import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models import BBBConv2d, BBBLinear, HBCNN
from utils import ensure_dir



def _sample(arr, max_points: int, rng):
    arr = arr.reshape(-1)
    if len(arr) <= max_points:
        return arr
    return arr[rng.choice(len(arr), max_points, replace=False)]


def save_hist(values, path, title, xlabel, bins: int = 100):
    ensure_dir(os.path.dirname(path))
    plt.figure(figsize=(6, 4))
    plt.hist(values, bins=bins)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def save_mu_sigma_plots(mu, sigma, out_dir, prefix, title_prefix, bins: int = 100):
    ensure_dir(out_dir)
    pd.DataFrame({"mu": mu, "sigma": sigma}).to_csv(os.path.join(out_dir, f"{prefix}_mu_sigma_sample.csv"), index=False)
    plt.figure(figsize=(6, 5))
    plt.scatter(mu, sigma, s=8, alpha=0.5)
    plt.xlabel("Mu")
    plt.ylabel("Sigma")
    plt.title(f"{title_prefix}: Mu-Sigma")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{prefix}_mu_sigma_scatter.png"), dpi=300)
    plt.close()
    save_hist(mu, os.path.join(out_dir, f"{prefix}_mu_hist.png"), f"{title_prefix}: Mu Histogram", "Mu", bins)
    save_hist(sigma, os.path.join(out_dir, f"{prefix}_sigma_hist.png"), f"{title_prefix}: Sigma Histogram", "Sigma", bins)


def collect_deterministic_sample(model, max_points=100_000, seed=42):
    rng = np.random.default_rng(seed)
    samples = []
    for name, param in model.named_parameters():
        if param.ndim >= 2 and name.endswith("weight"):
            arr = param.detach().cpu().numpy()
            samples.append(_sample(arr, min(max(1, max_points // 20), arr.size), rng))
    return _sample(np.concatenate(samples), max_points, rng) if samples else np.array([])


def collect_hbcnn_dcl_sample(model: HBCNN, max_points=100_000, seed=42):
    rng = np.random.default_rng(seed)
    samples = []
    for name, param in model.features.named_parameters():
        if param.ndim >= 2 and name.endswith("weight"):
            arr = param.detach().cpu().numpy()
            samples.append(_sample(arr, min(max(1, max_points // 20), arr.size), rng))
    return _sample(np.concatenate(samples), max_points, rng) if samples else np.array([])


def collect_bayesian_sample(model, max_points=100_000, seed=42):
    rng = np.random.default_rng(seed)
    mus = []
    sigmas = []
    for module in model.modules():
        if isinstance(module, (BBBConv2d, BBBLinear)):
            mu = module.weight_mu.detach().cpu().numpy().reshape(-1)
            sigma = module.rho_to_sigma(module.weight_rho).detach().cpu().numpy().reshape(-1)
            take = min(max(1, max_points // 30), len(mu))
            idx = rng.choice(len(mu), take, replace=False) if len(mu) > take else np.arange(len(mu))
            mus.append(mu[idx])
            sigmas.append(sigma[idx])
    if not mus:
        return np.array([]), np.array([])
    mu = np.concatenate(mus)
    sigma = np.concatenate(sigmas)
    if len(mu) > max_points:
        idx = rng.choice(len(mu), max_points, replace=False)
        mu = mu[idx]
        sigma = sigma[idx]
    return mu, sigma


def collect_fbcnn_bayesian_group_sample(model, group: str, max_points=100_000, seed=42):
    rng = np.random.default_rng(seed)
    mus = []
    sigmas = []
    module_type = BBBConv2d if group == "conv" else BBBLinear

    for module in model.modules():
        if isinstance(module, module_type):
            mu = module.weight_mu.detach().cpu().numpy().reshape(-1)
            sigma = module.rho_to_sigma(module.weight_rho).detach().cpu().numpy().reshape(-1)
            take = min(max(1, max_points // 30), len(mu))
            idx = rng.choice(len(mu), take, replace=False) if len(mu) > take else np.arange(len(mu))
            mus.append(mu[idx])
            sigmas.append(sigma[idx])

    if not mus:
        return np.array([]), np.array([])
    mu = np.concatenate(mus)
    sigma = np.concatenate(sigmas)
    if len(mu) > max_points:
        idx = rng.choice(len(mu), max_points, replace=False)
        mu = mu[idx]
        sigma = sigma[idx]
    return mu, sigma


def hbcnn_bfcl_mu_sigma(model: HBCNN):
    mu = model.bayes_fc.weight_mu.detach().cpu().numpy().reshape(-1)
    sigma = model.bayes_fc.rho_to_sigma(model.bayes_fc.weight_rho).detach().cpu().numpy().reshape(-1)
    return mu, sigma


def save_software_weight_statistics(model, model_type, out_dir, max_points=100_000, seed=42):
    if model_type == "fdcnn":
        values = collect_deterministic_sample(model, max_points, seed)
        pd.DataFrame({"weight": values}).to_csv(os.path.join(out_dir, "fdcnn_software_weight_sample.csv"), index=False)
        save_hist(values, os.path.join(out_dir, "fdcnn_software_weight_hist.png"), "FDCNN Software Weight Histogram", "Weight")
    elif model_type == "hbcnn":
        values = collect_hbcnn_dcl_sample(model, max_points, seed)
        pd.DataFrame({"weight": values}).to_csv(os.path.join(out_dir, "hbcnn_software_dcl_weight_sample.csv"), index=False)
        save_hist(values, os.path.join(out_dir, "hbcnn_software_dcl_weight_hist.png"), "HBCNN Software DCL Weight Histogram", "Weight")
        mu, sigma = hbcnn_bfcl_mu_sigma(model)
        save_mu_sigma_plots(mu, sigma, out_dir, "hbcnn_software_bfcl", "HBCNN Software BFCL")
    elif model_type == "fbcnn":
        mu, sigma = collect_bayesian_sample(model, max_points, seed)
        save_mu_sigma_plots(mu, sigma, out_dir, "fbcnn_software_bayesian", "FBCNN Software Bayesian Weights")


def save_mapped_weight_statistics(model, model_type, out_dir, max_points=100_000, seed=42, tag=None):
    prefix = model_type if tag is None else f"{model_type}_{tag}"
    title_suffix = "" if tag is None else f" ({tag})"
    if model_type == "fdcnn":
        values = collect_deterministic_sample(model, max_points, seed)
        pd.DataFrame({"weight": values}).to_csv(os.path.join(out_dir, f"{prefix}_mapped_weight_sample.csv"), index=False)
        save_hist(values, os.path.join(out_dir, f"{prefix}_mapped_weight_hist.png"), f"FDCNN Mapped Weight Histogram{title_suffix}", "Weight")
    elif model_type == "hbcnn":
        values = collect_hbcnn_dcl_sample(model, max_points, seed)
        pd.DataFrame({"weight": values}).to_csv(os.path.join(out_dir, f"{prefix}_mapped_dcl_weight_sample.csv"), index=False)
        save_hist(values, os.path.join(out_dir, f"{prefix}_mapped_dcl_weight_hist.png"), f"HBCNN Mapped DCL Weight Histogram{title_suffix}", "Weight")
        mu, sigma = hbcnn_bfcl_mu_sigma(model)
        save_mu_sigma_plots(mu, sigma, out_dir, f"{prefix}_mapped_bfcl", f"HBCNN Mapped BFCL{title_suffix}")
    elif model_type == "fbcnn":
        mu, sigma = collect_bayesian_sample(model, max_points, seed)
        save_mu_sigma_plots(mu, sigma, out_dir, f"{prefix}_mapped_bayesian", f"FBCNN Mapped Bayesian Weights{title_suffix}")
        conv_mu, conv_sigma = collect_fbcnn_bayesian_group_sample(model, "conv", max_points, seed)
        save_mu_sigma_plots(
            conv_mu,
            conv_sigma,
            out_dir,
            f"{prefix}_mapped_conv_bayesian",
            f"FBCNN Mapped Conv Bayesian Weights{title_suffix}",
        )
        fc_mu, fc_sigma = collect_fbcnn_bayesian_group_sample(model, "fc", max_points, seed)
        save_mu_sigma_plots(
            fc_mu,
            fc_sigma,
            out_dir,
            f"{prefix}_mapped_fc_bayesian",
            f"FBCNN Mapped FC Bayesian Weights{title_suffix}",
        )


def save_reliability_plot(curve_dict, path, title="Reliability Diagram"):
    ensure_dir(os.path.dirname(path))

    n_models = max(1, len(curve_dict))
    fig_width = max(5.0, 4.2 * n_models)
    fig, axes = plt.subplots(1, n_models, figsize=(fig_width, 4.4), sharey=True)
    if n_models == 1:
        axes = [axes]

    for ax, (label, df) in zip(axes, curve_dict.items()):
        if "bin_lower" in df and "bin_upper" in df:
            bin_lower = df["bin_lower"].to_numpy(dtype=float)
            bin_upper = df["bin_upper"].to_numpy(dtype=float)
            x = 0.5 * (bin_lower + bin_upper)
            width = 0.86 * np.nanmedian(bin_upper - bin_lower)
        elif "bin" in df:
            x = df["bin"].to_numpy(dtype=float)
            width = 0.08
        else:
            x = df.get("mean_predicted_probability", df.get("confidence")).to_numpy(dtype=float)
            width = 0.08

        conf_col = "mean_predicted_probability" if "mean_predicted_probability" in df else "confidence"
        acc_col = "fraction_of_positives" if "fraction_of_positives" in df else "accuracy"
        conf = df[conf_col].to_numpy(dtype=float)
        acc = df[acc_col].to_numpy(dtype=float)
        if "bin_fraction" in df:
            frac = df["bin_fraction"].to_numpy(dtype=float)
        elif "count" in df:
            counts = df["count"].to_numpy(dtype=float)
            frac = counts / max(1.0, np.nansum(counts))
        else:
            frac = np.ones(len(df), dtype=float) / max(1, len(df))
        mask = ~np.isnan(conf) & ~np.isnan(acc) & (frac > 0)

        acc_pct = 100.0 * acc[mask]
        conf_pct = 100.0 * conf[mask]
        x_plot = x[mask]
        gap_bottom = np.minimum(acc_pct, conf_pct)
        gap_height = np.abs(conf_pct - acc_pct)
        ece = float(np.nansum(frac * np.abs(acc - conf)))

        ax.bar(
            x_plot,
            acc_pct,
            width=width,
            color="blue",
            edgecolor="black",
            linewidth=0.8,
            alpha=0.95,
            label="Outputs",
        )
        ax.bar(
            x_plot,
            gap_height,
            width=width,
            bottom=gap_bottom,
            color="#c6c600",
            edgecolor="black",
            linewidth=0.8,
            alpha=0.95,
            label="Gap",
        )
        ax.plot([0, 1], [0, 100], linestyle="--", linewidth=1.2, color="black")
        ax.text(
            0.98,
            0.08,
            f"ECE={ece:.4f}",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=15,
            color="navy",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.55, "pad": 1.5},
        )
        ax.set_title(str(label))
        ax.set_xlabel("Confidence")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 100)
        ax.grid(True, axis="y", alpha=0.35)
        ax.legend(loc="upper left", frameon=True)

    axes[0].set_ylabel("Accuracy (%)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def save_ood_roc_plot(roc_dict, auc_dict, path, title="OOD Detection ROC"):
    ensure_dir(os.path.dirname(path))
    plt.figure(figsize=(5, 5))
    plt.plot([0, 1], [0, 1], linestyle="--", linewidth=1.2, color="gray", label="Random")
    for label, df in roc_dict.items():
        if "fpr" in df and "tpr" in df:
            x = df["fpr"].to_numpy(dtype=float)
            y = df["tpr"].to_numpy(dtype=float)
        else:
            x = df["one_minus_specificity"].to_numpy(dtype=float)
            y = df["sensitivity"].to_numpy(dtype=float)
        auc = auc_dict[label]
        plt.plot(x, y, linewidth=2, label=f"{label} ({auc:.2f})")
    plt.xlabel("1-Specificity")
    plt.ylabel("Sensitivity")
    plt.title(title)
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.legend()
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()
