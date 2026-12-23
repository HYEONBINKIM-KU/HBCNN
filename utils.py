import copy
import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Iterable, List

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from models import BBBConv2d, BBBLinear, FBCNN, FDCNN, HBCNN

if TYPE_CHECKING:
    from mapping import DeviceWeightPool


MODEL_ORDER = {"fdcnn": 0, "hbcnn": 1, "fbcnn": 2}
PHASE_ORDER = {"software": 0, "mapped": 1}


def ensure_dir(path: str):
    if path:
        os.makedirs(path, exist_ok=True)
    return path


def get_revision_dirs(out_dir: str) -> Dict[str, str]:
    dirs = {
        "root": out_dir,
        "revision": os.path.join(out_dir, "revision"),
        "metrics": os.path.join(out_dir, "revision", "metrics"),
        "figures": os.path.join(out_dir, "revision", "figures"),
        "tables": os.path.join(out_dir, "revision", "tables"),
        "checkpoints": os.path.join(out_dir, "revision", "checkpoints"),
    }
    for path in dirs.values():
        ensure_dir(path)
    return dirs


def classification_metrics(probs, labels, n_bins: int = 15):
    probs = np.asarray(probs)
    labels = np.asarray(labels).astype(int)
    eps = 1e-12
    preds = probs.argmax(axis=1)
    confs = probs.max(axis=1)
    acc = float(np.mean(preds == labels))
    nll = float(-np.mean(np.log(probs[np.arange(len(labels)), labels] + eps)))
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(labels)), labels] = 1.0
    brier = float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (confs > lo) & (confs <= hi) if i > 0 else (confs >= lo) & (confs <= hi)
        if np.any(mask):
            ece += float(np.mean(mask) * abs(np.mean(preds[mask] == labels[mask]) - np.mean(confs[mask])))
    return {"accuracy": acc, "nll": nll, "brier": brier, "ece": float(ece)}


def summarize_repeated_metrics(rows, keys, replicate):
    id_metrics = ["accuracy", "nll", "ece", "brier"]
    wide = rows.pivot(index=keys + [replicate] + id_metrics, columns="ood_dataset", values="ood_auroc")
    wide = wide.add_prefix("auroc_").reset_index()
    wide["accuracy_percent"] = 100 * wide.pop("accuracy")
    columns = ["accuracy_percent", "nll", "ece", "brier"] + [
        f"auroc_{name}" for name in ("SVHN", "CIFAR100", "TinyImageNet") if f"auroc_{name}" in wide
    ]
    grouped = wide.groupby(keys, sort=False)
    summary = grouped[columns].agg(["mean", "std"])
    summary.columns = ["_".join(name) for name in summary.columns]
    summary.insert(0, "n_runs", grouped.size())
    return summary.reset_index()


def save_repeated_metrics(rows, prefix, directory, keys, replicate):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    data = pd.DataFrame(rows)
    summary = summarize_repeated_metrics(data, keys, replicate)
    for name, frame in (("metrics", data), ("summary", summary)):
        path = directory / f"{prefix}_{name}.csv"
        frame.to_csv(path, index=False)
        print("Saved:", path, flush=True)
    return data, summary


def iter_dtd_seed_rows(baseline, model_name, cv, condition, test_loader, ood_loaders, *, perturb, evaluate, seeds, mc_samples):
    for seed in seeds:
        print(f"[{model_name} | {condition} | seed={seed}] Evaluating...", flush=True)
        varied = perturb(baseline, model_name, cv, seed)
        phase = f"fixed_assignment_independent_cell_variation_seed{seed}"
        seed_rows = evaluate(varied, model_name, phase, test_loader, ood_loaders, mc_samples, evaluation_key="dtd_shared")
        for row in seed_rows:
            row.update({
                "condition": condition,
                "encoding": "independent_effective_weight_and_sigma_variation_no_remapping",
                "variation_seed": seed,
                **{f"cv_{key}": value for key, value in cv.items()},
            })
        del varied
        yield seed_rows


def predictive_entropy(probs, eps=1e-12):
    probs = np.asarray(probs)
    return -np.sum(probs * np.log(np.clip(probs, eps, 1.0)), axis=1)


def _average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(len(values), dtype=float)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_values[end] == sorted_values[start]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + end - 1) + 1.0
        start = end
    return ranks


def auroc_binary(scores_id, scores_ood):
    id_scores = np.asarray(scores_id, dtype=float)
    ood_scores = np.asarray(scores_ood, dtype=float)
    scores = np.concatenate([id_scores, ood_scores])
    labels = np.concatenate([np.zeros_like(id_scores), np.ones_like(ood_scores)])
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = _average_ranks(scores)
    pos_rank_sum = ranks[labels == 1].sum()
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def reliability_curve_df(probs, labels, n_bins: int = 10):
    probs = np.asarray(probs)
    labels = np.asarray(labels).astype(int)
    preds = probs.argmax(axis=1)
    confs = probs.max(axis=1)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    total = max(1, len(labels))
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (confs >= lo) & (confs <= hi) if i == 0 else (confs > lo) & (confs <= hi)
        count = int(mask.sum())
        confidence = float(np.mean(confs[mask])) if count else np.nan
        accuracy = float(np.mean(preds[mask] == labels[mask])) if count else np.nan
        rows.append(
            {
                "bin": i,
                "bin_lower": lo,
                "bin_upper": hi,
                "confidence": confidence,
                "accuracy": accuracy,
                "count": count,
                "mean_predicted_probability": confidence,
                "fraction_of_positives": accuracy,
                "bin_fraction": count / total,
            }
        )
    return pd.DataFrame(rows)


def roc_curve_binary_df(scores_id, scores_ood):
    id_scores = np.asarray(scores_id, dtype=float)
    ood_scores = np.asarray(scores_ood, dtype=float)
    scores = np.concatenate([id_scores, ood_scores])
    labels = np.concatenate([np.zeros_like(id_scores), np.ones_like(ood_scores)])
    thresholds = np.r_[np.inf, np.sort(np.unique(scores))[::-1], -np.inf]
    rows = []
    positives = max(1, int(labels.sum()))
    negatives = max(1, int((1 - labels).sum()))
    for threshold in thresholds:
        pred = scores >= threshold
        tp = int(np.sum(pred & (labels == 1)))
        fp = int(np.sum(pred & (labels == 0)))
        rows.append({"threshold": float(threshold), "tpr": tp / positives, "fpr": fp / negatives})
    return pd.DataFrame(rows)


@torch.no_grad()
def predict_proba_deterministic(model, loader, device):
    model.eval()
    probs_all, labels_all = [], []
    for x, y in loader:
        x = x.to(device)
        probs_all.append(F.softmax(model(x), dim=1).cpu().numpy())
        labels_all.append(y.numpy())
    return np.concatenate(probs_all, axis=0), np.concatenate(labels_all, axis=0)


@torch.no_grad()
def predict_proba_mc(model, loader, device, mc_samples: int):
    model.eval()
    probs_all, labels_all = [], []
    for x, y in loader:
        x = x.to(device)
        prob_sum = None
        for _ in range(mc_samples):
            logits, _ = model(x, sample=True)
            probs = F.softmax(logits, dim=1)
            prob_sum = probs if prob_sum is None else prob_sum + probs
        probs_all.append((prob_sum / mc_samples).cpu().numpy())
        labels_all.append(y.numpy())
    return np.concatenate(probs_all, axis=0), np.concatenate(labels_all, axis=0)


@torch.no_grad()
def predict_proba_mc_with_uncertainty(model, loader, device, mc_samples: int):
    model.eval()
    probs_all, labels_all, entropy_all, aleatoric_all, epistemic_all = [], [], [], [], []
    eps = 1e-12
    for x, y in loader:
        x = x.to(device)
        samples = []
        for _ in range(mc_samples):
            logits, _ = model(x, sample=True)
            samples.append(F.softmax(logits, dim=1))
        stacked = torch.stack(samples, dim=0)
        mean_probs = stacked.mean(dim=0)
        each_entropy = -(stacked * torch.log(stacked.clamp_min(eps))).sum(dim=2)
        aleatoric = each_entropy.mean(dim=0)
        entropy = -(mean_probs * torch.log(mean_probs.clamp_min(eps))).sum(dim=1)
        epistemic = torch.clamp(entropy - aleatoric, min=0.0)
        probs_all.append(mean_probs.cpu().numpy())
        labels_all.append(y.numpy())
        entropy_all.append(entropy.cpu().numpy())
        aleatoric_all.append(aleatoric.cpu().numpy())
        epistemic_all.append(epistemic.cpu().numpy())
    return (
        np.concatenate(probs_all, axis=0),
        np.concatenate(labels_all, axis=0),
        {
            "predictive_entropy": np.concatenate(entropy_all, axis=0),
            "aleatoric": np.concatenate(aleatoric_all, axis=0),
            "epistemic": np.concatenate(epistemic_all, axis=0),
        },
    )


def load_cfg(out_dir: str = "./outputs"):
    from common import Config, load_config
    config_path = os.path.join(out_dir, "config.json")
    return load_config(config_path) if os.path.exists(config_path) else Config(out_dir=out_dir)


def load_fdcnn(path: str, device: torch.device) -> FDCNN:
    from common import load_checkpoint
    from models import FDCNN as FDCNNModel
    ckpt = load_checkpoint(path, device)
    model = FDCNNModel(num_classes=ckpt.get("num_classes", 10), use_bn=True).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    return model


def load_hbcnn(path: str, device: torch.device, cfg) -> HBCNN:
    from common import load_checkpoint
    from models import HBCNN as HBCNNModel
    ckpt = load_checkpoint(path, device)
    model = HBCNNModel(
        num_classes=ckpt.get("num_classes", 10),
        prior_sigma=ckpt.get("prior_sigma", cfg.hbcnn_prior_sigma),
        posterior_init_sigma=ckpt.get("posterior_init_sigma", cfg.hbcnn_posterior_init_sigma),
        use_bn=True,
        freeze_features=True,
    ).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    return model


def load_fbcnn(path: str, device: torch.device, cfg) -> FBCNN:
    from common import load_checkpoint
    from models import FBCNN as FBCNNModel
    ckpt = load_checkpoint(path, device)
    model = FBCNNModel(
        num_classes=ckpt.get("num_classes", 10),
        prior_sigma=ckpt.get("prior_sigma", cfg.fbcnn_prior_sigma),
        posterior_init_sigma=ckpt.get("posterior_init_sigma", cfg.fbcnn_posterior_init_sigma),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    return model


def load_model_for_family(model_name: str, phase: str, out_dir: str, device: torch.device, cfg):
    path = os.path.join(out_dir, f"{model_name}_{phase}.pth")
    if model_name == "fdcnn":
        return load_fdcnn(path, device)
    if model_name == "hbcnn":
        return load_hbcnn(path, device, cfg)
    if model_name == "fbcnn":
        return load_fbcnn(path, device, cfg)
    raise ValueError(model_name)


def load_all_models(out_dir: str, cfg, device: torch.device) -> Dict[str, torch.nn.Module]:
    return {
        "fdcnn_software": load_fdcnn(os.path.join(out_dir, "fdcnn_software.pth"), device),
        "fdcnn_mapped": load_fdcnn(os.path.join(out_dir, "fdcnn_mapped.pth"), device),
        "hbcnn_software": load_hbcnn(os.path.join(out_dir, "hbcnn_software.pth"), device, cfg),
        "hbcnn_mapped": load_hbcnn(os.path.join(out_dir, "hbcnn_mapped.pth"), device, cfg),
        "fbcnn_software": load_fbcnn(os.path.join(out_dir, "fbcnn_software.pth"), device, cfg),
        "fbcnn_mapped": load_fbcnn(os.path.join(out_dir, "fbcnn_mapped.pth"), device, cfg),
    }


def predict_by_type(model, model_type: str, loader, device, mc_samples: int):
    if model_type == "fdcnn":
        probs, labels = predict_proba_deterministic(model, loader, device)
        return probs, labels, {"predictive_entropy": predictive_entropy(probs)}
    return predict_proba_mc_with_uncertainty(model, loader, device, mc_samples)


def eval_seed(base_seed, *parts):
    text = "|".join(str(part) for part in parts)
    return int(base_seed + sum((idx + 1) * ord(ch) for idx, ch in enumerate(text)))


def stable_eval_seed(base_seed: int, *parts) -> int:
    seed = int(base_seed) & 0x7FFFFFFF
    for part in parts:
        for ch in str(part):
            seed = (seed * 131 + ord(ch)) & 0x7FFFFFFF
    return seed


def safe_name(value) -> str:
    import re
    return re.sub(r"[^0-9A-Za-z_.-]+", "_", str(value)).strip("_")


def state_sort_key(value) -> int:
    import re
    match = re.search(r"\d+", str(value))
    return int(match.group(0)) if match else 0


def uncertainty_means(prefix: str, uncertainty: Dict[str, np.ndarray]) -> Dict[str, float]:
    return {
        f"{prefix}_predictive_entropy_mean": float(np.mean(uncertainty["predictive_entropy"])),
        f"{prefix}_aleatoric_mean": float(np.mean(uncertainty["aleatoric"])),
        f"{prefix}_epistemic_mean": float(np.mean(uncertainty["epistemic"])),
    }


def state_dict_cpu(model) -> Dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def evaluate_one_model_phase(model, model_type, name, phase, test_loader, ood_loaders, cfg, device, out_dir):
    from common import set_seed
    ensure_dir(out_dir)
    set_seed(eval_seed(cfg.seed, name, phase, "id"))
    probs_id, labels_id, uncertainty_id = predict_by_type(model, model_type, test_loader, device, cfg.mc_test_samples)
    metrics = classification_metrics(probs_id, labels_id, n_bins=cfg.ece_bins)
    reliability_path = os.path.join(out_dir, f"{name}_{phase}_reliability_curve.csv")
    reliability_curve_df(probs_id, labels_id, n_bins=cfg.ece_bins).to_csv(reliability_path, index=False)
    pred_details = pd.DataFrame(
        {
            "label": labels_id,
            "prediction": probs_id.argmax(axis=1),
            "confidence": probs_id.max(axis=1),
            "correct": (probs_id.argmax(axis=1) == labels_id).astype(int),
            "predictive_entropy": uncertainty_id["predictive_entropy"],
        }
    )
    if "epistemic" in uncertainty_id:
        pred_details["epistemic_uncertainty"] = uncertainty_id["epistemic"]
        pred_details["aleatoric_uncertainty"] = uncertainty_id["aleatoric"]
    pred_details_path = os.path.join(out_dir, f"{name}_{phase}_prediction_details.csv")
    pred_details.to_csv(pred_details_path, index=False)
    print(
        f"[{name} | {phase}] Acc={metrics['accuracy']*100:.2f}% "
        f"NLL={metrics['nll']:.4f} ECE={metrics['ece']:.4f} Brier={metrics['brier']:.4f}"
    )
    rows = []
    entropy_id = uncertainty_id["predictive_entropy"]
    for ood_name, ood_loader in ood_loaders.items():
        set_seed(eval_seed(cfg.seed, name, phase, ood_name))
        probs_ood, _, uncertainty_ood = predict_by_type(model, model_type, ood_loader, device, cfg.mc_test_samples)
        entropy_ood = uncertainty_ood["predictive_entropy"]
        ood_auc = auroc_binary(entropy_id, entropy_ood)
        roc_path = os.path.join(out_dir, f"{name}_{phase}_{ood_name}_ood_roc_entropy.csv")
        roc_curve_binary_df(entropy_id, entropy_ood).to_csv(roc_path, index=False)
        row = {
            "model": name,
            "phase": phase,
            "ood_dataset": ood_name,
            **metrics,
            "ood_auroc": ood_auc,
            "ood_auroc_entropy": ood_auc,
            "reliability_curve_csv": reliability_path,
            "ood_roc_entropy_csv": roc_path,
            "prediction_details_csv": pred_details_path,
        }
        rows.append(row)
        print(f"[{name} | {phase} | {ood_name}] OOD_AUROC={ood_auc:.4f}")
    return rows


def evaluate_id_and_ood(model, model_type, model_name, phase, id_loader, ood_loaders, cfg, device, out_dir):
    return evaluate_one_model_phase(model, model_type, model_name, phase, id_loader, ood_loaders, cfg, device, out_dir)


def sort_eval_summary(summary_df: pd.DataFrame, cfg) -> pd.DataFrame:
    ood_order = {name: idx for idx, name in enumerate(cfg.ood_datasets)}
    df = summary_df.copy()
    df["_model_order"] = df["model"].map(MODEL_ORDER).fillna(99)
    df["_phase_order"] = df["phase"].map(PHASE_ORDER).fillna(99)
    df["_ood_order"] = df["ood_dataset"].map(ood_order).fillna(99)
    return df.sort_values(["_model_order", "_phase_order", "_ood_order"]).drop(columns=["_model_order", "_phase_order", "_ood_order"]).reset_index(drop=True)


def update_eval_summary_csv(new_rows, out_dir: str, cfg):
    summary_path = os.path.join(out_dir, "all_model_eval_summary.csv")
    new_df = pd.DataFrame(new_rows)
    if os.path.exists(summary_path):
        old_df = pd.read_csv(summary_path)
        old_df = old_df[[col for col in old_df.columns if col in new_df.columns]]
        old_df = old_df[~old_df["model"].isin(new_df["model"].unique())]
        summary_df = pd.concat([old_df, new_df], ignore_index=True)
    else:
        summary_df = new_df
    summary_df = sort_eval_summary(summary_df, cfg)
    summary_df.to_csv(summary_path, index=False)
    print(f"Saved summary -> {summary_path}")
    return summary_df


def refresh_summary_plots(summary_df: pd.DataFrame, out_dir: str):
    if summary_df.empty:
        return
    import importlib
    import plotting
    plotting = importlib.reload(plotting)
    save_reliability_plot = plotting.save_reliability_plot
    save_ood_roc_plot = plotting.save_ood_roc_plot
    for phase in summary_df["phase"].drop_duplicates():
        phase_df = summary_df[summary_df["phase"] == phase]
        first_ood = phase_df["ood_dataset"].iloc[0]
        first_ood_df = phase_df[phase_df["ood_dataset"] == first_ood]
        reliability, roc, auc = {}, {}, {}
        for _, row in first_ood_df.iterrows():
            label = row["model"].upper()
            reliability[label] = pd.read_csv(row["reliability_curve_csv"])
            roc[label] = pd.read_csv(row["ood_roc_entropy_csv"])
            auc[label] = row["ood_auroc_entropy"]
        save_reliability_plot(reliability, os.path.join(out_dir, f"{phase}_reliability_diagram.png"), f"{phase.title()} Reliability Diagram")
        save_ood_roc_plot(roc, auc, os.path.join(out_dir, f"{phase}_ood_roc_entropy_{first_ood}.png"), f"{phase.title()} OOD ROC ({first_ood})")


def evaluate_model_family(model_name: str, out_dir: str = "./outputs"):
    from common import get_cifar10_loaders, get_device, get_ood_loaders, load_config, set_seed
    cfg = load_config(os.path.join(out_dir, "config.json"))
    set_seed(cfg.seed)
    device = get_device()
    print(f"Device: {device}")
    print(f"Evaluating model family: {model_name}")
    _, _, test_loader = get_cifar10_loaders(cfg)
    ood_loaders = get_ood_loaders(cfg)
    rows = []
    for phase in ("software", "mapped"):
        model = load_model_for_family(model_name, phase, out_dir, device, cfg)
        rows.extend(evaluate_one_model_phase(model, model_name, model_name, phase, test_loader, ood_loaders, cfg, device, out_dir))
    summary_df = update_eval_summary_csv(rows, out_dir, cfg)
    refresh_summary_plots(summary_df, out_dir)
    return summary_df[summary_df["model"] == model_name].reset_index(drop=True)


@torch.no_grad()
def predict_probs_with_input_noise(model, model_type: str, loader, device: torch.device, mc_samples: int, input_noise_sigma: float):
    model.eval()
    probs_all, labels_all = [], []
    for x, y in loader:
        x = x.to(device)
        if input_noise_sigma > 0:
            x = x + torch.randn_like(x) * input_noise_sigma
        if model_type == "fdcnn":
            probs = F.softmax(model(x), dim=1)
        else:
            prob_sum = None
            for _ in range(mc_samples):
                logits, _ = model(x, sample=True)
                probs = F.softmax(logits, dim=1)
                prob_sum = probs if prob_sum is None else prob_sum + probs
            probs = prob_sum / mc_samples
        probs_all.append(probs.cpu().numpy())
        labels_all.append(y.numpy())
    return np.concatenate(probs_all, axis=0), np.concatenate(labels_all, axis=0)


def evaluate_at_input_noise(model, model_type: str, model_name: str, phase: str, id_loader, ood_loader, ood_name: str, cfg, device: torch.device, input_noise_sigma: float) -> Dict[str, float]:
    probs_id, labels_id = predict_probs_with_input_noise(model, model_type, id_loader, device, cfg.mc_test_samples, input_noise_sigma)
    probs_ood, _ = predict_probs_with_input_noise(model, model_type, ood_loader, device, cfg.mc_test_samples, input_noise_sigma)
    metrics = classification_metrics(probs_id, labels_id, n_bins=cfg.ece_bins)
    return {
        "model": model_name,
        "phase": phase,
        "ood_dataset": ood_name,
        "input_noise_sigma": input_noise_sigma,
        **metrics,
        "ood_auroc_entropy": float(auroc_binary(predictive_entropy(probs_id), predictive_entropy(probs_ood))),
    }


def set_hbcnn_bfcl_sigma_multiplier(model: HBCNN, multiplier: float) -> HBCNN:
    new_model = copy.deepcopy(model)
    with torch.no_grad():
        sigma = new_model.bayes_fc.rho_to_sigma(new_model.bayes_fc.weight_rho)
        sigma_scaled = torch.clamp(sigma * multiplier, min=1e-12)
        new_model.bayes_fc.weight_rho.copy_(new_model.bayes_fc.sigma_to_rho(sigma_scaled))
    new_model.eval()
    return new_model


def summarize_hbcnn_bfcl_sigma(model: HBCNN) -> Dict[str, float]:
    with torch.no_grad():
        sigma = model.bayes_fc.rho_to_sigma(model.bayes_fc.weight_rho).detach().cpu().numpy().reshape(-1)
        mu = model.bayes_fc.weight_mu.detach().cpu().numpy().reshape(-1)
    return {
        "mu_max_abs": float(np.max(np.abs(mu))),
        "sigma_mean": float(np.mean(sigma)),
        "sigma_std": float(np.std(sigma)),
        "sigma_min": float(np.min(sigma)),
        "sigma_max": float(np.max(sigma)),
        "sigma_median": float(np.median(sigma)),
    }


def used_wb_state_table(software_model: HBCNN, mapped_model: HBCNN, out_csv: str = None) -> pd.DataFrame:
    with torch.no_grad():
        sw_mu = software_model.bayes_fc.weight_mu.detach().cpu().numpy().reshape(-1)
        sw_sigma = software_model.bayes_fc.rho_to_sigma(software_model.bayes_fc.weight_rho).detach().cpu().numpy().reshape(-1)
        mp_mu = mapped_model.bayes_fc.weight_mu.detach().cpu().numpy().reshape(-1)
        mp_sigma = mapped_model.bayes_fc.rho_to_sigma(mapped_model.bayes_fc.weight_rho).detach().cpu().numpy().reshape(-1)
    df = pd.DataFrame({"software_mu": sw_mu, "software_sigma": sw_sigma, "mapped_mu": mp_mu, "mapped_sigma": mp_sigma})
    state_df = df.groupby(["mapped_mu", "mapped_sigma"]).size().reset_index(name="count").sort_values("count", ascending=False)
    state_df["usage_ratio"] = state_df["count"] / len(df)
    if out_csv is not None:
        ensure_dir(os.path.dirname(out_csv))
        state_df.to_csv(out_csv, index=False)
    return state_df


def apply_hbcnn_dcl_multiplicative_noise(model: HBCNN, cv: float, seed: int = 42) -> HBCNN:
    torch.manual_seed(seed)
    new_model = copy.deepcopy(model)
    with torch.no_grad():
        for name, param in new_model.features.named_parameters():
            if param.ndim >= 2 and name.endswith("weight"):
                param.mul_(1.0 + torch.randn_like(param) * cv)
    new_model.eval()
    return new_model


def apply_hbcnn_dcl_additive_noise(model: HBCNN, sigma: float, seed: int = 42) -> HBCNN:
    torch.manual_seed(seed)
    new_model = copy.deepcopy(model)
    with torch.no_grad():
        for name, param in new_model.features.named_parameters():
            if param.ndim >= 2 and name.endswith("weight"):
                param.add_(torch.randn_like(param) * sigma)
    new_model.eval()
    return new_model


def sampled_deterministic_error(software_model, mapped_model, scope: str, max_points: int = 100_000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    if scope == "fdcnn":
        sw_params = dict(software_model.named_parameters())
        mp_params = dict(mapped_model.named_parameters())
        names = [name for name, p in sw_params.items() if p.ndim >= 2 and name.endswith("weight")]
    elif scope == "hbcnn_dcl":
        sw_params = dict(software_model.features.named_parameters())
        mp_params = dict(mapped_model.features.named_parameters())
        names = [name for name, p in sw_params.items() if p.ndim >= 2 and name.endswith("weight")]
    else:
        raise ValueError("scope must be 'fdcnn' or 'hbcnn_dcl'.")
    for name in names:
        sw = sw_params[name].detach().cpu().numpy().reshape(-1)
        mp = mp_params[name].detach().cpu().numpy().reshape(-1)
        take = min(max(1, max_points // max(1, len(names))), len(sw))
        idx = rng.choice(len(sw), take, replace=False) if len(sw) > take else np.arange(len(sw))
        err = mp[idx] - sw[idx]
        rows.append(pd.DataFrame({"layer": name, "software_weight": sw[idx], "mapped_weight": mp[idx], "error": err, "abs_error": np.abs(err)}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def sampled_bayesian_error(software_model, mapped_model, max_points: int = 100_000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    sw_modules = dict(software_model.named_modules())
    mp_modules = dict(mapped_model.named_modules())
    bbb_names = [name for name, module in sw_modules.items() if isinstance(module, (BBBConv2d, BBBLinear))]
    for name in bbb_names:
        sw_module = sw_modules[name]
        mp_module = mp_modules[name]
        sw_mu = sw_module.weight_mu.detach().cpu().numpy().reshape(-1)
        sw_sigma = sw_module.rho_to_sigma(sw_module.weight_rho).detach().cpu().numpy().reshape(-1)
        mp_mu = mp_module.weight_mu.detach().cpu().numpy().reshape(-1)
        mp_sigma = mp_module.rho_to_sigma(mp_module.weight_rho).detach().cpu().numpy().reshape(-1)
        take = min(max(1, max_points // max(1, len(bbb_names))), len(sw_mu))
        idx = rng.choice(len(sw_mu), take, replace=False) if len(sw_mu) > take else np.arange(len(sw_mu))
        mu_err = mp_mu[idx] - sw_mu[idx]
        sigma_err = mp_sigma[idx] - sw_sigma[idx]
        rows.append(
            pd.DataFrame(
                {
                    "layer": name,
                    "software_mu": sw_mu[idx],
                    "software_sigma": sw_sigma[idx],
                    "mapped_mu": mp_mu[idx],
                    "mapped_sigma": mp_sigma[idx],
                    "mu_error": mu_err,
                    "sigma_error": sigma_err,
                    "abs_mu_error": np.abs(mu_err),
                    "abs_sigma_error": np.abs(sigma_err),
                    "l2_error": np.sqrt(mu_err**2 + sigma_err**2),
                }
            )
        )
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def error_summary(df: pd.DataFrame, error_cols: Iterable[str]) -> pd.DataFrame:
    rows = []
    for col in error_cols:
        if col not in df.columns:
            continue
        values = df[col].dropna().to_numpy()
        rows.append({"metric": col, "mean": float(np.mean(values)), "std": float(np.std(values)), "median": float(np.median(values)), "max": float(np.max(values)), "p95": float(np.percentile(values, 95)), "p99": float(np.percentile(values, 99))})
    return pd.DataFrame(rows)


def save_line_plot(df: pd.DataFrame, x: str, y_cols: List[str], path: str, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ensure_dir(os.path.dirname(path))
    plt.figure(figsize=(6, 4))
    for y in y_cols:
        if y in df.columns:
            plt.plot(df[x], df[y], marker="o", label=y)
    plt.xlabel(x)
    plt.ylabel("Metric value")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()



def supplementary_root():
    return os.path.dirname(os.path.abspath(__file__))


def supplementary_out_dir():
    return os.path.join(supplementary_root(), "outputs")


def set_supplementary_cwd():
    os.chdir(supplementary_root())


def run_train_fdcnn():
    set_supplementary_cwd()
    try:
        from IPython.display import display
    except Exception:
        display = print
    import os

    from common import (
        Config,
        eval_deterministic_loss_acc,
        get_cifar10_loaders,
        get_device,
        save_checkpoint,
        save_config,
        save_history,
        set_seed,
        train_fdcnn_with_snapshot,
    )
    from models import FDCNN
    from plotting import save_software_weight_statistics


    def _run_train_fdcnn_main():
        cfg = Config()
        os.makedirs(cfg.out_dir, exist_ok=True)
        save_config(cfg, os.path.join(cfg.out_dir, "config.json"))
        set_seed(cfg.seed)
        device = get_device()

        print(f"Device: {device}")
        print("Training: FDCNN only")
        print(f"Train augmentation: {'ON' if cfg.use_train_augmentation else 'OFF'}")
        print("Validation/test/OOD augmentation: OFF")
        print("Mapping policy: no conv/linear bias, BatchNorm affine=False")

        train_loader, valid_loader, test_loader = get_cifar10_loaders(cfg)

        fdcnn = FDCNN(num_classes=10, use_bn=True).to(device)
        fdcnn_history, fdcnn_best_state, fdcnn_best_info, fdcnn_dcl_state, fdcnn_dcl_info = train_fdcnn_with_snapshot(
            fdcnn,
            train_loader,
            valid_loader,
            cfg,
            device,
            snapshot_epoch=cfg.hbcnn_dcl_snapshot_epoch,
        )

        save_history(fdcnn_history, os.path.join(cfg.out_dir, "fdcnn_metrics.csv"))
        fdcnn.load_state_dict(fdcnn_best_state, strict=True)
        fdcnn_loss, fdcnn_acc = eval_deterministic_loss_acc(fdcnn, test_loader, device)
        print(
            f"[FDCNN] Best Val {fdcnn_best_info['val_acc']*100:.2f}% "
            f"@ epoch {fdcnn_best_info['epoch']} | "
            f"Test Loss {fdcnn_loss:.4f}, Test Acc {fdcnn_acc*100:.2f}%"
        )

        save_checkpoint(
            os.path.join(cfg.out_dir, "fdcnn_software.pth"),
            {
                "model_type": "fdcnn",
                "state_dict": fdcnn.state_dict(),
                "num_classes": 10,
                "trained_epochs": cfg.fdcnn_epochs,
                "selected_epoch": fdcnn_best_info["epoch"],
                "best_val_acc": fdcnn_best_info["val_acc"],
                "best_val_loss": fdcnn_best_info["val_loss"],
                "augmentation": "train_random_crop_flip" if cfg.use_train_augmentation else "none",
                "bn_affine": False,
                "bias": False,
            },
        )
        save_checkpoint(
            os.path.join(cfg.out_dir, "fdcnn_best_first50_for_hbcnn_dcl.pth"),
            {
                "model_type": "fdcnn",
                "state_dict": fdcnn_dcl_state,
                "num_classes": 10,
                "selected_epoch": fdcnn_dcl_info["epoch"],
                "best_val_acc": fdcnn_dcl_info["val_acc"],
                "best_val_loss": fdcnn_dcl_info["val_loss"],
                "selection_window": f"epochs_1_to_{cfg.hbcnn_dcl_snapshot_epoch}",
                "purpose": "HBCNN deterministic feature initialization from best validation checkpoint within first window",
                "augmentation": "train_random_crop_flip" if cfg.use_train_augmentation else "none",
                "bn_affine": False,
                "bias": False,
            },
        )
        save_checkpoint(
            os.path.join(cfg.out_dir, "fdcnn_snapshot_for_hbcnn_dcl.pth"),
            {
                "model_type": "fdcnn",
                "state_dict": fdcnn_dcl_state,
                "num_classes": 10,
                "selected_epoch": fdcnn_dcl_info["epoch"],
                "best_val_acc": fdcnn_dcl_info["val_acc"],
                "best_val_loss": fdcnn_dcl_info["val_loss"],
                "alias_of": "fdcnn_best_first50_for_hbcnn_dcl.pth",
                "purpose": "Backward-compatible HBCNN DCL initialization checkpoint",
                "augmentation": "train_random_crop_flip" if cfg.use_train_augmentation else "none",
                "bn_affine": False,
                "bias": False,
            },
        )
        save_software_weight_statistics(fdcnn, "fdcnn", cfg.out_dir, cfg.plot_sample_points, cfg.seed)


    return _run_train_fdcnn_main()


def run_train_hbcnn():
    set_supplementary_cwd()
    try:
        from IPython.display import display
    except Exception:
        display = print
    import os
    import importlib

    import common

    common = importlib.reload(common)
    from common import (
        get_cifar10_loaders,
        get_device,
        load_checkpoint,
        load_or_create_config,
        save_checkpoint,
        save_history,
        set_seed,
        train_bayesian_model,
    )
    from models import FDCNN, HBCNN
    from plotting import save_software_weight_statistics


    def _run_train_hbcnn_main():
        out_dir = "./outputs"
        cfg = load_or_create_config(out_dir)

        cfg.beta_type = 1e-2
        cfg.prior_sigma = 0.004
        cfg.posterior_init_sigma = 0.0005
        cfg.hbcnn_prior_sigma = 0.004
        cfg.hbcnn_posterior_init_sigma = 0.0005
        set_seed(cfg.seed)
        device = get_device()

        print(f"Device: {device}")
        print("Training: HBCNN only")
        print("Required input: outputs/fdcnn_best_first50_for_hbcnn_dcl.pth")
        print(f"Bayesian loss: CE + beta * KL / train_size, beta_type={cfg.beta_type}")

        snapshot_path = os.path.join(cfg.out_dir, "fdcnn_best_first50_for_hbcnn_dcl.pth")
        if not os.path.exists(snapshot_path):
            fallback_path = os.path.join(cfg.out_dir, "fdcnn_snapshot_for_hbcnn_dcl.pth")
            if os.path.exists(fallback_path):
                snapshot_path = fallback_path
            else:
                raise FileNotFoundError(
                    "HBCNN requires the best FDCNN DCL checkpoint from the first training window. "
                    "Run 01_Training.ipynb first, or place the checkpoint at "
                    f"{snapshot_path}."
                )

        train_loader, valid_loader, _ = get_cifar10_loaders(cfg)

        snapshot_ckpt = load_checkpoint(snapshot_path, device)
        fdcnn_snapshot = FDCNN(num_classes=snapshot_ckpt.get("num_classes", 10), use_bn=True).to(device)
        fdcnn_snapshot.load_state_dict(snapshot_ckpt["state_dict"], strict=True)
        fdcnn_snapshot.eval()

        hbcnn = HBCNN(
            num_classes=10,
            prior_sigma=cfg.hbcnn_prior_sigma,
            posterior_init_sigma=cfg.hbcnn_posterior_init_sigma,
            use_bn=True,
            pretrained_backbone=fdcnn_snapshot.backbone,
            freeze_features=True,
        ).to(device)

        print(
            f"[HBCNN] Trainable parameters: "
            f"{sum(p.numel() for p in hbcnn.parameters() if p.requires_grad):,} / "
            f"{sum(p.numel() for p in hbcnn.parameters()):,}"
        )

        hbcnn_lr_total_epochs = cfg.hbcnn_dcl_snapshot_epoch + cfg.hbcnn_bfcl_epochs
        hbcnn_history, hbcnn_best_state, hbcnn_best_info = train_bayesian_model(
            hbcnn,
            train_loader,
            valid_loader,
            cfg,
            device,
            cfg.hbcnn_bfcl_epochs,
            cfg.hbcnn_bfcl_lr,
            "HBCNN-BFCL",
            scheduler_total_epochs=hbcnn_lr_total_epochs,
            scheduler_start_epoch=cfg.hbcnn_dcl_snapshot_epoch,
        )
        save_history(hbcnn_history, os.path.join(cfg.out_dir, "hbcnn_metrics.csv"))
        hbcnn.load_state_dict(hbcnn_best_state, strict=True)

        save_checkpoint(
            os.path.join(cfg.out_dir, "hbcnn_software.pth"),
            {
                "model_type": "hbcnn",
                "state_dict": hbcnn.state_dict(),
                "num_classes": 10,
                "prior_sigma": cfg.hbcnn_prior_sigma,
                "posterior_init_sigma": cfg.hbcnn_posterior_init_sigma,
                "beta_type": cfg.beta_type,
                "dcl_init": snapshot_path,
                "dcl_selected_epoch": snapshot_ckpt.get("selected_epoch"),
                "dcl_best_val_acc": snapshot_ckpt.get("best_val_acc"),
                "dcl_frozen": True,
                "bfcl_epochs": cfg.hbcnn_bfcl_epochs,
                "bfcl_lr_base": cfg.hbcnn_bfcl_lr,
                "bfcl_lr_scheduler_start_epoch": cfg.hbcnn_dcl_snapshot_epoch,
                "bfcl_lr_scheduler_total_epochs": hbcnn_lr_total_epochs,
                "selected_epoch": hbcnn_best_info["epoch"],
                "best_val_acc": hbcnn_best_info["val_acc"],
                "best_val_elbo": hbcnn_best_info["val_elbo"],
                "augmentation": "train_random_crop_flip" if cfg.use_train_augmentation else "none",
                "bn_affine": False,
                "bias": False,
            },
        )
        save_software_weight_statistics(hbcnn, "hbcnn", cfg.out_dir, cfg.plot_sample_points, cfg.seed)


    return _run_train_hbcnn_main()


def run_train_fbcnn():
    set_supplementary_cwd()
    try:
        from IPython.display import display
    except Exception:
        display = print
    import os
    import importlib

    import common

    common = importlib.reload(common)
    from common import (
        get_cifar10_loaders,
        get_device,
        load_or_create_config,
        save_checkpoint,
        save_history,
        set_seed,
        train_bayesian_model,
    )
    from models import FBCNN
    from plotting import save_software_weight_statistics


    def _run_train_fbcnn_main():
        out_dir = "./outputs"
        cfg = load_or_create_config(out_dir)

        cfg.beta_type = 1e-4
        cfg.prior_sigma = 0.025
        cfg.posterior_init_sigma = 0.025
        cfg.fbcnn_prior_sigma = 0.025
        cfg.fbcnn_posterior_init_sigma = 0.025
        set_seed(cfg.seed)
        device = get_device()

        print(f"Device: {device}")
        print("Training: FBCNN only")
        print(f"Train augmentation: {'ON' if cfg.use_train_augmentation else 'OFF'}")
        print("Validation/test/OOD augmentation: OFF")
        print(f"Bayesian loss: CE + beta * KL / train_size, beta_type={cfg.beta_type}")

        train_loader, valid_loader, _ = get_cifar10_loaders(cfg)

        fbcnn = FBCNN(
            num_classes=10,
            prior_sigma=cfg.fbcnn_prior_sigma,
            posterior_init_sigma=cfg.fbcnn_posterior_init_sigma,
        ).to(device)

        fbcnn_history, fbcnn_best_state, fbcnn_best_info = train_bayesian_model(
            fbcnn,
            train_loader,
            valid_loader,
            cfg,
            device,
            cfg.fbcnn_epochs,
            cfg.fbcnn_lr,
            "FBCNN",
        )
        save_history(fbcnn_history, os.path.join(cfg.out_dir, "fbcnn_metrics.csv"))
        fbcnn.load_state_dict(fbcnn_best_state, strict=True)

        save_checkpoint(
            os.path.join(cfg.out_dir, "fbcnn_software.pth"),
            {
                "model_type": "fbcnn",
                "state_dict": fbcnn.state_dict(),
                "num_classes": 10,
                "prior_sigma": cfg.fbcnn_prior_sigma,
                "posterior_init_sigma": cfg.fbcnn_posterior_init_sigma,
                "beta_type": cfg.beta_type,
                "trained_epochs": cfg.fbcnn_epochs,
                "selected_epoch": fbcnn_best_info["epoch"],
                "best_val_acc": fbcnn_best_info["val_acc"],
                "best_val_nll": fbcnn_best_info["val_nll"],
                "best_val_ece": fbcnn_best_info["val_ece"],
                "best_val_brier": fbcnn_best_info["val_brier"],
                "best_val_elbo": fbcnn_best_info["val_elbo"],
                "validation_metric": "mc_average_probability_accuracy",
                "augmentation": "train_random_crop_flip" if cfg.use_train_augmentation else "none",
                "bn_affine": False,
                "bias": False,
            },
        )
        save_software_weight_statistics(fbcnn, "fbcnn", cfg.out_dir, cfg.plot_sample_points, cfg.seed)


    return _run_train_fbcnn_main()


def run_ex_situ_transfer():
    set_supplementary_cwd()
    try:
        from IPython.display import display
    except Exception:
        display = print
    import os
    import importlib

    import pandas as pd
    import torch
    import torch.nn as nn

    import common
    import mapping

    common = importlib.reload(common)
    mapping = importlib.reload(mapping)
    from common import Config, get_cifar10_loaders, get_device, load_checkpoint, load_config, save_checkpoint, set_seed
    from mapping import map_model_to_device
    from models import FBCNN, FDCNN, HBCNN
    from plotting import save_mapped_weight_statistics


    DETERMINISTIC_STAGEWISE_D_SCALE = True
    FBCNN_STAGEWISE_B_SCALE = True
    BAYESIAN_MU_FOCUSED_DISTANCE_WEIGHT = 0.01
    FBCNN_MAPPED_BN_RECALIBRATION = True
    FBCNN_BN_RECALIBRATION_MAX_BATCHES = None





    def save_mapped_checkpoint(path, model_type, model, cfg, mapping_summary):
        b_scale_source = mapping_summary.get("B_scale_source")
        mapping_policy = "all conv/linear analog weights mapped to device states"
        if b_scale_source:
            mapping_policy = f"{mapping_policy}; Bayesian B scale source: {b_scale_source}"
        payload = {
            "model_type": model_type,
            "state_dict": model.state_dict(),
            "num_classes": 10,
            "prior_sigma": None if model_type == "fdcnn" else getattr(model, "prior_sigma", cfg.hbcnn_prior_sigma if model_type == "hbcnn" else cfg.fbcnn_prior_sigma),
            "posterior_init_sigma": None if model_type == "fdcnn" else getattr(model, "posterior_init_sigma", cfg.hbcnn_posterior_init_sigma if model_type == "hbcnn" else cfg.fbcnn_posterior_init_sigma),
            "beta_type": cfg.beta_type,
            "mapping_summary": mapping_summary,
            "augmentation": "none",
            "bn_affine": False,
            "bias": False,
            "mapping_policy": mapping_policy,
        }
        save_checkpoint(path, payload)



    def recalibrate_batchnorm_buffers(model, loader, device, max_batches=None, seed=None):
        bn_layers = [module for module in model.modules() if isinstance(module, nn.modules.batchnorm._BatchNorm)]
        if not bn_layers:
            return 0

        if seed is not None:
            set_seed(seed)

        original_training = model.training
        original_momenta = {module: module.momentum for module in bn_layers}

        for module in bn_layers:
            module.reset_running_stats()
            module.momentum = None

        model.train()
        batches_used = 0
        with torch.no_grad():
            for batch_idx, (x, _) in enumerate(loader):
                if max_batches is not None and batch_idx >= max_batches:
                    break
                x = x.to(device)
                model(x, sample=True)
                batches_used += 1

        for module, momentum in original_momenta.items():
            module.momentum = momentum

        model.train(original_training)
        model.eval()
        return batches_used


    def maybe_recalibrate_mapped_fbcnn(model, model_type, train_loader, device, cfg, summary):
        if model_type != "fbcnn" or not FBCNN_MAPPED_BN_RECALIBRATION:
            return summary
        seed = eval_seed(cfg.seed, model_type, "mapped", "bn_recalibration")
        batches_used = recalibrate_batchnorm_buffers(
            model,
            train_loader,
            device,
            max_batches=FBCNN_BN_RECALIBRATION_MAX_BATCHES,
            seed=seed,
        )
        summary = dict(summary)
        summary["batchnorm_recalibrated"] = True
        summary["batchnorm_recalibration_batches"] = batches_used
        summary["batchnorm_recalibration_seed"] = seed
        print(f"[{model_type} | mapped] BatchNorm recalibrated before checkpoint save with {batches_used} batches")
        return summary


    def _run_ex_situ_transfer_main():
        out_dir = "./outputs"
        cfg = load_config(os.path.join(out_dir, "config.json"))
        device = get_device()
        print(f"Device: {device}")
        train_loader_for_bn = None

        summaries = []
        fdcnn = load_fdcnn(os.path.join(out_dir, "fdcnn_software.pth"), device)
        mapped, summary, layer_df = map_model_to_device(
            fdcnn,
            model_type="fdcnn",
            mapping_csv=cfg.weight_mapping_csv,
            out_dir=out_dir,
            chunk_size=cfg.mapping_chunk_size,
            normalize_pair_distance=cfg.mapping_normalize_pair_distance,
            deterministic_stagewise_scale=DETERMINISTIC_STAGEWISE_D_SCALE,
            output_prefix="fdcnn",
        )
        summary["mapping_variant"] = "deterministic_stagewise_mu_max_abs" if DETERMINISTIC_STAGEWISE_D_SCALE else "deterministic"
        summaries.append(summary)
        save_mapped_checkpoint(os.path.join(out_dir, "fdcnn_mapped.pth"), "fdcnn", mapped, cfg, summary)
        save_mapped_weight_statistics(mapped, "fdcnn", out_dir, cfg.plot_sample_points, cfg.seed)
        print(f"[fdcnn] Mapping completed. Layer rows: {len(layer_df)}")

        bayesian_models = [
            ("hbcnn", load_hbcnn(os.path.join(out_dir, "hbcnn_software.pth"), device, cfg)),
            ("fbcnn", load_fbcnn(os.path.join(out_dir, "fbcnn_software.pth"), device, cfg)),
        ]

        for model_type, model in bayesian_models:
            use_stagewise_scale = FBCNN_STAGEWISE_B_SCALE if model_type == "fbcnn" else False
            mapped, summary, layer_df = map_model_to_device(
                model,
                model_type=model_type,
                mapping_csv=cfg.weight_mapping_csv,
                out_dir=out_dir,
                chunk_size=cfg.mapping_chunk_size,
                normalize_pair_distance=cfg.mapping_normalize_pair_distance,
                deterministic_stagewise_scale=DETERMINISTIC_STAGEWISE_D_SCALE,
                bayesian_scale_source="mu_max_abs",
                hbcnn_bayes_sigma_distance_weight=BAYESIAN_MU_FOCUSED_DISTANCE_WEIGHT if model_type == "hbcnn" else 1.0,
                bayesian_groupwise_scale=use_stagewise_scale,
                fbcnn_conv_sigma_distance_weight=BAYESIAN_MU_FOCUSED_DISTANCE_WEIGHT if use_stagewise_scale else 1.0,
                fbcnn_fc_sigma_distance_weight=BAYESIAN_MU_FOCUSED_DISTANCE_WEIGHT if use_stagewise_scale else 1.0,
                fbcnn_stagewise_scale=use_stagewise_scale,
                output_prefix=model_type,
            )
            if model_type == "fbcnn" and use_stagewise_scale:
                summary["mapping_variant"] = "stagewise_conv1_layer1_4_fc_mu_focused"
            elif model_type == "hbcnn" and DETERMINISTIC_STAGEWISE_D_SCALE:
                summary["mapping_variant"] = "dcl_stagewise_mu_max_abs_bayes_mu_focused"
            else:
                summary["mapping_variant"] = "mu"
            if model_type == "fbcnn" and FBCNN_MAPPED_BN_RECALIBRATION:
                if train_loader_for_bn is None:
                    train_loader_for_bn, _, _ = get_cifar10_loaders(cfg)
                summary = maybe_recalibrate_mapped_fbcnn(mapped, model_type, train_loader_for_bn, device, cfg, summary)
            summaries.append(summary)
            pd.DataFrame([summary]).to_csv(os.path.join(out_dir, f"{model_type}_mapping_summary.csv"), index=False)
            save_mapped_checkpoint(os.path.join(out_dir, f"{model_type}_mapped.pth"), model_type, mapped, cfg, summary)
            save_mapped_weight_statistics(mapped, model_type, out_dir, cfg.plot_sample_points, cfg.seed)
            if model_type == "fbcnn" and use_stagewise_scale:
                scale_desc = "conv1/layer1-4/fc stagewise mu_max_abs scale with mu-focused distance"
            elif model_type == "hbcnn" and DETERMINISTIC_STAGEWISE_D_SCALE:
                scale_desc = "DCL stagewise mu_max_abs scale with Bayesian mu-focused distance"
            else:
                scale_desc = "mu_max_abs scale"
            print(f"[{model_type}] Mapping completed with {scale_desc}. Layer rows: {len(layer_df)}")

        pd.DataFrame(summaries).to_csv(os.path.join(out_dir, "all_mapping_summary.csv"), index=False)
        print("All mapping completed.")


    return _run_ex_situ_transfer_main()


def run_04_dcl_noise_sweep():
    set_supplementary_cwd()
    try:
        from IPython.display import display
    except Exception:
        display = print
    import os
    import importlib

    import pandas as pd

    import common

    common = importlib.reload(common)
    from common import get_cifar10_loaders, get_device, get_ood_loaders

    def _run_04_dcl_noise_sweep_main():
        out_dir = "./outputs"
        cfg = load_cfg(out_dir)
        device = get_device()
        dirs = get_revision_dirs(out_dir)

        _, _, test_loader = get_cifar10_loaders(cfg)
        ood_loaders = get_ood_loaders(cfg, cfg.ood_datasets)
        base_model = load_hbcnn(os.path.join(out_dir, "hbcnn_mapped.pth"), device, cfg)

        dcl_noise_cvs = [0.01, 0.02, 0.04, 0.06, 0.08, 0.10]
        rows = []
        for cv in dcl_noise_cvs:
            noisy_model = apply_hbcnn_dcl_multiplicative_noise(base_model, cv=cv, seed=cfg.seed)
            eval_rows = evaluate_id_and_ood(
                model=noisy_model,
                model_type="hbcnn",
                model_name="hbcnn",
                phase=f"dcl_noise_cv{cv}",
                id_loader=test_loader,
                ood_loaders=ood_loaders,
                cfg=cfg,
                device=device,
                out_dir=dirs["metrics"],
            )
            for row in eval_rows:
                row["dcl_noise_cv"] = cv
                row["noise_type"] = "multiplicative"
                rows.append(row)
            print(f"Completed DCL multiplicative noise CV={cv}")

        df = pd.DataFrame(rows)
        csv_path = os.path.join(dirs["metrics"], "hbcnn_dcl_noise_sweep.csv")
        df.to_csv(csv_path, index=False)

        compact = (
            df.groupby("dcl_noise_cv")
            .agg(
                {
                    "accuracy": "mean",
                    "nll": "mean",
                    "ece": "mean",
                    "brier": "mean",
                    "ood_auroc_entropy": "mean",
                }
            )
            .reset_index()
        )
        compact_path = os.path.join(dirs["metrics"], "hbcnn_dcl_noise_sweep_compact.csv")
        compact.to_csv(compact_path, index=False)

        save_line_plot(
            compact,
            x="dcl_noise_cv",
            y_cols=["accuracy", "nll", "ece", "brier", "ood_auroc_entropy"],
            path=os.path.join(dirs["figures"], "hbcnn_dcl_noise_sweep_metrics.png"),
            title="HBCNN deterministic-layer noise sweep",
        )

        print("Saved:")
        print(csv_path)
        print(compact_path)


    return _run_04_dcl_noise_sweep_main()


def run_04_mapped_model_noise():
    set_supplementary_cwd()
    try:
        from IPython.display import display
    except Exception:
        display = print
    import copy, importlib, os

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import torch

    import common, models
    common = importlib.reload(common)
    models = importlib.reload(models)

    from common import get_cifar10_loaders, get_device, get_ood_loaders, set_seed
    from models import BBBConv2d, BBBLinear
    NOISE_CVS = [0.01, 0.02, 0.04, 0.06, 0.08, 0.10]
    MODEL_SPECS = [
        ("fdcnn", "fdcnn_mapped.pth"),
        ("hbcnn", "hbcnn_mapped.pth"),
        ("fbcnn", "fbcnn_mapped.pth"),
    ]
    OOD_NAME = "SVHN"
    PHASE = "mapped_full_model_noise"


    @torch.no_grad()
    def mul_noise_(x, cv):
        if cv <= 0:
            return 0
        x.mul_(1.0 + torch.randn_like(x) * float(cv))
        return int(x.numel())


    @torch.no_grad()
    def sigma_noise_(module, rho, cv):
        if cv <= 0:
            return 0
        sigma = module.rho_to_sigma(rho)
        sigma = torch.clamp(sigma * (1.0 + torch.randn_like(sigma) * float(cv)), min=1e-12)
        rho.copy_(module.sigma_to_rho(sigma))
        return int(rho.numel())


    @torch.no_grad()
    def perturb_model_(model, model_name, cv):
        counts = {"mu_d_elements": 0, "mu_b_elements": 0, "sigma_b_elements": 0}
        if model_name == "fdcnn":
            for name, p in model.named_parameters():
                if p.ndim >= 2 and name.endswith("weight"):
                    counts["mu_d_elements"] += mul_noise_(p, cv)
            return counts

        if model_name == "hbcnn":
            for name, p in model.features.named_parameters():
                if p.ndim >= 2 and name.endswith("weight"):
                    counts["mu_d_elements"] += mul_noise_(p, cv)
            modules = [("bayes_fc", model.bayes_fc)]
        else:
            modules = [(name, m) for name, m in model.named_modules() if isinstance(m, (BBBConv2d, BBBLinear))]

        for _, m in modules:
            counts["mu_b_elements"] += mul_noise_(m.weight_mu, cv)
            counts["sigma_b_elements"] += sigma_noise_(m, m.weight_rho, cv)
            if getattr(m, "use_bias", False):
                counts["mu_b_elements"] += mul_noise_(m.bias_mu, cv)
                counts["sigma_b_elements"] += sigma_noise_(m, m.bias_rho, cv)
        return counts


    def entropy_np(probs, eps=1e-12):
        probs = np.clip(probs, eps, 1.0)
        return -(probs * np.log(probs)).sum(axis=1)


    def mean_or_nan(x):
        x = np.asarray(x)
        return float("nan") if np.isnan(x).all() else float(np.nanmean(x))


    def eval_once(base_model, model_name, cv, cfg, device, test_loader, svhn_loader, metrics_dir):
        set_seed(cfg.seed + int(round(cv * 1000)) + (0 if model_name == "hbcnn" else 10000))
        model = copy.deepcopy(base_model).to(device).eval()
        counts = perturb_model_(model, model_name, cv)

        if model_name == "fdcnn":
            probs_id, y_id = predict_proba_deterministic(model, test_loader, device)
            probs_ood, _ = predict_proba_deterministic(model, svhn_loader, device)
            u_id = {"predictive_entropy": entropy_np(probs_id), "aleatoric": np.full(len(probs_id), np.nan), "epistemic": np.full(len(probs_id), np.nan)}
            u_ood = {"predictive_entropy": entropy_np(probs_ood), "aleatoric": np.full(len(probs_ood), np.nan), "epistemic": np.full(len(probs_ood), np.nan)}
            mc_samples = 1
        else:
            probs_id, y_id, u_id = predict_proba_mc_with_uncertainty(model, test_loader, device, cfg.mc_test_samples)
            probs_ood, _, u_ood = predict_proba_mc_with_uncertainty(model, svhn_loader, device, cfg.mc_test_samples)
            mc_samples = cfg.mc_test_samples
        m = classification_metrics(probs_id, y_id, n_bins=cfg.ece_bins)

        row = {
            "model": model_name,
            "phase": PHASE,
            "noise_cv": cv,
            "noise_percent": cv * 100.0,
            "mc_samples": mc_samples,
            **counts,
            **m,
            "id_predictive_entropy_mean": float(np.mean(u_id["predictive_entropy"])),
            "id_aleatoric_mean": mean_or_nan(u_id["aleatoric"]),
            "id_epistemic_mean": mean_or_nan(u_id["epistemic"]),
            "ood_dataset": OOD_NAME,
            "ood_predictive_entropy_mean": float(np.mean(u_ood["predictive_entropy"])),
            "ood_aleatoric_mean": mean_or_nan(u_ood["aleatoric"]),
            "ood_epistemic_mean": mean_or_nan(u_ood["epistemic"]),
            "ood_auroc_entropy": auroc_binary(u_id["predictive_entropy"], u_ood["predictive_entropy"]),
        }
        print(f"[{model_name} | noise={cv*100:.0f}%] Acc={m['accuracy']*100:.2f}% NLL={m['nll']:.4f} ECE={m['ece']:.4f} Brier={m['brier']:.4f} OOD_AUROC={row['ood_auroc_entropy']:.4f} AU={row['id_aleatoric_mean']:.4f} EU={row['id_epistemic_mean']:.4f}")
        return row


    def plot_sweep(df, out_path):
        metrics = ["accuracy", "nll", "ece", "brier", "ood_auroc_entropy", "id_aleatoric_mean", "id_epistemic_mean"]
        fig, axes = plt.subplots(2, 4, figsize=(16, 7), constrained_layout=True)
        for ax, metric in zip(axes.ravel(), metrics):
            for model_name in ["fdcnn", "hbcnn", "fbcnn"]:
                sub = df[df["model"] == model_name]
                y = sub[metric] * 100.0 if metric == "accuracy" else sub[metric]
                ax.plot(sub["noise_percent"], y, marker="o", label=model_name.upper())
            ax.set_title("Accuracy (%)" if metric == "accuracy" else metric)
            ax.set_xlabel("model noise CV (%)")
            ax.grid(True, alpha=0.3)
        axes.ravel()[-1].axis("off")
        axes.ravel()[0].legend()
        fig.suptitle("Mapped Full Model-Noise Sweep (FDCNN/HBCNN/FBCNN, SVHN)", fontsize=16)
        fig.savefig(out_path, dpi=220)
        plt.close(fig)


    def _run_04_mapped_model_noise_main():
        cfg = load_cfg("./outputs")
        device = get_device()
        dirs = get_revision_dirs(cfg.out_dir)
        set_seed(cfg.seed)
        _, _, test_loader = get_cifar10_loaders(cfg)
        svhn_loader = get_ood_loaders(cfg, [OOD_NAME])[OOD_NAME]
        loaders = {
            "fdcnn": load_fdcnn(os.path.join(cfg.out_dir, "fdcnn_mapped.pth"), device),
            "hbcnn": load_hbcnn(os.path.join(cfg.out_dir, "hbcnn_mapped.pth"), device, cfg),
            "fbcnn": load_fbcnn(os.path.join(cfg.out_dir, "fbcnn_mapped.pth"), device, cfg),
        }

        rows = [eval_once(loaders[name], name, cv, cfg, device, test_loader, svhn_loader, dirs["metrics"]) for name, _ in MODEL_SPECS for cv in NOISE_CVS]
        df = pd.DataFrame(rows)
        raw_csv = os.path.join(dirs["metrics"], "mapped_full_model_noise_fdcnn_hbcnn_fbcnn_svhn.csv")
        compact_csv = os.path.join(dirs["metrics"], "mapped_full_model_noise_fdcnn_hbcnn_fbcnn_svhn_compact.csv")
        fig_path = os.path.join(dirs["figures"], "mapped_full_model_noise_fdcnn_hbcnn_fbcnn_svhn.png")
        df.to_csv(raw_csv, index=False)
        df.groupby(["model", "noise_cv", "noise_percent"], as_index=False).mean(numeric_only=True).to_csv(compact_csv, index=False)
        plot_sweep(df, fig_path)
        print("Saved:", raw_csv, compact_csv, fig_path, sep="\n")
        return df


    full_model_noise_df = _run_04_mapped_model_noise_main()
    return full_model_noise_df


def run_04_mapped_input_noise():
    set_supplementary_cwd()
    try:
        from IPython.display import display
    except Exception:
        display = print
    import os
    import importlib

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn.functional as F

    import common

    common = importlib.reload(common)
    from common import (
        get_cifar10_loaders,
        get_device,
        get_ood_loaders,
        set_seed,
    )

    CIFAR_STD = (0.2023, 0.1994, 0.2010)
    INPUT_NOISE_SIGMAS = [0.0, 0.001, 0.005, 0.01, 0.012, 0.018, 0.02, 0.03, 0.04, 0.05]
    MC_SAMPLES = None
    PHASE = "mapped"
    OOD_DATASET_NAME = "SVHN"
    MODEL_SPECS = [
        {"name": "fdcnn", "type": "fdcnn", "checkpoint": "fdcnn_mapped.pth"},
        {"name": "hbcnn", "type": "hbcnn", "checkpoint": "hbcnn_mapped.pth"},
        {"name": "fbcnn", "type": "fbcnn", "checkpoint": "fbcnn_mapped.pth"},
    ]



    def entropy_torch(probs, eps=1e-12):
        probs = probs.clamp_min(eps)
        return -(probs * probs.log()).sum(dim=1)


    def load_mapped_model(spec, out_dir, cfg, device):
        path = os.path.join(out_dir, spec["checkpoint"])
        if spec["type"] == "fdcnn":
            return load_fdcnn(path, device)
        if spec["type"] == "hbcnn":
            return load_hbcnn(path, device, cfg)
        if spec["type"] == "fbcnn":
            return load_fbcnn(path, device, cfg)
        raise ValueError(f"Unsupported model type: {spec['type']}")


    @torch.no_grad()
    def predict_model_noisy_mc(model, model_type, loader, device, mc_samples, sigma_pixel):
        model.eval()
        sigma_pixel = float(sigma_pixel)
        std = torch.tensor(CIFAR_STD, dtype=torch.float32, device=device).view(1, 3, 1, 1)
        sigma_norm = sigma_pixel / std if sigma_pixel > 0 else None

        probs_all = []
        labels_all = []
        predictive_entropy_all = []
        aleatoric_all = []
        epistemic_all = []

        for x, y in loader:
            x = x.to(device)
            if sigma_norm is not None:
                x = x + torch.randn_like(x) * sigma_norm

            if model_type == "fdcnn":
                output = model(x)
                logits = output[0] if isinstance(output, tuple) else output
                mean_probs = F.softmax(logits, dim=1)
                predictive_entropy = entropy_torch(mean_probs)
                aleatoric = torch.zeros_like(predictive_entropy)
                epistemic = torch.zeros_like(predictive_entropy)
            else:
                probs_sum = None
                entropy_sum = None
                for _ in range(mc_samples):
                    logits, _ = model(x, sample=True)
                    probs = F.softmax(logits, dim=1)
                    probs_sum = probs if probs_sum is None else probs_sum + probs
                    entropy = entropy_torch(probs)
                    entropy_sum = entropy if entropy_sum is None else entropy_sum + entropy

                mean_probs = probs_sum / mc_samples
                predictive_entropy = entropy_torch(mean_probs)
                aleatoric = entropy_sum / mc_samples
                epistemic = torch.clamp(predictive_entropy - aleatoric, min=0.0)

            probs_all.append(mean_probs.cpu().numpy())
            labels_all.append(y.numpy())
            predictive_entropy_all.append(predictive_entropy.cpu().numpy())
            aleatoric_all.append(aleatoric.cpu().numpy())
            epistemic_all.append(epistemic.cpu().numpy())

        uncertainty = {
            "predictive_entropy": np.concatenate(predictive_entropy_all, axis=0),
            "aleatoric": np.concatenate(aleatoric_all, axis=0),
            "epistemic": np.concatenate(epistemic_all, axis=0),
        }
        return np.concatenate(probs_all, axis=0), np.concatenate(labels_all, axis=0), uncertainty


    def evaluate_mapped_input_noise(base_models, test_loader, ood_loaders, cfg, device, out_dir, mc_samples):
        dirs = get_revision_dirs(out_dir)
        raw_rows = []
        raw_csv = os.path.join(dirs["metrics"], "mapped_input_noise_svhn_full_metrics.csv")

        for spec, model in base_models:
            model_name = spec["name"]
            model_type = spec["type"]
            for sigma in INPUT_NOISE_SIGMAS:
                set_seed(eval_seed(cfg.seed, model_name, PHASE, "input_noise", sigma, "id"))
                probs_id, labels_id, uncertainty_id = predict_model_noisy_mc(
                    model,
                    model_type,
                    test_loader,
                    device,
                    mc_samples=mc_samples,
                    sigma_pixel=sigma,
                )
                id_metrics = classification_metrics(probs_id, labels_id, n_bins=cfg.ece_bins)

                entropy_id = uncertainty_id["predictive_entropy"]
                id_uncertainty_means = {
                    "id_predictive_entropy_mean": float(np.mean(uncertainty_id["predictive_entropy"])),
                    "id_aleatoric_mean": float(np.mean(uncertainty_id["aleatoric"])),
                    "id_epistemic_mean": float(np.mean(uncertainty_id["epistemic"])),
                }

                for ood_name, ood_loader in ood_loaders.items():
                    set_seed(eval_seed(cfg.seed, model_name, PHASE, "input_noise", sigma, ood_name))
                    _, _, uncertainty_ood = predict_model_noisy_mc(
                        model,
                        model_type,
                        ood_loader,
                        device,
                        mc_samples=mc_samples,
                        sigma_pixel=sigma,
                    )
                    entropy_ood = uncertainty_ood["predictive_entropy"]
                    row = {
                        "model": model_name,
                        "phase": PHASE,
                        "sigma_pixel": sigma,
                        "ood_dataset": ood_name,
                        **id_metrics,
                        "ood_auroc_entropy": float(auroc_binary(entropy_id, entropy_ood)),
                        "mc_samples": mc_samples,
                        **id_uncertainty_means,
                        "ood_predictive_entropy_mean": float(np.mean(uncertainty_ood["predictive_entropy"])),
                        "ood_aleatoric_mean": float(np.mean(uncertainty_ood["aleatoric"])),
                        "ood_epistemic_mean": float(np.mean(uncertainty_ood["epistemic"])),
                    }
                    raw_rows.append(row)
                    pd.DataFrame(raw_rows).to_csv(raw_csv, index=False)
                    print(
                        f"[{model_name} mapped input noise | sigma={sigma:.3f} | {ood_name}] "
                        f"Acc={id_metrics['accuracy']*100:.2f}% NLL={id_metrics['nll']:.4f} "
                        f"ECE={id_metrics['ece']:.4f} Brier={id_metrics['brier']:.4f} "
                        f"OOD_AUROC={row['ood_auroc_entropy']:.4f}"
                        f"ID_AU={row['id_aleatoric_mean']:.4f} ID_EU={row['id_epistemic_mean']:.4f} "
                        f"OOD_AU={row['ood_aleatoric_mean']:.4f} OOD_EU={row['ood_epistemic_mean']:.4f}"
                    )

        raw_df = pd.DataFrame(raw_rows)
        raw_df.to_csv(raw_csv, index=False)
        compact = raw_df.sort_values(["model", "sigma_pixel"]).reset_index(drop=True)
        compact_csv = os.path.join(dirs["metrics"], "mapped_input_noise_svhn_full_metrics_compact.csv")
        compact.to_csv(compact_csv, index=False)
        return raw_df, compact, raw_csv, compact_csv


    def plot_mapped_input_noise_metrics(compact, out_dir):
        dirs = get_revision_dirs(out_dir)
        fig_path = os.path.join(dirs["figures"], "mapped_input_noise_svhn_full_metrics.png")
        y_cols = [
            "accuracy",
            "nll",
            "ece",
            "brier",
            "ood_auroc_entropy",

            "id_aleatoric_mean",
            "id_epistemic_mean",
            "ood_aleatoric_mean",
            "ood_epistemic_mean",
        ]

        fig, axes = plt.subplots(2, 5, figsize=(20.0, 7.6))
        axes = axes.reshape(-1)
        for ax, y in zip(axes, y_cols):
            for model_name, model_df in compact.groupby("model"):
                ax.plot(model_df["sigma_pixel"], model_df[y], marker="o", linewidth=2.0, label=model_name.upper())
            ax.set_xlabel("Input noise sigma (pixel space)")
            ax.set_xlim(min(INPUT_NOISE_SIGMAS) - 0.002, max(INPUT_NOISE_SIGMAS) + 0.005)
            ax.set_xticks(INPUT_NOISE_SIGMAS)
            ax.tick_params(axis="x", labelrotation=30)
            ax.set_ylabel(y)
            ax.set_title(y)
            ax.grid(True, alpha=0.3)
        axes[0].legend()
        fig.suptitle("Mapped input-noise sweep (SVHN OOD)")
        fig.tight_layout()
        fig.savefig(fig_path, dpi=300, bbox_inches="tight")
        return fig_path


    def _run_04_mapped_input_noise_main():
        out_dir = "./outputs"
        cfg = load_cfg(out_dir)
        device = get_device()
        mc_samples = cfg.mc_test_samples if MC_SAMPLES is None else int(MC_SAMPLES)
        set_seed(cfg.seed)

        _, _, test_loader = get_cifar10_loaders(cfg)
        ood_loaders = get_ood_loaders(cfg, [OOD_DATASET_NAME])
        base_models = [(spec, load_mapped_model(spec, out_dir, cfg, device)) for spec in MODEL_SPECS]
        raw_df, compact, raw_csv, compact_csv = evaluate_mapped_input_noise(
            base_models,
            test_loader,
            ood_loaders,
            cfg,
            device,
            out_dir,
            mc_samples,
        )
        fig_path = plot_mapped_input_noise_metrics(compact, out_dir)

        print("Saved:")
        print(raw_csv)
        print(compact_csv)
        print(fig_path)
        print(compact)


    return _run_04_mapped_input_noise_main()


def run_04_reliability_curve():
    set_supplementary_cwd()
    try:
        from IPython.display import display
    except Exception:
        display = print
    import os
    import importlib

    import pandas as pd

    import common
    import plotting

    common = importlib.reload(common)
    plotting = importlib.reload(plotting)
    from common import (
        get_cifar10_loaders,
        get_device,
        load_checkpoint,
        load_config,
        set_seed,
    )
    from models import FBCNN, FDCNN, HBCNN
    from plotting import save_reliability_plot





    def predict_for_reliability(model, model_type, loader, device, cfg, seed_offset=0):
        if model_type == "fdcnn":
            return predict_proba_deterministic(model, loader, device)
        set_seed(int(cfg.seed) + int(seed_offset))
        probs, labels, _ = predict_proba_mc_with_uncertainty(model, loader, device, cfg.mc_test_samples)
        return probs, labels


    def _run_04_reliability_curve_main():
        out_dir = "./outputs"
        cfg = load_config(os.path.join(out_dir, "config.json"))
        device = get_device()
        _, _, test_loader = get_cifar10_loaders(cfg)

        revision_dir = os.path.join(out_dir, "revision")
        figure_dir = os.path.join(revision_dir, "figures")
        metric_dir = os.path.join(revision_dir, "metrics")
        os.makedirs(figure_dir, exist_ok=True)
        os.makedirs(metric_dir, exist_ok=True)

        loaders = {
            "fdcnn": lambda phase: load_fdcnn(os.path.join(out_dir, f"fdcnn_{phase}.pth"), device),
            "hbcnn": lambda phase: load_hbcnn(os.path.join(out_dir, f"hbcnn_{phase}.pth"), device, cfg),
            "fbcnn": lambda phase: load_fbcnn(os.path.join(out_dir, f"fbcnn_{phase}.pth"), device, cfg),
        }

        for phase in ["software", "mapped"]:
            curves = {}
            for idx, (model_type, display_name) in enumerate([("fdcnn", "FDCNN"), ("hbcnn", "HBCNN"), ("fbcnn", "FBCNN")]):
                model = loaders[model_type](phase)
                probs, y_true = predict_for_reliability(model, model_type, test_loader, device, cfg, seed_offset=1000 * idx)
                curve = reliability_curve_df(probs, y_true, n_bins=10)
                curve_path = os.path.join(metric_dir, f"{phase}_{model_type}_reliability_curve.csv")
                curve.to_csv(curve_path, index=False)
                curves[display_name] = curve

            fig_path = os.path.join(figure_dir, f"{phase}_reliability_diagram.png")
            save_reliability_plot(curves, fig_path, f"{phase.title()} Reliability Diagram")
            print(f"[Saved] {fig_path}")


    return _run_04_reliability_curve_main()


def run_04_hbcnn_au_eu_distributions():
    set_supplementary_cwd()
    try:
        from IPython.display import display
    except Exception:
        display = print
    import os
    import importlib

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    import common
    import models

    common = importlib.reload(common)
    models = importlib.reload(models)

    from common import (
        get_cifar10_loaders,
        get_device,
        get_ood_loaders,
        load_checkpoint,
        load_config,
        set_seed,
    )
    from models import HBCNN


    TARGET_OOD_DATASETS = ["SVHN", "CIFAR100", "TinyImageNet"]
    MC_SAMPLES_OVERRIDE = None
    HIST_BINS = 45


    def load_hbcnn_mapped(path, device, cfg):
        ckpt = load_checkpoint(path, device)
        model = HBCNN(
            num_classes=ckpt.get("num_classes", 10),
            prior_sigma=ckpt.get("prior_sigma", cfg.hbcnn_prior_sigma),
            posterior_init_sigma=ckpt.get("posterior_init_sigma", cfg.hbcnn_posterior_init_sigma),
            use_bn=True,
            freeze_features=True,
        ).to(device)
        model.load_state_dict(ckpt["state_dict"], strict=True)
        model.eval()
        return model


    def uncertainty_sample_frame(dataset, split, uncertainty, labels=None, preds=None, confidences=None):
        n = len(uncertainty["aleatoric"])
        df = pd.DataFrame(
            {
                "dataset": dataset,
                "split": split,
                "sample_index": np.arange(n, dtype=np.int64),
                "aleatoric": uncertainty["aleatoric"],
                "epistemic": uncertainty["epistemic"],
                "predictive_entropy": uncertainty["predictive_entropy"],
            }
        )
        if labels is not None:
            df["label"] = labels
        if preds is not None:
            df["pred"] = preds
        if confidences is not None:
            df["confidence"] = confidences
        return df


    def summarize_uncertainty(samples_df):
        rows = []
        for (dataset, split), sub in samples_df.groupby(["dataset", "split"], sort=False):
            for metric in ["aleatoric", "epistemic", "predictive_entropy"]:
                values = sub[metric].to_numpy(dtype=np.float64)
                rows.append(
                    {
                        "dataset": dataset,
                        "split": split,
                        "metric": metric,
                        "n": int(values.size),
                        "mean": float(np.mean(values)),
                        "std": float(np.std(values, ddof=1)) if values.size > 1 else 0.0,
                        "median": float(np.median(values)),
                        "p05": float(np.percentile(values, 5)),
                        "p25": float(np.percentile(values, 25)),
                        "p75": float(np.percentile(values, 75)),
                        "p95": float(np.percentile(values, 95)),
                        "min": float(np.min(values)),
                        "max": float(np.max(values)),
                    }
                )
        return pd.DataFrame(rows)


    def histogram_probability_rows(samples_df, metric, bins):
        rows = []
        for (dataset, split), sub in samples_df.groupby(["dataset", "split"], sort=False):
            values = sub[metric].to_numpy(dtype=np.float64)
            counts, edges = np.histogram(values, bins=bins)
            probs = counts / max(1, counts.sum())
            for i, prob in enumerate(probs):
                rows.append(
                    {
                        "dataset": dataset,
                        "split": split,
                        "metric": metric,
                        "bin_left": float(edges[i]),
                        "bin_right": float(edges[i + 1]),
                        "bin_center": float(0.5 * (edges[i] + edges[i + 1])),
                        "count": int(counts[i]),
                        "probability": float(prob),
                    }
                )
        return rows


    def plot_au_eu_distributions(samples_df, out_path, bins=45):
        colors = {
            "CIFAR-10 Correct": "#4C72B0",
            "CIFAR-10 Wrong": "#F28E2B",
            "SVHN": "#B07AA1",
            "CIFAR100": "#59A14F",
            "TinyImageNet": "#9C755F",
        }
        fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharey=False)
        metric_info = [("aleatoric", "AU"), ("epistemic", "EU")]

        for col, (metric, xlabel) in enumerate(metric_info):
            all_values = samples_df[metric].to_numpy(dtype=np.float64)
            edges = np.linspace(float(all_values.min()), float(all_values.max()), bins + 1)
            if np.allclose(edges[0], edges[-1]):
                edges = np.linspace(edges[0] - 1e-6, edges[-1] + 1e-6, bins + 1)

            ax_id = axes[0, col]
            for split in ["CIFAR-10 Correct", "CIFAR-10 Wrong"]:
                values = samples_df.loc[samples_df["split"] == split, metric].to_numpy(dtype=np.float64)
                if len(values) == 0:
                    continue
                weights = np.ones_like(values, dtype=np.float64) / len(values)
                ax_id.hist(values, bins=edges, weights=weights, alpha=0.72, color=colors[split], label=split)
            ax_id.set_title(f"CIFAR-10 correct/wrong: {xlabel}")
            ax_id.set_ylabel("Occurrence probability")
            ax_id.set_xlabel(xlabel)
            ax_id.legend()
            ax_id.grid(True, alpha=0.25)

            ax_ood = axes[1, col]
            for dataset in TARGET_OOD_DATASETS:
                values = samples_df.loc[samples_df["dataset"] == dataset, metric].to_numpy(dtype=np.float64)
                if len(values) == 0:
                    continue
                weights = np.ones_like(values, dtype=np.float64) / len(values)
                ax_ood.hist(values, bins=edges, weights=weights, histtype="step", linewidth=2.0, color=colors[dataset], label=dataset)
            ax_ood.set_title(f"OOD datasets: {xlabel}")
            ax_ood.set_ylabel("Occurrence probability")
            ax_ood.set_xlabel(xlabel)
            ax_ood.legend()
            ax_ood.grid(True, alpha=0.25)

        fig.suptitle("HBCNN mapped uncertainty distributions")
        fig.tight_layout()
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        return out_path


    def _run_04_hbcnn_au_eu_distributions_main():
        out_dir = "./outputs"
        cfg = load_config(os.path.join(out_dir, "config.json"))
        device = get_device()
        mc_samples = cfg.mc_test_samples if MC_SAMPLES_OVERRIDE is None else int(MC_SAMPLES_OVERRIDE)
        set_seed(cfg.seed + 4500)

        _, _, test_loader = get_cifar10_loaders(cfg)
        ood_loaders = get_ood_loaders(cfg, TARGET_OOD_DATASETS)
        model = load_hbcnn_mapped(os.path.join(out_dir, "hbcnn_mapped.pth"), device, cfg)

        revision_dir = os.path.join(out_dir, "revision")
        figure_dir = os.path.join(revision_dir, "figures")
        metric_dir = os.path.join(revision_dir, "metrics")
        os.makedirs(figure_dir, exist_ok=True)
        os.makedirs(metric_dir, exist_ok=True)

        set_seed(cfg.seed + 4501)
        probs_id, labels_id, unc_id = predict_proba_mc_with_uncertainty(model, test_loader, device, mc_samples)
        preds_id = probs_id.argmax(axis=1)
        conf_id = probs_id.max(axis=1)
        correct_mask = preds_id == labels_id

        id_all = uncertainty_sample_frame("CIFAR-10", "CIFAR-10 All", unc_id, labels_id, preds_id, conf_id)
        id_correct = uncertainty_sample_frame(
            "CIFAR-10",
            "CIFAR-10 Correct",
            {key: value[correct_mask] for key, value in unc_id.items()},
            labels_id[correct_mask],
            preds_id[correct_mask],
            conf_id[correct_mask],
        )
        id_wrong = uncertainty_sample_frame(
            "CIFAR-10",
            "CIFAR-10 Wrong",
            {key: value[~correct_mask] for key, value in unc_id.items()},
            labels_id[~correct_mask],
            preds_id[~correct_mask],
            conf_id[~correct_mask],
        )

        frames = [id_all, id_correct, id_wrong]
        for offset, (ood_name, loader) in enumerate(ood_loaders.items(), start=1):
            set_seed(cfg.seed + 4501 + offset)
            _, _, unc_ood = predict_proba_mc_with_uncertainty(model, loader, device, mc_samples)
            frames.append(uncertainty_sample_frame(ood_name, ood_name, unc_ood))

        samples_df = pd.concat(frames, ignore_index=True)
        summary_df = summarize_uncertainty(samples_df)

        metric_ranges = {
            "aleatoric": np.linspace(samples_df["aleatoric"].min(), samples_df["aleatoric"].max(), HIST_BINS + 1),
            "epistemic": np.linspace(samples_df["epistemic"].min(), samples_df["epistemic"].max(), HIST_BINS + 1),
        }
        hist_rows = []
        for metric, bins in metric_ranges.items():
            if np.allclose(bins[0], bins[-1]):
                bins = np.linspace(bins[0] - 1e-6, bins[-1] + 1e-6, HIST_BINS + 1)
            hist_rows.extend(histogram_probability_rows(samples_df, metric, bins))
        hist_df = pd.DataFrame(hist_rows)

        sample_csv = os.path.join(metric_dir, "hbcnn_mapped_au_eu_samples.csv")
        summary_csv = os.path.join(metric_dir, "hbcnn_mapped_au_eu_summary.csv")
        hist_csv = os.path.join(metric_dir, "hbcnn_mapped_au_eu_histogram_probability.csv")
        fig_path = os.path.join(figure_dir, "hbcnn_mapped_au_eu_distributions.png")

        samples_df.to_csv(sample_csv, index=False)
        summary_df.to_csv(summary_csv, index=False)
        hist_df.to_csv(hist_csv, index=False)
        plot_au_eu_distributions(samples_df[samples_df["split"] != "CIFAR-10 All"], fig_path, bins=HIST_BINS)

        print("Saved:")
        print(sample_csv)
        print(summary_csv)
        print(hist_csv)
        print(fig_path)
        print(summary_df)


    return _run_04_hbcnn_au_eu_distributions_main()






def run_04_empirical_sampling():
    set_supplementary_cwd()
    try:
        from IPython.display import display
    except Exception:
        display = print
    import importlib
    import os
    import re
    import types
    from typing import Dict, List

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import torch

    import common
    import mapping
    import models

    models = importlib.reload(models)
    common = importlib.reload(common)
    mapping = importlib.reload(mapping)

    from common import (
        get_cifar10_loaders,
        get_device,
        get_ood_loaders,
        set_seed,
    )
    from mapping import bayesian_modules, nearest_2d_states_chunked
    WEIGHT_MAPPING_CSV = "./Weight_mapping.csv"
    WB_RAW_DATA_CSV = "./WB_raw_data.csv"
    HBCNN_MAPPED_CHECKPOINT = "./outputs/hbcnn_mapped.pth"
    FBCNN_MAPPED_CHECKPOINT = "./outputs/fbcnn_mapped.pth"

    HBCNN_MAPPING_SUMMARY_CSV = "./outputs/hbcnn_mapping_summary.csv"
    FBCNN_MAPPING_LAYER_CSV = "./outputs/fbcnn_mapping_layer_errors.csv"

    MC_SAMPLES = None
    OOD_DATASETS = None
    SIGMA_DISTANCE_WEIGHT = 0.01
    PHASE = "empirical_memristor_raw_sampling"







    eval_seed = stable_eval_seed


    def load_wb_weight_mapping(path: str) -> pd.DataFrame:
        df = pd.read_csv(path)
        wb_name_col = df.columns[3]
        wb_mu_col = "mu.1" if "mu.1" in df.columns else df.columns[4]
        wb_sigma_col = "sigma" if "sigma" in df.columns else df.columns[5]
        wb = df[[wb_name_col, wb_mu_col, wb_sigma_col]].copy()
        wb.columns = ["wb_state", "wb_mu", "wb_sigma"]
        wb["wb_state"] = wb["wb_state"].astype(str)
        wb["wb_mu"] = pd.to_numeric(wb["wb_mu"], errors="coerce")
        wb["wb_sigma"] = pd.to_numeric(wb["wb_sigma"], errors="coerce")
        wb = wb.dropna()
        wb = wb[wb["wb_state"].str.startswith("WB")]
        wb = wb.sort_values("wb_state", key=lambda col: col.map(state_sort_key)).reset_index(drop=True)
        if wb.empty:
            raise ValueError("No WB states were found in Weight_mapping.csv")
        if (wb["wb_sigma"] <= 0).any():
            raise ValueError("WB sigma values must be positive.")
        return wb


    def load_wb_raw_data(path: str, wb_states: List[str]) -> np.ndarray:
        raw_df = pd.read_csv(path)
        missing = [state for state in wb_states if state not in raw_df.columns]
        if missing:
            raise ValueError(f"WB_raw_data.csv is missing columns: {missing[:5]}")
        raw = raw_df[wb_states].apply(pd.to_numeric, errors="coerce")
        if raw.isna().any().any():
            raise ValueError("WB_raw_data.csv contains non-numeric or missing raw values.")
        return raw.to_numpy(dtype=np.float32)


    def compute_wb_raw_normality(raw_values: np.ndarray, wb: pd.DataFrame) -> pd.DataFrame:
        n = raw_values.shape[0]
        mean = raw_values.mean(axis=0)
        std = raw_values.std(axis=0, ddof=1)
        centered = raw_values - mean[None, :]
        safe_std = np.maximum(std, 1e-30)
        skew = np.mean((centered / safe_std[None, :]) ** 3, axis=0)
        kurt_excess = np.mean((centered / safe_std[None, :]) ** 4, axis=0) - 3.0
        jarque_bera = n / 6.0 * (skew**2 + 0.25 * kurt_excess**2)
        jb_pvalue = np.exp(-0.5 * jarque_bera)
        out = wb.copy()
        out["raw_n"] = int(n)
        out["raw_mean"] = mean
        out["raw_std"] = std
        out["raw_skew"] = skew
        out["raw_kurtosis_excess"] = kurt_excess
        out["jarque_bera"] = jarque_bera
        out["jarque_bera_pvalue"] = jb_pvalue
        out["mean_minus_mapping_mu"] = out["raw_mean"] - out["wb_mu"]
        out["std_minus_mapping_sigma"] = out["raw_std"] - out["wb_sigma"]
        return out


    def load_b_scale_lookup(model_name: str) -> Dict[str, float]:
        if model_name == "hbcnn":
            if os.path.exists(HBCNN_MAPPING_SUMMARY_CSV):
                summary = pd.read_csv(HBCNN_MAPPING_SUMMARY_CSV).iloc[0]
                return {"__default__": float(summary["B_scale"])}
            return {}

        if model_name == "fbcnn":
            if os.path.exists(FBCNN_MAPPING_LAYER_CSV):
                layer_df = pd.read_csv(FBCNN_MAPPING_LAYER_CSV)
                layer_df = layer_df.dropna(subset=["B_scale"])
                return {str(row["name"]): float(row["B_scale"]) for _, row in layer_df.iterrows()}
            return {}

        raise ValueError(f"Unsupported model name: {model_name}")


    def fallback_b_scale_from_mapped_mu(module, wb_mu: np.ndarray) -> float:
        mapped_max = float(module.weight_mu.detach().abs().max().cpu())
        hw_max = float(np.max(np.abs(wb_mu)))
        if mapped_max <= 0 or hw_max <= 0:
            return 1.0
        return mapped_max / hw_max


    def empirical_sample_parameter(self, mu, rho):
        if hasattr(self, "_empirical_wb_idx") and mu.data_ptr() == self.weight_mu.data_ptr():
            idx = self._empirical_wb_idx
            raw_scaled = self._empirical_raw_scaled
            sample_rows = torch.randint(
                low=0,
                high=raw_scaled.shape[0],
                size=idx.shape,
                device=idx.device,
                dtype=torch.long,
            )
            return raw_scaled[sample_rows, idx]
        return self._original_sample_parameter(mu, rho)


    def attach_empirical_memristor_sampler(model, model_name: str, wb: pd.DataFrame, raw_values: np.ndarray, cfg) -> pd.DataFrame:
        wb_mu = wb["wb_mu"].to_numpy(dtype=np.float32)
        wb_sigma = wb["wb_sigma"].to_numpy(dtype=np.float32)
        scale_lookup = load_b_scale_lookup(model_name)
        rows = []

        with torch.no_grad():
            for module_name, module in bayesian_modules(model):
                tensor_name = f"{module_name}.weight"
                b_scale = scale_lookup.get(tensor_name, scale_lookup.get("__default__"))
                if b_scale is None:
                    b_scale = fallback_b_scale_from_mapped_mu(module, wb_mu)

                device_mu = torch.as_tensor(wb_mu * b_scale, dtype=module.weight_mu.dtype, device=module.weight_mu.device)
                device_sigma = torch.as_tensor(wb_sigma * abs(b_scale), dtype=module.weight_mu.dtype, device=module.weight_mu.device)
                mapped_sigma = module.rho_to_sigma(module.weight_rho).detach()
                recon_mu, recon_sigma, state_idx = nearest_2d_states_chunked(
                    module.weight_mu.detach(),
                    mapped_sigma,
                    device_mu,
                    device_sigma,
                    cfg.mapping_chunk_size,
                    normalize_pair_distance=cfg.mapping_normalize_pair_distance,
                    sigma_distance_weight=SIGMA_DISTANCE_WEIGHT,
                )

                raw_scaled = torch.as_tensor(raw_values * b_scale, dtype=module.weight_mu.dtype, device=module.weight_mu.device)
                module._empirical_wb_idx = state_idx.to(device=module.weight_mu.device, dtype=torch.long)
                module._empirical_raw_scaled = raw_scaled
                if not hasattr(module, "_original_sample_parameter"):
                    module._original_sample_parameter = module.sample_parameter
                module.sample_parameter = types.MethodType(empirical_sample_parameter, module)

                mu_err = (recon_mu - module.weight_mu.detach()).detach().cpu().numpy().reshape(-1)
                sigma_err = (recon_sigma - mapped_sigma).detach().cpu().numpy().reshape(-1)
                state_idx_np = state_idx.detach().cpu().numpy().reshape(-1)
                rows.append({
                    "model": model_name,
                    "module": module_name,
                    "tensor": tensor_name,
                    "numel": int(state_idx_np.size),
                    "B_scale": float(b_scale),
                    "unique_wb_states": int(np.unique(state_idx_np).size),
                    "mean_abs_mu_reconstruction_error": float(np.mean(np.abs(mu_err))),
                    "p95_abs_mu_reconstruction_error": float(np.percentile(np.abs(mu_err), 95)),
                    "max_abs_mu_reconstruction_error": float(np.max(np.abs(mu_err))),
                    "mean_abs_sigma_reconstruction_error": float(np.mean(np.abs(sigma_err))),
                    "p95_abs_sigma_reconstruction_error": float(np.percentile(np.abs(sigma_err), 95)),
                    "max_abs_sigma_reconstruction_error": float(np.max(np.abs(sigma_err))),
                    "empirical_sampling": "independent_weight_element_raw_draw",
                    "raw_samples_per_state": int(raw_values.shape[0]),
                })
        return pd.DataFrame(rows)




    def evaluate_empirical_model(model, model_name: str, test_loader, ood_loaders, cfg, device, metric_dir: str):
        mc_samples = int(MC_SAMPLES or cfg.mc_test_samples)
        set_seed(eval_seed(cfg.seed, PHASE, model_name, "id"))
        model.eval()
        probs_id, labels_id, uncertainty_id = predict_proba_mc_with_uncertainty(model, test_loader, device, mc_samples)
        metrics = classification_metrics(probs_id, labels_id, n_bins=cfg.ece_bins)

        stem = f"{model_name}_{PHASE}"
        rel_path = os.path.join(metric_dir, f"{stem}_reliability.csv")
        pred_path = os.path.join(metric_dir, f"{stem}_id_predictions.csv")
        reliability_curve_df(probs_id, labels_id, n_bins=cfg.ece_bins).to_csv(rel_path, index=False)
        pd.DataFrame({
            "label": labels_id,
            "pred": probs_id.argmax(axis=1),
            "confidence": probs_id.max(axis=1),
            "predictive_entropy": uncertainty_id["predictive_entropy"],
            "aleatoric": uncertainty_id["aleatoric"],
            "epistemic": uncertainty_id["epistemic"],
        }).to_csv(pred_path, index=False)

        id_row = {
            "model": model_name,
            "phase": PHASE,
            "mc_samples": mc_samples,
            **metrics,
            **uncertainty_means("id", uncertainty_id),
            "reliability_csv": rel_path,
            "prediction_csv": pred_path,
        }

        ood_rows = []
        for ood_name, ood_loader in ood_loaders.items():
            set_seed(eval_seed(cfg.seed, PHASE, model_name, ood_name))
            _, _, uncertainty_ood = predict_proba_mc_with_uncertainty(model, ood_loader, device, mc_samples)
            ood_safe = safe_name(ood_name)
            roc_entropy_path = os.path.join(metric_dir, f"{stem}_{ood_safe}_roc_entropy.csv")
            roc_curve_binary_df(uncertainty_id["predictive_entropy"], uncertainty_ood["predictive_entropy"]).to_csv(roc_entropy_path, index=False)
            ood_rows.append({
                **id_row,
                "ood_dataset": ood_name,
                "ood_auroc_entropy": float(auroc_binary(uncertainty_id["predictive_entropy"], uncertainty_ood["predictive_entropy"])),
                **uncertainty_means("ood", uncertainty_ood),
                "roc_entropy_csv": roc_entropy_path,
            })
        return id_row, ood_rows

    def plot_empirical_id_metrics(id_df: pd.DataFrame, figure_dir: str):
        metric_names = ["accuracy", "nll", "ece", "brier", "id_epistemic_mean", "id_aleatoric_mean"]
        fig, axes = plt.subplots(2, 4, figsize=(18, 8))
        axes = axes.reshape(-1)
        x = np.arange(len(id_df))
        labels = id_df["model"].tolist()
        for ax, metric in zip(axes, metric_names):
            ax.bar(x, id_df[metric])
            ax.set_xticks(x)
            ax.set_xticklabels(labels)
            ax.set_ylabel(metric)
            ax.grid(True, axis="y", alpha=0.3)
        for ax in axes[len(metric_names):]:
            ax.axis("off")
        fig.suptitle("Empirical Memristor Raw-Sampling ID Metrics")
        fig.tight_layout()
        out_path = os.path.join(figure_dir, "memristor_empirical_id_metrics.png")
        fig.savefig(out_path, dpi=180)
        plt.close(fig)
        return out_path


    def plot_empirical_ood_aurocs(summary_df: pd.DataFrame, figure_dir: str):
        fig, ax = plt.subplots(figsize=(9, 5))
        for model_name, sub in summary_df.groupby("model"):
            ax.plot(sub["ood_dataset"], sub["ood_auroc_entropy"], marker="o", label=f"{model_name} entropy")
        ax.set_xlabel("OOD dataset")
        ax.set_ylabel("OOD AUROC")
        ax.set_ylim(0.0, 1.0)
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        out_path = os.path.join(figure_dir, "memristor_empirical_ood_auroc.png")
        fig.savefig(out_path, dpi=180)
        plt.close(fig)
        return out_path

    cfg = load_cfg("./outputs")
    set_seed(cfg.seed)
    device = get_device()
    dirs = get_revision_dirs(cfg.out_dir)

    metric_dir = ensure_dir(os.path.join(dirs["metrics"], "memristor_inference"))
    figure_dir = ensure_dir(os.path.join(dirs["figures"], "memristor_inference"))

    train_loader, valid_loader, test_loader = get_cifar10_loaders(cfg)
    ood_loaders = get_ood_loaders(cfg, OOD_DATASETS or cfg.ood_datasets)

    wb = load_wb_weight_mapping(WEIGHT_MAPPING_CSV)
    raw_values = load_wb_raw_data(WB_RAW_DATA_CSV, wb["wb_state"].tolist())
    normality_df = compute_wb_raw_normality(raw_values, wb)
    normality_csv = os.path.join(metric_dir, "wb_raw_normality_summary.csv")
    normality_df.to_csv(normality_csv, index=False)

    model_specs = [
        {"model": "hbcnn", "checkpoint": HBCNN_MAPPED_CHECKPOINT, "loader": load_hbcnn},
        {"model": "fbcnn", "checkpoint": FBCNN_MAPPED_CHECKPOINT, "loader": load_fbcnn},
    ]

    id_rows = []
    ood_rows = []
    program_frames = []

    print("Device:", device)
    print("MC samples:", int(MC_SAMPLES or cfg.mc_test_samples))
    print("WB states:", len(wb), "| raw samples per state:", raw_values.shape[0])
    print("Normality summary:", normality_csv)

    for spec in model_specs:
        model_name = spec["model"]
        checkpoint = spec["checkpoint"]
        if not os.path.exists(checkpoint):
            raise FileNotFoundError(f"Mapped checkpoint not found: {checkpoint}")

        print(f"\n[{model_name}] loading mapped checkpoint: {checkpoint}")
        model = spec["loader"](checkpoint, device, cfg)
        model.eval()

        program_df = attach_empirical_memristor_sampler(model, model_name, wb, raw_values, cfg)
        program_df.to_csv(os.path.join(metric_dir, f"{model_name}_empirical_wb_program.csv"), index=False)
        program_frames.append(program_df)

        id_row, rows = evaluate_empirical_model(model, model_name, test_loader, ood_loaders, cfg, device, metric_dir)
        id_rows.append(id_row)
        ood_rows.extend(rows)
        print(
            f"[{model_name}] Acc={id_row['accuracy']*100:.2f}% NLL={id_row['nll']:.4f} "
            f"ECE={id_row['ece']:.4f} Brier={id_row['brier']:.4f}"
        )
        for row in rows:
            print(
                f"  [{row['ood_dataset']}] OOD_AUROC={row['ood_auroc_entropy']:.4f}"
            )

    id_df = pd.DataFrame(id_rows)
    summary_df = pd.DataFrame(ood_rows)
    program_all_df = pd.concat(program_frames, ignore_index=True) if program_frames else pd.DataFrame()

    id_csv = os.path.join(metric_dir, "memristor_empirical_id_metrics.csv")
    summary_csv = os.path.join(metric_dir, "memristor_empirical_eval_summary.csv")
    program_csv = os.path.join(metric_dir, "memristor_empirical_wb_program_all.csv")
    id_df.to_csv(id_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)
    program_all_df.to_csv(program_csv, index=False)

    id_fig = plot_empirical_id_metrics(id_df, figure_dir)
    ood_fig = plot_empirical_ood_aurocs(summary_df, figure_dir)

    print("\nSaved:")
    for path in [normality_csv, id_csv, summary_csv, program_csv, id_fig, ood_fig]:
        print(" -", path)

    display(id_df)
    display(summary_df)
    display(normality_df.head())
    return summary_df


def run_04_accuracy_sigma_tradeoff():
    set_supplementary_cwd()
    try:
        from IPython.display import display
    except Exception:
        display = print
    import copy
    import importlib
    import os

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import torch

    import common
    import mapping

    common = importlib.reload(common)
    mapping = importlib.reload(mapping)

    from common import (
        get_cifar10_loaders,
        get_device,
        get_ood_loaders,
        set_seed,
    )
    from mapping import map_model_to_device
    EXPERIMENT_NAME = "accuracy_sigma_tradeoff"


    SIGMA_CLIP_QUANTILES = [0.00, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 1.00]
    SIGMA_CLIP_VALUES = None

    OOD_DATASETS = ["SVHN"]
    MC_SAMPLES_OVERRIDE = None
    SAVE_MAPPED_CHECKPOINTS = False

    DETERMINISTIC_STAGEWISE_D_SCALE = True
    BAYESIAN_SCALE_SOURCE = "mu_max_abs"
    BAYESIAN_SIGMA_DISTANCE_WEIGHT = 0.01

    ENABLE_FBCNN = False
    MODEL_SPECS = [
        {"name": "hbcnn", "type": "hbcnn", "checkpoint": "hbcnn_software.pth"},
    ]
    if ENABLE_FBCNN:
        MODEL_SPECS.append({"name": "fbcnn", "type": "fbcnn", "checkpoint": "fbcnn_software.pth"})


    def find_bayesian_mu_column(df):
        if "mu.1" in df.columns:
            return "mu.1"
        mu_cols = [col for col in df.columns if str(col).startswith("mu")]
        if len(mu_cols) < 2:
            raise ValueError("Weight_mapping.csv must contain deterministic mu and Bayesian mu columns.")
        return mu_cols[1]


    def resolve_mapping_csv(cfg):
        candidates = [
            cfg.weight_mapping_csv,
            os.path.join(".", cfg.weight_mapping_csv),
            os.path.join(os.getcwd(), cfg.weight_mapping_csv),
        ]
        for path in candidates:
            if path and os.path.exists(path):
                return path
        raise FileNotFoundError(f"Could not find Weight_mapping CSV: {cfg.weight_mapping_csv}")


    def read_measured_wb_sigma(base_csv):
        df = pd.read_csv(base_csv)
        if "sigma" not in df.columns:
            raise ValueError("Weight_mapping.csv must contain a 'sigma' column for Bayesian weights.")
        sigma_series = pd.to_numeric(df["sigma"], errors="coerce")
        valid = sigma_series.notna()
        measured_sigma = sigma_series.loc[valid].to_numpy(dtype=np.float64)
        measured_sigma = measured_sigma[np.isfinite(measured_sigma)]
        measured_sigma = measured_sigma[measured_sigma > 0]
        if measured_sigma.size == 0:
            raise ValueError("No valid positive WB sigma values were found.")
        return measured_sigma


    def measured_quantile_value(values, q):
        values = np.sort(np.asarray(values, dtype=np.float64))
        q = float(q)
        idx = int(np.round((values.size - 1) * q))
        idx = int(np.clip(idx, 0, values.size - 1))
        return float(values[idx])


    def build_sigma_clip_specs(base_csv):
        measured_sigma = read_measured_wb_sigma(base_csv)
        measured_min = float(np.min(measured_sigma))
        measured_max = float(np.max(measured_sigma))

        specs = []
        if SIGMA_CLIP_VALUES is not None:
            for upper_bound in SIGMA_CLIP_VALUES:
                upper_bound = float(np.clip(upper_bound, measured_min, measured_max))
                q = float(np.mean(measured_sigma <= upper_bound))
                specs.append({"sigma_clip_quantile": q, "sigma_upper_bound": upper_bound})
        else:
            for q in SIGMA_CLIP_QUANTILES:
                upper_bound = measured_quantile_value(measured_sigma, q)
                specs.append({"sigma_clip_quantile": float(q), "sigma_upper_bound": upper_bound})

        unique_specs = []
        seen = set()
        for spec in specs:
            key = round(spec["sigma_upper_bound"], 18)
            if key in seen:
                continue
            seen.add(key)
            spec = dict(spec)
            spec.update(
                {
                    "measured_sigma_min": measured_min,
                    "measured_sigma_max": measured_max,
                    "measured_sigma_mean": float(np.mean(measured_sigma)),
                    "measured_sigma_std": float(np.std(measured_sigma, ddof=1)),
                    "sigma_upper_bound_ratio_to_measured_max": float(spec["sigma_upper_bound"] / measured_max),
                }
            )
            unique_specs.append(spec)
        return unique_specs


    def make_sigma_clipped_mapping_csv(base_csv, out_csv, clip_spec):
        df = pd.read_csv(base_csv)
        wb_mu_col = find_bayesian_mu_column(df)
        sigma_series = pd.to_numeric(df["sigma"], errors="coerce")
        valid = sigma_series.notna()
        measured_sigma = sigma_series.loc[valid].to_numpy(dtype=np.float64)
        upper_bound = float(clip_spec["sigma_upper_bound"])
        clipped_sigma = np.minimum(measured_sigma, upper_bound)

        df.loc[valid, "sigma"] = clipped_sigma
        df.to_csv(out_csv, index=False)

        clipped_count = int(np.sum(measured_sigma > upper_bound))
        clipped_fraction = float(clipped_count / measured_sigma.size)
        summary = dict(clip_spec)
        summary.update(
            {
                "wb_mu_column": wb_mu_col,
                "sigma_clipping_mode": "upper_bound",
                "mapped_pool_sigma_min": float(np.min(clipped_sigma)),
                "mapped_pool_sigma_max": float(np.max(clipped_sigma)),
                "mapped_pool_sigma_mean": float(np.mean(clipped_sigma)),
                "mapped_pool_sigma_std": float(np.std(clipped_sigma, ddof=1)) if clipped_sigma.size > 1 else 0.0,
                "mapped_pool_sigma_window": float(np.max(clipped_sigma) - np.min(clipped_sigma)),
                "sigma_clipped_count": clipped_count,
                "sigma_clipped_fraction": clipped_fraction,
                "mapping_csv": out_csv,
            }
        )
        return summary


    def load_software_model(spec, cfg, device):
        path = os.path.join(cfg.out_dir, spec["checkpoint"])
        if spec["type"] == "hbcnn":
            return load_hbcnn(path, device, cfg)
        if spec["type"] == "fbcnn":
            return load_fbcnn(path, device, cfg)
        raise ValueError(f"Unsupported model type for this notebook: {spec['type']}")


    def safe_auroc(id_scores, ood_scores):
        id_scores = np.asarray(id_scores)
        ood_scores = np.asarray(ood_scores)
        if np.isnan(id_scores).all() or np.isnan(ood_scores).all():
            return float("nan")
        return float(auroc_binary(id_scores, ood_scores))


    def predict_with_uncertainty(model, loader, device, mc_samples, seed):
        set_seed(seed)
        return predict_proba_mc_with_uncertainty(model, loader, device, mc_samples=mc_samples)


    def evaluate_mapped_model(model, spec, cfg, device, test_loader, ood_loaders, mc_samples, seed_base, metrics_dir, tag):
        probs_id, labels_id, unc_id = predict_with_uncertainty(model, test_loader, device, mc_samples, seed_base)
        id_metrics = classification_metrics(probs_id, labels_id, n_bins=cfg.ece_bins)

        base_row = {
            "model": spec["name"],
            "phase": "sigma_clipped_mapped",
            "mc_samples": int(mc_samples),
            **id_metrics,
            "id_predictive_entropy_mean": float(np.mean(unc_id["predictive_entropy"])),
            "id_aleatoric_mean": float(np.mean(unc_id["aleatoric"])),
            "id_epistemic_mean": float(np.mean(unc_id["epistemic"])),
        }

        rows = []
        for ood_idx, (ood_name, ood_loader) in enumerate(ood_loaders.items()):
            _, _, unc_ood = predict_with_uncertainty(
                model,
                ood_loader,
                device,
                mc_samples,
                seed_base + 1000 + 31 * ood_idx,
            )
            row = dict(base_row)
            row.update(
                {
                    "ood_dataset": ood_name,
                    "ood_predictive_entropy_mean": float(np.mean(unc_ood["predictive_entropy"])),
                    "ood_aleatoric_mean": float(np.mean(unc_ood["aleatoric"])),
                    "ood_epistemic_mean": float(np.mean(unc_ood["epistemic"])),
                    "ood_auroc_entropy": safe_auroc(unc_id["predictive_entropy"], unc_ood["predictive_entropy"]),
                }
            )
            rows.append(row)
        return rows


    def map_for_sigma_clip(software_model, spec, clipped_mapping_csv, cfg, mapping_dir, tag):
        kwargs = dict(
            model=software_model,
            model_type=spec["type"],
            mapping_csv=clipped_mapping_csv,
            out_dir=mapping_dir,
            chunk_size=cfg.mapping_chunk_size,
            normalize_pair_distance=cfg.mapping_normalize_pair_distance,
            deterministic_stagewise_scale=DETERMINISTIC_STAGEWISE_D_SCALE,
            bayesian_scale_source=BAYESIAN_SCALE_SOURCE,
            output_prefix=tag,
        )
        if spec["type"] == "hbcnn":
            kwargs["hbcnn_bayes_sigma_distance_weight"] = BAYESIAN_SIGMA_DISTANCE_WEIGHT
        elif spec["type"] == "fbcnn":
            kwargs.update(
                bayesian_groupwise_scale=True,
                fbcnn_stagewise_scale=True,
                fbcnn_conv_sigma_distance_weight=BAYESIAN_SIGMA_DISTANCE_WEIGHT,
                fbcnn_fc_sigma_distance_weight=BAYESIAN_SIGMA_DISTANCE_WEIGHT,
            )
        return map_model_to_device(**kwargs)

    cfg = load_cfg("./outputs")
    device = get_device()
    set_seed(cfg.seed)
    mc_samples = int(cfg.mc_test_samples if MC_SAMPLES_OVERRIDE is None else MC_SAMPLES_OVERRIDE)

    base_mapping_csv = resolve_mapping_csv(cfg)
    dirs = get_revision_dirs(cfg.out_dir)
    experiment_dir = ensure_dir(os.path.join(dirs["revision"], EXPERIMENT_NAME))
    metrics_dir = ensure_dir(os.path.join(experiment_dir, "metrics"))
    figures_dir = ensure_dir(os.path.join(experiment_dir, "figures"))
    mapping_pool_dir = ensure_dir(os.path.join(experiment_dir, "mapping_pools"))
    mapping_detail_dir = ensure_dir(os.path.join(experiment_dir, "mapping_details"))
    checkpoint_dir = ensure_dir(os.path.join(experiment_dir, "checkpoints"))

    _, _, test_loader = get_cifar10_loaders(cfg)
    ood_loaders = get_ood_loaders(cfg, OOD_DATASETS)
    clip_specs = build_sigma_clip_specs(base_mapping_csv)
    clip_table = pd.DataFrame(clip_specs)

    print(f"Device: {device}")
    print(f"MC samples: {mc_samples}")
    print(f"Base mapping CSV: {base_mapping_csv}")
    print(f"Models: {[spec['name'] for spec in MODEL_SPECS]}")
    print(f"OOD datasets: {list(ood_loaders)}")
    display(clip_table[["sigma_clip_quantile", "sigma_upper_bound", "sigma_upper_bound_ratio_to_measured_max"]])

    software_models = {spec["name"]: load_software_model(spec, cfg, device).eval() for spec in MODEL_SPECS}

    all_rows = []
    all_mapping_summaries = []
    all_sigma_summaries = []
    all_layer_frames = []

    for clip_spec in clip_specs:
        q = float(clip_spec["sigma_clip_quantile"])
        upper_bound = float(clip_spec["sigma_upper_bound"])
        clip_label = f"sigma_clip_q{int(round(1000 * q)):03d}"
        clipped_csv = os.path.join(mapping_pool_dir, f"Weight_mapping_{clip_label}.csv")
        sigma_summary = make_sigma_clipped_mapping_csv(base_mapping_csv, clipped_csv, clip_spec)
        all_sigma_summaries.append(sigma_summary)

        for spec_idx, spec in enumerate(MODEL_SPECS):
            tag = f"{spec['name']}_{clip_label}"
            print(f"\n[{spec['name']}] q={q:.2f} sigma_upper_bound={upper_bound:.6e}")
            mapped_model, mapping_summary, layer_df = map_for_sigma_clip(
                software_models[spec["name"]],
                spec,
                clipped_csv,
                cfg,
                mapping_detail_dir,
                tag,
            )
            mapped_model.to(device).eval()

            mapping_summary = dict(mapping_summary)
            mapping_summary.update(sigma_summary)
            mapping_summary.update({"model": spec["name"], "tag": tag})
            all_mapping_summaries.append(mapping_summary)

            layer_df = layer_df.copy()
            layer_df.insert(0, "model", spec["name"])
            layer_df.insert(1, "sigma_clip_quantile", q)
            layer_df.insert(2, "sigma_upper_bound", upper_bound)
            layer_df.insert(3, "tag", tag)
            all_layer_frames.append(layer_df)

            eval_seed = int(cfg.seed + 10000 * spec_idx + round(1e12 * upper_bound))
            rows = evaluate_mapped_model(
                mapped_model,
                spec,
                cfg,
                device,
                test_loader,
                ood_loaders,
                mc_samples,
                eval_seed,
                metrics_dir,
                tag,
            )
            for row in rows:
                row.update(sigma_summary)
                row.update(
                    {
                        "tag": tag,
                        "B_scale": mapping_summary.get("B_scale", np.nan),
                        "D_scale": mapping_summary.get("D_scale", np.nan),
                        "B_scale_source": mapping_summary.get("B_scale_source", ""),
                        "sigma_distance_weight_bayesian": mapping_summary.get("sigma_distance_weight_bayesian", BAYESIAN_SIGMA_DISTANCE_WEIGHT),
                    }
                )
                all_rows.append(row)
                print(
                    f"  {row['ood_dataset']}: Acc={row['accuracy'] * 100:.2f}% "
                    f"NLL={row['nll']:.4f} ECE={row['ece']:.4f} "
                    f" OOD_AUROC={row['ood_auroc_entropy']:.4f}"
                    f"ID_AU={row['id_aleatoric_mean']:.4f} ID_EU={row['id_epistemic_mean']:.4f}"
                )

            if SAVE_MAPPED_CHECKPOINTS:
                torch.save(
                    {
                        "model_type": spec["type"],
                        "state_dict": mapped_model.state_dict(),
                        "mapping_summary": mapping_summary,
                        "sigma_clip_quantile": q,
                        "sigma_upper_bound": upper_bound,
                    },
                    os.path.join(checkpoint_dir, f"{tag}.pth"),
                )

            del mapped_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    results_df = pd.DataFrame(all_rows)
    mapping_summary_df = pd.DataFrame(all_mapping_summaries)
    sigma_summary_df = pd.DataFrame(all_sigma_summaries)
    layer_detail_df = pd.concat(all_layer_frames, ignore_index=True) if all_layer_frames else pd.DataFrame()

    results_csv = os.path.join(metrics_dir, "accuracy_sigma_tradeoff_metrics.csv")
    mapping_summary_csv = os.path.join(metrics_dir, "accuracy_sigma_tradeoff_mapping_summary.csv")
    sigma_summary_csv = os.path.join(metrics_dir, "accuracy_sigma_tradeoff_sigma_clips.csv")
    layer_detail_csv = os.path.join(metrics_dir, "accuracy_sigma_tradeoff_layer_mapping_details.csv")

    results_df.to_csv(results_csv, index=False)
    mapping_summary_df.to_csv(mapping_summary_csv, index=False)
    sigma_summary_df.to_csv(sigma_summary_csv, index=False)
    layer_detail_df.to_csv(layer_detail_csv, index=False)

    print("\nSaved:")
    print(results_csv)
    print(mapping_summary_csv)
    print(sigma_summary_csv)
    print(layer_detail_csv)

    results_df

    summary_cols = [
        "model",
        "sigma_clip_quantile",
        "sigma_upper_bound",
        "sigma_upper_bound_ratio_to_measured_max",
        "sigma_clipped_fraction",
        "mapped_pool_sigma_min",
        "mapped_pool_sigma_max",
        "mapped_pool_sigma_std",
        "ood_dataset",
        "accuracy",
        "nll",
        "ece",
        "brier",

        "ood_auroc_entropy",
        "id_aleatoric_mean",
        "id_epistemic_mean",
    ]
    results_df[summary_cols].sort_values(["model", "ood_dataset", "sigma_upper_bound"])
    return results_df


RETENTION_DAYS = (0, 7, 14, 21, 28)
RETENTION_MODES = (
    "fixed_assignment_no_recalibration",
    "fixed_assignment_scaling_recalibration",
    "per_time_optimal_remapping",
)


@dataclass(frozen=True)
class RetentionPool:
    day: int
    time: str
    weights: "DeviceWeightPool"
    unit: str = "S"


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse_retention_pool(frame, time_name, conductance_unit="S"):
    from mapping import DeviceWeightPool

    if conductance_unit != "S":
        raise ValueError("Retention input must declare conductance in S; implicit unit conversion is disabled")
    columns = {str(c).strip().lower(): c for c in frame}
    time_column = columns.get("retention_time", columns.get("time"))
    if time_column is None:
        raise ValueError("Missing Retention_time column")
    rows = frame[frame[time_column].astype(str) == str(time_name)]
    if rows.empty:
        raise ValueError(f"No retention measurements for {time_name}")
    match = re.fullmatch(r"(\d+)\s*days?", str(time_name).strip(), re.IGNORECASE)
    if match is None:
        raise ValueError(f"Unsupported retention time: {time_name}")
    for key in ("unit", "mu_unit", "sigma_unit"):
        if key in columns and set(rows[columns[key]].astype(str).str.strip()) != {"S"}:
            raise ValueError(f"{time_name}: inconsistent {key}; all values must use S")
    pools = {}
    for prefix, value_columns in [("WD", ["mu"]), ("WB", ["mu.1", "sigma"])]:
        if prefix.lower() not in columns or any(c not in columns for c in value_columns):
            raise ValueError(f"Missing {prefix} ID/value columns")
        id_column = columns[prefix.lower()]
        value_names = [columns[c] for c in value_columns]
        records = {}
        for row in rows.to_dict(orient="records"):
            state, values = row[id_column], [row[c] for c in value_names]
            if pd.isna(state):
                if not all(pd.isna(value) for value in values):
                    raise ValueError(f"{time_name}: {prefix} measurement without a state ID")
                continue
            state = str(state).strip()
            if not re.fullmatch(rf"{prefix}[1-9]\d*", state):
                raise ValueError(f"{time_name}: invalid {prefix} state ID {state!r}")
            if state in records:
                raise ValueError(f"{time_name}: duplicate state ID {state}")
            numeric = np.asarray(values, dtype=np.float64)
            if not np.isfinite(numeric).all():
                raise ValueError(f"{time_name}/{state}: missing or non-finite measurement")
            if prefix == "WB" and numeric[1] <= 0:
                raise ValueError(f"{time_name}/{state}: sigma must be positive")
            if np.any(np.abs(numeric) >= 1.0):
                raise ValueError(f"{time_name}/{state}: values inconsistent with the declared S-scale retention library")
            records[state] = numeric
        ids = tuple(sorted(records, key=lambda x: int(x[len(prefix):])))
        if not ids:
            raise ValueError(f"{time_name}: empty {prefix} pool")
        pools[prefix] = (ids, np.asarray([records[state] for state in ids]))
    wd_ids, wd = pools["WD"]
    wb_ids, wb = pools["WB"]
    weights = DeviceWeightPool(wd[:, 0], wb[:, 0], wb[:, 1], wd_ids, wb_ids)
    if np.max(np.abs(weights.wd)) == 0 or np.max(np.abs(weights.wb_mu)) == 0:
        raise ValueError(f"{time_name}: zero hardware mu range")
    return RetentionPool(int(match.group(1)), str(time_name), weights)


def load_retention_pools(path):
    frame = pd.read_csv(path, float_precision="round_trip")
    columns = {str(c).strip().lower(): c for c in frame}
    time_column = columns.get("retention_time", columns.get("time"))
    if time_column is None or frame[time_column].isna().any():
        raise ValueError("Missing retention time values")
    pools = {}
    for label in frame[time_column].astype(str).unique():
        pool = parse_retention_pool(frame, label)
        if pool.day in pools:
            raise ValueError(f"Duplicate retention-day labels for day {pool.day}")
        pools[pool.day] = pool
    if set(pools) != set(RETENTION_DAYS):
        raise ValueError(f"Expected days {RETENTION_DAYS}, found {sorted(pools)}")
    base = pools[0].weights
    for day, pool in pools.items():
        for prefix, expected, actual in [("WD", base.wd_ids, pool.weights.wd_ids), ("WB", base.wb_ids, pool.weights.wb_ids)]:
            if set(expected) != set(actual):
                raise ValueError(f"Day {day} {prefix} pool changed: missing={sorted(set(expected)-set(actual))}, extra={sorted(set(actual)-set(expected))}")
        for name in ["wd", "wb_mu", "wb_sigma"]:
            ratio = np.max(np.abs(getattr(pool.weights, name))) / np.max(np.abs(getattr(base, name)))
            if not 1e-3 < ratio < 1e3:
                raise ValueError(f"Day {day}: {name} scale changes by {ratio:g}; check units before inference")
    return pools


def build_hbcnn_retention_assignment(software_model, pool0, out_dir, source_csv):
    from mapping import map_model_to_device

    return map_model_to_device(
        software_model, "hbcnn", str(source_csv), str(out_dir),
        deterministic_stagewise_scale=True, bayesian_scale_source="mu_max_abs",
        normalize_pair_distance=True, hbcnn_bayes_sigma_distance_weight=0.01,
        device_pool=pool0.weights, return_assignments=True,
        output_prefix=f"retention_canonical_{pool0.time}",
    )


def assignment_hash(assignment):
    digest = hashlib.sha256()
    digest.update(json.dumps([assignment["wd_state_ids"], assignment["wb_state_ids"]]).encode())
    for kind in ["d", "b"]:
        for name, item in sorted(assignment[kind].items()):
            digest.update(f"{kind}:{name}:{tuple(item['shape'])}".encode())
            digest.update(np.asarray(item["state_index"], dtype="<u2").tobytes())
    return digest.hexdigest()


def assignment_scales(assignment):
    scales = {}
    for item in assignment["d"].values():
        key = f"D_{item['group']}"
        value = float(item["base_scale"])
        if key in scales and scales[key] != value:
            raise AssertionError(f"Different scales within stage {key}")
        scales[key] = value
    for name, item in assignment["b"].items():
        scales[f"B_{name}"] = float(item["base_scale"])
    return scales


def save_retention_assignment(assignment, prefix):
    prefix = Path(prefix)
    arrays = {"wd_state_ids": np.asarray(assignment["wd_state_ids"]), "wb_state_ids": np.asarray(assignment["wb_state_ids"])}
    manifest = {k: v for k, v in assignment.items() if k not in ["d", "b"]}
    manifest.update({"d": {}, "b": {}, "assignment_sha256": assignment_hash(assignment)})
    for kind in ["d", "b"]:
        for number, (name, item) in enumerate(assignment[kind].items()):
            key = f"{kind}_{number}"
            arrays[key] = np.asarray(item["state_index"], dtype=np.uint16)
            manifest[kind][name] = {k: v for k, v in item.items() if k != "state_index"}
            manifest[kind][name]["index_array_key"] = key
    np.savez_compressed(prefix.with_suffix(".npz"), **arrays)
    prefix.with_suffix(".json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def load_retention_assignment(prefix):
    prefix = Path(prefix)
    manifest = json.loads(prefix.with_suffix(".json").read_text(encoding="utf-8"))
    with np.load(prefix.with_suffix(".npz"), allow_pickle=False) as arrays:
        assignment = {k: v for k, v in manifest.items() if k not in ["assignment_sha256", "d", "b"]}
        assignment["wd_state_ids"] = tuple(arrays["wd_state_ids"].tolist())
        assignment["wb_state_ids"] = tuple(arrays["wb_state_ids"].tolist())
        for kind in ["d", "b"]:
            assignment[kind] = {}
            for name, record in manifest[kind].items():
                assignment[kind][name] = {k: v for k, v in record.items() if k != "index_array_key"}
                assignment[kind][name]["state_index"] = arrays[record["index_array_key"]].copy()
    if assignment_hash(assignment) != manifest["assignment_sha256"]:
        raise ValueError("Saved retention assignment failed its hash check")
    return assignment


def values_by_state_id(expected_ids, current_ids, values):
    if len(set(current_ids)) != len(current_ids) or set(expected_ids) != set(current_ids):
        raise ValueError("Retention state IDs changed or contain duplicates")
    lookup = dict(zip(current_ids, values))
    return np.asarray([lookup[state] for state in expected_ids], dtype=np.float64)


@torch.no_grad()
def apply_hbcnn_fixed_retention(software_model, assignment, pool, recalibrate_scale=False):
    from mapping import compute_scale

    model = copy.deepcopy(software_model).eval()
    parameters, modules = dict(model.named_parameters()), dict(model.named_modules())
    wd = values_by_state_id(assignment["wd_state_ids"], pool.weights.wd_ids, pool.weights.wd)
    wb_mu = values_by_state_id(assignment["wb_state_ids"], pool.weights.wb_ids, pool.weights.wb_mu)
    wb_sigma = values_by_state_id(assignment["wb_state_ids"], pool.weights.wb_ids, pool.weights.wb_sigma)
    scales = {}
    for name, item in assignment["d"].items():
        scale = compute_scale(item["software_wmax"], float(np.max(np.abs(wd)))) if recalibrate_scale else item["base_scale"]
        values = wd[item["state_index"]] * scale
        parameter = parameters[name]
        parameter.copy_(torch.as_tensor(values, dtype=parameter.dtype, device=parameter.device))
        scales[f"D_{item['group']}"] = float(scale)
    for name, item in assignment["b"].items():
        module_name, tensor_name = name.rsplit(".", 1)
        module = modules[module_name]
        mu, rho = getattr(module, tensor_name + "_mu"), getattr(module, tensor_name + "_rho")
        scale = compute_scale(item["software_mu_wmax"], float(np.max(np.abs(wb_mu)))) if recalibrate_scale else item["base_scale"]
        mu.copy_(torch.as_tensor(wb_mu[item["state_index"]] * scale, dtype=mu.dtype, device=mu.device))
        sigma = torch.as_tensor(wb_sigma[item["state_index"]] * abs(scale), dtype=rho.dtype, device=rho.device)
        rho.copy_(module.sigma_to_rho(sigma))
        scales[f"B_{name}"] = float(scale)
    return model, scales


def assert_models_equal(reference, actual):
    left, right = reference.state_dict(), actual.state_dict()
    if left.keys() != right.keys():
        raise AssertionError("Model state keys differ")
    for name in left:
        if not torch.equal(left[name], right[name]):
            raise AssertionError(f"Model state differs: {name}")


def assert_unmapped_state_unchanged(software, model, assignment):
    allowed = set(assignment["d"])
    for name in assignment["b"]:
        allowed.update([name + "_mu", name + "_rho"])
    reference = software.state_dict()
    for name, value in model.state_dict().items():
        if name not in allowed and not torch.equal(value, reference[name]):
            raise AssertionError(f"Unmapped state/BatchNorm changed: {name}")


@torch.inference_mode()
def mc_probabilities(model, loader, device, mc_test_samples, seed):
    from common import set_seed
    set_seed(seed)
    model.eval()
    probabilities, labels = [], []
    for x, y in loader:
        features = model.forward_features(x.to(device))
        samples = [torch.softmax(model.bayes_fc(features, sample=True), dim=1) for _ in range(mc_test_samples)]
        probabilities.append(torch.stack(samples).mean(0).cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(probabilities), np.concatenate(labels)


def validate_day0_models(software, baseline, assignment, pool0, seed, device):
    first, first_scales = apply_hbcnn_fixed_retention(software, assignment, pool0, False)
    second, second_scales = apply_hbcnn_fixed_retention(software, assignment, pool0, True)
    expected_scales = assignment_scales(assignment)
    assert_models_equal(baseline, first)
    assert_models_equal(baseline, second)
    if first_scales != expected_scales or second_scales != expected_scales:
        raise AssertionError("Day 0 scales differ between conditions")
    for model in [baseline, first, second]:
        assert_unmapped_state_unchanged(software, model, assignment)
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(4, 3, 32, 32, generator=generator)
    loader = [(x, torch.zeros(4, dtype=torch.long))]
    predictions = [mc_probabilities(model, loader, device, 30, seed)[0] for model in [first, second, baseline]]
    if not all(np.array_equal(predictions[0], p) for p in predictions[1:]):
        raise AssertionError("Day 0 same-input, same-seed MC predictions differ")
    return {"state_dict_bitwise_equal": True, "scales_equal": True, "all_unmapped_and_batchnorm_state_unchanged": True, "same_input_same_seed_mc_predictions_equal": True}


def load_evaluation_data(cfg):
    from torchvision import datasets
    from common import _make_loader, cifar_no_aug_transform, tinyimagenet_ood_transform, TinyImageNetValDataset
    transform = cifar_no_aug_transform()
    id_dataset = datasets.CIFAR10(root=cfg.data_dir, train=False, download=False, transform=transform)
    ood = {
        "SVHN": datasets.SVHN(root=cfg.data_dir, split="test", download=False, transform=transform),
        "CIFAR100": datasets.CIFAR100(root=cfg.data_dir, train=False, download=False, transform=transform),
        "TinyImageNet": TinyImageNetValDataset(str(Path(cfg.data_dir) / "tiny-imagenet-200"), tinyimagenet_ood_transform()),
    }
    loaders = {"CIFAR10": _make_loader(id_dataset, cfg.batch_size, False, cfg.num_workers, cfg.seed + 3)}
    loaders.update({name: _make_loader(data, cfg.batch_size, False, cfg.num_workers, cfg.seed + 4 + i) for i, (name, data) in enumerate(ood.items())})
    return loaders


def save_response_tables(metrics, directory):
    keys = ["retention_day", "retention_mode"]
    id_table = metrics[keys + ["accuracy", "nll", "ece", "brier"]].drop_duplicates(keys).copy()
    id_table["accuracy_percent"] = id_table.pop("accuracy") * 100
    auroc = metrics.pivot(index=keys, columns="ood_dataset", values="ood_auroc").add_prefix("AUROC_").reset_index()
    table = id_table.merge(auroc, on=keys).sort_values(keys)
    table.to_csv(directory / "retention_response_table_full_precision.csv", index=False, float_format="%.17g")
    display = table.copy()
    for column in display.columns[2:]:
        display[column] = display[column].map(lambda value: f"{value:.2f}" if column == "accuracy_percent" else f"{value:.4f}")
    display.to_csv(directory / "retention_response_table.csv", index=False)
    return table


def plot_retention(metrics, figure_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in metrics.groupby("ood_dataset", sort=False):
        for metric in ["accuracy", "nll", "ece", "brier", "ood_auroc"]:
            fig, ax = plt.subplots(figsize=(7, 4))
            for mode in RETENTION_MODES:
                subset = frame[frame.retention_mode == mode].sort_values("retention_day")
                ax.plot(subset.retention_day, subset[metric], marker="o", label=mode.replace("_", " "))
            ax.set(xlabel="Retention day", ylabel=metric, title=f"HBCNN retention: {name}", xticks=list(RETENTION_DAYS))
            ax.legend(fontsize=7)
            fig.tight_layout()
            fig.savefig(figure_dir / f"retention_{metric}_{name.lower()}.png", dpi=180)
            plt.close(fig)


def run_retention_analysis(project_dir=None, validate_only=False):
    from common import get_device
    root = Path(project_dir or Path(__file__).parent).resolve()
    source = root / "Retention_weight_mapping.csv"
    checkpoint = root / "outputs/hbcnn_software.pth"
    if not source.is_file() or not checkpoint.is_file():
        raise FileNotFoundError(f"Required retention input/checkpoint: {source}, {checkpoint}")
    out = root / "outputs/revision/metrics/second_additional/retention"
    out.mkdir(parents=True, exist_ok=True)
    original_hashes = {str(p.relative_to(root)): file_hash(p) for p in [source, checkpoint]}
    cfg = copy.deepcopy(load_cfg(str(root / "outputs")))
    cfg.mc_test_samples = 30
    cfg.data_dir = str((root / cfg.data_dir).resolve())
    device = get_device()
    pools = load_retention_pools(source)
    software = load_hbcnn(str(checkpoint), device, cfg)
    baseline, summary, _, assignment = build_hbcnn_retention_assignment(software, pools[0], out, source)
    prefix = out / "retention_canonical_assignment"
    save_retention_assignment(assignment, prefix)
    restored = load_retention_assignment(prefix)
    reconstructed, _ = apply_hbcnn_fixed_retention(software, restored, pools[0])
    assert_models_equal(baseline, reconstructed)
    base_hash = assignment_hash(restored)
    validation = validate_day0_models(software, baseline, restored, pools[0], cfg.seed, device)
    inventory = []
    for day, pool in pools.items():
        for prefix_name, ids, means, sigmas in [
            ("WD", pool.weights.wd_ids, pool.weights.wd, [np.nan] * len(pool.weights.wd)),
            ("WB", pool.weights.wb_ids, pool.weights.wb_mu, pool.weights.wb_sigma),
        ]:
            inventory.extend({"retention_day": day, "retention_time": pool.time, "pool": prefix_name, "state_id": state, "mu_S": mu, "sigma_S": sigma} for state, mu, sigma in zip(ids, means, sigmas))
    pd.DataFrame(inventory).to_csv(out / "retention_state_inventory.csv", index=False, float_format="%.17g")
    metadata = {
        "source_csv": source.name, "checkpoint": str(checkpoint.relative_to(root)), "input_sha256": original_hashes,
        "conductance_unit": "S", "unit_validation": "Declared S convention, optional unit-column checks, absolute magnitude and cross-time factor checks; CSV has no embedded unit metadata",
        "wd_state_ids": list(pools[0].weights.wd_ids), "wb_state_ids": list(pools[0].weights.wb_ids),
        "wd_count": len(pools[0].weights.wd), "wb_count": len(pools[0].weights.wb_mu),
        "stage_rule": "mapping.deterministic_stage_group; one software stage max_abs shared by all stage tensors",
        "bayesian_scale_source": "mu_max_abs", "normalize_pair_distance": True, "sigma_distance_weight": 0.01,
        "mc_test_samples": cfg.mc_test_samples, "seed": cfg.seed, "batch_size": cfg.batch_size,
        "no_training_finetuning_or_batchnorm_recalibration": True,
        "feature_policy": "Evaluate deterministic features once per batch; sample only the Bayesian final layer 30 times",
        "canonical_assignment_sha256": base_hash, "day0_validation": validation,
        "condition_checks": [], "evaluation_seeds": {},
    }
    (out / "retention_run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Retention pool: WD={metadata['wd_count']} / WB={metadata['wb_count']}; Day 0 state/scales/BN/MC predictions verified.", flush=True)
    if validate_only:
        return metadata
    loaders = load_evaluation_data(cfg)
    for name in loaders:
        metadata["evaluation_seeds"][name] = int(eval_seed(cfg.seed, "hbcnn", "retention_shared", name))
    metrics, scale_rows, count_rows, day0_predictions = [], [], [], {}
    for day in RETENTION_DAYS:
        pool = pools[day]
        for mode in RETENTION_MODES:
            if mode == "per_time_optimal_remapping":
                if day == 0:
                    model, current_assignment = baseline, restored
                else:
                    model, _, _, current_assignment = build_hbcnn_retention_assignment(software, pool, out, source)
                    save_retention_assignment(current_assignment, out / f"retention_remapped_assignment_day{day}")
                scales = assignment_scales(current_assignment)
            else:
                current_assignment = restored
                model, scales = apply_hbcnn_fixed_retention(software, restored, pool, mode.endswith("scaling_recalibration"))
                if assignment_hash(current_assignment) != base_hash:
                    raise AssertionError("Fixed-condition state assignment changed")
                if mode == "fixed_assignment_no_recalibration" and scales != assignment_scales(restored):
                    raise AssertionError("Condition (i) initial scales changed")
            assert_unmapped_state_unchanged(software, model, restored)
            scale_rows.extend({"retention_day": day, "retention_mode": mode, "scale_group": group, "scale": value} for group, value in scales.items())
            for kind in ["d", "b"]:
                ids = current_assignment["wd_state_ids" if kind == "d" else "wb_state_ids"]
                for name, item in current_assignment[kind].items():
                    unique, counts = np.unique(item["state_index"], return_counts=True)
                    count_rows.extend({"retention_day": day, "retention_mode": mode, "tensor": name, "state_id": ids[int(index)], "weight_count": int(count)} for index, count in zip(unique, counts))
            metadata["condition_checks"].append({"retention_day": day, "retention_mode": mode, "assignment_sha256": assignment_hash(current_assignment), "batchnorm_and_unmapped_state_unchanged": True, "scales": scales})
            predictions = {}
            for name, loader in loaders.items():
                seed = metadata["evaluation_seeds"][name]
                predictions[name] = mc_probabilities(model, loader, device, cfg.mc_test_samples, seed)
                if day == 0:
                    if name in day0_predictions and not np.array_equal(predictions[name][0], day0_predictions[name]):
                        raise AssertionError(f"Day 0 full-dataset MC predictions differ for {name}")
                    day0_predictions.setdefault(name, predictions[name][0].copy())
                print(f"[retention day={day} | {mode}] {name}: {len(loader.dataset)} samples evaluated", flush=True)
            probabilities, labels = predictions["CIFAR10"]
            values = classification_metrics(probabilities, labels, n_bins=cfg.ece_bins)
            id_entropy = predictive_entropy(probabilities)
            for name in loaders:
                if name == "CIFAR10":
                    continue
                metrics.append({
                    "model": "hbcnn", "retention_day": day, "retention_time": pool.time, "retention_mode": mode,
                    "mc_test_samples": cfg.mc_test_samples, "ood_dataset": name, **values,
                    "ood_auroc": auroc_binary(id_entropy, predictive_entropy(predictions[name][0])),
                    "id_seed": metadata["evaluation_seeds"]["CIFAR10"], "ood_seed": metadata["evaluation_seeds"][name],
                })
            pd.DataFrame(metrics).to_csv(out / "retention_fixed_assignment_vs_remapping_metrics.csv", index=False, float_format="%.17g")
            print(f"[day={day} | {mode}] Acc={100*values['accuracy']:.2f}% NLL={values['nll']:.4f} ECE={values['ece']:.4f} Brier={values['brier']:.4f}", flush=True)
            if model is not baseline:
                del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    result = pd.DataFrame(metrics)
    response = save_response_tables(result, out)
    pd.DataFrame(scale_rows).to_csv(out / "retention_scales.csv", index=False, float_format="%.17g")
    pd.DataFrame(count_rows).to_csv(out / "retention_assignment_state_counts.csv", index=False)
    for name, expected in original_hashes.items():
        if file_hash(root / name) != expected:
            raise AssertionError(f"Original input changed: {name}")
    metadata.update({"original_inputs_unchanged": True, "day0_full_dataset_predictions_identical": True, "completed": True})
    (out / "retention_run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    plot_retention(result, root / "outputs/revision/figures/second_additional/retention")
    print(response.to_string(index=False), flush=True)
    return result, response
