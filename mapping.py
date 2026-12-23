import copy
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from models import BBBConv2d, BBBLinear, HBCNN


@dataclass
class DeviceWeightPool:
    wd: np.ndarray
    wb_mu: np.ndarray
    wb_sigma: np.ndarray
    wd_ids: Optional[Tuple[str, ...]] = None
    wb_ids: Optional[Tuple[str, ...]] = None


def load_device_weight_pool(csv_path: str) -> DeviceWeightPool:
    df = pd.read_csv(csv_path)
    if "mu" not in df.columns or "sigma" not in df.columns:
        raise ValueError("Weight mapping CSV must contain deterministic mu and Bayesian sigma columns.")

    bayes_mu_col = "mu.1" if "mu.1" in df.columns else None
    if bayes_mu_col is None:
        mu_cols = [col for col in df.columns if col.startswith("mu")]
        if len(mu_cols) < 2:
            raise ValueError("Weight mapping CSV must contain a second Bayesian mu column, usually named 'mu.1'.")
        bayes_mu_col = mu_cols[1]

    wd = df["mu"].dropna().to_numpy(dtype=np.float64)
    wb = df[[bayes_mu_col, "sigma"]].dropna()
    wb_mu = wb[bayes_mu_col].to_numpy(dtype=np.float64)
    wb_sigma = wb["sigma"].to_numpy(dtype=np.float64)

    if len(wd) == 0 or len(wb_mu) == 0:
        raise ValueError("Device mapping pools must not be empty.")
    if not np.all(np.isfinite(wd)) or not np.all(np.isfinite(wb_mu)) or not np.all(np.isfinite(wb_sigma)):
        raise ValueError("Device mapping pools contain non-finite values.")
    if np.any(wb_sigma <= 0):
        raise ValueError("Bayesian device sigma values must be positive.")

    return DeviceWeightPool(wd=wd, wb_mu=wb_mu, wb_sigma=wb_sigma)


def compute_scale(sw_max_abs: float, hw_max_abs: float, eps: float = 1e-12) -> float:
    if sw_max_abs < eps:
        return 1.0
    if hw_max_abs < eps:
        raise ValueError("Hardware/device max absolute value is zero.")
    return float(sw_max_abs / hw_max_abs)


def deterministic_weight_params(model):
    for name, param in model.named_parameters():
        if param.ndim >= 2 and name.endswith("weight"):
            yield name, param


def hbcnn_dcl_weight_params(model: HBCNN):
    for name, param in model.features.named_parameters():
        if param.ndim >= 2 and name.endswith("weight"):
            yield f"features.{name}", param


def bayesian_modules(model):
    for name, module in model.named_modules():
        if (
            hasattr(module, "weight_mu")
            and hasattr(module, "weight_rho")
            and callable(getattr(module, "rho_to_sigma", None))
            and callable(getattr(module, "sigma_to_rho", None))
        ):
            yield name, module


def max_abs_params(named_params) -> float:
    mx = 0.0
    for _, param in named_params:
        mx = max(mx, float(param.detach().abs().max().cpu()))
    return mx


def deterministic_stage_group(name: str) -> str:
    if name.startswith("backbone.conv1.") or name.startswith("features.0.") or name.startswith("0."):
        return "conv1"
    if ".layer1." in name or name.startswith("backbone.layer1.") or name.startswith("features.4.") or name.startswith("4."):
        return "layer1"
    if ".layer2." in name or name.startswith("backbone.layer2.") or name.startswith("features.5.") or name.startswith("5."):
        return "layer2"
    if ".layer3." in name or name.startswith("backbone.layer3.") or name.startswith("features.6.") or name.startswith("6."):
        return "layer3"
    if ".layer4." in name or name.startswith("backbone.layer4.") or name.startswith("features.7.") or name.startswith("7."):
        return "layer4"
    if name.startswith("backbone.fc.") or name.startswith("fc."):
        return "fc"
    return "other"


def bayesian_mu_max_abs(model) -> float:
    mx = 0.0
    for _, module in bayesian_modules(model):
        mx = max(mx, float(module.weight_mu.detach().abs().max().cpu()))
        if module.use_bias:
            mx = max(mx, float(module.bias_mu.detach().abs().max().cpu()))
    return mx


def bayesian_sigma_max_abs(model) -> float:
    mx = 0.0
    for _, module in bayesian_modules(model):
        weight_sigma = module.rho_to_sigma(module.weight_rho)
        mx = max(mx, float(weight_sigma.detach().abs().max().cpu()))
        if module.use_bias:
            bias_sigma = module.rho_to_sigma(module.bias_rho)
            mx = max(mx, float(bias_sigma.detach().abs().max().cpu()))
    return mx


def _normalize_bayesian_scale_source(scale_source: str) -> str:
    source = str(scale_source).lower()
    aliases = {
        "mu": "mu_max_abs",
        "mu_max": "mu_max_abs",
        "mu_max_abs": "mu_max_abs",
        "sigma": "sigma_max_abs",
        "sigma_max": "sigma_max_abs",
        "sigma_max_abs": "sigma_max_abs",
    }
    source = aliases.get(source)
    if source is None:
        raise ValueError("bayesian_scale_source must be one of: mu_max_abs, sigma_max_abs")
    return source


def bayesian_module_max_abs(module) -> Tuple[float, float]:
    software_mu = float(module.weight_mu.detach().abs().max().cpu())
    software_sigma = float(module.rho_to_sigma(module.weight_rho).detach().abs().max().cpu())
    if module.use_bias:
        software_mu = max(software_mu, float(module.bias_mu.detach().abs().max().cpu()))
        software_sigma = max(software_sigma, float(module.rho_to_sigma(module.bias_rho).detach().abs().max().cpu()))
    return software_mu, software_sigma


def bayesian_modules_max_abs(modules) -> Tuple[float, float]:
    software_mu = 0.0
    software_sigma = 0.0
    for module in modules:
        module_mu, module_sigma = bayesian_module_max_abs(module)
        software_mu = max(software_mu, module_mu)
        software_sigma = max(software_sigma, module_sigma)
    return software_mu, software_sigma


def bayesian_scale_factor(model, pool: DeviceWeightPool, scale_source: str, fixed_scale: Optional[float] = None) -> Tuple[float, Dict[str, float]]:
    source = _normalize_bayesian_scale_source(scale_source)
    software_mu = bayesian_mu_max_abs(model)
    software_sigma = bayesian_sigma_max_abs(model)
    hardware_mu = float(np.max(np.abs(pool.wb_mu)))
    hardware_sigma = float(np.max(np.abs(pool.wb_sigma)))

    if fixed_scale is not None:
        scale = float(fixed_scale)
        source = "fixed"
    elif source == "mu_max_abs":
        scale = compute_scale(software_mu, hardware_mu)
    else:
        scale = compute_scale(software_sigma, hardware_sigma)

    return scale, {
        "B_scale_source": source,
        "software_B_mu_wmax": software_mu,
        "software_B_sigma_wmax": software_sigma,
        "hardware_WB_mu_max_abs": hardware_mu,
        "hardware_WB_sigma_max_abs": hardware_sigma,
    }


def bayesian_group_scale_factor(group_name: str, modules, pool: DeviceWeightPool, scale_source: str) -> Tuple[float, Dict[str, float]]:
    source = _normalize_bayesian_scale_source(scale_source)
    software_mu, software_sigma = bayesian_modules_max_abs(modules)
    hardware_mu = float(np.max(np.abs(pool.wb_mu)))
    hardware_sigma = float(np.max(np.abs(pool.wb_sigma)))

    if source == "mu_max_abs":
        scale = compute_scale(software_mu, hardware_mu)
    else:
        scale = compute_scale(software_sigma, hardware_sigma)

    return scale, {
        "B_scale_group": group_name,
        "B_scale": scale,
        "B_scale_source": f"groupwise_{source}",
        "software_B_mu_wmax": software_mu,
        "software_B_sigma_wmax": software_sigma,
        "hardware_WB_mu_max_abs": hardware_mu,
        "hardware_WB_sigma_max_abs": hardware_sigma,
    }


def bayesian_module_scale_factor(module, pool: DeviceWeightPool, scale_source: str) -> Tuple[float, Dict[str, float]]:
    source = _normalize_bayesian_scale_source(scale_source)
    software_mu, software_sigma = bayesian_module_max_abs(module)
    hardware_mu = float(np.max(np.abs(pool.wb_mu)))
    hardware_sigma = float(np.max(np.abs(pool.wb_sigma)))

    if source == "mu_max_abs":
        scale = compute_scale(software_mu, hardware_mu)
    else:
        scale = compute_scale(software_sigma, hardware_sigma)

    return scale, {
        "B_scale": scale,
        "B_scale_source": f"layerwise_{source}",
        "software_B_mu_wmax": software_mu,
        "software_B_sigma_wmax": software_sigma,
        "hardware_WB_mu_max_abs": hardware_mu,
        "hardware_WB_sigma_max_abs": hardware_sigma,
    }


def nearest_1d_chunked(values, levels, chunk_size: int, return_indices: bool = False):
    flat = values.reshape(-1)
    out = torch.empty_like(flat)
    indices = torch.empty(flat.numel(), dtype=torch.long, device=flat.device) if return_indices else None
    for start in range(0, flat.numel(), chunk_size):
        end = min(start + chunk_size, flat.numel())
        dist = torch.abs(flat[start:end, None] - levels[None, :])
        idx = torch.argmin(dist, dim=1)
        out[start:end] = levels[idx]
        if indices is not None:
            indices[start:end] = idx
    if return_indices:
        return out.reshape(values.shape), indices.reshape(values.shape)
    return out.reshape(values.shape)


def nearest_2d_states_chunked(
    mu,
    sigma,
    device_mu,
    device_sigma,
    chunk_size: int,
    normalize_pair_distance: bool = True,
    sigma_distance_weight: float = 1.0,
):
    shape = mu.shape
    muf = mu.reshape(-1)
    sigf = sigma.reshape(-1)
    out_mu = torch.empty_like(muf)
    out_sigma = torch.empty_like(sigf)
    out_idx = torch.empty(muf.numel(), dtype=torch.long, device=muf.device)

    if normalize_pair_distance:
        mu_den = device_mu.detach().abs().max().clamp_min(1e-12)
        sigma_den = device_sigma.detach().abs().max().clamp_min(1e-12)
    else:
        mu_den = torch.ones((), device=device_mu.device, dtype=device_mu.dtype)
        sigma_den = torch.ones((), device=device_sigma.device, dtype=device_sigma.dtype)

    for start in range(0, muf.numel(), chunk_size):
        end = min(start + chunk_size, muf.numel())
        d_mu = (muf[start:end, None] - device_mu[None, :]) / mu_den
        d_sigma = (sigf[start:end, None] - device_sigma[None, :]) / sigma_den
        dist = d_mu.square() + float(sigma_distance_weight) * d_sigma.square()
        idx = torch.argmin(dist, dim=1)
        out_mu[start:end] = device_mu[idx]
        out_sigma[start:end] = device_sigma[idx]
        out_idx[start:end] = idx

    return out_mu.reshape(shape), out_sigma.reshape(shape), out_idx.reshape(shape)


def _summary_row(scope: str, name: str, before, after) -> Dict[str, float]:
    before_np = before.detach().cpu().numpy().reshape(-1)
    after_np = after.detach().cpu().numpy().reshape(-1)
    err = after_np - before_np
    return {
        "scope": scope,
        "name": name,
        "numel": int(before_np.size),
        "before_max_abs": float(np.max(np.abs(before_np))),
        "after_max_abs": float(np.max(np.abs(after_np))),
        "mean_abs_error": float(np.mean(np.abs(err))),
        "p95_abs_error": float(np.percentile(np.abs(err), 95)),
        "max_abs_error": float(np.max(np.abs(err))),
        "unique_mapped_values": int(np.unique(after_np).size),
    }


def map_deterministic_weights_inplace(model, named_params, wd_scaled, chunk_size: int) -> List[Dict[str, float]]:
    rows = []
    with torch.no_grad():
        for name, param in named_params:
            before = param.detach().clone()
            levels = torch.as_tensor(wd_scaled, dtype=param.dtype, device=param.device)
            mapped = nearest_1d_chunked(param.data, levels, chunk_size)
            param.copy_(mapped)
            rows.append(_summary_row("deterministic", name, before, param))
    return rows


def map_deterministic_weights_inplace_stagewise(named_params, wd, chunk_size: int, assignments=None) -> List[Dict[str, float]]:
    groups = {group_name: [] for group_name in ("conv1", "layer1", "layer2", "layer3", "layer4", "fc", "other")}
    for name, param in named_params:
        groups[deterministic_stage_group(name)].append((name, param))

    hwd = float(np.max(np.abs(wd)))
    rows = []
    with torch.no_grad():
        for group_name, group_items in groups.items():
            if not group_items:
                continue
            swd = max_abs_params(group_items)
            d_scale = compute_scale(swd, hwd)
            levels = None
            for name, param in group_items:
                before = param.detach().clone()
                if levels is None or levels.dtype != param.dtype or levels.device != param.device:
                    levels = torch.as_tensor(wd * d_scale, dtype=param.dtype, device=param.device)
                result = nearest_1d_chunked(param.data, levels, chunk_size, return_indices=assignments is not None)
                if assignments is None:
                    mapped = result
                else:
                    mapped, indices = result
                    assignments[name] = {
                        "group": group_name, "shape": tuple(param.shape), "base_scale": d_scale,
                        "software_wmax": swd,
                        "state_index": indices.detach().cpu().numpy(),
                    }
                param.copy_(mapped)
                row = _summary_row("deterministic", name, before, param)
                row.update(
                    {
                        "D_scale_group": group_name,
                        "D_scale": d_scale,
                        "D_scale_source": "stagewise_mu_max_abs",
                        "software_D_wmax": swd,
                        "hardware_WD_max_abs": hwd,
                    }
                )
                rows.append(row)
    return rows


def summarize_deterministic_scales(rows: List[Dict[str, float]], source: str = "stagewise_mu_max_abs") -> Dict[str, float]:
    group_scales = {}
    deterministic_rows = [row for row in rows if row.get("scope") == "deterministic"]
    for row in deterministic_rows:
        group_name = row.get("D_scale_group")
        if group_name and "D_scale" in row:
            group_scales[group_name] = row["D_scale"]

    d_scales = list(group_scales.values())
    summary = {
        "D_scale": np.nan,
        "D_scale_source": source,
        "D_scale_conv1": group_scales.get("conv1", np.nan),
        "D_scale_layer1": group_scales.get("layer1", np.nan),
        "D_scale_layer2": group_scales.get("layer2", np.nan),
        "D_scale_layer3": group_scales.get("layer3", np.nan),
        "D_scale_layer4": group_scales.get("layer4", np.nan),
        "D_scale_fc": group_scales.get("fc", np.nan),
        "D_scale_other": group_scales.get("other", np.nan),
        "D_scale_min": float(np.min(d_scales)) if d_scales else np.nan,
        "D_scale_mean": float(np.mean(d_scales)) if d_scales else np.nan,
        "D_scale_max": float(np.max(d_scales)) if d_scales else np.nan,
        "D_scale_groups": ",".join(sorted(group_scales)),
    }
    if deterministic_rows:
        summary["hardware_WD_max_abs"] = deterministic_rows[0].get("hardware_WD_max_abs", np.nan)
        summary["software_D_wmax"] = max(float(row.get("software_D_wmax", 0.0)) for row in deterministic_rows)
    return summary


def _map_one_bayesian_tensor(
    module,
    tensor_name: str,
    mu_param,
    rho_param,
    device_mu,
    device_sigma,
    chunk_size,
    normalize_pair_distance,
    sigma_distance_weight: float = 1.0,
    assignments=None,
):
    before_mu = mu_param.detach().clone()
    before_sigma = module.rho_to_sigma(rho_param).detach().clone()
    mapped_mu, mapped_sigma, state_idx = nearest_2d_states_chunked(
        before_mu,
        before_sigma,
        device_mu,
        device_sigma,
        chunk_size,
        normalize_pair_distance,
        sigma_distance_weight,
    )
    mu_param.copy_(mapped_mu)
    rho_param.copy_(module.sigma_to_rho(mapped_sigma))
    if assignments is not None:
        assignments[tensor_name] = {
            "shape": tuple(mu_param.shape),
            "state_index": state_idx.detach().cpu().numpy(),
        }

    mu_err = (mapped_mu - before_mu).detach().cpu().numpy().reshape(-1)
    sigma_err = (mapped_sigma - before_sigma).detach().cpu().numpy().reshape(-1)
    return {
        "scope": "bayesian",
        "name": tensor_name,
        "numel": int(before_mu.numel()),
        "mean_abs_mu_error": float(np.mean(np.abs(mu_err))),
        "p95_abs_mu_error": float(np.percentile(np.abs(mu_err), 95)),
        "max_abs_mu_error": float(np.max(np.abs(mu_err))),
        "mean_abs_sigma_error": float(np.mean(np.abs(sigma_err))),
        "p95_abs_sigma_error": float(np.percentile(np.abs(sigma_err), 95)),
        "max_abs_sigma_error": float(np.max(np.abs(sigma_err))),
        "unique_device_states": int(torch.unique(state_idx.detach().cpu()).numel()),
        "sigma_distance_weight": float(sigma_distance_weight),
    }


def map_bayesian_layers_inplace(
    model,
    wb_mu_scaled,
    wb_sigma_scaled,
    chunk_size: int,
    normalize_pair_distance: bool,
    sigma_distance_weight: float = 1.0,
    assignments=None,
) -> List[Dict[str, float]]:
    rows = []
    with torch.no_grad():
        for module_name, module in bayesian_modules(model):
            device_mu = torch.as_tensor(wb_mu_scaled, dtype=module.weight_mu.dtype, device=module.weight_mu.device)
            device_sigma = torch.as_tensor(wb_sigma_scaled, dtype=module.weight_mu.dtype, device=module.weight_mu.device)
            rows.append(
                _map_one_bayesian_tensor(
                    module,
                    f"{module_name}.weight",
                    module.weight_mu,
                    module.weight_rho,
                    device_mu,
                    device_sigma,
                    chunk_size,
                    normalize_pair_distance,
                    sigma_distance_weight,
                    assignments=assignments,
                )
            )
            if module.use_bias:
                rows.append(
                    _map_one_bayesian_tensor(
                        module,
                        f"{module_name}.bias",
                        module.bias_mu,
                        module.bias_rho,
                        device_mu,
                        device_sigma,
                        chunk_size,
                        normalize_pair_distance,
                        sigma_distance_weight,
                        assignments=assignments,
                    )
                )
    return rows


def map_bayesian_layers_inplace_groupwise(
    model,
    pool: DeviceWeightPool,
    chunk_size: int,
    normalize_pair_distance: bool,
    scale_source: str = "mu_max_abs",
    conv_sigma_distance_weight: float = 1.0,
    fc_sigma_distance_weight: float = 1.0,
    stagewise_scale: bool = False,
    include_groups: Optional[Tuple[str, ...]] = None,
) -> List[Dict[str, float]]:
    if stagewise_scale:
        module_groups = {group_name: [] for group_name in ("conv1", "layer1", "layer2", "layer3", "layer4", "fc")}
        for name, module in bayesian_modules(model):
            group_name = name.split(".", 1)[0]
            if group_name in module_groups:
                module_groups[group_name].append((name, module))
    else:
        module_groups = {
            "conv": [(name, module) for name, module in bayesian_modules(model) if isinstance(module, BBBConv2d)],
            "fc": [(name, module) for name, module in bayesian_modules(model) if isinstance(module, BBBLinear)],
        }

    if include_groups is not None:
        include = set(include_groups)
        module_groups = {group_name: group_items for group_name, group_items in module_groups.items() if group_name in include}

    rows = []
    with torch.no_grad():
        for group_name, group_items in module_groups.items():
            if not group_items:
                continue
            modules = [module for _, module in group_items]
            b_scale, b_summary = bayesian_group_scale_factor(group_name, modules, pool, scale_source)
            if stagewise_scale:
                b_summary = {
                    **b_summary,
                    "B_scale_source": f"stagewise_{_normalize_bayesian_scale_source(scale_source)}",
                }
            is_conv_group = group_name.startswith("conv") or group_name.startswith("layer")
            sigma_distance_weight = float(conv_sigma_distance_weight) if is_conv_group else float(fc_sigma_distance_weight)
            for module_name, module in group_items:
                device_mu = torch.as_tensor(pool.wb_mu * b_scale, dtype=module.weight_mu.dtype, device=module.weight_mu.device)
                device_sigma = torch.as_tensor(pool.wb_sigma * abs(b_scale), dtype=module.weight_mu.dtype, device=module.weight_mu.device)
                row = _map_one_bayesian_tensor(
                    module,
                    f"{module_name}.weight",
                    module.weight_mu,
                    module.weight_rho,
                    device_mu,
                    device_sigma,
                    chunk_size,
                    normalize_pair_distance,
                    sigma_distance_weight,
                )
                row.update(b_summary)
                rows.append(row)
                if module.use_bias:
                    row = _map_one_bayesian_tensor(
                        module,
                        f"{module_name}.bias",
                        module.bias_mu,
                        module.bias_rho,
                        device_mu,
                        device_sigma,
                        chunk_size,
                        normalize_pair_distance,
                        sigma_distance_weight,
                    )
                    row.update(b_summary)
                    rows.append(row)
    return rows


def map_bayesian_layers_inplace_layerwise(
    model,
    pool: DeviceWeightPool,
    chunk_size: int,
    normalize_pair_distance: bool,
    scale_source: str = "mu_max_abs",
) -> List[Dict[str, float]]:
    rows = []
    with torch.no_grad():
        for module_name, module in bayesian_modules(model):
            b_scale, b_summary = bayesian_module_scale_factor(module, pool, scale_source)
            device_mu = torch.as_tensor(pool.wb_mu * b_scale, dtype=module.weight_mu.dtype, device=module.weight_mu.device)
            device_sigma = torch.as_tensor(pool.wb_sigma * abs(b_scale), dtype=module.weight_mu.dtype, device=module.weight_mu.device)
            row = _map_one_bayesian_tensor(
                module,
                f"{module_name}.weight",
                module.weight_mu,
                module.weight_rho,
                device_mu,
                device_sigma,
                chunk_size,
                normalize_pair_distance,
            )
            row.update(b_summary)
            rows.append(row)
            if module.use_bias:
                row = _map_one_bayesian_tensor(
                    module,
                    f"{module_name}.bias",
                    module.bias_mu,
                    module.bias_rho,
                    device_mu,
                    device_sigma,
                    chunk_size,
                    normalize_pair_distance,
                )
                row.update(b_summary)
                rows.append(row)
    return rows


def map_model_to_device(
    model,
    model_type: str,
    mapping_csv: str,
    out_dir: str,
    chunk_size: int = 100_000,
    normalize_pair_distance: bool = True,
    deterministic_stagewise_scale: bool = False,
    bayesian_scale_source: str = "mu_max_abs",
    fixed_b_scale: Optional[float] = None,
    bayesian_groupwise_scale: bool = False,
    bayesian_layerwise_scale: bool = False,
    hbcnn_bayes_sigma_distance_weight: float = 1.0,
    fbcnn_conv_sigma_distance_weight: float = 1.0,
    fbcnn_fc_sigma_distance_weight: float = 1.0,
    fbcnn_global_sigma_distance_weight: float = 1.0,
    fbcnn_stagewise_scale: bool = False,
    fbcnn_group_include: Optional[Tuple[str, ...]] = None,
    output_prefix: Optional[str] = None,
    device_pool: Optional[DeviceWeightPool] = None,
    return_assignments: bool = False,
):
    os.makedirs(out_dir, exist_ok=True)
    pool = load_device_weight_pool(mapping_csv) if device_pool is None else device_pool
    if return_assignments and (model_type != "hbcnn" or not deterministic_stagewise_scale):
        raise ValueError("Assignment export currently requires HBCNN stage-wise deterministic mapping")
    if return_assignments and (pool.wd_ids is None or pool.wb_ids is None):
        raise ValueError("Assignment export requires explicit WD and WB state IDs")
    d_assignments = {} if return_assignments else None
    b_assignments = {} if return_assignments else None
    mapped = copy.deepcopy(model)
    summary = {
        "model_type": model_type,
        "mapping_csv": mapping_csv,
        "normalize_pair_distance": normalize_pair_distance,
    }
    layer_rows: List[Dict[str, float]] = []

    hwd = float(np.max(np.abs(pool.wd)))

    if model_type == "fdcnn":
        if deterministic_stagewise_scale:
            layer_rows.extend(
                map_deterministic_weights_inplace_stagewise(
                    list(deterministic_weight_params(mapped)),
                    pool.wd,
                    chunk_size,
                )
            )
            summary.update({**summarize_deterministic_scales(layer_rows), "B_scale": np.nan})
        else:
            swd = max_abs_params(deterministic_weight_params(model))
            d_scale = compute_scale(swd, hwd)
            layer_rows.extend(
                map_deterministic_weights_inplace(
                    mapped,
                    list(deterministic_weight_params(mapped)),
                    pool.wd * d_scale,
                    chunk_size,
                )
            )
            summary.update({"D_scale": d_scale, "B_scale": np.nan, "software_D_wmax": swd, "hardware_WD_max_abs": hwd})

    elif model_type == "hbcnn":
        b_scale, b_summary = bayesian_scale_factor(model, pool, bayesian_scale_source, fixed_scale=fixed_b_scale)
        if deterministic_stagewise_scale:
            layer_rows.extend(
                map_deterministic_weights_inplace_stagewise(
                    list(hbcnn_dcl_weight_params(mapped)),
                    pool.wd,
                    chunk_size,
                    assignments=d_assignments,
                )
            )
            d_summary = summarize_deterministic_scales(layer_rows)
        else:
            swd = max_abs_params(hbcnn_dcl_weight_params(model))
            d_scale = compute_scale(swd, hwd)
            layer_rows.extend(
                map_deterministic_weights_inplace(
                    mapped,
                    list(hbcnn_dcl_weight_params(mapped)),
                    pool.wd * d_scale,
                    chunk_size,
                )
            )
            d_summary = {"D_scale": d_scale, "software_D_wmax": swd, "hardware_WD_max_abs": hwd}
        layer_rows.extend(
            map_bayesian_layers_inplace(
                mapped,
                pool.wb_mu * b_scale,
                pool.wb_sigma * abs(b_scale),
                chunk_size,
                normalize_pair_distance,
                sigma_distance_weight=hbcnn_bayes_sigma_distance_weight,
                assignments=b_assignments,
            )
        )
        summary.update(
            {
                "B_scale": b_scale,
                "sigma_distance_weight_bayesian": float(hbcnn_bayes_sigma_distance_weight),
                **d_summary,
                **b_summary,
            }
        )

    elif model_type == "fbcnn":
        if bayesian_groupwise_scale:
            _, b_summary = bayesian_scale_factor(model, pool, bayesian_scale_source)
            layer_rows.extend(
                map_bayesian_layers_inplace_groupwise(
                    mapped,
                    pool,
                    chunk_size,
                    normalize_pair_distance,
                    scale_source=bayesian_scale_source,
                    conv_sigma_distance_weight=fbcnn_conv_sigma_distance_weight,
                    fc_sigma_distance_weight=fbcnn_fc_sigma_distance_weight,
                    stagewise_scale=fbcnn_stagewise_scale,
                    include_groups=fbcnn_group_include,
                )
            )
            group_scales = {}
            group_sigma_weights = {}
            for row in layer_rows:
                group_name = row.get("B_scale_group")
                if row.get("scope") == "bayesian" and group_name and "B_scale" in row:
                    group_scales[group_name] = row["B_scale"]
                    group_sigma_weights[group_name] = row.get("sigma_distance_weight", np.nan)
            b_scales = list(group_scales.values())
            summary.update(
                {
                    "D_scale": np.nan,
                    "B_scale": np.nan,
                    "B_scale_source": (
                        f"stagewise_{_normalize_bayesian_scale_source(bayesian_scale_source)}"
                        if fbcnn_stagewise_scale
                        else f"groupwise_{_normalize_bayesian_scale_source(bayesian_scale_source)}"
                    ),
                    "B_scale_conv": group_scales.get("conv", np.nan),
                    "B_scale_conv1": group_scales.get("conv1", np.nan),
                    "B_scale_layer1": group_scales.get("layer1", np.nan),
                    "B_scale_layer2": group_scales.get("layer2", np.nan),
                    "B_scale_layer3": group_scales.get("layer3", np.nan),
                    "B_scale_layer4": group_scales.get("layer4", np.nan),
                    "B_scale_fc": group_scales.get("fc", np.nan),
                    "B_scale_min": float(np.min(b_scales)) if b_scales else np.nan,
                    "B_scale_mean": float(np.mean(b_scales)) if b_scales else np.nan,
                    "B_scale_max": float(np.max(b_scales)) if b_scales else np.nan,
                    "B_scale_groups": ",".join(sorted(group_scales)),
                    "sigma_distance_weight_conv": group_sigma_weights.get("conv", np.nan),
                    "sigma_distance_weight_conv1": group_sigma_weights.get("conv1", np.nan),
                    "sigma_distance_weight_layer1": group_sigma_weights.get("layer1", np.nan),
                    "sigma_distance_weight_layer2": group_sigma_weights.get("layer2", np.nan),
                    "sigma_distance_weight_layer3": group_sigma_weights.get("layer3", np.nan),
                    "sigma_distance_weight_layer4": group_sigma_weights.get("layer4", np.nan),
                    "sigma_distance_weight_fc": group_sigma_weights.get("fc", np.nan),
                    **{key: value for key, value in b_summary.items() if key not in ("B_scale", "B_scale_source")},
                }
            )
            output_prefix = output_prefix or model_type
            pd.DataFrame([summary]).to_csv(os.path.join(out_dir, f"{output_prefix}_mapping_summary.csv"), index=False)
            pd.DataFrame(layer_rows).to_csv(os.path.join(out_dir, f"{output_prefix}_mapping_layer_errors.csv"), index=False)
            return mapped, summary, pd.DataFrame(layer_rows)

        if bayesian_layerwise_scale:
            _, b_summary = bayesian_scale_factor(model, pool, bayesian_scale_source)
            layer_rows.extend(
                map_bayesian_layers_inplace_layerwise(
                    mapped,
                    pool,
                    chunk_size,
                    normalize_pair_distance,
                    scale_source=bayesian_scale_source,
                )
            )
            b_scales = [row["B_scale"] for row in layer_rows if row.get("scope") == "bayesian" and "B_scale" in row]
            summary.update(
                {
                    "D_scale": np.nan,
                    "B_scale": np.nan,
                    "B_scale_source": f"layerwise_{_normalize_bayesian_scale_source(bayesian_scale_source)}",
                    "B_scale_min": float(np.min(b_scales)) if b_scales else np.nan,
                    "B_scale_mean": float(np.mean(b_scales)) if b_scales else np.nan,
                    "B_scale_max": float(np.max(b_scales)) if b_scales else np.nan,
                    **{key: value for key, value in b_summary.items() if key != "B_scale_source"},
                }
            )
            output_prefix = output_prefix or model_type
            pd.DataFrame([summary]).to_csv(os.path.join(out_dir, f"{output_prefix}_mapping_summary.csv"), index=False)
            pd.DataFrame(layer_rows).to_csv(os.path.join(out_dir, f"{output_prefix}_mapping_layer_errors.csv"), index=False)
            return mapped, summary, pd.DataFrame(layer_rows)

        b_scale, b_summary = bayesian_scale_factor(model, pool, bayesian_scale_source, fixed_scale=fixed_b_scale)
        layer_rows.extend(
            map_bayesian_layers_inplace(
                mapped,
                pool.wb_mu * b_scale,
                pool.wb_sigma * abs(b_scale),
                chunk_size,
                normalize_pair_distance,
                sigma_distance_weight=fbcnn_global_sigma_distance_weight,
            )
        )
        summary.update(
            {
                "D_scale": np.nan,
                "B_scale": b_scale,
                "sigma_distance_weight_bayesian": float(fbcnn_global_sigma_distance_weight),
                **b_summary,
            }
        )

    else:
        raise ValueError("model_type must be one of: fdcnn, hbcnn, fbcnn")

    output_prefix = output_prefix or model_type
    pd.DataFrame([summary]).to_csv(os.path.join(out_dir, f"{output_prefix}_mapping_summary.csv"), index=False)
    pd.DataFrame(layer_rows).to_csv(os.path.join(out_dir, f"{output_prefix}_mapping_layer_errors.csv"), index=False)
    if return_assignments:
        for item in b_assignments.values():
            item.update({"base_scale": b_scale, "software_mu_wmax": b_summary["software_B_mu_wmax"]})
        assignment = {
            "wd_state_ids": tuple(pool.wd_ids), "wb_state_ids": tuple(pool.wb_ids),
            "d": d_assignments, "b": b_assignments,
            "normalize_pair_distance": bool(normalize_pair_distance),
            "sigma_distance_weight": float(hbcnn_bayes_sigma_distance_weight),
            "bayesian_scale_source": bayesian_scale_source,
        }
        return mapped, summary, pd.DataFrame(layer_rows), assignment
    return mapped, summary, pd.DataFrame(layer_rows)
