import json
import os
import random
from dataclasses import asdict, dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms
from torchvision.datasets.folder import default_loader
from torchvision.datasets.utils import download_and_extract_archive
from utils import classification_metrics, ensure_dir


BetaType = Union[str, float, int]


@dataclass
class Config:
    seed: int = 42

    batch_size: int = 64
    num_workers: int = 0
    valid_ratio: float = 0.2
    use_train_augmentation: bool = True

    fdcnn_epochs: int = 100
    hbcnn_dcl_snapshot_epoch: int = 50
    hbcnn_bfcl_epochs: int = 50
    fbcnn_epochs: int = 100

    fdcnn_lr: float = 1e-3
    hbcnn_bfcl_lr: float = 1e-3
    fbcnn_lr: float = 1e-3
    use_lr_scheduler: bool = True
    min_lr: float = 1e-5

    bayesian_weight_decay: float = 0.0

    prior_sigma: float = 0.006
    posterior_init_sigma: float = 0.006
    hbcnn_prior_sigma: float = 0.006
    hbcnn_posterior_init_sigma: float = 0.006
    fbcnn_prior_sigma: float = 0.012
    fbcnn_posterior_init_sigma: float = 0.012
    beta_type: BetaType = 1e-4

    mc_val_samples: int = 10
    mc_test_samples: int = 30

    data_dir: str = "./data"
    out_dir: str = "./outputs"
    weight_mapping_csv: str = "Weight_mapping.csv"

    mapping_chunk_size: int = 100_000
    mapping_normalize_pair_distance: bool = True
    plot_sample_points: int = 100_000
    ece_bins: int = 15
    ood_datasets: Sequence[str] = field(default_factory=lambda: ("SVHN", "CIFAR100", "TinyImageNet"))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")



def save_config(cfg: Config, path: str) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=4)


def load_config(path: str) -> Config:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    payload = {key: value for key, value in payload.items() if key in Config.__dataclass_fields__}
    return Config(**payload)


def load_or_create_config(out_dir: str = "./outputs") -> Config:
    config_path = os.path.join(out_dir, "config.json")
    if os.path.exists(config_path):
        return load_config(config_path)
    cfg = Config(out_dir=out_dir)
    ensure_dir(cfg.out_dir)
    save_config(cfg, config_path)
    return cfg


def save_history(history: Dict[str, List[float]], path: str) -> None:
    ensure_dir(os.path.dirname(path))
    pd.DataFrame(history).to_csv(path, index=False)


def save_checkpoint(path: str, payload: dict) -> None:
    ensure_dir(os.path.dirname(path))
    torch.save(payload, path)
    print(f"Saved checkpoint -> {path}")


def load_checkpoint(path: str, device: torch.device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)
    except Exception:
        return torch.load(path, map_location=device, weights_only=False)


def cifar_no_aug_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(
                (0.4914, 0.4822, 0.4465),
                (0.2023, 0.1994, 0.2010),
            ),
        ]
    )


def tinyimagenet_ood_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
            transforms.Normalize(
                (0.4914, 0.4822, 0.4465),
                (0.2023, 0.1994, 0.2010),
            ),
        ]
    )


def cifar_train_transform(use_augmentation: bool) -> transforms.Compose:
    if not use_augmentation:
        return cifar_no_aug_transform()
    return transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(
                (0.4914, 0.4822, 0.4465),
                (0.2023, 0.1994, 0.2010),
            ),
        ]
    )


def _make_loader(
    dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    seed: int,
) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        worker_init_fn=seed_worker if num_workers > 0 else None,
        generator=generator,
    )


def get_cifar10_loaders(cfg: Config):
    train_tf = cifar_train_transform(cfg.use_train_augmentation)
    eval_tf = cifar_no_aug_transform()

    train_valid_set = datasets.CIFAR10(
        root=cfg.data_dir,
        train=True,
        download=True,
        transform=train_tf,
    )
    valid_full_set = datasets.CIFAR10(
        root=cfg.data_dir,
        train=True,
        download=True,
        transform=eval_tf,
    )
    test_set = datasets.CIFAR10(
        root=cfg.data_dir,
        train=False,
        download=True,
        transform=eval_tf,
    )

    n_valid = int(len(train_valid_set) * cfg.valid_ratio)
    n_train = len(train_valid_set) - n_valid
    split_generator = torch.Generator().manual_seed(cfg.seed)
    indices = torch.randperm(len(train_valid_set), generator=split_generator).tolist()
    train_indices = indices[:n_train]
    valid_indices = indices[n_train:]
    train_subset = Subset(train_valid_set, train_indices)
    valid_subset = Subset(valid_full_set, valid_indices)

    train_loader = _make_loader(
        train_subset,
        cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        seed=cfg.seed + 1,
    )
    valid_loader = _make_loader(
        valid_subset,
        cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        seed=cfg.seed + 2,
    )
    test_loader = _make_loader(
        test_set,
        cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        seed=cfg.seed + 3,
    )
    return train_loader, valid_loader, test_loader


def clone_state_dict_cpu(model) -> Dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def make_scheduler(
    optimizer,
    epochs: int,
    cfg: Config,
    total_epochs: Optional[int] = None,
    start_epoch: int = 0,
):
    if not cfg.use_lr_scheduler:
        return None
    total_epochs = max(1, int(total_epochs or epochs))
    start_epoch = max(0, int(start_epoch))
    if start_epoch > 0:
        for group in optimizer.param_groups:
            group.setdefault("initial_lr", group["lr"])
        return CosineAnnealingLR(
            optimizer,
            T_max=total_epochs,
            eta_min=cfg.min_lr,
            last_epoch=start_epoch - 1,
        )
    return CosineAnnealingLR(optimizer, T_max=total_epochs, eta_min=cfg.min_lr)


def get_svhn_ood_loader(cfg: Config):
    ds = datasets.SVHN(
        root=cfg.data_dir,
        split="test",
        download=True,
        transform=cifar_no_aug_transform(),
    )
    return _make_loader(ds, cfg.batch_size, False, cfg.num_workers, cfg.seed + 4)


def get_cifar100_ood_loader(cfg: Config):
    ds = datasets.CIFAR100(
        root=cfg.data_dir,
        train=False,
        download=True,
        transform=cifar_no_aug_transform(),
    )
    return _make_loader(ds, cfg.batch_size, False, cfg.num_workers, cfg.seed + 5)


class TinyImageNetValDataset(Dataset):
    def __init__(self, root: str, transform=None):
        self.root = root
        self.transform = transform
        annotation_path = os.path.join(root, "val", "val_annotations.txt")
        image_dir = os.path.join(root, "val", "images")
        if not os.path.exists(annotation_path) or not os.path.isdir(image_dir):
            raise FileNotFoundError(
                "TinyImageNet validation split was not found. Expected "
                f"{annotation_path} and {image_dir}."
            )
        with open(annotation_path, "r", encoding="utf-8") as f:
            self.samples = [
                os.path.join(image_dir, line.split("\t")[0])
                for line in f
                if line.strip()
            ]
        if not self.samples:
            raise RuntimeError(f"No TinyImageNet validation images found under {image_dir}.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image = default_loader(self.samples[index])
        if self.transform is not None:
            image = self.transform(image)
        return image, 0


def get_tinyimagenet_ood_loader(cfg: Config):
    root = os.path.join(cfg.data_dir, "tiny-imagenet-200")
    if not os.path.isdir(root):
        download_and_extract_archive(
            "http://cs231n.stanford.edu/tiny-imagenet-200.zip",
            download_root=cfg.data_dir,
            filename="tiny-imagenet-200.zip",
            extract_root=cfg.data_dir,
        )
    ds = TinyImageNetValDataset(root=root, transform=tinyimagenet_ood_transform())
    return _make_loader(ds, cfg.batch_size, False, cfg.num_workers, cfg.seed + 6)


def get_ood_loaders(cfg: Config, names: Iterable[str] = None):
    names = list(names or cfg.ood_datasets)
    loaders = {}
    for name in names:
        key = name.lower().replace("-", "").replace("_", "")
        if key == "svhn":
            loaders["SVHN"] = get_svhn_ood_loader(cfg)
        elif key == "cifar100":
            loaders["CIFAR100"] = get_cifar100_ood_loader(cfg)
        elif key in {"tinyimagenet", "tinyimagenet200"}:
            loaders["TinyImageNet"] = get_tinyimagenet_ood_loader(cfg)
        else:
            raise ValueError(f"Unsupported OOD dataset: {name}")
    return loaders


def get_beta(
    batch_idx: int,
    total_batches: int,
    beta_type: BetaType,
    epoch: int = 1,
    num_epochs: int = 1,
) -> float:
    if isinstance(beta_type, (float, int)):
        return float(beta_type)

    key = str(beta_type).lower()
    if key == "blundell":
        numerator = 2 ** (total_batches - batch_idx - 1)
        denominator = 2 ** total_batches - 1
        return float(numerator / denominator)
    if key == "soenderby":
        return min(1.0, float(epoch / max(1, num_epochs)))
    if key in {"standard", "constant"}:
        return 1.0
    if key in {"none", "off"}:
        return 0.0
    raise ValueError(f"Unsupported beta_type: {beta_type}")


def bayesian_elbo_loss(logits, target, kl, beta: float, train_size: int):
    ce = F.cross_entropy(logits, target, reduction="mean")
    kl_term = beta * kl / max(1, train_size)
    return ce + kl_term, ce.detach(), kl_term.detach()


def extract_logits(output):
    return output[0] if isinstance(output, tuple) else output


def forward_deterministic(model, x):
    try:
        output = model(x, sample=False)
    except TypeError:
        output = model(x)
    return extract_logits(output)


def forward_bayesian(model, x, sample: bool = True):
    output = model(x, sample=sample)
    if not isinstance(output, tuple) or len(output) != 2:
        raise RuntimeError("Bayesian model must return (logits, kl).")
    return output


@torch.no_grad()
def eval_deterministic_loss_acc(model, loader, device):
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = forward_deterministic(model, x)
        loss = criterion(logits, y)
        total_loss += loss.item() * y.size(0)
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += y.size(0)

    return total_loss / total, correct / total


def train_deterministic_model(
    model,
    train_loader,
    valid_loader,
    cfg: Config,
    device,
    epochs: int,
    lr: float,
    label: str,
):
    optimizer = Adam(
        model.parameters(),
        lr=lr,
    )
    scheduler = make_scheduler(optimizer, epochs, cfg)
    criterion = nn.CrossEntropyLoss()
    history = {"epoch": [], "lr": [], "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_state = None
    best_info = {"epoch": 0, "val_acc": -1.0, "val_loss": float("inf")}

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = forward_deterministic(model, x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * y.size(0)
            correct += (logits.argmax(dim=1) == y).sum().item()
            total += y.size(0)

        val_loss, val_acc = eval_deterministic_loss_acc(model, valid_loader, device)
        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": total_loss / total,
            "train_acc": correct / total,
            "val_loss": val_loss,
            "val_acc": val_acc,
        }
        for key, value in row.items():
            history[key].append(value)

        if val_acc > best_info["val_acc"]:
            best_state = clone_state_dict_cpu(model)
            best_info = {"epoch": epoch, "val_acc": val_acc, "val_loss": val_loss}

        if scheduler is not None:
            scheduler.step()

        print(
            f"[{label}] Epoch {epoch}/{epochs} | "
            f"LR {row['lr']:.2e} | "
            f"Train Loss {row['train_loss']:.4f} Acc {row['train_acc']*100:.2f}% | "
            f"Val Loss {val_loss:.4f} Acc {val_acc*100:.2f}% | "
            f"Best Val {best_info['val_acc']*100:.2f}% @ {best_info['epoch']}"
        )

    return history, best_state, best_info


def train_fdcnn_with_snapshot(
    model,
    train_loader,
    valid_loader,
    cfg: Config,
    device,
    snapshot_epoch: int,
):
    optimizer = Adam(
        model.parameters(),
        lr=cfg.fdcnn_lr,
    )
    scheduler = make_scheduler(optimizer, cfg.fdcnn_epochs, cfg)
    criterion = nn.CrossEntropyLoss()
    history = {"epoch": [], "lr": [], "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_state = None
    best_info = {"epoch": 0, "val_acc": -1.0, "val_loss": float("inf")}
    dcl_best_state = None
    dcl_best_info = {"epoch": 0, "val_acc": -1.0, "val_loss": float("inf")}

    for epoch in range(1, cfg.fdcnn_epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = forward_deterministic(model, x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * y.size(0)
            correct += (logits.argmax(dim=1) == y).sum().item()
            total += y.size(0)

        val_loss, val_acc = eval_deterministic_loss_acc(model, valid_loader, device)
        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": total_loss / total,
            "train_acc": correct / total,
            "val_loss": val_loss,
            "val_acc": val_acc,
        }
        for key, value in row.items():
            history[key].append(value)

        if val_acc > best_info["val_acc"]:
            best_state = clone_state_dict_cpu(model)
            best_info = {"epoch": epoch, "val_acc": val_acc, "val_loss": val_loss}

        if epoch <= snapshot_epoch and val_acc > dcl_best_info["val_acc"]:
            dcl_best_state = clone_state_dict_cpu(model)
            dcl_best_info = {"epoch": epoch, "val_acc": val_acc, "val_loss": val_loss}

        if scheduler is not None:
            scheduler.step()

        print(
            f"[FDCNN] Epoch {epoch}/{cfg.fdcnn_epochs} | "
            f"LR {row['lr']:.2e} | "
            f"Train Loss {row['train_loss']:.4f} Acc {row['train_acc']*100:.2f}% | "
            f"Val Loss {val_loss:.4f} Acc {val_acc*100:.2f}% | "
            f"Best Val {best_info['val_acc']*100:.2f}% @ {best_info['epoch']} | "
            f"DCL Best <= {snapshot_epoch}: {dcl_best_info['val_acc']*100:.2f}% @ {dcl_best_info['epoch']}"
        )

    if dcl_best_state is None:
        raise RuntimeError(f"No DCL best checkpoint found before or at epoch {snapshot_epoch}.")
    return history, best_state, best_info, dcl_best_state, dcl_best_info


@torch.no_grad()
def eval_bayesian_mc(model, loader, cfg: Config, device, train_size: int):
    model.eval()
    correct = [0 for _ in range(cfg.mc_val_samples)]
    elbo_sum = [0.0 for _ in range(cfg.mc_val_samples)]
    probs_all = []
    labels_all = []
    total = 0
    beta = get_beta(0, 1, cfg.beta_type)

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        prob_sum = None
        total += y.size(0)
        for s in range(cfg.mc_val_samples):
            logits, kl = forward_bayesian(model, x, sample=True)
            loss, _, _ = bayesian_elbo_loss(logits, y, kl, beta, train_size)
            probs = F.softmax(logits, dim=1)
            prob_sum = probs if prob_sum is None else prob_sum + probs
            correct[s] += (logits.argmax(dim=1) == y).sum().item()
            elbo_sum[s] += loss.item() * y.size(0)

        probs_all.append((prob_sum / cfg.mc_val_samples).cpu().numpy())
        labels_all.append(y.cpu().numpy())

    val_probs = np.concatenate(probs_all, axis=0)
    val_labels = np.concatenate(labels_all, axis=0)
    val_metrics = classification_metrics(val_probs, val_labels, n_bins=cfg.ece_bins)
    val_metrics["elbo"] = float(np.mean([v / total for v in elbo_sum]))

    return [c / total for c in correct], [v / total for v in elbo_sum], val_metrics


def train_bayesian_model(
    model,
    train_loader,
    valid_loader,
    cfg: Config,
    device,
    epochs: int,
    lr: float,
    label: str,
    scheduler_total_epochs: Optional[int] = None,
    scheduler_start_epoch: int = 0,
):
    optimizer = Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
        weight_decay=cfg.bayesian_weight_decay,
    )
    scheduler = make_scheduler(
        optimizer,
        epochs,
        cfg,
        total_epochs=scheduler_total_epochs,
        start_epoch=scheduler_start_epoch,
    )
    train_size = len(train_loader.dataset)
    total_batches = len(train_loader)
    history = {
        "epoch": [],
        "lr": [],
        "train_loss": [],
        "train_acc": [],
        "train_ce": [],
        "train_kl_term": [],
        "val_acc_mc": [],
        "val_nll_mc": [],
        "val_ece_mc": [],
        "val_brier_mc": [],
        "val_elbo_mc": [],
    }
    best_state = None
    best_info = {
        "epoch": 0,
        "val_acc": -1.0,
        "val_nll": float("inf"),
        "val_ece": float("inf"),
        "val_brier": float("inf"),
        "val_elbo": float("inf"),
    }

    for s in range(cfg.mc_val_samples):
        history[f"val_acc_s{s + 1}"] = []
        history[f"val_elbo_s{s + 1}"] = []

    for epoch in range(1, epochs + 1):
        global_epoch = scheduler_start_epoch + epoch
        model.train()
        total_loss = 0.0
        total_ce = 0.0
        total_kl_term = 0.0
        correct = 0
        total = 0

        for batch_idx, (x, y) in enumerate(train_loader):
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits, kl = forward_bayesian(model, x, sample=True)
            beta = get_beta(batch_idx, total_batches, cfg.beta_type, epoch, epochs)
            loss, ce, kl_term = bayesian_elbo_loss(logits, y, kl, beta, train_size)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * y.size(0)
            total_ce += ce.item() * y.size(0)
            total_kl_term += kl_term.item() * y.size(0)
            correct += (logits.argmax(dim=1) == y).sum().item()
            total += y.size(0)

        val_accs, val_elbos, val_metrics = eval_bayesian_mc(model, valid_loader, cfg, device, train_size)
        history["epoch"].append(epoch)
        if scheduler_start_epoch > 0:
            history.setdefault("global_epoch", []).append(global_epoch)
        history["lr"].append(optimizer.param_groups[0]["lr"])
        history["train_loss"].append(total_loss / total)
        history["train_acc"].append(correct / total)
        history["train_ce"].append(total_ce / total)
        history["train_kl_term"].append(total_kl_term / total)
        for s in range(cfg.mc_val_samples):
            history[f"val_acc_s{s + 1}"].append(val_accs[s])
            history[f"val_elbo_s{s + 1}"].append(val_elbos[s])
        history["val_acc_mc"].append(val_metrics["accuracy"])
        history["val_nll_mc"].append(val_metrics["nll"])
        history["val_ece_mc"].append(val_metrics["ece"])
        history["val_brier_mc"].append(val_metrics["brier"])
        history["val_elbo_mc"].append(val_metrics["elbo"])

        if val_metrics["accuracy"] > best_info["val_acc"]:
            best_state = clone_state_dict_cpu(model)
            best_info = {
                "epoch": epoch,
                "val_acc": val_metrics["accuracy"],
                "val_nll": val_metrics["nll"],
                "val_ece": val_metrics["ece"],
                "val_brier": val_metrics["brier"],
                "val_elbo": val_metrics["elbo"],
            }

        current_lr = optimizer.param_groups[0]["lr"]
        if scheduler is not None:
            scheduler.step()

        print(
            f"[{label}] Epoch {epoch}/{epochs} | "
            + (
                f"Global Epoch {global_epoch}/{scheduler_total_epochs or epochs} | "
                if scheduler_start_epoch > 0
                else ""
            )
            + f"LR {current_lr:.2e} | "
            f"Train Loss {total_loss/total:.4f} "
            f"CE {total_ce/total:.4f} KL {total_kl_term/total:.4f} "
            f"Acc {correct/total*100:.2f}% | "
            f"Val MC Acc {val_metrics['accuracy']*100:.2f}% "
            f"NLL {val_metrics['nll']:.4f} ECE {val_metrics['ece']:.4f} | "
            f"Best Val {best_info['val_acc']*100:.2f}% @ {best_info['epoch']}"
        )

    return history, best_state, best_info
