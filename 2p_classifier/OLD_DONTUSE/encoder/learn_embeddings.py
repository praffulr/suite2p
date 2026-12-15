"""Train a 1D ResNet with ArcFace loss for 2P neural spike time series embeddings.

This module implements:
1. ResNet1D: A 1D convolutional residual network for temporal spike/calcium traces.
2. ArcMarginProduct: Additive Angular Margin Loss (ArcFace) as formulated by Deng et al. (2019).
3. Data pipelines: Loads baseline sessions and maps ground-truth PV and SST labels.
4. Embedding Extraction: Computes hypersphere embeddings for all units and saves
   them for downstream clustering (find_clusters.py) and visualization (visualization.py).
"""

from __future__ import annotations

import argparse
import math
import os
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

DEFAULT_BASE_DIR = Path("/home/pravuri/Desktop/Data_2P_F_data")
DEFAULT_EMBEDDINGS_EXPORT = DEFAULT_BASE_DIR / "combined_baseline_spike_dataset_embeddings.pkl"
DEFAULT_CHECKPOINT_DIR = Path(__file__).resolve().parent.parent / "moment_encoder_results" / "checkpoints"


# ==============================================================================
# 1. ArcFace Loss (Additive Angular Margin)
# ==============================================================================

class ArcMarginProduct(nn.Module):
    """Additive Angular Margin Loss (ArcFace) head.

    Formula:
        cos(theta_y + m) for ground truth class
        cos(theta_j) for other classes
        logits = s * cos(...)

    Parameters
    ----------
    in_features : int
        Dimension of the input embedding vector.
    out_features : int
        Number of classes (e.g. 2 for PV vs SST, or N_units for unit identification).
    s : float
        Feature scale / hypersphere radius (typically 16.0 - 64.0, default 30.0).
    m : float
        Angular margin penalty in radians (typically 0.2 - 0.5, default 0.35).
    easy_margin : bool
        Whether to use relaxed margin handling near boundaries.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        s: float = 30.0,
        m: float = 0.35,
        easy_margin: bool = False,
    ):
        super().__init__()
        if m >= math.pi or m > 1.5:
            deg = math.degrees(m)
            raise ValueError(
                f"[ArcFaceError] Angular margin 'm' is defined in RADIANS and must be < pi/2 (~1.57 rad). "
                f"You passed m={m} ({deg:.1f}°), which exceeds physical bounds on a sphere! "
                f"Standard values are 0.20 to 0.50 radians (e.g., 0.35 rad ≈ 20°). "
                f"If you intended {m:g} degrees, use: --margin {math.radians(m):.4f}"
            )

        self.in_features = in_features
        self.out_features = out_features
        self.s = s
        self.m = m
        self.easy_margin = easy_margin

        # Learnable class prototype weights on hypersphere
        self.weight = nn.Parameter(torch.FloatTensor(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)

        # Trigonometric pre-computations for speed and numerical stability
        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m

    def forward(self, x: torch.Tensor, label: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Embeddings of shape (batch_size, in_features).
        label : Optional[torch.Tensor]
            Target labels of shape (batch_size,). If None (inference),
            returns normalized cosine similarities scaled by s.

        Returns
        -------
        logits : torch.Tensor
            Scaled angular logits of shape (batch_size, out_features).
        """
        # 1. Normalize embeddings and weights to unit hypersphere
        norm_x = F.normalize(x, p=2, dim=1)
        norm_w = F.normalize(self.weight, p=2, dim=0 if self.weight.shape[1] == 1 else 1)

        # 2. Cosine similarity: cos(theta) = x · w^T
        cosine = F.linear(norm_x, norm_w)  # (batch_size, out_features)

        if label is None:
            return cosine * self.s

        # 3. Compute cos(theta + m) = cos(theta)*cos(m) - sin(theta)*sin(m)
        sine = torch.sqrt(torch.clamp(1.0 - torch.pow(cosine, 2), min=1e-7, max=1.0))
        phi = cosine * self.cos_m - sine * self.sin_m

        if self.easy_margin:
            phi = torch.where(cosine > 0, phi, cosine)
        else:
            phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        # 4. Replace ground truth logit with phi
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, label.view(-1, 1).long(), 1.0)
        output = (one_hot * phi) + ((1.0 - one_hot) * cosine)
        output = output * self.s

        return output


# ==============================================================================
# 2. ResNet-1D Architecture
# ==============================================================================

class ResidualBlock1D(nn.Module):
    """Basic 1D Residual Block with dilated / standard convolutions."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        dilation: int = 1,
        downsample: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=5,
            stride=stride,
            padding=2 * dilation,
            dilation=dilation,
            bias=False,
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.GELU()

        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size=5,
            stride=1,
            padding=2 * dilation,
            dilation=dilation,
            bias=False,
        )
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out = self.relu(out + identity)
        return out


class ResNet1D(nn.Module):
    """1D ResNet temporal encoder for neural calcium/spike traces."""

    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 64,
        layers: Tuple[int, int, int, int] = (2, 2, 2, 2),
        embedding_dim: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.in_channels = base_channels

        # Stem: Conv1d -> BatchNorm -> GELU (stride 1, preserving narrow spike rise transients)
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, base_channels, kernel_size=7, stride=1, padding=3, bias=False),
            nn.BatchNorm1d(base_channels),
            nn.GELU(),
        )

        # Residual stages with multi-scale receptive field
        self.layer1 = self._make_layer(base_channels, layers[0], stride=1, dilation=1)
        self.layer2 = self._make_layer(base_channels * 2, layers[1], stride=2, dilation=1)
        self.layer3 = self._make_layer(base_channels * 4, layers[2], stride=2, dilation=2)
        self.layer4 = self._make_layer(base_channels * 8, layers[3], stride=2, dilation=2)

        # Global temporal pooling: Concat Pooling (AvgPool + MaxPool)
        # Avg captures baseline/tonic firing rate; Max captures peak burst kinetics
        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)
        self.global_max_pool = nn.AdaptiveMaxPool1d(1)

        # Feature projection head (input dimension is 2x due to concat pooling)
        feature_dim = (base_channels * 8) * 2
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feature_dim, embedding_dim, bias=False),
            nn.BatchNorm1d(embedding_dim),
        )

    def _make_layer(
        self,
        out_channels: int,
        blocks: int,
        stride: int = 1,
        dilation: int = 1,
    ) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.in_channels != out_channels:
            downsample = nn.Sequential(
                nn.Conv1d(self.in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )

        layers = [
            ResidualBlock1D(
                self.in_channels,
                out_channels,
                stride=stride,
                dilation=dilation,
                downsample=downsample,
            )
        ]
        self.in_channels = out_channels
        for _ in range(1, blocks):
            layers.append(
                ResidualBlock1D(out_channels, out_channels, stride=1, dilation=dilation)
            )

        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract L2-normalized embedding for input time series.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (batch_size, 1, seq_len).

        Returns
        -------
        embeddings : torch.Tensor
            L2-normalized feature embeddings of shape (batch_size, embedding_dim).
        """
        out = self.stem(x)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)

        # Concat Pooling: combine tonic rate and peak transient burst response
        avg_feat = self.global_avg_pool(out).squeeze(-1)
        max_feat = self.global_max_pool(out).squeeze(-1)
        pooled = torch.cat([avg_feat, max_feat], dim=1)

        out = self.head(pooled)
        return F.normalize(out, p=2, dim=1)


# ==============================================================================
# 3. Data Pipeline & Label Loading
# ==============================================================================

def load_mouse_labels(folder: Path) -> Dict[int, str]:
    """Retrieve ground-truth cell labels for a mouse folder.

    Returns dict mapping unit_id (0-indexed ROI) to 'PV', 'SST', or 'Other'.
    """
    labels: Dict[int, str] = {}
    pv_candidates = [
        folder / "backup" / "iscell_PV" / "iscell.npy",
        folder / "backup" / "iscell_pv" / "iscell.npy",
    ]
    sst_candidates = [
        folder / "backup" / "iscell_SST" / "iscell.npy",
        folder / "backup" / "iscell_sst" / "iscell.npy",
    ]

    pv_idx = set()
    for p in pv_candidates:
        if p.is_file():
            arr = np.load(p, allow_pickle=True)
            pv_idx = set(np.where((arr[:, 0] == 1) | (arr[:, 0] > 0.5))[0])
            break

    sst_idx = set()
    for p in sst_candidates:
        if p.is_file():
            arr = np.load(p, allow_pickle=True)
            sst_idx = set(np.where((arr[:, 0] == 1) | (arr[:, 0] > 0.5))[0])
            break

    total_units = 0
    for cand in [folder / "iscell.npy", folder / "spks.npy"]:
        if cand.is_file():
            arr = np.load(cand, mmap_mode="r" if cand.name == "spks.npy" else None)
            total_units = arr.shape[0]
            break

    for u in range(total_units):
        is_pv = u in pv_idx
        is_sst = u in sst_idx
        if is_pv and not is_sst:
            labels[u] = "PV"
        elif is_sst and not is_pv:
            labels[u] = "SST"
        else:
            labels[u] = "Other"

    return labels


class NeuralSpikeDataset(Dataset):
    """PyTorch Dataset for 2P baseline spike sessions.

    Uses random temporal window cropping during training (and deterministic center
    cropping during validation/eval) to preserve exact physical time scale and
    sampling rates without temporal distortion.

    Parameters
    ----------
    records : List[Dict[str, Any]]
        List of session records with keys:
        'mouse_id', 'unit_id', 'day_id', 'session_id', 'spks', 'label'
    target_length : int
        Target sequence window length in frames (default 512 frames).
    augment : bool
        Whether to apply data augmentations (random cropping, jitter, scaling, dropout).
    """

    def __init__(
        self,
        records: List[Dict[str, Any]],
        target_length: int = 512,
        augment: bool = False,
    ):
        self.records = records
        self.target_length = target_length
        self.augment = augment

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, Dict[str, Any]]:
        rec = self.records[idx]
        spk_vals = rec["spks"]  # 1D numpy array of length L
        seq_len = len(spk_vals)

        # 1. Random or Center Window Cropping (preserves physical time scale)
        if seq_len > self.target_length:
            if self.augment:
                # Random window crop during training
                start_idx = int(np.random.randint(0, seq_len - self.target_length + 1))
            else:
                # Deterministic center crop during validation / evaluation
                start_idx = (seq_len - self.target_length) // 2
            crop = spk_vals[start_idx : start_idx + self.target_length]
        elif seq_len == self.target_length:
            crop = spk_vals
        else:
            # Pad sequence if shorter than target_length
            pad_width = self.target_length - seq_len
            crop = np.pad(spk_vals, (0, pad_width), mode="constant", constant_values=0.0)

        # Format to tensor [1, target_length]
        t = torch.tensor(crop, dtype=torch.float32).unsqueeze(0)

        # 2. Online data augmentations (if augment is True)
        if self.augment:
            # Random amplitude scaling (0.8x to 1.2x)
            scale = torch.empty(1).uniform_(0.8, 1.2).item()
            t = t * scale

            # Random circular shift / jitter
            if torch.rand(1).item() < 0.5:
                shift = torch.randint(-16, 16, (1,)).item()
                t = torch.roll(t, shifts=shift, dims=-1)

            # Random temporal masking (drop out contiguous 5% window)
            if torch.rand(1).item() < 0.3:
                mask_len = int(self.target_length * 0.05)
                start_mask = torch.randint(0, self.target_length - mask_len, (1,)).item()
                t[:, start_mask : start_mask + mask_len] = 0.0

        label = rec["label"]
        meta = {
            "mouse_id": rec["mouse_id"],
            "unit_id": rec["unit_id"],
            "day_id": rec["day_id"],
            "session_id": rec["session_id"],
            "cell_type": rec["cell_type"],
        }

        return t, label, meta


def build_labeled_and_all_records(
    base_dir: Union[str, Path] = DEFAULT_BASE_DIR,
    max_baseline_run_id: int = 30,
    exclude_mice: Optional[Sequence[str]] = ("6878",),
    include_mice: Optional[Sequence[str]] = None,
    include_excluded_in_export: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, int]]:
    """Scan all mouse folders and build record lists for training and full export.

    Parameters
    ----------
    base_dir : Union[str, Path]
        Directory containing mouse subdirectories.
    max_baseline_run_id : int
        Maximum run_id to include as baseline.
    exclude_mice : Optional[Sequence[str]]
        Mouse IDs to strictly exclude from model training/validation (default: ('6878',)).
    include_mice : Optional[Sequence[str]]
        Specific mouse IDs to whitelist for training.
    include_excluded_in_export : bool
        Whether excluded mice should still have embeddings exported after training.

    Returns
    -------
    labeled_records : List[Dict[str, Any]]
        Records with valid PV (0) or SST (1) labels from active training mice.
    all_records : List[Dict[str, Any]]
        Records for all detected units across baseline sessions.
    label_map : Dict[str, int]
        Mapping from cell type string to integer class.
    """
    base_path = Path(base_dir).expanduser().resolve()
    mouse_folders = [
        f for f in sorted(base_path.iterdir())
        if f.is_dir()
        and not f.name.startswith(".")
        and f.name not in ("clustering_results", "moment_embeddingsa")
    ]

    exclude_set = set(str(m).strip() for m in (exclude_mice or []))
    include_set = set(str(m).strip() for m in include_mice) if include_mice else None

    labeled_records: List[Dict[str, Any]] = []
    all_records: List[Dict[str, Any]] = []
    label_map = {"PV": 0, "SST": 1}

    print(f"[DataScan] Ingesting baseline sessions from {len(mouse_folders)} mouse folders...")
    if exclude_set:
        print(f"[DataScan] Mice excluded from training: {sorted(list(exclude_set))}")

    for folder in mouse_folders:
        proc_path = folder / "processed.npy"
        spks_path = folder / "spks.npy"
        if not proc_path.exists() or not spks_path.exists():
            continue

        proc = np.load(proc_path)
        spks = np.load(spks_path, mmap_mode="r")
        num_units = spks.shape[0]

        unit_labels = load_mouse_labels(folder)
        n_pv = sum(1 for v in unit_labels.values() if v == "PV")
        n_sst = sum(1 for v in unit_labels.values() if v == "SST")

        # Baseline sessions (run_id 1 to 30)
        baseline_mask = (
            (proc["is_baseline"] == True)
            & (proc["run_id"] >= 1)
            & (proc["run_id"] <= max_baseline_run_id)
        )
        baseline_sessions = proc[baseline_mask]

        mouse_id = folder.name.split("_")[0]
        is_training_mouse = (mouse_id not in exclude_set) and (
            include_set is None or mouse_id in include_set
        )

        status_tag = "[TRAINING]" if is_training_mouse else "[EXCLUDED FROM TRAINING]"
        print(
            f"  -> {folder.name} {status_tag}: {num_units} units ({n_pv} PV, {n_sst} SST) | "
            f"{len(baseline_sessions)} baseline runs"
        )

        for sess in baseline_sessions:
            day_id = int(sess["day"])
            session_id = int(sess["run_id"])
            f_start = int(sess["frame_start"])
            f_end = int(sess["frame_end"])

            for u in range(num_units):
                spk_slice = np.array(spks[u, f_start:f_end], dtype=np.float32)
                ctype = unit_labels.get(u, "Other")

                rec = {
                    "mouse_id": mouse_id,
                    "unit_id": u,
                    "day_id": day_id,
                    "session_id": session_id,
                    "spks": spk_slice,
                    "cell_type": ctype,
                    "label": label_map.get(ctype, -1),
                }

                if is_training_mouse or include_excluded_in_export:
                    all_records.append(rec)
                if is_training_mouse and ctype in label_map:
                    labeled_records.append(rec)

    print(
        f"[DataScan] Total records: {len(all_records)} | "
        f"Labeled records (PV/SST) for training: {len(labeled_records)}"
    )
    return labeled_records, all_records, label_map


# ==============================================================================
# 4. Training and Evaluation Pipeline
# ==============================================================================

def train_one_epoch(
    model: nn.Module,
    arc_head: ArcMarginProduct,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    epoch: Optional[int] = None,
    epochs: Optional[int] = None,
) -> Tuple[float, float]:
    """Execute one training epoch with live loss tracking."""
    model.train()
    arc_head.train()

    total_loss = 0.0
    correct = 0
    total = 0

    pbar_desc = f"Epoch {epoch:02d}/{epochs:02d} [Train]" if epoch and epochs else "Training"
    pbar = tqdm(loader, desc=pbar_desc, leave=False)

    for x, target, _ in pbar:
        x, target = x.to(device), target.to(device)
        optimizer.zero_grad()

        embeddings = model(x)
        logits = arc_head(embeddings, target)
        loss = criterion(logits, target)

        loss.backward()
        optimizer.step()

        batch_sz = x.size(0)
        total_loss += loss.item() * batch_sz
        preds = logits.argmax(dim=1)
        correct += (preds == target).sum().item()
        total += batch_sz

        running_loss = total_loss / max(total, 1)
        running_acc = (correct / max(total, 1)) * 100.0
        pbar.set_postfix({"batch_loss": f"{loss.item():.4f}", "avg_loss": f"{running_loss:.4f}"})

    avg_loss = total_loss / max(total, 1)
    acc = (correct / max(total, 1)) * 100.0
    return avg_loss, acc


@torch.no_grad()
def evaluate(
    model: nn.Module,
    arc_head: ArcMarginProduct,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float, float]:
    """Evaluate validation loss, accuracy, and angular inter-class separation."""
    model.eval()
    arc_head.eval()

    total_loss = 0.0
    correct = 0
    total = 0
    all_embs = []
    all_targets = []

    for x, target, _ in loader:
        x, target = x.to(device), target.to(device)
        embeddings = model(x)
        logits = arc_head(embeddings, target)
        loss = criterion(logits, target)

        total_loss += loss.item() * x.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == target).sum().item()
        total += x.size(0)

        all_embs.append(embeddings.cpu())
        all_targets.append(target.cpu())

    avg_loss = total_loss / max(total, 1)
    acc = (correct / max(total, 1)) * 100.0

    # Calculate average inter-class cosine angle
    embs = torch.cat(all_embs, dim=0)
    targets = torch.cat(all_targets, dim=0)
    pv_mean = F.normalize(embs[targets == 0].mean(dim=0, keepdim=True), p=2, dim=1)
    sst_mean = F.normalize(embs[targets == 1].mean(dim=0, keepdim=True), p=2, dim=1)
    cos_sim = torch.mm(pv_mean, sst_mean.t()).item()
    angle_deg = math.degrees(math.acos(max(min(cos_sim, 1.0), -1.0)))

    return avg_loss, acc, angle_deg


def select_device(preferred: str = "auto") -> torch.device:
    """Select compute device with fallback if GPU compute capability is unsupported."""
    if preferred.lower() == "cpu":
        return torch.device("cpu")
    if preferred.lower() == "cuda" and torch.cuda.is_available():
        try:
            # Test small operation on CUDA to detect unsupported compute capability
            test = torch.zeros(1, 1, 1).cuda()
            _ = F.conv1d(test, test)
            return torch.device("cuda")
        except Exception as e:
            print(f"[DeviceWarning] CUDA available but unsupported by installed PyTorch ({e}). Falling back to CPU.")
            return torch.device("cpu")

    if torch.cuda.is_available():
        try:
            test = torch.zeros(1, 1, 1).cuda()
            _ = F.conv1d(test, test)
            return torch.device("cuda")
        except Exception:
            print("[DeviceWarning] GPU architecture not supported by current PyTorch build. Falling back to CPU.")
            return torch.device("cpu")
    return torch.device("cpu")



# ==============================================================================
# 4. Training Callbacks: Early Stopping & Overfitting Checker
# ==============================================================================

class EarlyStoppingAndOverfitChecker:
    """Early stopping on validation loss with dual overfitting safeguards.

    Safeguards:
    1. Early Stopping: Triggers when validation loss fails to achieve a new best
       value for `patience` consecutive epochs (default: 5).
    2. Overfitting Divergence Streak: Triggers when training loss consistently drops
       while validation loss consistently rises for `max_divergence_epochs` consecutive
       epochs (default: 3), signaling active memorization rather than generalization.
    3. Overfitting Degradation Ratio: Triggers if validation loss degrades by more than
       `max_degradation_ratio` (default: 25%) above the best observed validation loss
       while training loss continues to improve.

    Parameters
    ----------
    patience : int
        Epoch patience for validation loss improvement (default: 5). Set <= 0 to disable.
    min_delta : float
        Minimum improvement required to qualify as a new best loss (default: 1e-4).
    max_divergence_epochs : int
        Maximum consecutive epochs of train-val divergence (default: 3). Set <= 0 to disable.
    max_degradation_ratio : float
        Maximum relative degradation from best validation loss (default: 0.25).
    """

    def __init__(
        self,
        patience: int = 5,
        min_delta: float = 1e-4,
        max_divergence_epochs: int = 3,
        max_degradation_ratio: float = 0.25,
    ):
        self.patience = patience if patience > 0 else 999999
        self.min_delta = min_delta
        self.max_divergence_epochs = max_divergence_epochs if max_divergence_epochs > 0 else 999999
        self.max_degradation_ratio = max_degradation_ratio

        self.best_val_loss = float("inf")
        self.best_epoch = 0
        self.patience_counter = 0
        self.divergence_counter = 0

        self.prev_train_loss: Optional[float] = None
        self.prev_val_loss: Optional[float] = None

        self.stop_training = False
        self.stop_reason = ""

    def step(
        self,
        epoch: int,
        train_loss: float,
        val_loss: float,
    ) -> Tuple[bool, str]:
        """Evaluate performance for the current epoch and return status.

        Returns
        -------
        is_best : bool
            Whether current epoch set a new best validation loss.
        badge : str
            A concise diagnostic string for stdout logging.
        """
        is_best = False

        # 1. Validation improvement check (Early Stopping)
        if val_loss < (self.best_val_loss - self.min_delta):
            self.best_val_loss = val_loss
            self.best_epoch = epoch
            self.patience_counter = 0
            is_best = True
        else:
            self.patience_counter += 1

        # 2. Train-Validation Divergence Check (Overfitting Detection)
        if self.prev_train_loss is not None and self.prev_val_loss is not None:
            train_improved = train_loss < (self.prev_train_loss - self.min_delta)
            val_worsened = val_loss > (self.prev_val_loss + self.min_delta)

            if train_improved and val_worsened:
                self.divergence_counter += 1
            elif val_loss <= self.prev_val_loss:
                # Validation loss stabilized or improved; reset divergence streak
                self.divergence_counter = 0

        self.prev_train_loss = train_loss
        self.prev_val_loss = val_loss

        # 3. Check trigger conditions
        # Trigger A: Early stopping (patience expired)
        if self.patience_counter >= self.patience:
            self.stop_training = True
            self.stop_reason = (
                f"[Early Stopping Triggered] Validation loss did not improve for "
                f"{self.patience} consecutive epochs. Best Val Loss: {self.best_val_loss:.4f} at Epoch {self.best_epoch}."
            )

        # Trigger B: Overfitting divergence streak
        elif self.divergence_counter >= self.max_divergence_epochs:
            self.stop_training = True
            self.stop_reason = (
                f"[Overfitting Checker Triggered] Persistent generalization divergence: "
                f"Train loss dropped while Val loss rose for {self.max_divergence_epochs} consecutive epochs "
                f"(Train: {train_loss:.4f}, Val: {val_loss:.4f}, Gap: {val_loss - train_loss:+.4f}). "
                f"Best Val Loss: {self.best_val_loss:.4f} at Epoch {self.best_epoch}."
            )

        # Trigger C: Severe validation degradation relative to best (>25% degradation while train loss drops)
        elif (
            self.best_val_loss < float("inf")
            and val_loss > self.best_val_loss * (1.0 + self.max_degradation_ratio)
            and self.patience_counter >= 2
        ):
            pct_worse = ((val_loss / self.best_val_loss) - 1.0) * 100.0
            self.stop_training = True
            self.stop_reason = (
                f"[Overfitting Checker Triggered] Severe generalization degradation: "
                f"Val loss ({val_loss:.4f}) is +{pct_worse:.1f}% worse than best "
                f"({self.best_val_loss:.4f} at Epoch {self.best_epoch}) while training loss is decreasing."
            )

        # Status badge formatting
        if is_best:
            badge = " [BEST]"
        else:
            p_badge = f"ES: {self.patience_counter}/{self.patience}" if self.patience < 99999 else "ES: off"
            d_badge = f"Div: {self.divergence_counter}/{self.max_divergence_epochs}" if self.max_divergence_epochs < 99999 else "Div: off"
            badge = f" [{p_badge} | {d_badge}]"

        return is_best, badge


def train_arcface_encoder(
    base_dir: Union[str, Path] = DEFAULT_BASE_DIR,
    epochs: int = 30,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    margin: float = 0.35,
    scale: float = 30.0,
    embedding_dim: int = 128,
    seq_len: int = 512,
    holdout_mouse: Optional[str] = "5954",
    exclude_mice: Optional[Sequence[str]] = ("6878",),
    include_mice: Optional[Sequence[str]] = None,
    device_name: str = "auto",
    patience: int = 5,
    max_divergence_epochs: int = 3,
    export_embeddings: bool = True,
    output_embeddings_path: Union[str, Path] = DEFAULT_EMBEDDINGS_EXPORT,
) -> Tuple[ResNet1D, ArcMarginProduct]:
    """Train ResNet-1D with ArcFace loss and export resulting embeddings."""
    device = select_device(device_name)
    print(f"\n[Training] Using device: {device}")

    # 1. Ingest records with mouse filtering
    labeled_records, all_records, label_map = build_labeled_and_all_records(
        base_dir=base_dir,
        exclude_mice=exclude_mice,
        include_mice=include_mice,
        include_excluded_in_export=True,
    )
    if not labeled_records:
        raise RuntimeError("No labeled PV/SST records found in training mice!")

    # 2. Split train / val
    # If holdout_mouse is provided, use leave-one-mouse-out validation
    if holdout_mouse and any(r["mouse_id"] == holdout_mouse for r in labeled_records):
        print(f"[Split] Using Leave-One-Mouse-Out validation on mouse: {holdout_mouse}")
        train_records = [r for r in labeled_records if r["mouse_id"] != holdout_mouse]
        val_records = [r for r in labeled_records if r["mouse_id"] == holdout_mouse]
    else:
        print("[Split] Random 80/20 unit-stratified split...")
        unique_units = list(set((r["mouse_id"], r["unit_id"], r["cell_type"]) for r in labeled_records))
        np.random.seed(42)
        np.random.shuffle(unique_units)
        n_val = max(1, int(len(unique_units) * 0.2))
        val_unit_set = set((u[0], u[1]) for u in unique_units[:n_val])

        train_records = [r for r in labeled_records if (r["mouse_id"], r["unit_id"]) not in val_unit_set]
        val_records = [r for r in labeled_records if (r["mouse_id"], r["unit_id"]) in val_unit_set]

    print(f"[Split] Train samples: {len(train_records)} | Val samples: {len(val_records)}")

    train_ds = NeuralSpikeDataset(train_records, target_length=seq_len, augment=True)
    val_ds = NeuralSpikeDataset(val_records, target_length=seq_len, augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    # 3. Model setup
    model = ResNet1D(
        in_channels=1,
        base_channels=64,
        layers=(2, 2, 2, 2),
        embedding_dim=embedding_dim,
        dropout=0.1,
    ).to(device)

    arc_head = ArcMarginProduct(
        in_features=embedding_dim,
        out_features=2,  # PV (0) vs SST (1)
        s=scale,
        m=margin,
        easy_margin=False,
    ).to(device)

    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(arc_head.parameters()),
        lr=lr,
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    criterion = nn.CrossEntropyLoss()

    best_weights_path = DEFAULT_CHECKPOINT_DIR / "resnet1d_arcface_best.pt"
    DEFAULT_CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    checker = EarlyStoppingAndOverfitChecker(
        patience=patience,
        max_divergence_epochs=max_divergence_epochs,
    )

    print("\n" + "=" * 75)
    print(f"  TRAINING RESNET-1D WITH ARCFACE LOSS (Margin: {margin} rad, Scale: {scale})")
    print(f"  Early Stopping Patience: {patience} epochs | Overfit Divergence Limit: {max_divergence_epochs} epochs")
    print("=" * 75)

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model,
            arc_head,
            train_loader,
            optimizer,
            criterion,
            device,
            epoch=epoch,
            epochs=epochs,
        )
        val_loss, val_acc, val_angle = evaluate(
            model, arc_head, val_loader, criterion, device
        )
        scheduler.step()

        is_best, badge = checker.step(epoch, train_loss, val_loss)
        if is_best:
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "arc_head_state_dict": arc_head.state_dict(),
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "val_angle_deg": val_angle,
                },
                best_weights_path,
            )

        gap = val_loss - train_loss
        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {train_loss:.4f} (Acc: {train_acc:.1f}%) | "
            f"Val Loss: {val_loss:.4f} (Acc: {val_acc:.1f}%) | "
            f"Gap: {gap:+.4f} | "
            f"PV-SST Angle: {val_angle:.1f}°{badge}",
            flush=True,
        )

        if checker.stop_training:
            print("\n" + "!" * 75)
            print(f"  {checker.stop_reason}")
            print(f"  Halting training early to preserve optimal generalization.")
            print("!" * 75 + "\n")
            break

    print("=" * 75)
    if best_weights_path.is_file():
        checkpoint = torch.load(best_weights_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        arc_head.load_state_dict(checkpoint["arc_head_state_dict"])
        print(f"Restored best model checkpoint from Epoch {checkpoint['epoch']} "
              f"(Val Loss: {checkpoint['val_loss']:.4f}, Val Acc: {checkpoint['val_acc']:.1f}%, Angle: {checkpoint['val_angle_deg']:.1f}°)")
        print(f"Best checkpoint path: {best_weights_path}")

    # 4. Extract and export embeddings for all units across mice
    if export_embeddings:
        print("\n[Export] Generating ArcFace embeddings for downstream clustering/visualization...")
        checkpoint = torch.load(best_weights_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        export_ds = NeuralSpikeDataset(all_records, target_length=seq_len, augment=False)
        export_loader = DataLoader(export_ds, batch_size=batch_size, shuffle=False)

        all_embeddings = []
        with torch.no_grad():
            for x, _, metas in tqdm(export_loader, desc="Extracting Embeddings"):
                x = x.to(device)
                embs = model(x).cpu().numpy()
                batch_len = len(embs)
                for k in range(batch_len):
                    all_embeddings.append({
                        "mouse_id": metas["mouse_id"][k],
                        "unit_id": int(metas["unit_id"][k]),
                        "day_id": int(metas["day_id"][k]),
                        "session_id": int(metas["session_id"][k]),
                        "embedding": embs[k],
                    })

        out_path = Path(output_embeddings_path).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "wb") as f:
            pickle.dump(all_embeddings, f, protocol=pickle.HIGHEST_PROTOCOL)

        print(f"[Export] Successfully saved {len(all_embeddings)} embeddings to:\n  -> {out_path}")

    return model, arc_head


# ==============================================================================
# 5. CLI Entrypoint
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Train ResNet-1D with ArcFace loss on 2P spike data."
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=str(DEFAULT_BASE_DIR),
        help="Path to folder containing mouse subdirectories.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=25,
        help="Number of training epochs (default: 25).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Mini-batch size (default: 128).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Initial learning rate (default: 0.001).",
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=0.35,
        help="ArcFace angular margin m in radians (default: 0.35).",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=30.0,
        help="ArcFace feature scale s / sphere radius (default: 30.0).",
    )
    parser.add_argument(
        "--dim",
        type=int,
        default=128,
        help="Embedding vector dimension (default: 128).",
    )
    parser.add_argument(
        "--holdout-mouse",
        type=str,
        default="5954",
        help="Mouse ID to hold out for validation (default: 5954). Set 'none' for random split.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Compute device ('auto', 'cuda', or 'cpu').",
    )
    parser.add_argument(
        "--skip-export",
        action="store_true",
        help="Skip extracting full embeddings after training.",
    )
    parser.add_argument(
        "--exclude-mice",
        type=str,
        default="6878",
        help="Comma-separated list of mouse IDs to exclude from training (default: '6878'). Set 'none' for none.",
    )
    parser.add_argument(
        "--include-mice",
        type=str,
        default=None,
        help="Optional comma-separated list of mouse IDs to strictly include for training (e.g. '5882,5950,5952,5954').",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=5,
        help="Early stopping patience: number of epochs without val loss improvement before stopping (default: 5). Set 0 to disable.",
    )
    parser.add_argument(
        "--max-divergence",
        type=int,
        default=3,
        help="Overfitting checker: stop if train loss drops while val loss rises for N consecutive epochs (default: 3). Set 0 to disable.",
    )
    parser.add_argument(
        "--export-path",
        type=str,
        default=str(DEFAULT_EMBEDDINGS_EXPORT),
        help="Path to output embeddings pickle file.",
    )

    args = parser.parse_args()
    holdout = None if args.holdout_mouse.lower() == "none" else args.holdout_mouse

    exclude_list = None if args.exclude_mice.lower() == "none" else [m.strip() for m in args.exclude_mice.split(",") if m.strip()]
    include_list = [m.strip() for m in args.include_mice.split(",") if m.strip()] if args.include_mice else None

    train_arcface_encoder(
        base_dir=args.data_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        margin=args.margin,
        scale=args.scale,
        embedding_dim=args.dim,
        holdout_mouse=holdout,
        exclude_mice=exclude_list,
        include_mice=include_list,
        device_name=args.device,
        patience=args.patience,
        max_divergence_epochs=args.max_divergence,
        export_embeddings=not args.skip_export,
        output_embeddings_path=args.export_path,
    )


if __name__ == "__main__":
    main()
