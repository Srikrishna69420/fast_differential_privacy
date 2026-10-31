"""
ViT Fine-tuning with Alpha-Gated Progressive Layer Pruning on CIFAR-100
=======================================================================

Two-phase training — transition happens automatically inside one loop:

  Phase 1 — DISCOVERY
  ┌─────────────────────────────────────────────────────────────────┐
  │ • Backbone weights FROZEN, only alpha_raw + head are trained    │
  │ • High alpha_reg (L1) pushes redundant layers toward zero       │
  │ • Pruner drops layers whose alpha < threshold one by one        │
  │ • Phase ends when alphas are STABLE (low variance over a        │
  │   window of recent epochs) — no hard epoch number needed        │
  └─────────────────────────────────────────────────────────────────┘
            ↓  automatic transition
  Phase 2 — FINE-TUNING
  ┌─────────────────────────────────────────────────────────────────┐
  │ • Dropped layers stay dropped (identity pass-through)           │
  │ • Remaining backbone weights UNFROZEN                           │
  │ • alpha_reg reduced → alphas settle near 1, stop interfering    │
  │ • Pruner continues with a stricter threshold so only truly      │
  │   dead layers (alpha < 0.05) are still eligible                 │
  │ • Cosine LR schedule restarts over remaining epochs             │
  └─────────────────────────────────────────────────────────────────┘

Alpha stability criterion
─────────────────────────
After every epoch we snapshot the current alpha vector.
We keep the last `stability_window` snapshots in a deque.
Once the deque is full, we compute per-alpha std across the window.
When max(std) < stability_eps AND at least min_discovery_epochs have
elapsed, alphas are declared stable and Phase 2 is triggered.
"""

import math
import collections
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import vit_b_16
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import logging
import logging.handlers
import os
from typing import Optional
import timm

# ─────────────────────────────────────────────
#  Logging
# ─────────────────────────────────────────────

LOG_FMT  = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FMT = "%Y-%m-%d %H:%M:%S"


def setup_logging(log_file: str = "logs/training2.log", level: int = logging.INFO) -> None:
    os.makedirs(os.path.dirname(log_file) if os.path.dirname(log_file) else ".", exist_ok=True)
    root = logging.getLogger()
    root.setLevel(level)

    console = logging.StreamHandler()
    console.setLevel(level)
    console.setFormatter(_ColouredFormatter(LOG_FMT, datefmt=DATE_FMT))
    root.addHandler(console)

    fh = logging.handlers.RotatingFileHandler(
        log_file, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8"
    )
    fh.setLevel(level)
    fh.setFormatter(logging.Formatter(LOG_FMT, datefmt=DATE_FMT))
    root.addHandler(fh)

    logging.getLogger(__name__).info(f"Logging initialised → console + '{log_file}'")


class _ColouredFormatter(logging.Formatter):
    _C = {logging.DEBUG: "\033[36m", logging.INFO: "\033[32m",
          logging.WARNING: "\033[33m", logging.ERROR: "\033[31m",
          logging.CRITICAL: "\033[35m"}
    _R = "\033[0m"

    def format(self, record):
        record.levelname = f"{self._C.get(record.levelno, '')}{record.levelname}{self._R}"
        return super().format(record)


log = logging.getLogger(__name__)

import copy

class DINOHead(nn.Module):
    def __init__(self, in_dim, out_dim=65536):
        super().__init__()
        self.dino_head = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.GELU(),
            nn.Linear(in_dim, out_dim)
        )

    def forward(self, x):
        return self.dino_head(x)


def build_dino_teacher(student):
    teacher = copy.deepcopy(student)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    return teacher


@torch.no_grad()
def update_teacher(student, teacher, momentum=0.996):
    for ps, pt in zip(student.parameters(), teacher.parameters()):
        pt.data = momentum * pt.data + (1 - momentum) * ps.data


def dino_loss(student_out, teacher_out, T_s=0.1, T_t=0.04):
    student_out = F.log_softmax(student_out / T_s, dim=-1)
    teacher_out = F.softmax(teacher_out / T_t, dim=-1).detach()
    return torch.sum(-teacher_out * student_out, dim=-1).mean()


# ─────────────────────────────────────────────
#  1.  Alpha-Gated Transformer Block
# ─────────────────────────────────────────────

class AlphaGatedBlock(nn.Module):
    """
    Residual block wrapper:  out = x + alpha * block(x)

    alpha = sigmoid(alpha_raw) ∈ (0, 1).
    When dropped, becomes a pure identity; block weights are frozen.
    """

    def __init__(self, block: nn.Module, layer_idx: int, init_alpha: float = 0.9):
        super().__init__()
        self.block     = block
        self.layer_idx = layer_idx
        self.active    = True
        # init_logit     = math.log(init_alpha / (1.0 - init_alpha))  # inverse sigmoid
        self.alpha_raw = nn.Parameter(torch.tensor(0.0))

    @property
    def alpha(self) -> torch.Tensor:
        return torch.sigmoid(self.alpha_raw)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.active:
            return x
        return x + self.alpha * self.block(x)

    def drop(self):
        self.active = False
        for p in self.block.parameters():
            p.requires_grad = False
        self.alpha_raw.requires_grad = False
        log.info(f"  ✂  Layer {self.layer_idx} dropped  (alpha={self.alpha.item():.4f})")

    def extra_repr(self):
        return (f"idx={self.layer_idx}, alpha={self.alpha.item():.4f}, "
                f"active={self.active}")


# ─────────────────────────────────────────────
#  2.  Model helpers
# ─────────────────────────────────────────────

def wrap_vit_with_alpha_gates(model: nn.Module, init_alpha: float = 0.9) -> nn.Module:
    layers = list(model.encoder.layers.children())
    model.encoder.layers = nn.Sequential(*[
        AlphaGatedBlock(blk, idx, init_alpha) for idx, blk in enumerate(layers)
    ])
    log.info(f"Wrapped {len(layers)} encoder blocks with AlphaGatedBlock.")
    return model


def replace_head_for_cifar100(model: nn.Module, num_classes: int = 100) -> nn.Module:
    in_features = model.heads.head.in_features
    model.heads.head = nn.Linear(in_features, num_classes)
    log.info(f"Head replaced: {in_features} → {num_classes} classes")
    return model


def freeze_backbone(model: nn.Module) -> None:
    """Phase 1: only alpha_raw params and the classification head are trainable."""
    for name, p in model.named_parameters():
        p.requires_grad = "alpha_raw" in name or "heads" in name or "dino_head" in name
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info(f"[Phase 1] Backbone frozen — trainable params: {n:,}")


def unfreeze_backbone(model: nn.Module) -> None:
    """Phase 2: unfreeze everything except already-dropped blocks."""
    for p in model.parameters():
        p.requires_grad = True
    # Re-freeze dropped blocks
    for m in model.encoder.layers:
        if isinstance(m, AlphaGatedBlock) and not m.active:
            for p in m.parameters():
                p.requires_grad = False
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info(f"[Phase 2] Backbone unfrozen — trainable params: {n:,}")


# ─────────────────────────────────────────────
#  3.  Phase Controller — the core of the idea
# ─────────────────────────────────────────────

class PhaseController:
    """
    Monitors alpha stability and fires the automatic Phase 1 → Phase 2
    transition exactly once when the discovery criterion is satisfied.

    Stability criterion
    -------------------
    Every epoch we record a snapshot of all active alpha values.
    We keep the last `stability_window` snapshots.
    Once the window is full, we compute, for each alpha position, its
    std across the window.  When max(std) < stability_eps AND at least
    min_discovery_epochs have elapsed, we declare the alphas stable and
    trigger Phase 2.

    Parameters
    ----------
    model                 : wrapped ViT
    min_discovery_epochs  : Phase 1 lasts at least this many epochs
    stability_window      : number of epoch snapshots to compare
    stability_eps         : max per-alpha std to declare stability
    phase2_alpha_reg      : L1 weight used in Phase 2 (much smaller)
    phase2_threshold      : drop threshold used in Phase 2 (stricter)
    """

    PHASE1 = "discovery"
    PHASE2 = "finetuning"

    def __init__(
        self,
        model: nn.Module,
        min_discovery_epochs: int = 5,
        stability_window: int     = 3,
        stability_eps: float      = 0.01,
        phase2_alpha_reg: float   = 1e-5,
        phase2_threshold: float   = 0.05,
    ):
        self.model                = model
        self.min_discovery_epochs = min_discovery_epochs
        self.stability_window     = stability_window
        self.stability_eps        = stability_eps
        self.phase2_alpha_reg     = phase2_alpha_reg
        self.phase2_threshold     = phase2_threshold

        self.phase             = self.PHASE1
        self.transition_epoch: Optional[int] = None
        self._alpha_history    = collections.deque(maxlen=stability_window)

    # ── public ───────────────────────────────────────────────────────

    def record_epoch(self, epoch: int) -> bool:
        """
        Call once per epoch (after the epoch finishes).
        Returns True if the transition to Phase 2 just happened.
        """
        if self.phase == self.PHASE2:
            return False

        self._alpha_history.append(self._snapshot())

        if epoch < self.min_discovery_epochs:
            log.info(
                f"[PhaseController] Phase 1 | epoch {epoch} | "
                f"waiting for min_discovery_epochs "
                f"({epoch}/{self.min_discovery_epochs})"
            )
            return False

        if len(self._alpha_history) < self.stability_window:
            log.info(
                f"[PhaseController] Phase 1 | epoch {epoch} | "
                f"filling stability window "
                f"({len(self._alpha_history)}/{self.stability_window})"
            )
            return False

        # Align on the shortest snapshot (a layer may have been dropped mid-window)
        min_len = min(len(s) for s in self._alpha_history)
        stacked = torch.stack([s[:min_len] for s in self._alpha_history])  # (W, L)
        max_std = stacked.std(dim=0).max().item()

        log.info(
            f"[PhaseController] Phase 1 | epoch {epoch} | "
            f"alpha stability max_std={max_std:.5f} "
            f"(eps={self.stability_eps})"
        )

        if max_std < self.stability_eps:
            self._trigger_phase2(epoch)
            return True

        return False

    @property
    def is_discovery(self) -> bool:
        return self.phase == self.PHASE1

    @property
    def is_finetuning(self) -> bool:
        return self.phase == self.PHASE2

    # ── private ──────────────────────────────────────────────────────

    def _snapshot(self) -> torch.Tensor:
        return torch.stack([
            m.alpha.detach().cpu()
            for m in self.model.encoder.layers
            if isinstance(m, AlphaGatedBlock) and m.active
        ])

    def _trigger_phase2(self, epoch: int):
        self.phase            = self.PHASE2
        self.transition_epoch = epoch
        active = sum(
            1 for m in self.model.encoder.layers
            if isinstance(m, AlphaGatedBlock) and m.active
        )
        log.info(
            f"\n{'='*62}\n"
            f"  ★  AUTO-TRANSITION → Phase 2 (Fine-tuning)  @ epoch {epoch}\n"
            f"     Active layers kept  : {active}\n"
            f"     alpha_reg           : → {self.phase2_alpha_reg}\n"
            f"     drop threshold      : → {self.phase2_threshold}\n"
            f"{'='*62}\n"
        )


# ─────────────────────────────────────────────
#  4.  Progressive Layer Pruner
# ─────────────────────────────────────────────

class ProgressiveLayerPruner:
    """
    Drops at most one layer per check — the weakest active block whose
    alpha is below the effective threshold.

    In Phase 1: uses the main threshold (e.g. 0.10).
    In Phase 2: uses the stricter phase2_threshold (e.g. 0.05), so only
                truly dead residuals are still cleaned up.
    """

    def __init__(
        self,
        model: nn.Module,
        threshold: float                      = 0.10,
        check_every: int                      = 100,
        min_layers: int                       = 4,
        phase_controller: Optional["PhaseController"] = None,
    ):
        self.model        = model
        self.threshold    = threshold
        self.check_every  = check_every
        self.min_layers   = min_layers
        self.pc           = phase_controller
        self.drop_history: list[tuple[int, int, float, str]] = []

    def _effective_threshold(self) -> float:
        if self.pc is not None and self.pc.is_finetuning:
            return self.pc.phase2_threshold
        return self.threshold

    def step(self, global_step: int):
        if global_step % self.check_every != 0:
            return

        active_blocks = [
            m for m in self.model.encoder.layers
            if isinstance(m, AlphaGatedBlock) and m.active
        ]
        if len(active_blocks) <= self.min_layers:
            return

        threshold = self._effective_threshold()
        weakest   = min(active_blocks, key=lambda m: m.alpha.item())

        if weakest.alpha.item() < threshold:
            phase = self.pc.phase if self.pc else "?"
            self.drop_history.append(
                (global_step, weakest.layer_idx, weakest.alpha.item(), phase)
            )
            weakest.drop()

    def alpha_table(self) -> str:
        rows = []
        for m in self.model.encoder.layers:
            if isinstance(m, AlphaGatedBlock):
                a       = m.alpha.item()
                bar_len = int(a * 20)
                bar     = "█" * bar_len + "░" * (20 - bar_len)
                status  = "active " if m.active else "DROPPED"
                rows.append(
                    f"  Layer {m.layer_idx:>2d} │ {bar} │ α={a:.4f} │ {status}"
                )
        return "\n".join(rows)

    def summary(self):
        active = sum(
            1 for m in self.model.encoder.layers
            if isinstance(m, AlphaGatedBlock) and m.active
        )
        log.info(f"Active layers remaining : {active}")
        log.info(f"Drop history            : {self.drop_history}")


# ─────────────────────────────────────────────
#  5.  Data loaders
# ─────────────────────────────────────────────

def get_cifar100_loaders(
    data_dir: str   = "./data",
    batch_size: int = 128,
    num_workers: int = 4,
    image_size: int  = 224,
) -> tuple[DataLoader, DataLoader]:
    mean = (0.5071, 0.4867, 0.4408)
    std  = (0.2675, 0.2565, 0.2761)

    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.Resize(image_size),
        transforms.RandAugment(num_ops=2, magnitude=9),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.33), ratio=(0.3, 3.3), value=0)
    ])
    val_tf = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_ds = datasets.CIFAR100(data_dir, train=True,  transform=train_tf, download=True)
    val_ds   = datasets.CIFAR100(data_dir, train=False, transform=val_tf,   download=True)

    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                   num_workers=num_workers, pin_memory=True, drop_last=True),
        DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False,
                   num_workers=num_workers, pin_memory=True),
    )


# ─────────────────────────────────────────────
#  6.  Logit Distillation
# ─────────────────────────────────────────────

def load_teacher(checkpoint_path: str, device: torch.device) -> nn.Module:
    """
    Load a pretrained teacher model from a checkpoint.

    The checkpoint must contain a 'model_state' key.  The teacher is
    expected to be a plain (unwrapped) ViT-B/16 fine-tuned on CIFAR-100,
    but any nn.Module that outputs (B, 100) logits will work — just swap
    the architecture lines below to match yours.

    The teacher is immediately frozen and put into eval mode; it never
    receives gradients.
    """
    log.info(f"Loading teacher from: {checkpoint_path}")
    ckpt    = torch.load(checkpoint_path, map_location=device)
    teacher = timm.create_model("vit_base_patch16_224", pretrained=True, num_classes=100)
    state_dict = ckpt.get('state_dict', ckpt)
    teacher.load_state_dict(state_dict)
    teacher.to(device).eval()
    for p in teacher.parameters():
        p.requires_grad = False
    n_params = sum(p.numel() for p in teacher.parameters()) / 1e6
    log.info(f"Teacher loaded and frozen ({n_params:.1f}M params).")
    return teacher


class DistillationLoss(nn.Module):
    """
    Combined hard-label cross-entropy + soft-label KL distillation loss.

        L = (1 - lambda_kd) * CE(logits, hard_labels)
          +       lambda_kd  * T² * KL(student_soft || teacher_soft)

    where soft = softmax(logits / T).

    The T² factor re-scales the KL term to have the same gradient
    magnitude as the CE term regardless of temperature (Hinton et al.).

    Parameters
    ----------
    temperature : float  — softens both distributions; 3–5 works well
    lambda_kd   : float  — weight on the KL term (0 = pure CE, 1 = pure KD)
    label_smoothing : float — applied to the hard CE term
    """

    def __init__(
        self,
        temperature: float     = 4.0,
        lambda_kd: float       = 0.5,
        label_smoothing: float = 0.1,
    ):
        super().__init__()
        self.T               = temperature
        self.lambda_kd       = lambda_kd
        self.label_smoothing = label_smoothing

    def forward(
        self,
        student_logits: torch.Tensor,   # (B, C)
        teacher_logits: torch.Tensor,   # (B, C)  — no_grad guaranteed by caller
        labels: torch.Tensor,           # (B,)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns (total_loss, ce_loss, kd_loss) for logging.
        """
        # Hard-label cross-entropy
        ce = F.cross_entropy(
            student_logits, labels, label_smoothing=self.label_smoothing
        )

        # Soft KL divergence
        student_soft = F.log_softmax(student_logits / self.T, dim=-1)
        teacher_soft = F.softmax(teacher_logits   / self.T, dim=-1)
        kd = F.kl_div(student_soft, teacher_soft, reduction="batchmean") * (self.T ** 2)

        total = (1.0 - self.lambda_kd) * ce + self.lambda_kd * kd
        return total, ce, kd


# ─────────────────────────────────────────────
#  8.  Optimiser helpers
# ─────────────────────────────────────────────

def build_optimizer(
    model: nn.Module,
    lr: float           = 1e-4,
    alpha_lr: float     = 1e-3,
    weight_decay: float = 1e-2,
) -> AdamW:
    """
    Three param groups:
      • backbone weights  → lr, weight_decay
      • head weights      → lr, weight_decay
      • alpha_raw         → alpha_lr, no decay
    Frozen params are excluded automatically (requires_grad=False).
    """
    alpha_params, head_params, backbone_params = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "alpha_raw" in name:
            alpha_params.append(p)
        elif "heads" in name:
            head_params.append(p)
        else:
            backbone_params.append(p)

    log.info(
        f"Optimizer | backbone={len(backbone_params)}, "
        f"head={len(head_params)}, alpha={len(alpha_params)} params"
    )
    return AdamW([
        {"params": backbone_params, "lr": lr,       "weight_decay": weight_decay},
        {"params": head_params,     "lr": lr,       "weight_decay": weight_decay},
        {"params": alpha_params,    "lr": alpha_lr, "weight_decay": 0.0},
    ])


def rebuild_optimizer_for_phase2(
    model: nn.Module,
    old_optimizer: AdamW,
    lr: float           = 1e-4,
    alpha_lr: float     = 1e-3,
    weight_decay: float = 1e-2,
) -> AdamW:
    """
    After unfreeze_backbone() the old optimizer has no momentum/variance
    state for the newly-unfrozen params.  We rebuild it and copy existing
    Adam state for params that were already being optimised (head + alphas)
    so their adaptive moments are preserved.
    """
    # Map param data_ptr → Adam state from old optimizer
    old_state = {}
    for group in old_optimizer.param_groups:
        for p in group["params"]:
            if p in old_optimizer.state:
                old_state[p.data_ptr()] = old_optimizer.state[p]

    new_opt = build_optimizer(model, lr=lr, alpha_lr=alpha_lr, weight_decay=weight_decay)

    # Restore Adam state where available
    for group in new_opt.param_groups:
        for p in group["params"]:
            ptr = p.data_ptr()
            if ptr in old_state:
                new_opt.state[p] = old_state[ptr]

    log.info("[Phase 2] Optimizer rebuilt — Adam state preserved for previously-tracked params.")
    return new_opt


def forward_features(model, x):
    # patch + position embedding
    x = model._process_input(x)   # (B, num_patches, dim)

    n = x.shape[0]

    # add CLS token
    cls_token = model.class_token.expand(n, -1, -1)
    x = torch.cat((cls_token, x), dim=1)

    # add positional embedding
    x = x + model.encoder.pos_embedding

    # encoder (this includes your gated blocks!)
    x = model.encoder(x)

    return x

# ─────────────────────────────────────────────
#  9.  Training loop (single epoch)
# ─────────────────────────────────────────────

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: AdamW,
    pruner: ProgressiveLayerPruner,
    device: torch.device,
    epoch: int,
    global_step: int,
    alpha_reg: float,
    phase_label: str                        = "discovery",
    teacher: Optional[nn.Module]            = None,
    distill_loss_fn: Optional[DistillationLoss] = None,
    dino_teacher: Optional[nn.Module] = None,
    dino_weight: float = 0.0,
    dino_momentum: float = 0.996,
    use_dino: bool = False,
) -> tuple[float, float, int]:
    """
    Returns (avg_loss, accuracy, updated_global_step).

    If `teacher` and `distill_loss_fn` are provided, the loss is:
        L = (1 - lambda_kd) * CE(logits, labels, smoothing)
          +       lambda_kd  * T² * KL(student_soft || teacher_soft)
          + alpha_reg * Σ active_alphas
    Otherwise falls back to plain cross-entropy + alpha L1.
    """
    model.train()
    total_loss = correct = total = 0

    for step, (imgs, labels) in enumerate(loader):
        imgs, labels = imgs.to(device), labels.to(device)

        student_logits = model(imgs)

        if use_dino and dino_teacher is not None:
            # two views (simple augmentation)
            imgs1 = imgs
            imgs2 = torch.flip(imgs, dims=[-1])

            # student features
            feat1 = forward_features(model, imgs1)
            feat2 = forward_features(model, imgs2)

            s1 = model.dino_head(feat1[:, 0])
            s2 = model.dino_head(feat2[:, 0])

            with torch.no_grad():
                tfeat1 = forward_features(dino_teacher, imgs1)
                tfeat2 = forward_features(dino_teacher, imgs2)

                t1 = dino_teacher.dino_head(tfeat1[:, 0])
                t2 = dino_teacher.dino_head(tfeat2[:, 0])

            dino = (dino_loss(s1, t2) + dino_loss(s2, t1)) / 2
        else:
            dino = torch.tensor(0.0, device=imgs.device)

        # ── Loss ───────────────────────────────────────────────────
        if teacher is not None and distill_loss_fn is not None:
            with torch.no_grad():
                teacher_logits = teacher(imgs)
            ce_kd_loss, ce_loss, kd_loss = distill_loss_fn(
                student_logits, teacher_logits, labels
            )
        else:
            ce_loss    = F.cross_entropy(student_logits, labels)
            ce_kd_loss = ce_loss
            kd_loss    = torch.tensor(0.0)

        # Alpha L1 regularisation
        active_alphas = torch.stack([
            m.alpha for m in model.encoder.layers
            if isinstance(m, AlphaGatedBlock) and m.active
        ])

        eps = 1e-8
        # reg = - (active_alphas * torch.log(active_alphas + eps) +
        #         (1 - active_alphas) * torch.log(1 - active_alphas + eps)).mean()

        reg = (active_alphas*(1-active_alphas)).mean()
        reg += active_alphas.mean()

        loss = ce_kd_loss + alpha_reg * reg
        # loss = ce_kd_loss + alpha_reg * active_alphas.sum()

        loss = ce_kd_loss + alpha_reg * reg

        if use_dino:
            loss = loss + dino_weight * dino

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        if use_dino and dino_teacher is not None:
            update_teacher(model, dino_teacher, momentum=dino_momentum)

        # Keep alpha_raw in a well-conditioned range for sigmoid
        with torch.no_grad():
            for m in model.encoder.layers:
                if isinstance(m, AlphaGatedBlock) and m.active:
                    m.alpha_raw.clamp_(-6.0, 6.0)

        total_loss += loss.item()
        correct    += student_logits.argmax(1).eq(labels).sum().item()
        total      += labels.size(0)

        global_step += 1
        pruner.step(global_step)

        if step % 50 == 0:
            active = sum(
                1 for m in model.encoder.layers
                if isinstance(m, AlphaGatedBlock) and m.active
            )
            log.info(
                f"[{phase_label}] Epoch {epoch} | step {step}/{len(loader)} | "
                f"loss={loss.item():.4f} "
                f"ce={ce_loss.item():.4f} "
                f"kd={kd_loss.item():.4f} "
                f"dino={dino.item():.4f} | "
                f"active_layers={active}"
            )

    return total_loss / len(loader), 100.0 * correct / total, global_step


# ─────────────────────────────────────────────
#  10.  Evaluation
# ─────────────────────────────────────────────

@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss = correct = total = 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        logits     = model(imgs)
        total_loss += F.cross_entropy(logits, labels, reduction="sum").item()
        correct    += logits.argmax(1).eq(labels).sum().item()
        total      += labels.size(0)
    return total_loss / total, 100.0 * correct / total


# ─────────────────────────────────────────────
#  11.  Main
# ─────────────────────────────────────────────

def main(
    # ── data ──────────────────────────────────────────────────────
    data_dir: str        = "./data",
    batch_size: int      = 64,
    num_workers: int     = 4,
    # ── model ─────────────────────────────────────────────────────
    init_alpha: float    = 0.9,
    # ── Phase 1: discovery ────────────────────────────────────────
    alpha_reg_p1: float       = 0.1,   # strong L1 to push weak layers to 0
    alpha_threshold_p1: float = 0.20,   # drop if alpha < this in Phase 1
    min_discovery_epochs: int = 5,      # Phase 1 lasts at least this long
    stability_window: int     = 3,      # epoch window for stability check
    stability_eps: float      = 0.001,   # max per-alpha std to call stable
    # ── Phase 2: fine-tuning ──────────────────────────────────────
    alpha_reg_p2: float       = 1e-4,   # near-zero; alphas stop interfering
    alpha_threshold_p2: float = 0.05,   # only drop truly dead layers
    # ── pruning (shared) ──────────────────────────────────────────
    prune_check_every: int = 100,
    min_layers: int        = 4,
    # ── optimiser ─────────────────────────────────────────────────
    lr: float              = 2e-5,
    alpha_lr: float        = 5e-3,
    weight_decay: float    = 1e-2,
    # ── schedule ──────────────────────────────────────────────────
    epochs: int            = 40,
    warmup_epochs: int     = 2,
    # ── misc ──────────────────────────────────────────────────────
    device_str: str        = "cuda:0",
    save_path: str         = "vit_cifar100_pruned.pt",
    log_file: str          = "logs/training26.log",
    # ── distillation (optional) ───────────────────────────────────
    teacher_checkpoint: Optional[str] = None,  # path to pretrained teacher .pt
    distill_temperature: float        = 4.0,   # softens teacher distribution
    distill_lambda: float             = 0.5,   # weight on KL term vs CE
    label_smoothing: float            = 0.1,   # applied to the CE term
):
    setup_logging(log_file=log_file)
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device}")

    # ── Build model ────────────────────────────────────────────────
    log.info("Loading pretrained ViT-B/16 …")
    model = vit_b_16(pretrained=True)
    model = wrap_vit_with_alpha_gates(model, init_alpha=init_alpha)
    model = replace_head_for_cifar100(model, num_classes=100)

    # ── DINO components ─────────────────────────
    model.dino_head = DINOHead(768).to(device)
    model = model.to(device)

    dino_teacher = build_dino_teacher(model)
    dino_teacher.dino_head = copy.deepcopy(model.dino_head).to(device)

    dino_momentum = 0.996
    dino_weight = 0.5   # tune (start 0.1–0.5)

    # ── Phase 1: freeze backbone ───────────────────────────────────
    # freeze_backbone(model)

    # ── Teacher (optional) ─────────────────────────────────────────
    teacher         = None
    distill_loss_fn = None
    if teacher_checkpoint is not None:
        teacher = load_teacher(teacher_checkpoint, device)
        distill_loss_fn = DistillationLoss(
            temperature     = distill_temperature,
            lambda_kd       = distill_lambda,
            label_smoothing = label_smoothing,
        )
        log.info(
            f"Distillation enabled | T={distill_temperature} "
            f"lambda_kd={distill_lambda} label_smoothing={label_smoothing}"
        )
    else:
        log.info("No teacher provided — training with plain cross-entropy.")

    # ── Data ───────────────────────────────────────────────────────
    train_loader, val_loader = get_cifar100_loaders(data_dir, batch_size, num_workers)

    # ── Optimiser ─────────────────────────────────────────────────
    # In Phase 1 the backbone params are frozen so they carry zero grad,
    # but they're already in the optimizer — no rebuild needed at transition.
    optimizer = build_optimizer(model, lr=lr, alpha_lr=alpha_lr, weight_decay=weight_decay)

    # ── Controllers ────────────────────────────────────────────────
    pc = PhaseController(
        model,
        min_discovery_epochs = min_discovery_epochs,
        stability_window     = stability_window,
        stability_eps        = stability_eps,
        phase2_alpha_reg     = alpha_reg_p2,
        phase2_threshold     = alpha_threshold_p2,
    )

    pruner = ProgressiveLayerPruner(
        model,
        threshold        = alpha_threshold_p1,
        check_every      = prune_check_every,
        min_layers       = min_layers,
        phase_controller = pc,
    )

    # ── LR scheduler (restarted at Phase 2 transition) ────────────
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, epochs - warmup_epochs))

    # ── Training loop ──────────────────────────────────────────────
    global_step = 0
    best_acc    = 0.0
    alpha_reg   = alpha_reg_p1          # switches to alpha_reg_p2 on transition

    for epoch in range(1, epochs + 1):

        # Linear LR warmup
        if epoch <= warmup_epochs:
            factor = epoch / warmup_epochs
            for pg in optimizer.param_groups:
                base = alpha_lr if pg["weight_decay"] == 0.0 else lr
                pg["lr"] = base * factor

        # ── One epoch ──────────────────────────────────────────────
        phase_label = pc.phase
        train_loss, train_acc, global_step = train_one_epoch(
            model, train_loader, optimizer, pruner,
            device, epoch, global_step,
            alpha_reg       = alpha_reg,
            phase_label     = phase_label,
            teacher         = teacher,
            distill_loss_fn = distill_loss_fn,
            dino_teacher = dino_teacher,
            dino_weight  = dino_weight,
            dino_momentum = dino_momentum,
            use_dino = pc.is_discovery 
        )

        if epoch > warmup_epochs:
            scheduler.step()

        val_loss, val_acc = evaluate(model, val_loader, device)

        log.info(
            f"[{phase_label}][Epoch {epoch:>3d}/{epochs}]  "
            f"train_loss={train_loss:.4f}  train_acc={train_acc:.2f}%  "
            f"val_loss={val_loss:.4f}  val_acc={val_acc:.2f}%"
        )
        log.info("Alpha table:\n" + pruner.alpha_table())

        # ── Check for automatic Phase 1 → Phase 2 transition ───────
        just_transitioned = pc.record_epoch(epoch)
        if just_transitioned:
            # 1. Unfreeze backbone weights
            unfreeze_backbone(model)

            # 2. Rebuild optimizer so newly-unfrozen params are tracked,
            #    while preserving Adam moments for head + alpha params
            optimizer = rebuild_optimizer_for_phase2(
                model, optimizer,
                lr=lr, alpha_lr=alpha_lr, weight_decay=weight_decay,
            )

            # 3. Restart cosine annealing over the remaining epochs
            remaining = max(1, epochs - epoch)
            scheduler = CosineAnnealingLR(optimizer, T_max=remaining)

            # 4. Reduce alpha regularisation so alphas no longer shrink
            alpha_reg = alpha_reg_p2

        # ── Save best checkpoint ───────────────────────────────────
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(
                {
                    "epoch":            epoch,
                    "phase":            pc.phase,
                    "transition_epoch": pc.transition_epoch,
                    "model_state":      model.state_dict(),
                    "optimizer_state":  optimizer.state_dict(),
                    "val_acc":          val_acc,
                    "drop_history":     pruner.drop_history,
                },
                save_path,
            )
            log.info(f"  ✔  Best saved → {save_path}  (val_acc={val_acc:.2f}%)")

    pruner.summary()
    log.info(
        f"Done.  Best val acc={best_acc:.2f}%  "
        f"| Transition epoch={pc.transition_epoch}"
    )


if __name__ == "__main__":
    main(
        teacher_checkpoint="/home/gourish/work/ishan/fast-differential-privacy/examples/poolformer/logs/vit_base_20260110_124523/best_model.pth"
    )