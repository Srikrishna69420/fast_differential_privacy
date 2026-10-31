"""
ViT Fine-tuning with Alpha-Gated Progressive Layer Pruning
+ Optional SiNGER Feature Distillation on CIFAR-100
=====================================================================

TWO-PHASE TRAINING STRATEGY
-----------------------------
Phase 1  — ACCURACY FIRST
  • Full fine-tuning on CIFAR-100 until the model converges.
  • Alpha gates are present but alpha_reg is set very low so layers
    are NOT dropped yet.  The goal is a strong starting checkpoint.
  • SiNGER is NOT active in Phase 1.

Phase 2  — STRUCTURED PRUNING
  • Loads the Phase-1 checkpoint and begins progressive layer dropping
    using the alpha gates.
  • SiNGER distillation is optionally added to maintain accuracy while
    pruning (controlled by `use_singer` flag).
  • Alpha L1 regularisation is turned up to push weak layers toward 0.

RUN WITHOUT SINGER (pure alpha-gate pruning):
  python vit_cifar100_train.py --mode phase1   # train to convergence
  python vit_cifar100_train.py --mode phase2 --no_singer

RUN WITH SINGER (distillation-guided pruning):
  python vit_cifar100_train.py --mode phase1
  python vit_cifar100_train.py --mode phase2 --teacher_checkpoint <path>

You can also run both phases back-to-back:
  python vit_cifar100_train.py --mode both --teacher_checkpoint <path>
"""

# ── std ───────────────────────────────────────────────────────────────────────
import math
import argparse
import collections
import os
import logging
import logging.handlers
from typing import Optional, List, Dict

# ── torch ─────────────────────────────────────────────────────────────────────
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

# ── timm ──────────────────────────────────────────────────────────────────────
import timm
from timm.data.mixup import Mixup


# ══════════════════════════════════════════════════════════════════════════════
#  Logging
# ══════════════════════════════════════════════════════════════════════════════

LOG_FMT  = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FMT = "%Y-%m-%d %H:%M:%S"


def setup_logging(log_file: str = "logs/training.log") -> None:
    os.makedirs(os.path.dirname(log_file) if os.path.dirname(log_file) else ".", exist_ok=True)
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    if not root.handlers:
        console = logging.StreamHandler()
        console.setLevel(logging.INFO)
        console.setFormatter(_ColouredFormatter(LOG_FMT, datefmt=DATE_FMT))
        root.addHandler(console)

        fh = logging.handlers.RotatingFileHandler(
            log_file, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8"
        )
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(logging.Formatter(LOG_FMT, datefmt=DATE_FMT))
        root.addHandler(fh)

    logging.getLogger(__name__).info(
        f"Logging initialised → console + '{log_file}'"
    )


class _ColouredFormatter(logging.Formatter):
    _C = {
        logging.DEBUG:    "\033[36m",
        logging.INFO:     "\033[32m",
        logging.WARNING:  "\033[33m",
        logging.ERROR:    "\033[31m",
        logging.CRITICAL: "\033[35m",
    }
    _R = "\033[0m"

    def format(self, record):
        record.levelname = (
            f"{self._C.get(record.levelno, '')}{record.levelname}{self._R}"
        )
        return super().format(record)


log = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
#  Alpha-Gated Transformer Block
# ══════════════════════════════════════════════════════════════════════════════

class AlphaGatedBlock(nn.Module):
    """
    Residual wrapper:  out = x + sigmoid(alpha_raw) * block(x)

    When .drop() is called the block becomes a pure identity and its
    weights are frozen so they consume no gradient memory.
    """

    def __init__(self, block: nn.Module, layer_idx: int, init_alpha: float = (1 - 1e9)):
        super().__init__()
        self.block     = block
        self.layer_idx = layer_idx
        self.active    = True
        init_logit     = math.log(init_alpha / (1.0 - init_alpha))
        self.alpha_raw = nn.Parameter(torch.tensor(init_logit))

    @property
    def alpha(self) -> torch.Tensor:
        return torch.sigmoid(self.alpha_raw)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.active:
            return x
        a = self.alpha
        return (1 - a) * x + a * self.block(x)

    def drop(self):
        self.active = False
        for p in self.block.parameters():
            p.requires_grad = False
        self.alpha_raw.requires_grad = False
        log.info(
            f"  ✂  Layer {self.layer_idx} dropped  "
            f"(alpha={self.alpha.item():.4f})"
        )

    def extra_repr(self):
        return (
            f"idx={self.layer_idx}, "
            f"alpha={self.alpha.item():.4f}, "
            f"active={self.active}"
        )


# ══════════════════════════════════════════════════════════════════════════════
#  Model helpers
# ══════════════════════════════════════════════════════════════════════════════

def wrap_vit_with_alpha_gates(
    model: nn.Module, init_alpha: float = 0.9
) -> nn.Module:
    layers = list(model.blocks.children())
    model.blocks = nn.Sequential(
        *[AlphaGatedBlock(blk, idx, init_alpha) for idx, blk in enumerate(layers)]
    )
    log.info(f"Wrapped {len(layers)} blocks with AlphaGatedBlock.")
    return model


def replace_head_for_cifar100(
    model: nn.Module, num_classes: int = 100
) -> nn.Module:
    in_features = model.head.in_features
    model.head  = nn.Linear(in_features, num_classes)
    log.info(f"Head replaced: {in_features} → {num_classes} classes")
    return model


def count_active(model: nn.Module) -> int:
    return sum(
        1 for m in model.blocks
        if isinstance(m, AlphaGatedBlock) and m.active
    )


# ══════════════════════════════════════════════════════════════════════════════
#  Progressive Layer Pruner
# ══════════════════════════════════════════════════════════════════════════════

class ProgressiveLayerPruner:
    """
    Drops the weakest active layer when it is significantly below the mean
    alpha (relative gap criterion) AND the bimodal pressure has had time to
    separate the distribution.

    threshold   — drop if weakest_alpha < threshold * mean_alpha (relative gap)
    check_every — how often (in optimiser steps) to evaluate
    min_layers  — never drop below this many active layers
    min_gap     — weakest must also be at least this far below the mean in
                  absolute terms (guards against dropping when all alphas are
                  already very small and similar)
    min_std     — require the std of active alphas to exceed this before any
                  drop; ensures the distribution has actually separated
    cooldown    — minimum number of steps between consecutive drops
                  (gives the model time to recover after each pruning event)
    """

    def __init__(
        self,
        model:        nn.Module,
        threshold:    float = 0.5,   # relative: drop if weakest < threshold * mean
        check_every:  int   = 100,
        min_layers:   int   = 4,
        min_gap:      float = 0.10,  # absolute minimum gap to mean
        min_std:      float = 0.10,  # distribution must be this spread out
        cooldown:     int   = 300,   # steps between drops
    ):
        self.model        = model
        self.threshold    = threshold
        self.check_every  = check_every
        self.min_layers   = min_layers
        self.min_gap      = min_gap
        self.min_std      = min_std
        self.cooldown     = cooldown
        self.drop_history: list = []
        self._last_drop_step: int = -cooldown  # allow drop at step 0

    def step(self, global_step: int) -> bool:
        """
        Returns True if a layer was dropped this step.

        Drop conditions (ALL must be satisfied):
          1. We are on a check step
          2. More than min_layers active layers remain
          3. Cooldown since last drop has elapsed
          4. Alpha std > min_std  (distribution has separated)
          5. weakest_alpha < threshold * mean_alpha  (relative gap)
          6. mean_alpha - weakest_alpha > min_gap    (absolute gap)
        """
        # ── condition 1: check cadence ────────────────────────────
        if global_step % self.check_every != 0:
            return False

        active_blocks = [
            m for m in self.model.blocks
            if isinstance(m, AlphaGatedBlock) and m.active
        ]

        # ── condition 2: layer budget ─────────────────────────────
        if len(active_blocks) <= self.min_layers:
            return False

        # ── condition 3: cooldown ─────────────────────────────────
        if (global_step - self._last_drop_step) < self.cooldown:
            return False

        alphas = torch.tensor(
            [m.alpha.item() for m in active_blocks],
            dtype=torch.float32,
        )
        mean_alpha    = alphas.mean().item()
        std_alpha     = alphas.std().item()
        weakest_block = active_blocks[alphas.argmin().item()]
        weakest_alpha = weakest_block.alpha.item()

        # ── condition 4: distribution must have separated ─────────
        if std_alpha < self.min_std:
            log.debug(
                f"[pruner] step={global_step}  skip: std={std_alpha:.4f} "
                f"< min_std={self.min_std}"
            )
            return False

        # ── condition 5: relative gap ─────────────────────────────
        if weakest_alpha >= self.threshold * mean_alpha:
            log.debug(
                f"[pruner] step={global_step}  skip: "
                f"weakest={weakest_alpha:.4f} >= "
                f"{self.threshold:.2f} * mean={mean_alpha:.4f}"
            )
            return False

        # ── condition 6: absolute gap ─────────────────────────────
        if (mean_alpha - weakest_alpha) < self.min_gap:
            log.debug(
                f"[pruner] step={global_step}  skip: "
                f"abs_gap={mean_alpha - weakest_alpha:.4f} "
                f"< min_gap={self.min_gap}"
            )
            return False

        # ── all conditions met: drop ───────────────────────────────
        self._last_drop_step = global_step
        self.drop_history.append(
            (global_step, weakest_block.layer_idx, weakest_alpha)
        )
        weakest_block.drop()
        log.info(
            f"[pruner] step={global_step}  "
            f"DROP layer {weakest_block.layer_idx}  "
            f"alpha={weakest_alpha:.4f}  mean={mean_alpha:.4f}  "
            f"std={std_alpha:.4f}  remaining={len(active_blocks) - 1}"
        )
        return True

    def alpha_table(self) -> str:
        rows = []
        for m in self.model.blocks:
            if isinstance(m, AlphaGatedBlock):
                a       = m.alpha.item()
                bar_len = int(a * 20)
                bar     = "█" * bar_len + "░" * (20 - bar_len)
                status  = "active " if m.active else "DROPPED"
                rows.append(
                    f"  Layer {m.layer_idx:>2d} │ {bar} │ "
                    f"α={a:.4f} │ {status}"
                )
        return "\n".join(rows)

    def summary(self):
        log.info(f"Active layers remaining : {count_active(self.model)}")
        log.info(f"Drop history            : {self.drop_history}")

# ══════════════════════════════════════════════════════════════════════════════
#  SiNGER Components  (only used when use_singer=True)
# ══════════════════════════════════════════════════════════════════════════════

class SiNGERAdapter(nn.Module):
    """
    Low-rank adapter from SVD of a teacher MLP weight matrix.
    Projects patch tokens into a structured subspace and back.
    """

    def __init__(
        self,
        W: torch.Tensor,
        rank: int         = 32,
        threshold: float  = 0.1,
    ):
        super().__init__()
        with torch.no_grad():
            U, S, Vh   = torch.linalg.svd(W.float(), full_matrices=False)
            s_norm     = S / (S[0] + 1e-8)
            keep       = (s_norm > threshold) & (
                torch.arange(len(S), device=S.device) < rank
            )
            if not keep.any():
                keep[0] = True
            U_k  = U[:, keep]
            Vh_k = Vh[keep, :]

        self.register_buffer("U",  U_k)
        self.register_buffer("Vh", Vh_k)
        self.log_scale = nn.Parameter(torch.zeros(U_k.shape[1]))

    @property
    def scale(self):
        return torch.exp(self.log_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, P, D]  (patch tokens only)
        h   = x @ self.Vh.T                                  # [B, P, k]
        h   = h * self.scale.unsqueeze(0).unsqueeze(0)
        out = h @ self.U.T                                    # [B, P, D]
        return out


class SimpleAdapter(nn.Module):
    """Linear projection: student_dim → teacher_dim."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim, bias=False)
        nn.init.orthogonal_(self.proj.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


# ── Feature-extraction wrappers ───────────────────────────────────────────────

class TeacherWithFeatures(nn.Module):
    def __init__(self, model: nn.Module, layers_to_capture: List[int]):
        super().__init__()
        self.model              = model
        self.layers_to_capture  = layers_to_capture
        self._feats: Dict[int, torch.Tensor] = {}
        self._hooks             = []
        self._register_hooks()

    def _register_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        for idx in self.layers_to_capture:
            block = self.model.blocks[idx]

            def make_hook(i):
                def hook(module, inp, out):
                    self._feats[i] = (
                        out if isinstance(out, torch.Tensor) else out[0]
                    )
                return hook

            self._hooks.append(
                block.register_forward_hook(make_hook(idx))
            )

    @property
    def blocks(self):
        return self.model.blocks

    def forward(self, x):
        return self.model(x)

    def forward_wohead(self, x):
        self._feats.clear()
        logits = self.model(x)
        feats  = {
            i: self._feats.get(i) for i in self.layers_to_capture
        }
        return logits, {"feats": feats}


class StudentWithFeatures(nn.Module):
    def __init__(self, model: nn.Module, layers_to_capture: List[int]):
        super().__init__()
        self.model              = model
        self.layers_to_capture  = layers_to_capture
        self._feats: Dict[int, torch.Tensor] = {}
        self._hooks             = []
        self._register_hooks()

    def _register_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        for idx in self.layers_to_capture:
            if idx < len(self.model.blocks):
                block = self.model.blocks[idx]

                def make_hook(i):
                    def hook(module, inp, out):
                        self._feats[i] = (
                            out if isinstance(out, torch.Tensor) else out[0]
                        )
                    return hook

                self._hooks.append(
                    block.register_forward_hook(make_hook(idx))
                )

    def refresh_hooks(self):
        self._register_hooks()

    def get_layers(self):
        return list(self.model.blocks)

    def forward(self, x):
        return self.model(x)

    def forward_wohead(self, x):
        self._feats.clear()
        logits = self.model(x)
        feats  = {
            i: self._feats.get(i) for i in self.layers_to_capture
        }
        return logits, {"feats": feats}


# ── SiNGER Distillation Loss ──────────────────────────────────────────────────

class SiNGERDistillation(nn.Module):
    """
    For each monitored (student_layer, teacher_layer) pair computes:

      L_KD      — student projected features vs SiNGER-adjusted teacher features
      L_outlier — suppresses high-norm outlier patch tokens in teacher features
      L_info    — forward-pass consistency (intermediate) or Gram coherence (last)
    """

    def __init__(
        self,
        teacher_model,
        m_layers: List[int],
        m_layers_stu: List[int],
        teacher_dim: int        = 1024,
        student_dim: int        = 1024,
        rank: int               = 32,
        null_threshold: float   = 0.1,
        outlier_q: float        = 0.75,
        feat_weight: float      = 1.0,
        outlier_weight: float   = 0.0,
        info_weight: float      = 0.5,
    ):
        super().__init__()
        self.m_layers     = list(m_layers)
        self.m_layers_stu = list(m_layers_stu)
        self.outlier_q    = outlier_q
        self.feat_weight    = feat_weight
        self.outlier_weight = outlier_weight
        self.info_weight    = info_weight

        # SimpleAdapters: student → teacher space
        self.adapter_list = nn.ModuleList([
            SimpleAdapter(student_dim, teacher_dim) for _ in m_layers
        ])

        # SiNGERAdapters: one per teacher layer
        singer_modules = {}
        last_layer     = m_layers[-1]
        teacher_blocks = teacher_model.blocks

        for l in m_layers:
            ref_block = teacher_blocks[l] if l == last_layer \
                        else teacher_blocks[l + 1]
            W = (
                ref_block.mlp.fc2.weight @ ref_block.mlp.fc1.weight
            ).t().detach()
            singer_modules[f"{l:03d}"] = SiNGERAdapter(
                W, rank=rank, threshold=null_threshold
            )

        self.singer_dict = nn.ModuleDict(singer_modules)

    def _apply_singer(self, f_t: torch.Tensor, l: int) -> torch.Tensor:
        cls, patch  = f_t[:, :1], f_t[:, 1:]
        patch_s     = self.singer_dict[f"{l:03d}"](patch)
        return torch.cat([cls, patch_s], dim=1)

    def forward(
        self,
        student_feats: List[Optional[torch.Tensor]],
        teacher_feats: List[Optional[torch.Tensor]],
        teacher_model,
    ) -> Dict[str, torch.Tensor]:
        device       = next(
            f for f in student_feats if f is not None
        ).device
        loss_kd      = torch.zeros(1, device=device)
        loss_outlier = torch.zeros(1, device=device)
        loss_info    = torch.zeros(1, device=device)
        inter_feat   = None

        for idx, (m_l_stu, m_l) in enumerate(
            zip(self.m_layers_stu, self.m_layers)
        ):
            f_s = student_feats[idx]
            f_t = teacher_feats[idx]
            if f_s is None or f_t is None:
                continue

            # ── L_KD ─────────────────────────────────────────────
            f_t_singer = self._apply_singer(f_t, m_l)
            proj_norm  = F.normalize(self.adapter_list[idx](f_s), dim=-1)
            tgt_norm   = F.normalize(f_t_singer, dim=-1)
            loss_kd    = loss_kd + F.mse_loss(proj_norm, tgt_norm)

            # ── L_outlier ─────────────────────────────────────────
            patch_norms = f_t_singer[:, 1:].norm(dim=-1)
            q_thresh    = torch.quantile(
                patch_norms, self.outlier_q, dim=1, keepdim=True
            ).detach()
            mask        = patch_norms > q_thresh
            outlier_n   = patch_norms[mask]
            target_n    = q_thresh.expand_as(patch_norms)[mask]
            if outlier_n.numel() > 0:
                loss_outlier = loss_outlier + F.mse_loss(
                    outlier_n, target_n
                )

            # ── L_info ────────────────────────────────────────────
            is_last = (m_l == self.m_layers[-1])
            if not is_last:
                teacher_model.blocks[m_l + 1].eval()
                with torch.no_grad():
                    f_t_next = teacher_model.blocks[m_l + 1](f_t)
                f_t_singer_next = teacher_model.blocks[m_l + 1](f_t_singer)
                loss_info = loss_info + F.mse_loss(
                    F.normalize(f_t_next,         dim=-1),
                    F.normalize(f_t_singer_next,  dim=-1),
                )
                inter_feat = f_t_singer
            else:
                if inter_feat is not None:
                    A     = F.normalize(f_t_singer[:, 1:], dim=-1)
                    B     = F.normalize(inter_feat[:, 1:],  dim=-1)
                    G_hat = A @ A.transpose(-1, -2)
                    G_int = B @ B.transpose(-1, -2)
                    loss_info = loss_info + F.mse_loss(G_hat, G_int)

        denom        = max(len(self.m_layers), 1)
        loss_kd      = self.feat_weight    * loss_kd      / denom
        loss_outlier = self.outlier_weight * loss_outlier / denom
        loss_info    = self.info_weight    * loss_info    / denom
        total        = loss_kd + loss_outlier + loss_info

        return {
            "loss_kd":           loss_kd,
            "loss_outlier":      loss_outlier,
            "loss_info":         loss_info,
            "loss_singer_total": total,
        }


def remap_singer_layers(
    singer: SiNGERDistillation,
    student_model: nn.Module,
    student_wrapped: Optional[StudentWithFeatures] = None,
):
    """
    After a layer is dropped, re-assign student monitoring indices
    using a monotone DP matching to the fixed teacher indices.
    """
    active_indices = sorted([
        m.layer_idx for m in student_model.blocks
        if isinstance(m, AlphaGatedBlock) and m.active
    ])
    if not active_indices:
        return

    m_layers  = singer.m_layers
    n_pairs   = len(m_layers)
    n_active  = len(active_indices)

    if n_active < n_pairs:
        active_indices = active_indices + [active_indices[-1]] * (
            n_pairs - n_active
        )
        n_active = len(active_indices)

    INF  = float("inf")
    dp   = [[INF] * n_active for _ in range(n_pairs)]
    prev = [[-1]  * n_active for _ in range(n_pairs)]

    for j in range(n_active):
        dp[0][j] = abs(active_indices[j] - m_layers[0])

    for i in range(1, n_pairs):
        for j in range(i, n_active):
            for k in range(i - 1, j):
                cost = dp[i-1][k] + abs(active_indices[j] - m_layers[i])
                if cost < dp[i][j]:
                    dp[i][j]   = cost
                    prev[i][j] = k

    best_last  = min(range(n_pairs - 1, n_active), key=lambda j: dp[n_pairs-1][j])
    assignment = [-1] * n_pairs
    j          = best_last
    for i in range(n_pairs - 1, -1, -1):
        assignment[i] = active_indices[j]
        if i > 0:
            j = prev[i][j]

    old = list(singer.m_layers_stu)
    if assignment != old:
        for t, o, n in zip(m_layers, old, assignment):
            if o != n:
                log.info(f"SiNGER remap: teacher {t} → student {o} → {n}")
        singer.m_layers_stu = assignment
        if student_wrapped is not None:
            student_wrapped.layers_to_capture = list(set(assignment))
            student_wrapped.refresh_hooks()


# ══════════════════════════════════════════════════════════════════════════════
#  Data loaders
# ══════════════════════════════════════════════════════════════════════════════

def get_cifar100_loaders(
    data_dir: str    = "./data",
    batch_size: int  = 64,
    num_workers: int = 4,
    image_size: int  = 224,
) -> tuple:
    mean = (0.485, 0.456, 0.406)
    std  = (0.229, 0.224, 0.225)

    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.Resize(image_size),
        transforms.RandAugment(num_ops=2, magnitude=9),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.33)),
    ])
    val_tf = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_ds = datasets.CIFAR100(
        data_dir, train=True,  transform=train_tf, download=True
    )
    val_ds = datasets.CIFAR100(
        data_dir, train=False, transform=val_tf,   download=True
    )
    return (
        DataLoader(
            train_ds, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, pin_memory=True, drop_last=True,
        ),
        DataLoader(
            val_ds, batch_size=batch_size * 2, shuffle=False,
            num_workers=num_workers, pin_memory=True,
        ),
    )


# ══════════════════════════════════════════════════════════════════════════════
#  Optimiser helpers
# ══════════════════════════════════════════════════════════════════════════════

def build_optimizer(
    model: nn.Module,
    singer_distill: Optional[nn.Module] = None,
    lr: float           = 1e-4,
    alpha_lr: float     = 1e-3,
    singer_lr: float    = 1e-4,
    weight_decay: float = 1e-2,
) -> AdamW:
    alpha_p, head_p, backbone_p = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "alpha_raw" in name:
            alpha_p.append(p)
        elif "head" in name:
            head_p.append(p)
        else:
            backbone_p.append(p)

    groups = [
        {"params": backbone_p, "lr": lr,       "weight_decay": weight_decay},
        {"params": head_p,     "lr": lr,       "weight_decay": weight_decay},
        {"params": alpha_p,    "lr": alpha_lr, "weight_decay": 0.0},
    ]
    if singer_distill is not None:
        singer_p = [p for p in singer_distill.parameters() if p.requires_grad]
        if singer_p:
            groups.append(
                {"params": singer_p, "lr": singer_lr, "weight_decay": weight_decay}
            )
    return AdamW(groups)


# ══════════════════════════════════════════════════════════════════════════════
#  Training loop helpers
# ══════════════════════════════════════════════════════════════════════════════

def _log_step(
    phase: str, epoch: int, step: int, n_steps: int,
    loss: float, ce: float, singer: float,
    singer_breakdown: dict, active: int,
):
    kd  = singer_breakdown.get("loss_kd",      torch.zeros(1)).item()
    out = singer_breakdown.get("loss_outlier",  torch.zeros(1)).item()
    inf = singer_breakdown.get("loss_info",     torch.zeros(1)).item()
    log.info(
        f"[{phase}] Ep {epoch} | {step}/{n_steps} | "
        f"loss={loss:.4f} ce={ce:.4f} singer={singer:.4f} "
        f"(kd={kd:.4f} out={out:.4f} inf={inf:.4f}) | "
        f"active={active}"
    )


# ══════════════════════════════════════════════════════════════════════════════
#  PHASE 1:  Accuracy-first fine-tuning  (no pruning, no SiNGER)
# ══════════════════════════════════════════════════════════════════════════════

def train_epoch_phase1(
    model: nn.Module,
    loader: DataLoader,
    optimizer: AdamW,
    device: torch.device,
    epoch: int,
    alpha_reg: float       = 1e-5,
    label_smoothing: float = 0.1,
    mixup_fn               = None,
    log_every: int         = 50,
) -> tuple:
    """
    Standard fine-tuning epoch.
    Alpha gates are present but alpha_reg is tiny — no pruning yet.
    Returns (avg_loss, train_acc, global_step).
    """
    model.train()
    total_loss = correct = total = 0

    for step, (imgs, labels) in enumerate(loader):
        imgs, labels = imgs.to(device), labels.to(device)
        hard_labels  = labels.clone()

        if mixup_fn is not None:
            imgs, labels = mixup_fn(imgs, labels)
            logits  = model(imgs)
            ce_loss = -torch.sum(
                F.log_softmax(logits, dim=-1) * labels, dim=-1
            ).mean()
        else:
            logits  = model(imgs)
            ce_loss = F.cross_entropy(
                logits, labels, label_smoothing=label_smoothing
            )

        # Very small alpha regularisation just to keep gates from going to 1
        active_alphas = torch.stack([
            m.alpha for m in model.blocks
            if isinstance(m, AlphaGatedBlock) and m.active
        ])
        reg  = alpha_reg * active_alphas.mean()
        loss = ce_loss + reg

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        with torch.no_grad():
            for m in model.blocks:
                if isinstance(m, AlphaGatedBlock) and m.active:
                    m.alpha_raw.clamp_(-6.0, 6.0)

        total_loss += loss.item()
        ref_labels  = hard_labels if mixup_fn is not None else labels
        correct    += logits.argmax(1).eq(ref_labels).sum().item()
        total      += ref_labels.size(0)

        if step % log_every == 0:
            log.info(
                f"[phase1] Ep {epoch} | {step}/{len(loader)} | "
                f"loss={loss.item():.4f} ce={ce_loss.item():.4f}"
            )

    return total_loss / len(loader), 100.0 * correct / total


# ══════════════════════════════════════════════════════════════════════════════
#  PHASE 2:  Pruning epoch  (with optional SiNGER)
# ══════════════════════════════════════════════════════════════════════════════

def train_epoch_phase2(
    student_wrapped: StudentWithFeatures,
    loader: DataLoader,
    optimizer: AdamW,
    pruner: ProgressiveLayerPruner,
    device: torch.device,
    epoch: int,
    global_step: int,
    alpha_reg: float               = 1e-3,
    label_smoothing: float         = 0.1,
    mixup_fn                       = None,
    # ── optional SiNGER ──────────────────────────────────────────
    use_singer: bool               = False,
    teacher: Optional[TeacherWithFeatures]        = None,
    singer_distill: Optional[SiNGERDistillation]  = None,
    ce_weight: float               = 1.0,
    singer_weight: float           = 1.0,
    log_every: int                 = 50,
) -> tuple:
    student_wrapped.train()
    if singer_distill is not None:
        singer_distill.train()

    total_loss = correct = total = 0

    for step, (imgs, labels) in enumerate(loader):
        imgs, labels = imgs.to(device), labels.to(device)
        hard_labels  = labels.clone()
        clean_images = imgs.clone()

        # ── Student forward ────────────────────────────────────────
        if use_singer and singer_distill is not None:
            if mixup_fn is not None:
                imgs, labels = mixup_fn(imgs, labels)
                student_logits, s_feats = student_wrapped.forward_wohead(imgs)
                ce_loss = -torch.sum(
                    F.log_softmax(student_logits, dim=-1) * labels, dim=-1
                ).mean()
            else:
                student_logits, s_feats = student_wrapped.forward_wohead(imgs)
                ce_loss = F.cross_entropy(
                    student_logits, labels, label_smoothing=label_smoothing
                )
        else:
            # No feature capture needed if no SiNGER
            if mixup_fn is not None:
                imgs, labels = mixup_fn(imgs, labels)
                student_logits = student_wrapped(imgs)
                ce_loss = -torch.sum(
                    F.log_softmax(student_logits, dim=-1) * labels, dim=-1
                ).mean()
            else:
                student_logits = student_wrapped(imgs)
                ce_loss = F.cross_entropy(
                    student_logits, labels, label_smoothing=label_smoothing
                )

        # ── SiNGER distillation ────────────────────────────────────
        singer_loss      = torch.zeros(1, device=device)
        singer_breakdown = {}

        if use_singer and teacher is not None and singer_distill is not None:
            with torch.no_grad():
                _, t_feats = teacher.forward_wohead(clean_images)

            student_feats_list = [
                s_feats["feats"].get(l)
                for l in singer_distill.m_layers_stu
            ]
            teacher_feats_list = [
                t_feats["feats"].get(l)
                for l in singer_distill.m_layers
            ]

            singer_breakdown = singer_distill(
                student_feats_list, teacher_feats_list, teacher
            )
            singer_loss = singer_breakdown["loss_singer_total"]

        # ── Alpha regularisation ───────────────────────────────────
        # Higher alpha_reg in phase 2 pushes weak layers toward 0.
        active_alphas = torch.stack([
            m.alpha for m in student_wrapped.model.blocks
            if isinstance(m, AlphaGatedBlock) and m.active
        ])
        # Target: keep only `target_keep` fraction of layers active
        target_keep = 0.5  # e.g. keep ~50% of layers → tune this

        # Per-layer bimodal pressure (crisp 0/1 decisions)
        bimodal = (active_alphas * (1.0 - active_alphas)).mean()

        # Global budget: penalize if total "on-ness" exceeds the target
        budget_pressure = F.relu(active_alphas.mean() - target_keep) ** 2

        reg = alpha_reg * bimodal + alpha_reg * 5.0 * budget_pressure

        loss = ce_weight * ce_loss + singer_weight * singer_loss + reg

        optimizer.zero_grad()
        params_to_clip = list(student_wrapped.parameters())
        if singer_distill is not None:
            params_to_clip += list(singer_distill.parameters())
        loss.backward()
        nn.utils.clip_grad_norm_(params_to_clip, max_norm=1.0)
        optimizer.step()

        with torch.no_grad():
            for m in student_wrapped.model.blocks:
                if isinstance(m, AlphaGatedBlock) and m.active:
                    m.alpha_raw.clamp_(-6.0, 6.0)

        total_loss  += loss.item()
        ref_labels   = hard_labels if mixup_fn is not None else labels
        correct     += student_logits.argmax(1).eq(ref_labels).sum().item()
        total       += ref_labels.size(0)
        global_step += 1

        dropped = pruner.step(global_step)
        if dropped and use_singer and singer_distill is not None:
            remap_singer_layers(
                singer_distill, student_wrapped.model, student_wrapped
            )

        if step % log_every == 0:
            active = count_active(student_wrapped.model)
            _log_step(
                "phase2", epoch, step, len(loader),
                loss.item(), ce_loss.item(),
                singer_loss.item() if use_singer else 0.0,
                singer_breakdown, active,
            )

    return total_loss / len(loader), 100.0 * correct / total, global_step


# ══════════════════════════════════════════════════════════════════════════════
#  Evaluation
# ══════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple:
    model.eval()
    total_loss = correct = total = 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        logits      = model(imgs)
        total_loss += F.cross_entropy(logits, labels, reduction="sum").item()
        correct    += logits.argmax(1).eq(labels).sum().item()
        total      += labels.size(0)
    return total_loss / total, 100.0 * correct / total


# ══════════════════════════════════════════════════════════════════════════════
#  Build model
# ══════════════════════════════════════════════════════════════════════════════

def build_student(
    device: torch.device,
    init_alpha: float = 0.9,
    num_classes: int  = 100,
    arch: str         = "vit_large_patch16_224",
    pretrained: bool  = True,
) -> nn.Module:
    log.info(f"Building student: {arch}  pretrained={pretrained}")
    model = timm.create_model(arch, pretrained=pretrained, num_classes=num_classes)
    model = wrap_vit_with_alpha_gates(model, init_alpha=init_alpha)
    return model.to(device)


def load_teacher(
    checkpoint_path: str,
    device: torch.device,
    layers_to_capture: List[int],
    arch: str = "vit_large_patch16_224",
) -> TeacherWithFeatures:
    log.info(f"Loading teacher from: {checkpoint_path}")
    ckpt       = torch.load(checkpoint_path, map_location=device)
    base       = timm.create_model(arch, pretrained=True, num_classes=100)
    state_dict = ckpt.get("state_dict", ckpt.get("model_state", ckpt))
    base.load_state_dict(state_dict, strict=False)
    teacher    = TeacherWithFeatures(base, layers_to_capture)
    teacher.to(device).eval()
    for p in teacher.parameters():
        p.requires_grad = False
    log.info(
        f"Teacher loaded, capturing layers {layers_to_capture}"
    )
    return teacher


# ══════════════════════════════════════════════════════════════════════════════
#  PHASE 1 runner
# ══════════════════════════════════════════════════════════════════════════════

def run_phase1(cfg: argparse.Namespace):
    """Fine-tune to convergence. No pruning. No SiNGER."""
    setup_logging(cfg.log_file)
    device = torch.device(
        cfg.device if torch.cuda.is_available() else "cpu"
    )
    log.info(f"=== PHASE 1: Accuracy-first fine-tuning  (device={device}) ===")

    # ── model ──────────────────────────────────────────────────────
    model = build_student(device, cfg.init_alpha, arch=cfg.arch)

    # ── data ───────────────────────────────────────────────────────
    train_loader, val_loader = get_cifar100_loaders(
        cfg.data_dir, cfg.batch_size, cfg.num_workers
    )
    mixup_fn = Mixup(
        mixup_alpha     = 0.2,
        cutmix_alpha    = 0.2,
        prob            = 0.3,
        switch_prob     = 0.5,
        label_smoothing = cfg.label_smoothing,
        num_classes     = 100,
    )

    # ── optimiser ──────────────────────────────────────────────────
    optimizer = build_optimizer(
        model, None,
        lr=cfg.lr, alpha_lr=cfg.alpha_lr, weight_decay=cfg.weight_decay
    )
    scheduler = CosineAnnealingLR(
        optimizer, T_max=max(1, cfg.phase1_epochs - cfg.warmup_epochs)
    )

    best_acc = 0.0
    for epoch in range(1, cfg.phase1_epochs + 1):
        if epoch <= cfg.warmup_epochs:
            factor = epoch / cfg.warmup_epochs
            for pg in optimizer.param_groups:
                pg["lr"] = (
                    cfg.alpha_lr if pg["weight_decay"] == 0.0 else cfg.lr
                ) * factor

        train_loss, train_acc = train_epoch_phase1(
            model, train_loader, optimizer, device, epoch,
            alpha_reg       = 1e-5,      # near-zero: don't prune yet
            label_smoothing = cfg.label_smoothing,
            mixup_fn        = mixup_fn,
        )
        if epoch > cfg.warmup_epochs:
            scheduler.step()

        val_loss, val_acc = evaluate(model, val_loader, device)
        log.info(
            f"[phase1][Ep {epoch:>3d}/{cfg.phase1_epochs}]  "
            f"train={train_loss:.4f}/{train_acc:.2f}%  "
            f"val={val_loss:.4f}/{val_acc:.2f}%"
        )

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(
                {
                    "epoch":       epoch,
                    "model_state": model.state_dict(),
                    "val_acc":     val_acc,
                    "arch":        cfg.arch,
                },
                cfg.phase1_save,
            )
            log.info(f"  ✔  Phase-1 checkpoint saved → {cfg.phase1_save}  (val={val_acc:.2f}%)")

    log.info(f"Phase 1 done.  Best val acc={best_acc:.2f}%")
    return best_acc


# ══════════════════════════════════════════════════════════════════════════════
#  PHASE 2 runner
# ══════════════════════════════════════════════════════════════════════════════

def run_phase2(cfg: argparse.Namespace):
    """
    Load phase-1 checkpoint, then prune progressively.
    SiNGER is active only when cfg.use_singer=True.
    """
    setup_logging(cfg.log_file)
    device = torch.device(
        cfg.device if torch.cuda.is_available() else "cpu"
    )
    use_singer = cfg.use_singer
    log.info(
        f"=== PHASE 2: Progressive pruning  "
        f"use_singer={use_singer}  (device={device}) ==="
    )

    # ── Student ────────────────────────────────────────────────────
    model = build_student(device, cfg.init_alpha, arch=cfg.arch, pretrained=False)
    ckpt  = torch.load(cfg.phase1_save, map_location=device)
    model.load_state_dict(ckpt["model_state"], strict=True)
    log.info(
        f"Phase-1 checkpoint loaded from {cfg.phase1_save}  "
        f"(val_acc={ckpt.get('val_acc', '?'):.2f}%)"
    )

    n_layers = len(list(model.blocks))   # 24 for ViT-L

    # ── Teacher + SiNGER (optional) ───────────────────────────────
    teacher        = None
    singer_distill = None
    singer_m_layers = []

    if use_singer:
        if not cfg.teacher_checkpoint:
            raise ValueError(
                "--teacher_checkpoint is required when using SiNGER."
            )
        singer_m_layers = cfg.singer_layers or list(range(3, n_layers, 4))
        if (n_layers - 1) not in singer_m_layers:
            singer_m_layers.append(n_layers - 1)
        log.info(f"SiNGER teacher layers: {singer_m_layers}")

        teacher = load_teacher(
            cfg.teacher_checkpoint, device, singer_m_layers, arch=cfg.arch
        )
        singer_distill = SiNGERDistillation(
            teacher_model   = teacher,
            m_layers        = singer_m_layers,
            m_layers_stu    = singer_m_layers[:],
            teacher_dim     = cfg.hidden_dim,
            student_dim     = cfg.hidden_dim,
            rank            = cfg.singer_rank,
            null_threshold  = cfg.singer_null_threshold,
            outlier_q       = cfg.singer_outlier_q,
            feat_weight     = cfg.singer_feat_weight,
            outlier_weight  = cfg.singer_outlier_weight,
            info_weight     = cfg.singer_info_weight,
        ).to(device)
        log.info(
            f"SiNGER params: "
            f"{sum(p.numel() for p in singer_distill.parameters())/1e6:.2f}M"
        )

    # ── Wrap student for feature capture (needed even if no SiNGER) ─
    capture_layers = singer_m_layers if use_singer else []
    student = StudentWithFeatures(model, capture_layers)

    # ── Data ───────────────────────────────────────────────────────
    train_loader, val_loader = get_cifar100_loaders(
        cfg.data_dir, cfg.batch_size, cfg.num_workers
    )
    mixup_fn = Mixup(
        mixup_alpha     = 0.2,
        cutmix_alpha    = 0.2,
        prob            = 0.3,
        switch_prob     = 0.5,
        label_smoothing = cfg.label_smoothing,
        num_classes     = 100,
    )

    # ── Optimiser & scheduler ──────────────────────────────────────
    optimizer = build_optimizer(
        model, singer_distill,
        lr=cfg.lr, alpha_lr=cfg.alpha_lr,
        singer_lr=cfg.singer_lr, weight_decay=cfg.weight_decay,
    )
    scheduler = CosineAnnealingLR(
        optimizer, T_max=max(1, cfg.phase2_epochs - cfg.warmup_epochs)
    )

    # ── Pruner ─────────────────────────────────────────────────────
    pruner = ProgressiveLayerPruner(
        model,
        threshold   = cfg.alpha_threshold,
        check_every = cfg.prune_check_every,
        min_layers  = cfg.min_layers,
    )

    best_acc    = 0.0
    global_step = 0

    for epoch in range(1, cfg.phase2_epochs + 1):
        if epoch <= cfg.warmup_epochs:
            factor = epoch / cfg.warmup_epochs
            for pg in optimizer.param_groups:
                pg["lr"] = (
                    cfg.alpha_lr if pg["weight_decay"] == 0.0 else cfg.lr
                ) * factor

        train_loss, train_acc, global_step = train_epoch_phase2(
            student_wrapped = student,
            loader          = train_loader,
            optimizer       = optimizer,
            pruner          = pruner,
            device          = device,
            epoch           = epoch,
            global_step     = global_step,
            alpha_reg       = cfg.alpha_reg,   # higher than phase1
            label_smoothing = cfg.label_smoothing,
            mixup_fn        = mixup_fn,
            use_singer      = use_singer,
            teacher         = teacher,
            singer_distill  = singer_distill,
            ce_weight       = cfg.ce_weight,
            singer_weight   = cfg.singer_weight,
        )

        if epoch > cfg.warmup_epochs:
            scheduler.step()

        val_loss, val_acc = evaluate(student, val_loader, device)
        active = count_active(model)
        log.info(
            f"[phase2][Ep {epoch:>3d}/{cfg.phase2_epochs}]  "
            f"train={train_loss:.4f}/{train_acc:.2f}%  "
            f"val={val_loss:.4f}/{val_acc:.2f}%  "
            f"active_layers={active}"
        )
        log.info("Alpha table:\n" + pruner.alpha_table())

        if val_acc > best_acc:
            best_acc = val_acc
            save_dict = {
                "epoch":         epoch,
                "model_state":   model.state_dict(),
                "val_acc":       val_acc,
                "active_layers": active,
                "drop_history":  pruner.drop_history,
                "arch":          cfg.arch,
            }
            if singer_distill is not None:
                save_dict["singer_state"]    = singer_distill.state_dict()
                save_dict["singer_m_layers"] = singer_m_layers
            torch.save(save_dict, cfg.phase2_save)
            log.info(
                f"  ✔  Phase-2 checkpoint saved → {cfg.phase2_save}  "
                f"(val={val_acc:.2f}%  layers={active})"
            )

    pruner.summary()
    log.info(
        f"Phase 2 done.  Best val acc={best_acc:.2f}%  "
        f"Active layers={count_active(model)}"
    )
    return best_acc


# ══════════════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="ViT CIFAR-100: Phase 1 (accuracy) + Phase 2 (pruning)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ── mode ──────────────────────────────────────────────────────
    p.add_argument(
        "--mode", choices=["phase1", "phase2", "both"], default="both",
        help="phase1=fine-tune only, phase2=prune only, both=full pipeline",
    )

    # ── SiNGER toggle ─────────────────────────────────────────────
    singer_g = p.add_mutually_exclusive_group()
    singer_g.add_argument(
        "--use_singer", dest="use_singer", action="store_true",  default=True,
        help="Enable SiNGER distillation in Phase 2 (default: on)",
    )
    singer_g.add_argument(
        "--no_singer",  dest="use_singer", action="store_false",
        help="Disable SiNGER distillation — pure alpha-gate pruning",
    )

    # ── architecture ──────────────────────────────────────────────
    p.add_argument("--arch",       default="vit_large_patch16_224")
    p.add_argument("--hidden_dim", type=int, default=1024,
                   help="Hidden dim of the ViT (768 for Base, 1024 for Large)")
    p.add_argument("--init_alpha", type=float, default=0.9)

    # ── data ──────────────────────────────────────────────────────
    p.add_argument("--data_dir",    default="./data")
    p.add_argument("--batch_size",  type=int, default=64)
    p.add_argument("--num_workers", type=int, default=4)

    # ── phase 1 ───────────────────────────────────────────────────
    p.add_argument("--phase1_epochs", type=int,   default=10)
    p.add_argument("--phase1_save",   default="checkpoints/phase1_best.pt")

    # ── phase 2 ───────────────────────────────────────────────────
    p.add_argument("--phase2_epochs",    type=int,   default=40)
    p.add_argument("--phase2_save",      default="checkpoints/phase2_best.pt")
    p.add_argument("--alpha_reg",        type=float, default=0.1,
                   help="Alpha L1 regularisation weight in Phase 2")
    p.add_argument("--alpha_threshold",  type=float, default=0.75,
                   help="Drop layer when alpha < this value")
    p.add_argument("--prune_check_every",type=int,   default=100)
    p.add_argument("--min_layers",       type=int,   default=4)

    # ── optimiser ─────────────────────────────────────────────────
    p.add_argument("--lr",           type=float, default=2e-5)
    p.add_argument("--alpha_lr",     type=float, default=0.01)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--warmup_epochs",type=int,   default=2)
    p.add_argument("--label_smoothing", type=float, default=0.1)

    # ── teacher / SiNGER ──────────────────────────────────────────
    p.add_argument("--teacher_checkpoint", default=None,
                   help="Path to the teacher .pth for SiNGER distillation")
    p.add_argument("--singer_layers", type=int, nargs="*", default=None,
                   help="Teacher layer indices to distil from (default: every 4th)")
    p.add_argument("--singer_rank",            type=int,   default=48)
    p.add_argument("--singer_null_threshold",  type=float, default=0.1)
    p.add_argument("--singer_outlier_q",       type=float, default=0.75)
    p.add_argument("--singer_feat_weight",     type=float, default=1.0)
    p.add_argument("--singer_outlier_weight",  type=float, default=0.0)
    p.add_argument("--singer_info_weight",     type=float, default=0.5)
    p.add_argument("--singer_weight",          type=float, default=5.0,
                   help="Global weight on the total SiNGER loss")
    p.add_argument("--singer_lr",              type=float, default=1e-4)
    p.add_argument("--ce_weight",              type=float, default=1.0)

    # ── misc ──────────────────────────────────────────────────────
    p.add_argument("--device",   default="cuda:1")
    p.add_argument("--log_file", default="logs/training_rev12.log")

    return p.parse_args()


# ══════════════════════════════════════════════════════════════════════════════
#  Entry point
# ══════════════════════════════════════════════════════════════════════════════

def main():
    cfg = parse_args()
    os.makedirs("checkpoints", exist_ok=True)

    if cfg.mode in ("phase1", "both"):
        run_phase1(cfg)

    if cfg.mode in ("phase2", "both"):
        run_phase2(cfg)


if __name__ == "__main__":
    main()