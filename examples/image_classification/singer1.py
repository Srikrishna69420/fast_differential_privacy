"""
ViT Fine-tuning with Alpha-Gated Progressive Layer Pruning
+ SiNGER Feature Distillation on CIFAR-100
==========================================================

SiNGER replaces the plain logit-KL distillation with a richer
feature-level distillation that operates on intermediate ViT
patch tokens.  Three losses are added on top of the standard CE:

  L_KD      — student projected features vs. SiNGER-adjusted teacher features
  L_outlier — suppresses high-norm outlier patch tokens in teacher features
  L_info    — preserves inter-layer information flow consistency

Architecture bridge
-------------------
SiNGER expects teacher.blocks[l] (timm DINOv2/ViT style).
Your teacher is loaded via timm (vit_base_patch16_224) — it already
has .blocks[], so SiNGER works directly.

Your student is torchvision vit_b_16 wrapped with AlphaGatedBlock.
We expose a .blocks property on the wrapped model so SiNGER can
read MLP weights for basis construction, and we add forward_wohead()
to both teacher and student to return intermediate features.
"""

import math
import collections
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import logging
import logging.handlers
import os
from typing import Optional, List, Dict
import timm
from timm.data.mixup import Mixup

# ─────────────────────────────────────────────
#  Logging
# ─────────────────────────────────────────────

LOG_FMT  = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FMT = "%Y-%m-%d %H:%M:%S"


def setup_logging(log_file: str = "logs/training_singer.log", level: int = logging.DEBUG) -> None:
    os.makedirs(os.path.dirname(log_file) if os.path.dirname(log_file) else ".", exist_ok=True)
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)  # always allow all, control via handlers
    if not root.handlers:
        console = logging.StreamHandler()
        console.setLevel(logging.INFO)  # cleaner console
        console.setFormatter(_ColouredFormatter(LOG_FMT, datefmt=DATE_FMT))
        root.addHandler(console)

        fh = logging.handlers.RotatingFileHandler(
            log_file, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8"
        )
        fh.setLevel(logging.DEBUG)  # full logs in file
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


# ─────────────────────────────────────────────
#  SiNGER Components
# ─────────────────────────────────────────────

class SiNGERAdapter(nn.Module):
    """
    Low-rank adapter built from the MLP weight matrix of a teacher block.

    Given W = fc2 @ fc1  (shape: [d_model, d_model]), we compute a
    low-rank approximation via SVD and use it to project patch tokens
    into a more structured subspace, optionally filtering near-null
    singular directions.

    Parameters
    ----------
    W         : weight matrix [d_out, d_in] used to build the basis
    rank      : number of singular vectors to keep
    threshold : minimum singular value (relative to max) to retain a
                direction; directions below this are treated as null
    method    : 'svd' (default) — currently the only supported method
    """

    def __init__(self, W: torch.Tensor, rank: int = 32,
                 threshold: float = 0.1, method: str = 'svd'):
        super().__init__()
        self.rank      = rank
        self.threshold = threshold
        self.method    = method

        # Compute SVD on CPU, store as fixed basis + learnable scale
        with torch.no_grad():
            U, S, Vh = torch.linalg.svd(W.float(), full_matrices=False)
            # Keep top-`rank` components above threshold
            s_norm     = S / (S[0] + 1e-8)
            keep       = (s_norm > threshold) & (torch.arange(len(S), device = S.device) < rank)
            # Fallback: always keep at least 1
            if not keep.any():
                keep[0] = True
            U_k = U[:, keep]       # [d_out, k]
            S_k = S[keep]          # [k]
            Vh_k = Vh[keep, :]     # [k, d_in]

        self.register_buffer('U',   U_k)
        self.register_buffer('Vh',  Vh_k)
        # Learnable diagonal scale — initialised to 1 so the adapter
        # starts as the identity projection
        self.log_scale = nn.Parameter(torch.zeros(U_k.shape[1]))

    @property
    def scale(self):
        return torch.exp(self.log_scale)       # always positive

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : [B, P, D]  patch tokens (without CLS)
        Returns reconstructed features in the same space.
        """
        # Project into low-rank space, scale, project back
        # x @ Vh.T  →  [B, P, k]
        h = x @ self.Vh.T                      # [B, P, k]
        h = h * self.scale.unsqueeze(0).unsqueeze(0)
        # Project back to original space via U
        out = h @ self.U.T                     # [B, P, d_out]
        return out


class SimpleAdapter(nn.Module):
    """Linear projection: student_dim → teacher_dim."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim, bias=False)
        nn.init.orthogonal_(self.proj.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


# ─────────────────────────────────────────────
#  Feature-extraction wrappers
# ─────────────────────────────────────────────

class TeacherWithFeatures(nn.Module):
    """
    Wraps a timm ViT teacher and exposes:
      - forward()            → logits (original behaviour)
      - forward_wohead()     → (logits, {"feats": [feat_per_layer]})
      - blocks               → list of transformer blocks
      - get_layers()         → same list
    """

    def __init__(self, model: nn.Module, layers_to_capture: List[int]):
        super().__init__()
        self.model              = model
        self.layers_to_capture = layers_to_capture
        self._feats: Dict[int, torch.Tensor] = {}
        self._hooks = []
        self._register_hooks()

    def _register_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        for idx in self.layers_to_capture:
            block = self.model.blocks[idx]

            def make_hook(i):
                def hook(module, inp, out):
                    # timm blocks return a tensor directly
                    self._feats[i] = out if isinstance(out, torch.Tensor) else out[0]
                return hook

            self._hooks.append(block.register_forward_hook(make_hook(idx)))

    @property
    def blocks(self):
        return self.model.blocks

    def get_layers(self):
        return self.model.blocks

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def forward_wohead(self, x: torch.Tensor):
        self._feats.clear()
        logits = self.model(x) if hasattr(self.model, 'forward') else self(x)
        # return dict keyed by layer index instead of flat list
        feats  = {i: self._feats.get(i, None) for i in self.layers_to_capture}
        return logits, {"feats": feats}

    def extra_repr(self):
        return f"layers_to_capture={self.layers_to_capture}"


class StudentWithFeatures(nn.Module):
    """
    Wraps a torchvision ViT-B/16 (after AlphaGated wrapping) and exposes:
      - forward()        → logits
      - forward_wohead() → (logits, {"feats": [feat_per_layer]})

    We capture the output of each AlphaGatedBlock at the requested
    student layer indices.
    """

    def __init__(self, model: nn.Module, layers_to_capture: List[int]):
        super().__init__()
        self.model              = model
        self.layers_to_capture = layers_to_capture
        self._feats: Dict[int, torch.Tensor] = {}
        self._hooks = []
        self._register_hooks()

    def _register_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        for idx in self.layers_to_capture:
            block = self.model.blocks[idx]

            def make_hook(i):
                def hook(module, inp, out):
                    self._feats[i] = out if isinstance(out, torch.Tensor) else out[0]
                return hook

            self._hooks.append(block.register_forward_hook(make_hook(idx)))

    def refresh_hooks(self):
        """Call after layers are dropped so hooks target only active blocks."""
        self._register_hooks()

    def get_layers(self):
        return list(self.model.blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def forward_wohead(self, x: torch.Tensor):
        self._feats.clear()
        logits = self.model(x) if hasattr(self.model, 'forward') else self(x)
        # return dict keyed by layer index instead of flat list
        feats  = {i: self._feats.get(i, None) for i in self.layers_to_capture}
        return logits, {"feats": feats}


# ─────────────────────────────────────────────
#  SiNGER Distillation Loss Module
# ─────────────────────────────────────────────

class SiNGERDistillation(nn.Module):
    """
    Feature distillation using SiNGER-adapted teacher representations.

    For each monitored layer pair (student layer m_l_stu ↔ teacher layer m_l):

      1. L_KD      : MSE( SimpleAdapter(f_s),  SiNGERAdapter(f_t_patches) )
                     Student learns to match the structured teacher features.

      2. L_outlier : MSE of high-norm patches vs their quantile threshold.
                     Prevents the student from chasing outlier tokens.

      3. L_info    : For intermediate layers — MSE of f_t_next vs
                     block(f_t_singer), preserving forward-pass consistency.
                     For the last layer — Gram-matrix MSE between last and
                     second-to-last SiNGER features (structural coherence).

    Parameters
    ----------
    teacher_model   : TeacherWithFeatures wrapper
    m_layers        : teacher layer indices to distil from
    m_layers_stu    : corresponding student layer indices
    teacher_dim     : teacher hidden dim  (768 for ViT-B)
    student_dim     : student hidden dim  (768 for ViT-B, same arch here)
    rank            : SiNGERAdapter low-rank dimension
    null_threshold  : singular value threshold (relative) in SiNGERAdapter
    outlier_q       : quantile for outlier suppression (e.g. 0.75)
    singer_method   : 'svd' (only option currently)
    feat_weight     : weight on L_KD
    outlier_weight  : weight on L_outlier
    info_weight     : weight on L_info
    """

    def __init__(
        self,
        teacher_model,        # TeacherWithFeatures
        m_layers: List[int],
        m_layers_stu: List[int],
        teacher_dim: int   = 768,
        student_dim: int   = 768,
        rank: int          = 32,
        null_threshold: float  = 0.1,
        outlier_q: float       = 0.75,
        singer_method: str     = 'svd',
        feat_weight: float     = 1.0,
        outlier_weight: float  = 0.0,
        info_weight: float     = 0.5,
    ):
        super().__init__()
        self.m_layers     = m_layers
        self.m_layers_stu = m_layers_stu
        self.outlier_q    = outlier_q
        self.feat_weight    = feat_weight
        self.outlier_weight = outlier_weight
        self.info_weight    = info_weight

        # ── SimpleAdapters: student → teacher space ──────────────
        self.adapter_list = nn.ModuleList([
            SimpleAdapter(student_dim, teacher_dim)
            for _ in m_layers
        ])

        # ── SiNGERAdapters: one per teacher layer ─────────────────
        # Build W = fc2.weight @ fc1.weight for each monitored teacher layer.
        # For the last layer we use its own MLP; for intermediate layers we
        # use the *next* layer's MLP (matching the original SiNGER paper).
        singer_modules = {}
        last_layer = m_layers[-1]
        teacher_blocks = teacher_model.blocks

        for l in m_layers:
            if l == last_layer:
                ref_block = teacher_blocks[l]
            else:
                ref_block = teacher_blocks[l + 1]

            # timm ViT MLP: block.mlp.fc1 / block.mlp.fc2
            W = (ref_block.mlp.fc2.weight @ ref_block.mlp.fc1.weight).t().detach()
            singer_modules[f"{l:03d}"] = SiNGERAdapter(
                W, rank=rank, threshold=null_threshold, method=singer_method
            )

        self.singer_dict = nn.ModuleDict(singer_modules)

    # ── helper ────────────────────────────────────────────────────

    def _apply_singer(self, f_t: torch.Tensor, l: int) -> torch.Tensor:
        """Apply SiNGER only to patch tokens; preserve CLS."""
        cls, patch = f_t[:, :1], f_t[:, 1:]
        patch_singer = self.singer_dict[f"{l:03d}"](patch)
        return torch.cat([cls, patch_singer], dim=1)

    # ── main ──────────────────────────────────────────────────────

    def forward(
        self,
        student_feats: List[torch.Tensor],
        teacher_feats: List[torch.Tensor],
        teacher_model,
    ):
        loss_kd      = torch.tensor(0.0, device=student_feats[0].device)
        loss_outlier = torch.tensor(0.0, device=student_feats[0].device)
        loss_info    = torch.tensor(0.0, device=student_feats[0].device)
        inter_feat   = None

        for idx, (m_l_stu, m_l) in enumerate(zip(self.m_layers_stu, self.m_layers)):

            f_s = student_feats[idx]
            f_t = teacher_feats[idx]
            if f_s is None or f_t is None:
                continue

            # L_KD
            f_t_singer      = self._apply_singer(f_t, m_l)
            proj_f_s_norm = F.normalize(
                self.adapter_list[idx](f_s),
                dim=-1
            )
            f_t_singer_norm = F.normalize(f_t_singer, dim=-1)
            loss_kd         = loss_kd + F.mse_loss(proj_f_s_norm, f_t_singer_norm)

            # L_outlier
            patch_norms = f_t_singer[:, 1:].norm(dim=-1)
            q_thresh    = torch.quantile(patch_norms, self.outlier_q, dim=1, keepdim=True).detach()
            mask        = patch_norms > q_thresh
            outlier_n   = patch_norms[mask]
            target_n    = q_thresh.expand_as(patch_norms)[mask]
            if outlier_n.numel() > 0:
                loss_outlier = loss_outlier + F.mse_loss(outlier_n, target_n)

            # L_info
            is_last = (m_l == self.m_layers[-1])
            if not is_last:
                teacher_model.blocks[m_l + 1].eval()
                with torch.no_grad():
                    f_t_next        = teacher_model.blocks[m_l + 1].forward(f_t)
                f_t_singer_next = teacher_model.blocks[m_l + 1].forward(f_t_singer)
                loss_info       = loss_info + F.mse_loss(
                    F.normalize(f_t_next,        dim=-1),
                    F.normalize(f_t_singer_next, dim=-1),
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

def remap_singer_layers(singer_distill, student_model, student_wrapped=None):
    active_indices = sorted([
        m.layer_idx for m in student_model.blocks
        if isinstance(m, AlphaGatedBlock) and m.active
    ])
    if not active_indices:
        return

    m_layers     = singer_distill.m_layers      # teacher layers, fixed
    m_layers_stu = singer_distill.m_layers_stu  # current student layers
    n_pairs      = len(m_layers)

    # ── optimal monotonic assignment ─────────────────────────────
    # We need to pick n_pairs indices from active_indices (in order)
    # such that sum of |student[i] - teacher[i]| is minimized
    # This is solved with DP over active_indices

    n_active = len(active_indices)

    if n_active < n_pairs:
        # fewer active layers than pairs — allow reuse of last active
        # pad active_indices with last element
        active_indices = active_indices + [active_indices[-1]] * (n_pairs - n_active)
        n_active = len(active_indices)

    # dp[i][j] = min cost to assign first i teacher layers
    #            using active_indices[0..j] with last pick = active_indices[j]
    INF = float('inf')
    dp   = [[INF] * n_active for _ in range(n_pairs)]
    prev = [[-1]  * n_active for _ in range(n_pairs)]

    # base case: first teacher layer paired with each possible active layer
    for j in range(n_active):
        dp[0][j] = abs(active_indices[j] - m_layers[0])

    # fill DP — each subsequent teacher layer must pick a strictly later active index
    for i in range(1, n_pairs):
        for j in range(i, n_active):  # j >= i ensures enough indices remain
            for k in range(i - 1, j):  # k < j (monotonic)
                cost = dp[i-1][k] + abs(active_indices[j] - m_layers[i])
                if cost < dp[i][j]:
                    dp[i][j]   = cost
                    prev[i][j] = k

    # backtrack to find best assignment
    # find best last position
    best_last = min(range(n_pairs - 1, n_active), key=lambda j: dp[n_pairs-1][j])

    assignment = [-1] * n_pairs
    j = best_last
    for i in range(n_pairs - 1, -1, -1):
        assignment[i] = active_indices[j]
        j = prev[i][j]

    new_stu_layers = assignment

    # ── log changes ──────────────────────────────────────────────
    changed = (new_stu_layers != list(m_layers_stu))
    if changed:
        for t, old, new in zip(m_layers, m_layers_stu, new_stu_layers):
            if old != new:
                log.info(f"SiNGER: teacher {t} → student {old} → {new}")
        singer_distill.m_layers_stu = new_stu_layers
        log.info(f"SiNGER: m_layers     = {singer_distill.m_layers}")
        log.info(f"SiNGER: m_layers_stu = {singer_distill.m_layers_stu}")

        if student_wrapped is not None:
            student_wrapped.layers_to_capture = list(set(new_stu_layers))
            student_wrapped.refresh_hooks()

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
        log.info(f"  ✂  Layer {self.layer_idx} dropped  (alpha={self.alpha.item():.4f})")

    def extra_repr(self):
        return (f"idx={self.layer_idx}, alpha={self.alpha.item():.4f}, "
                f"active={self.active}")


# ─────────────────────────────────────────────
#  2.  Model helpers
# ─────────────────────────────────────────────

def wrap_vit_with_alpha_gates(model: nn.Module, init_alpha: float = 0.9) -> nn.Module:
    layers = list(model.blocks.children())
    model.blocks = nn.Sequential(*[
        AlphaGatedBlock(blk, idx, init_alpha) for idx, blk in enumerate(layers)
    ])
    log.info(f"Wrapped {len(layers)} blocks with AlphaGatedBlock.")
    return model


def replace_head_for_cifar100(model: nn.Module, num_classes: int = 100) -> nn.Module:
    in_features = model.head.in_features
    model.head = nn.Linear(in_features, num_classes)
    log.info(f"Head replaced: {in_features} → {num_classes} classes")
    return model


def freeze_backbone(model: nn.Module) -> None:
    for name, p in model.named_parameters():
        p.requires_grad = "alpha_raw" in name or name.startswith("head.")
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info(f"[Phase 1] Backbone frozen — trainable params: {n:,}")


def unfreeze_backbone(model: nn.Module) -> None:
    for p in model.parameters():
        p.requires_grad = True
    for m in model.blocks:
        if isinstance(m, AlphaGatedBlock) and not m.active:
            for p in m.parameters():
                p.requires_grad = False
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info(f"[Phase 2] Backbone unfrozen — trainable params: {n:,}")


# ─────────────────────────────────────────────
#  3.  Phase Controller
# ─────────────────────────────────────────────

class PhaseController:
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

    def record_epoch(self, epoch: int) -> bool:
        if self.phase == self.PHASE2:
            return False
        self._alpha_history.append(self._snapshot())
        if epoch < self.min_discovery_epochs:
            log.info(f"[PhaseController] Phase 1 | epoch {epoch} | "
                     f"waiting ({epoch}/{self.min_discovery_epochs})")
            return False
        if len(self._alpha_history) < self.stability_window:
            log.info(f"[PhaseController] Phase 1 | epoch {epoch} | "
                     f"filling window ({len(self._alpha_history)}/{self.stability_window})")
            return False
        min_len = min(len(s) for s in self._alpha_history)
        stacked = torch.stack([s[:min_len] for s in self._alpha_history])
        max_std = stacked.std(dim=0).max().item()
        log.info(f"[PhaseController] Phase 1 | epoch {epoch} | "
                 f"max_std={max_std:.5f} (eps={self.stability_eps})")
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

    def _snapshot(self) -> torch.Tensor:
        return torch.stack([
            m.alpha.detach().cpu()
            for m in self.model.blocks
            if isinstance(m, AlphaGatedBlock) and m.active
        ])

    def _trigger_phase2(self, epoch: int):
        self.phase            = self.PHASE2
        self.transition_epoch = epoch
        active = sum(1 for m in self.model.blocks
                     if isinstance(m, AlphaGatedBlock) and m.active)
        log.info(f"\n{'='*62}\n"
                 f"  ★  AUTO-TRANSITION → Phase 2 @ epoch {epoch}\n"
                 f"     Active layers: {active}\n"
                 f"{'='*62}\n")


# ─────────────────────────────────────────────
#  4.  Progressive Layer Pruner
# ─────────────────────────────────────────────

class ProgressiveLayerPruner:
    def __init__(
        self,
        model: nn.Module,
        threshold: float          = 0.10,
        check_every: int          = 100,
        min_layers: int           = 4,
        phase_controller: Optional["PhaseController"] = None,
    ):
        self.model       = model
        self.threshold   = threshold
        self.check_every = check_every
        self.min_layers  = min_layers
        self.pc          = phase_controller
        self.drop_history: list = []

    def _effective_threshold(self) -> float:
        if self.pc is not None and self.pc.is_finetuning:
            return self.pc.phase2_threshold
        return self.threshold

    def step(self, global_step: int):
        if global_step % self.check_every != 0:
            return
        active_blocks = [m for m in self.model.blocks
                         if isinstance(m, AlphaGatedBlock) and m.active]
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
        for m in self.model.blocks:
            if isinstance(m, AlphaGatedBlock):
                a       = m.alpha.item()
                bar_len = int(a * 20)
                bar     = "█" * bar_len + "░" * (20 - bar_len)
                status  = "active " if m.active else "DROPPED"
                rows.append(f"  Layer {m.layer_idx:>2d} │ {bar} │ α={a:.4f} │ {status}")
        return "\n".join(rows)

    def summary(self):
        active = sum(1 for m in self.model.blocks
                     if isinstance(m, AlphaGatedBlock) and m.active)
        log.info(f"Active layers remaining : {active}")
        log.info(f"Drop history            : {self.drop_history}")


# ─────────────────────────────────────────────
#  5.  Data loaders
# ─────────────────────────────────────────────

def get_cifar100_loaders(
    data_dir: str    = "./data",
    batch_size: int  = 128,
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
    train_ds = datasets.CIFAR100(data_dir, train=True,  transform=train_tf, download=True)
    val_ds   = datasets.CIFAR100(data_dir, train=False, transform=val_tf,   download=True)
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                   num_workers=num_workers, pin_memory=True, drop_last=True),
        DataLoader(val_ds,   batch_size=batch_size * 2, shuffle=False,
                   num_workers=num_workers, pin_memory=True),
    )


# ─────────────────────────────────────────────
#  6.  Teacher loading
# ─────────────────────────────────────────────

def load_teacher(
    checkpoint_path: str,
    device: torch.device,
    layers_to_capture: List[int],
) -> TeacherWithFeatures:
    log.info(f"Loading teacher from: {checkpoint_path}")
    ckpt    = torch.load(checkpoint_path, map_location=device)
    base    = timm.create_model("vit_large_patch16_224", pretrained=True, num_classes=100)
    state_dict = ckpt.get('state_dict', ckpt)
    base.load_state_dict(state_dict)
    teacher = TeacherWithFeatures(base, layers_to_capture)
    teacher.to(device).eval()
    for p in teacher.parameters():
        p.requires_grad = False
    n = sum(p.numel() for p in teacher.parameters()) / 1e6
    log.info(f"Teacher loaded ({n:.1f}M params), capturing layers {layers_to_capture}")
    return teacher


# ─────────────────────────────────────────────
#  7.  Optimiser helpers
# ─────────────────────────────────────────────

def build_optimizer(
    model: nn.Module,
    singer_distill: Optional[nn.Module] = None,
    lr: float            = 1e-4,
    alpha_lr: float      = 1e-3,
    singer_lr: float     = 1e-4,
    weight_decay: float  = 1e-2,
) -> AdamW:
    alpha_params, head_params, backbone_params = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "alpha_raw" in name:
            alpha_params.append(p)
        elif "head" in name:
            head_params.append(p)
        else:
            backbone_params.append(p)

    param_groups = [
        {"params": backbone_params, "lr": lr,       "weight_decay": weight_decay},
        {"params": head_params,     "lr": lr,       "weight_decay": weight_decay},
        {"params": alpha_params,    "lr": alpha_lr, "weight_decay": 0.0},
    ]

    # SiNGER adapters get their own lr group
    if singer_distill is not None:
        singer_params = [p for p in singer_distill.parameters() if p.requires_grad]
        if singer_params:
            param_groups.append(
                {"params": singer_params, "lr": singer_lr, "weight_decay": weight_decay}
            )
            log.info(f"  SiNGER params added to optimizer: {len(singer_params)} tensors")

    log.info(f"Optimizer | backbone={len(backbone_params)}, head={len(head_params)}, "
             f"alpha={len(alpha_params)} params")
    return AdamW(param_groups)


def rebuild_optimizer_for_phase2(
    model: nn.Module,
    old_optimizer: AdamW,
    singer_distill: Optional[nn.Module] = None,
    lr: float            = 1e-4,
    alpha_lr: float      = 1e-3,
    singer_lr: float     = 1e-4,
    weight_decay: float  = 1e-2,
) -> AdamW:
    old_state = {}
    for group in old_optimizer.param_groups:
        for p in group["params"]:
            if p in old_optimizer.state:
                old_state[p.data_ptr()] = old_optimizer.state[p]

    new_opt = build_optimizer(model, singer_distill, lr, alpha_lr, singer_lr, weight_decay)
    for group in new_opt.param_groups:
        for p in group["params"]:
            ptr = p.data_ptr()
            if ptr in old_state:
                new_opt.state[p] = old_state[ptr]

    log.info("[Phase 2] Optimizer rebuilt — Adam state preserved where available.")
    return new_opt


# ─────────────────────────────────────────────
#  8.  Training loop (single epoch)
# ─────────────────────────────────────────────

def train_one_epoch(
    student_wrapped: StudentWithFeatures,
    loader: DataLoader,
    optimizer: AdamW,
    pruner: ProgressiveLayerPruner,
    device: torch.device,
    epoch: int,
    global_step: int,
    alpha_reg: float,
    phase_label: str                             = "discovery",
    teacher: Optional[TeacherWithFeatures]       = None,
    singer_distill: Optional[SiNGERDistillation] = None,
    ce_weight: float                             = 1.0,
    singer_weight: float                         = 1.0,
    label_smoothing: float                       = 0.1,
    mixup_fn = None,
) -> tuple:
    student_wrapped.train()
    if singer_distill is not None:
        singer_distill.train()

    total_loss = correct = total = 0

    for step, (imgs, labels) in enumerate(loader):
        imgs, labels = imgs.to(device), labels.to(device)
        hard_labels = labels.clone()
        clean_images = imgs.clone()

        # ── Forward (student) ─────────────────────────────────────
        if mixup_fn is not None:
            imgs, labels = mixup_fn(imgs, labels)
            # labels is now [B, 100] soft targets — use soft CE
            student_logits, student_feat_dict = student_wrapped.forward_wohead(imgs)
            ce_loss = -torch.sum(
                F.log_softmax(student_logits, dim=-1) * labels, dim=-1
            ).mean()
        else:
            student_logits, student_feat_dict = student_wrapped.forward_wohead(imgs)
            ce_loss = F.cross_entropy(
                student_logits, labels, label_smoothing=label_smoothing
            )

        # ── SiNGER distillation loss ──────────────────────────────
        singer_loss = torch.tensor(0.0, device=device)
        singer_breakdown = {}
        if teacher is not None and singer_distill is not None and phase_label == "finetuning":
            with torch.no_grad():
                _, teacher_feat_dict = teacher.forward_wohead(clean_images)

            # fetch student feats using current (possibly remapped) m_layers_stu
            student_feats_singer = [
                student_feat_dict["feats"].get(l) for l in singer_distill.m_layers_stu
            ]

            teacher_feats_singer = [
                teacher_feat_dict["feats"].get(l) for l in singer_distill.m_layers
            ]

            singer_breakdown = singer_distill(
                student_feats_singer,
                teacher_feats_singer,
                teacher,
            )
            singer_loss = singer_breakdown["loss_singer_total"]
        else:
            singer_loss      = torch.tensor(0.0, device=device)
            singer_breakdown = {}

        # ── Alpha L1 regularisation ───────────────────────────────
        active = [
            m.alpha for m in student_wrapped.model.blocks
            if isinstance(m, AlphaGatedBlock) and m.active
        ]

        if len(active) > 0:
            active_alphas = torch.stack(active)
            reg = active_alphas.mean() + (active_alphas * (1 - active_alphas)).mean()
        else:
            reg = torch.tensor(0.0, device=device)

        loss = ce_weight * ce_loss + singer_weight * singer_loss + alpha_reg * reg

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(
            list(student_wrapped.parameters()) +
            (list(singer_distill.parameters()) if singer_distill else []),
            max_norm=1.0
        )
        optimizer.step()

        # Clamp alpha_raw for numerical stability
        with torch.no_grad():
            for m in student_wrapped.model.blocks:
                if isinstance(m, AlphaGatedBlock) and m.active:
                    m.alpha_raw.clamp_(-6.0, 6.0)

        total_loss += loss.item()
        if mixup_fn is None:
            correct += student_logits.argmax(1).eq(labels).sum().item()
        else:
            # use hard labels for display (labels.argmax when soft)
            correct += student_logits.argmax(1).eq(hard_labels).sum().item()
        total      += labels.size(0)
        global_step += 1
        pruner.step(global_step)

        if singer_distill is not None :
            remap_singer_layers(singer_distill, student_wrapped.model,student_wrapped)

        if step % 50 == 0:
            active = sum(1 for m in student_wrapped.model.blocks
                         if isinstance(m, AlphaGatedBlock) and m.active)
            kd_v  = singer_breakdown.get("loss_kd",      torch.tensor(0.0)).item()
            out_v = singer_breakdown.get("loss_outlier",  torch.tensor(0.0)).item()
            inf_v = singer_breakdown.get("loss_info",     torch.tensor(0.0)).item()
            log.info(
                f"[{phase_label}] Epoch {epoch} | step {step}/{len(loader)} | "
                f"loss={loss.item():.4f} "
                f"ce={ce_loss.item():.4f} "
                f"singer={singer_loss.item():.4f} "
                f"(kd={kd_v:.4f} out={out_v:.4f} inf={inf_v:.4f}) | "
                f"active_layers={active}"
            )

    return total_loss / len(loader), 100.0 * correct / total, global_step


# ─────────────────────────────────────────────
#  9.  Evaluation
# ─────────────────────────────────────────────

@torch.no_grad()
def evaluate(
    student_wrapped: StudentWithFeatures,
    loader: DataLoader,
    device: torch.device,
) -> tuple:
    student_wrapped.eval()
    total_loss = correct = total = 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        logits      = student_wrapped(imgs)
        total_loss += F.cross_entropy(logits, labels, reduction="sum").item()
        correct    += logits.argmax(1).eq(labels).sum().item()
        total      += labels.size(0)
    return total_loss / total, 100.0 * correct / total


# ─────────────────────────────────────────────
#  10.  Main
# ─────────────────────────────────────────────

def  main(
    # ── data ──────────────────────────────────────────────────────
    data_dir: str        = "./data",
    batch_size: int      = 64,
    num_workers: int     = 4,
    # ── model ─────────────────────────────────────────────────────
    init_alpha: float    = (1 - 1e-2),
    # ── SiNGER distillation ───────────────────────────────────────
    singer_m_layers: List[int] = None,   # teacher layers; None → auto (every 3rd)
    singer_rank: int           = 32,
    singer_null_threshold: float = 0.1,
    singer_outlier_q: float    = 0.75,
    singer_feat_weight: float  = 1.0,
    singer_outlier_weight: float = 0.0,
    singer_info_weight: float  = 0.5,
    singer_weight: float       = 1.0,    # global weight on total SiNGER loss
    ce_weight: float           = 1.0,
    label_smoothing: float     = 0.1,
    singer_lr: float           = 1e-4,
    # ── Phase 1: discovery ────────────────────────────────────────
    alpha_reg_p1: float       = 0.1,
    alpha_threshold_p1: float = 0.20,
    min_discovery_epochs: int = 5,
    stability_window: int     = 4,
    stability_eps: float      = 0.001,
    # ── Phase 2: fine-tuning ──────────────────────────────────────
    alpha_reg_p2: float       = 0.0,
    alpha_threshold_p2: float = 0.05,
    # ── pruning ───────────────────────────────────────────────────
    prune_check_every: int = 100,
    min_layers: int        = 4,
    # ── optimiser ─────────────────────────────────────────────────
    lr: float              = 2e-5,
    alpha_lr: float        = 0.03,
    weight_decay: float    = 1e-2,
    # ── schedule ──────────────────────────────────────────────────
    epochs: int            = 40,
    warmup_epochs: int     = 2,
    # ── misc ──────────────────────────────────────────────────────
    device_str: str        = "cuda:1",
    save_path: str         = "vit_cifar100_singer_pruned.pt",
    log_file: str          = "logs/training_singer.log",
    # ── teacher checkpoint (required for SiNGER) ──────────────────
    teacher_checkpoint: Optional[str] = None,
):
    setup_logging(log_file=log_file)
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device}")

    log.info(f"===== CONFIGURATION =====")

    # ── data ──────────────────────────────────────
    log.info(f"data_dir: {data_dir}")
    log.info(f"batch_size: {batch_size}")
    log.info(f"num_workers: {num_workers}")

    # ── model ─────────────────────────────────────
    log.info(f"init_alpha: {init_alpha}")

    # ── SiNGER distillation ───────────────────────
    log.info(f"singer_m_layers: {singer_m_layers}")
    log.info(f"singer_rank: {singer_rank}")
    log.info(f"singer_null_threshold: {singer_null_threshold}")
    log.info(f"singer_outlier_q: {singer_outlier_q}")
    log.info(f"singer_feat_weight: {singer_feat_weight}")
    log.info(f"singer_outlier_weight: {singer_outlier_weight}")
    log.info(f"singer_info_weight: {singer_info_weight}")
    log.info(f"singer_weight: {singer_weight}")
    log.info(f"ce_weight: {ce_weight}")
    log.info(f"label_smoothing: {label_smoothing}")
    log.info(f"singer_lr: {singer_lr}")

    # ── Phase 1: discovery ────────────────────────
    log.info(f"alpha_reg_p1: {alpha_reg_p1}")
    log.info(f"alpha_threshold_p1: {alpha_threshold_p1}")
    log.info(f"min_discovery_epochs: {min_discovery_epochs}")
    log.info(f"stability_window: {stability_window}")
    log.info(f"stability_eps: {stability_eps}")

    # ── Phase 2: fine-tuning ──────────────────────
    log.info(f"alpha_reg_p2: {alpha_reg_p2}")
    log.info(f"alpha_threshold_p2: {alpha_threshold_p2}")

    # ── pruning ───────────────────────────────────
    log.info(f"prune_check_every: {prune_check_every}")
    log.info(f"min_layers: {min_layers}")

    # ── optimiser ─────────────────────────────────
    log.info(f"lr: {lr}")
    log.info(f"alpha_lr: {alpha_lr}")
    log.info(f"weight_decay: {weight_decay}")

    # ── schedule ──────────────────────────────────
    log.info(f"epochs: {epochs}")
    log.info(f"warmup_epochs: {warmup_epochs}")

    # ── misc ──────────────────────────────────────
    log.info(f"device_str: {device_str}")
    log.info(f"save_path: {save_path}")
    log.info(f"log_file: {log_file}")

    # ── teacher checkpoint ────────────────────────
    log.info(f"teacher_checkpoint: {teacher_checkpoint}")

    log.info(f"==========================")

    # ── Build & wrap student ───────────────────────────────────────
    log.info("Loading pretrained Timm ViT-L/16 student …")
    raw_student = timm.create_model(
        "vit_large_patch16_224",
        pretrained=True,
        num_classes=100,
    )
    raw_student = wrap_vit_with_alpha_gates(raw_student, init_alpha=init_alpha)
    raw_student = raw_student.to(device)

    n_teacher_layers = 24   # ViT-L/16 has 24 blocks

    # ── Decide which layers to distil ─────────────────────────────
    if singer_m_layers is None:
        # Every 4th layer for 24-layer model, always including the last
        singer_m_layers = list(range(3, n_teacher_layers, 4))   # [3,7,11,15,19,23]
        if (n_teacher_layers - 1) not in singer_m_layers:
            singer_m_layers.append(n_teacher_layers - 1)
    log.info(f"SiNGER teacher layers: {singer_m_layers}")

    # Student layers are 1:1 mapped (same architecture)
    singer_m_layers_stu = singer_m_layers[:]

    # ── Load teacher ──────────────────────────────────────────────
    if teacher_checkpoint is None:
        raise ValueError("teacher_checkpoint must be provided for SiNGER distillation.")
    teacher = load_teacher(teacher_checkpoint, device, singer_m_layers)

    # ── Wrap student for feature extraction ───────────────────────
    student = StudentWithFeatures(raw_student, singer_m_layers_stu)

    # ── Build SiNGER distillation module ──────────────────────────
    teacher_dim = 1024  # ViT-B hidden dim
    student_dim = 1024

    singer_distill = SiNGERDistillation(
        teacher_model     = teacher,
        m_layers          = singer_m_layers,
        m_layers_stu      = singer_m_layers_stu,
        teacher_dim       = teacher_dim,
        student_dim       = student_dim,
        rank              = singer_rank,
        null_threshold    = singer_null_threshold,
        outlier_q         = singer_outlier_q,
        feat_weight    = singer_feat_weight,
        outlier_weight    = singer_outlier_weight,
        info_weight       = singer_info_weight,
    ).to(device)

    total_singer_params = sum(p.numel() for p in singer_distill.parameters()) / 1e6
    log.info(f"SiNGER extra params: {total_singer_params:.2f}M")

    # ── Phase 1: freeze backbone ───────────────────────────────────
    freeze_backbone(raw_student)

    # ── Data ───────────────────────────────────────────────────────
    train_loader, val_loader = get_cifar100_loaders(data_dir, batch_size, num_workers)

    mixup_fn = Mixup(
        mixup_alpha  = 0.2,   # ← softer blend
        cutmix_alpha = 0.2,   # ← softer cut
        prob         = 0.3,   # ← only 50% of batches are mixed
        switch_prob  = 0.5,
        label_smoothing = label_smoothing,
        num_classes  = 100,
    )

    # ── Optimiser ─────────────────────────────────────────────────
    optimizer = build_optimizer(
        raw_student, singer_distill,
        lr=lr, alpha_lr=alpha_lr, singer_lr=singer_lr, weight_decay=weight_decay
    )

    # ── Controllers ────────────────────────────────────────────────
    pc = PhaseController(
        raw_student,
        min_discovery_epochs = min_discovery_epochs,
        stability_window     = stability_window,
        stability_eps        = stability_eps,
        phase2_alpha_reg     = alpha_reg_p2,
        phase2_threshold     = alpha_threshold_p2,
    )
    pruner = ProgressiveLayerPruner(
        raw_student,
        threshold        = alpha_threshold_p1,
        check_every      = prune_check_every,
        min_layers       = min_layers,
        phase_controller = pc,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, epochs - warmup_epochs))

    # ── Training loop ──────────────────────────────────────────────
    global_step = 0
    best_acc    = 0.0
    alpha_reg   = alpha_reg_p1

    for epoch in range(1, epochs + 1):

        # Linear LR warmup
        if epoch <= warmup_epochs:
            factor = epoch / warmup_epochs
            for pg in optimizer.param_groups:
                base = alpha_lr if pg["weight_decay"] == 0.0 else lr
                pg["lr"] = base * factor

        phase_label = pc.phase
        train_loss, train_acc, global_step = train_one_epoch(
            student_wrapped = student,
            loader          = train_loader,
            optimizer       = optimizer,
            pruner          = pruner,
            device          = device,
            epoch           = epoch,
            global_step     = global_step,
            alpha_reg       = alpha_reg,
            phase_label     = phase_label,
            teacher         = teacher,
            singer_distill  = singer_distill,
            ce_weight       = ce_weight,
            singer_weight   = singer_weight,
            label_smoothing = label_smoothing,
            mixup_fn=mixup_fn,
        )

        if epoch > warmup_epochs:
            scheduler.step()

        val_loss, val_acc = evaluate(student, val_loader, device)

        log.info(
            f"[{phase_label}][Epoch {epoch:>3d}/{epochs}]  "
            f"train_loss={train_loss:.4f}  train_acc={train_acc:.2f}%  "
            f"val_loss={val_loss:.4f}  val_acc={val_acc:.2f}%"
        )
        log.info("Alpha table:\n" + pruner.alpha_table())

        # ── Phase 1 → 2 transition ─────────────────────────────────
        just_transitioned = pc.record_epoch(epoch)
        if just_transitioned:
            unfreeze_backbone(raw_student)
            # Refresh hooks because dropping layers may shift indices
            student.refresh_hooks()
            optimizer = rebuild_optimizer_for_phase2(
                raw_student, optimizer,
                singer_distill = singer_distill,
                lr=lr, alpha_lr=alpha_lr, singer_lr=singer_lr, weight_decay=weight_decay,
            )
            remaining = max(1, epochs - epoch)
            scheduler = CosineAnnealingLR(optimizer, T_max=remaining)
            alpha_reg = alpha_reg_p2
            
        # ── Checkpoint ────────────────────────────────────────────
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(
                {
                    "epoch":             epoch,
                    "phase":             pc.phase,
                    "transition_epoch":  pc.transition_epoch,
                    "model_state":       raw_student.state_dict(),
                    "singer_state":      singer_distill.state_dict(),
                    "optimizer_state":   optimizer.state_dict(),
                    "val_acc":           val_acc,
                    "drop_history":      pruner.drop_history,
                    "singer_m_layers":   singer_m_layers,
                },
                save_path,
            )
            log.info(f"  ✔  Best saved → {save_path}  (val_acc={val_acc:.2f}%)")

    pruner.summary()
    log.info(f"Done.  Best val acc={best_acc:.2f}%  "
             f"| Transition epoch={pc.transition_epoch}")


if __name__ == "__main__":
    main(
        teacher_checkpoint=(
            "/home/gourish/work/ishan/fast-differential-privacy/examples/poolformer/logs/vit_base_20260418_214349/best_model.pth"
        ),
        singer_m_layers    = None,  # distil from 6 teacher layers
        singer_rank        = 48,
        singer_weight      = 5,
        ce_weight          = 1.0,
        epochs             = 50,
        batch_size         = 64,
        device_str         = "cuda:0",
        log_file           = "logs/training_Singer31.log",
        save_path          = "vit_cifar100_singer_pruned9.pt",
    )