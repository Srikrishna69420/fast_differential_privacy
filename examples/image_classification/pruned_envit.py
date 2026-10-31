"""
PrunedEnViT — Task 1
=====================
Load a checkpoint from the alpha-gate pruning pipeline and add early-exit
classifiers on top.  The pruned backbone is frozen; only the exit
classifiers are trained.

Usage
-----
  from models.pruned_envit import PrunedEnViT

  model = PrunedEnViT.from_pruning_checkpoint(
      ckpt_path   = "checkpoints/phase2_best_layers_9.pt",
      arch        = "vit_large_patch16_224",
      num_classes = 100,
      exit_every_n_layers = 2,   # among ACTIVE layers only
  )
  loss, exit_logits, exit_masks = model(imgs, labels)  # train
  logits, exit_idx              = model(imgs)           # inference
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

# Re-use AlphaGatedBlock definition from the pruning script
# (copied here so this file is self-contained)

class AlphaGatedBlock(nn.Module):
    """Residual wrapper: out = (1-α)*x + α*block(x). Dropped → identity."""

    def __init__(self, block: nn.Module, layer_idx: int, init_alpha: float = 0.9):
        super().__init__()
        self.block     = block
        self.layer_idx = layer_idx
        self.active    = True
        logit          = math.log(init_alpha / (1.0 - init_alpha))
        self.alpha_raw = nn.Parameter(torch.tensor(logit))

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


class ExitClassifier(nn.Module):
    """LayerNorm + Linear head on the CLS token."""

    def __init__(self, hidden_size: int, num_classes: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.head = nn.Linear(hidden_size, num_classes)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.head(self.norm(h[:, 0, :]))


class PrunedEnViT(nn.Module):
    """
    Early-exit ViT on top of a pruned (alpha-gated) backbone.

    The backbone's active/dropped state is preserved from the checkpoint.
    Exit classifiers are placed only at ACTIVE layers.

    Parameters
    ----------
    backbone        : timm ViT with AlphaGatedBlock wrapping (already loaded)
    num_classes     : number of output classes
    exit_layer_idxs : 0-based indices into backbone.blocks that carry exits.
                      If None, automatically placed at every `exit_every`-th
                      active layer.
    exit_every      : place exits at every N-th active layer (ignored if
                      exit_layer_idxs is provided)
    p_max, alpha, temperature, exit_threshold : EnViT hyperparams
    freeze_backbone : if True, backbone weights are frozen (default True)
    """

    def __init__(
        self,
        backbone:         nn.Module,
        num_classes:      int   = 100,
        exit_layer_idxs:  Optional[list] = None,
        exit_every:       int   = 2,
        p_max:            float = 0.3,
        alpha:            float = 0.5,
        temperature:      float = 4.0,
        exit_threshold:   float = 0.5,
        freeze_backbone:  bool  = True,
    ):
        super().__init__()
        self.num_classes     = num_classes
        self.alpha           = alpha
        self.temperature     = temperature
        self.exit_threshold  = exit_threshold

        self.backbone = backbone
        self.blocks   = backbone.blocks         # Sequential[AlphaGatedBlock]
        self.num_layers = len(self.blocks)

        # ---- identify active blocks ----
        self.active_idxs = [
            i for i, blk in enumerate(self.blocks)
            if isinstance(blk, AlphaGatedBlock) and blk.active
        ]

        # ---- decide exit placement ----
        if exit_layer_idxs is not None:
            # Validate: exits must be at active layers
            for idx in exit_layer_idxs:
                assert idx in self.active_idxs, \
                    f"Exit at layer {idx} but that layer is pruned (inactive)."
            self.exit_layers = sorted(exit_layer_idxs)
        else:
            # Every `exit_every`-th active layer; always include the last one
            candidates = self.active_idxs[exit_every - 1 :: exit_every]
            last = self.active_idxs[-1]
            if last not in candidates:
                candidates.append(last)
            self.exit_layers = sorted(candidates)

        self.M = len(self.exit_layers)

        # ---- exit classifiers ----
        hidden_size = backbone.embed_dim
        self.hidden_size = hidden_size
        self.classifiers = nn.ModuleList([
            ExitClassifier(hidden_size, num_classes)
            for _ in range(self.M)
        ])

        # ---- per-layer structured dropout probs (EnViT Eq.10) ----
        # Only active layers participate; dropped layers are always passthrough
        self.layer_dropout_probs = self._compute_dropout_probs(p_max)

        # ---- optionally freeze backbone ----
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

    # ------------------------------------------------------------------
    # class method: build from pruning checkpoint
    # ------------------------------------------------------------------

    @classmethod
    def from_pruning_checkpoint(
        cls,
        ckpt_path:   str,
        arch:        str   = "vit_large_patch16_224",
        num_classes: int   = 100,
        exit_every:  int   = 2,
        p_max:       float = 0.3,
        alpha:       float = 0.5,
        temperature: float = 4.0,
        exit_threshold: float = 0.5,
        freeze_backbone: bool = True,
        device:      str   = "cpu",
    ) -> "PrunedEnViT":
        """
        Rebuilds the alpha-gated backbone from a pruning checkpoint and
        wraps it with early-exit classifiers.
        """
        # 1. Build bare timm model
        base = timm.create_model(arch, pretrained=False, num_classes=num_classes)

        # 2. Wrap blocks with AlphaGatedBlock (same as pruning script)
        layers = list(base.blocks.children())
        base.blocks = nn.Sequential(
            *[AlphaGatedBlock(blk, idx) for idx, blk in enumerate(layers)]
        )

        # 3. Load state dict
        ckpt = torch.load(ckpt_path, map_location=device)
        state = ckpt.get("model_state", ckpt)
        acc = ckpt.get("val_acc",ckpt)
        base.load_state_dict(state, strict=True)

        # 4. Reconstruct dropped state from alpha values
        #    (The checkpoint saves alpha_raw; blocks with alpha < 0.05 are dead)
        #    Alternatively, if drop_history is saved we can use that directly.
        drop_history = ckpt.get("drop_history", [])
        dropped_idxs = {entry[1] for entry in drop_history}  # entry = (step, layer_idx, alpha)

        for blk in base.blocks:
            if isinstance(blk, AlphaGatedBlock):
                if blk.layer_idx in dropped_idxs or blk.alpha.item() < 0.05:
                    blk.active = False
                    for p in blk.block.parameters():
                        p.requires_grad = False
                    blk.alpha_raw.requires_grad = False

        active_count = sum(1 for b in base.blocks
                           if isinstance(b, AlphaGatedBlock) and b.active)
        print(f"[PrunedEnViT] Loaded checkpoint: {active_count}/{len(layers)} layers active")
        print(f"[PrunedEnViT] Dropped layers: {sorted(dropped_idxs)}")
        print(f"[PrunedEnViT] val_acc: {acc}")

        base = base.to(device)

        return cls(
            backbone        = base,
            num_classes     = num_classes,
            exit_every      = exit_every,
            p_max           = p_max,
            alpha           = alpha,
            temperature     = temperature,
            exit_threshold  = exit_threshold,
            freeze_backbone = freeze_backbone,
        )

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _compute_dropout_probs(self, p_max: float) -> list:
        """
        Eq. 10, but only counting ACTIVE layers.
        Dropped layers always get p=0 (they are already identity ops).
        """
        probs = [0.0] * self.num_layers

        # Map: exit_layers[j] → which segment index j this layer belongs to
        for ell in range(self.num_layers):
            if ell not in self.active_idxs:
                probs[ell] = 0.0   # dropped → always passthrough, no mask needed
                continue
            # Find segment: first exit_layer >= ell
            j = next((idx for idx, s in enumerate(self.exit_layers) if ell <= s),
                     self.M - 1)
            probs[ell] = 0.0 if j == 0 else (j / (self.M - 1)) * p_max

        return probs

    def _embed(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone.patch_embed(x)
        x = self.backbone._pos_embed(x)
        x = self.backbone.patch_drop(x)
        x = self.backbone.norm_pre(x)
        return x

    def _final_norm(self, h: torch.Tensor) -> torch.Tensor:
        return self.backbone.norm(h)

    # ------------------------------------------------------------------
    # training forward
    # ------------------------------------------------------------------

    def forward_train(self, pixel_values: torch.Tensor, labels: torch.Tensor):
        B      = pixel_values.size(0)
        device = pixel_values.device

        hidden = self._embed(pixel_values)   # (B, seq_len, H)

        # Sample per-layer structured dropout masks
        # Dropped layers: mask is always False (never skip — they are identity)
        layer_masks = []
        for ell in range(self.num_layers):
            p = self.layer_dropout_probs[ell]
            if p > 0.0:
                mask = torch.bernoulli(torch.full((B,), p, device=device)).bool()
            else:
                mask = torch.zeros(B, dtype=torch.bool, device=device)
            layer_masks.append(mask)

        exit_logits = []
        exit_masks  = []

        for ell, block in enumerate(self.blocks):
            m          = layer_masks[ell]
            remain_idx = (~m).nonzero(as_tuple=True)[0]
            drop_idx   = m.nonzero(as_tuple=True)[0]

            # AlphaGatedBlock handles inactive (dropped) layers as identity
            if remain_idx.numel() == 0:
                pass
            elif drop_idx.numel() == 0:
                hidden = block(hidden)
            else:
                r_h = block(hidden[remain_idx])
                merged = hidden.clone()
                merged[remain_idx] = r_h
                hidden = merged

            if ell in self.exit_layers:
                exit_j           = self.exit_layers.index(ell)
                exit_remain_mask = ~layer_masks[ell]
                remain_for_exit  = exit_remain_mask.nonzero(as_tuple=True)[0]

                if remain_for_exit.numel() > 0:
                    h_normed = self._final_norm(hidden[remain_for_exit])
                    logits   = self.classifiers[exit_j](h_normed)
                else:
                    logits = torch.zeros(0, self.num_classes, device=device)

                exit_logits.append(logits)
                exit_masks.append(exit_remain_mask)

        # Teacher: full model soft labels for all B samples
        full_logits = self.classifiers[-1](self._final_norm(hidden))
        soft_labels = F.softmax(full_logits / self.temperature, dim=-1)

        total_loss  = torch.tensor(0.0, device=device)
        valid_exits = 0

        for j in range(self.M):
            p_j    = self.layer_dropout_probs[self.exit_layers[j]]
            weight = 1.0 / max(1.0 - p_j, 1e-6)

            remain_idx = exit_masks[j].nonzero(as_tuple=True)[0]
            if remain_idx.numel() == 0:
                continue

            logits_j  = exit_logits[j]
            labels_j  = labels[remain_idx]
            loss_hard = F.cross_entropy(logits_j, labels_j)

            if j < self.M - 1:
                soft_j       = soft_labels[remain_idx]
                student_log  = F.log_softmax(logits_j / self.temperature, dim=-1)
                loss_distill = (self.temperature ** 2) * F.kl_div(
                    student_log, soft_j, reduction="batchmean"
                )
                loss_j = (1 - self.alpha) * loss_hard + self.alpha * loss_distill
            else:
                loss_j = loss_hard

            total_loss  = total_loss + weight * loss_j
            valid_exits += 1

        if valid_exits > 0:
            total_loss = total_loss / valid_exits

        return total_loss, exit_logits, exit_masks

    # ------------------------------------------------------------------
    # inference forward
    # ------------------------------------------------------------------

    @torch.no_grad()
    def forward_inference(
        self,
        pixel_values: torch.Tensor,
        threshold:    Optional[float] = None,
    ):
        if threshold is None:
            threshold = self.exit_threshold

        B      = pixel_values.size(0)
        device = pixel_values.device

        hidden         = self._embed(pixel_values)
        pending        = torch.ones(B, dtype=torch.bool, device=device)
        final_logits   = torch.zeros(B, self.num_classes, device=device)
        final_exit_idx = torch.full((B,), self.M - 1, dtype=torch.long, device=device)

        exit_ptr = 0

        for ell, block in enumerate(self.blocks):
            if not pending.any():
                break
            # Dropped blocks are AlphaGatedBlock with active=False → identity, cheap
            hidden = block(hidden)

            if exit_ptr < self.M and ell == self.exit_layers[exit_ptr]:
                h          = self._final_norm(hidden)
                logits     = self.classifiers[exit_ptr](h)
                confidence = F.softmax(logits, dim=-1).max(dim=-1).values

                should_exit = (confidence > threshold) & pending
                if should_exit.any():
                    idx = should_exit.nonzero(as_tuple=True)[0]
                    final_logits[idx]   = logits[idx]
                    final_exit_idx[idx] = exit_ptr
                    pending[idx]        = False

                exit_ptr += 1

        if pending.any():
            idx  = pending.nonzero(as_tuple=True)[0]
            h    = self._final_norm(hidden)
            logits_last = self.classifiers[-1](h)
            final_logits[idx]   = logits_last[idx]
            final_exit_idx[idx] = self.M - 1

        return final_logits, final_exit_idx

    # ------------------------------------------------------------------
    # standard forward
    # ------------------------------------------------------------------

    def forward(
        self,
        pixel_values: torch.Tensor,
        labels:       Optional[torch.Tensor] = None,
        threshold:    Optional[float] = None,
    ):
        if self.training and labels is not None:
            return self.forward_train(pixel_values, labels)
        return self.forward_inference(pixel_values, threshold)

    # ------------------------------------------------------------------
    # utility
    # ------------------------------------------------------------------

    def describe(self):
        lines = [
            f"PrunedEnViT — {self.num_layers} total blocks",
            f"  Active layers : {self.active_idxs}",
            f"  Exit layers   : {self.exit_layers}",
            f"  M (exits)     : {self.M}",
            f"  Dropout probs : {[f'{p:.3f}' for p in self.layer_dropout_probs]}",
        ]
        return "\n".join(lines)