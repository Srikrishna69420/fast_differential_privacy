"""
JointEnViT — Task 2
====================
Combines alpha-gate progressive pruning (from vit_cifar100_train.py)
with EnViT early-exit + exit-aware structured dropout, trained jointly.

Design
------
  - Backbone: timm ViT wrapped with AlphaGatedBlock (same as pruning code)
  - Exit classifiers: placed at a fixed subset of layers
  - THREE loss components trained simultaneously:

    L_total = L_envit          (EnViT CE + self-distillation, weighted)
            + λ_bimodal * bimodal_reg   (push alpha → 0 or 1)
            + λ_budget  * budget_pressure  (penalize total "on-ness")

  - Progressive pruning runs in the background via ProgressiveLayerPruner
  - When a layer is dropped mid-training, its exit (if any) is DEACTIVATED
    and the remaining exits renumber automatically at the next forward call.

Key difference from running the two separately
-----------------------------------------------
  Joint training lets the alpha gates and the exit classifiers co-adapt:
  - Layers that are about to be pruned receive less gradient from the
    distillation loss (because their corresponding exit is penalised by
    structured dropout), making the pruning decision more stable.
  - Exit classifiers at early layers strengthen the feature quality at
    those layers, giving the pruner a better signal about which later
    layers are truly redundant.

Usage
-----
  model = JointEnViT(
      timm_model_name = "vit_large_patch16_224",
      pretrained      = True,
      num_classes     = 100,
  )
  # training step:
  loss, exit_logits, exit_masks = model(imgs, labels)
  # pruning step (call every N steps):
  model.pruner.step(global_step)
  # inference:
  logits, exit_idx = model(imgs)
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


# ── re-used building blocks ───────────────────────────────────────────────────

class AlphaGatedBlock(nn.Module):
    def __init__(self, block: nn.Module, layer_idx: int, init_alpha: float = 0.9):
        super().__init__()
        self.block     = block
        self.layer_idx = layer_idx
        self.active    = True
        logit          = math.log(init_alpha / (1.0 - init_alpha))
        self.alpha_raw = nn.Parameter(torch.tensor(logit))

    @property
    def alpha(self):
        return torch.sigmoid(self.alpha_raw)

    def forward(self, x):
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
    def __init__(self, hidden_size, num_classes, mlp=True):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        if mlp:
            self.head = nn.Sequential(
                nn.Linear(hidden_size, hidden_size // 2),
                nn.GELU(),
                nn.Linear(hidden_size // 2, num_classes),
            )
        else:
            self.head = nn.Linear(hidden_size, num_classes)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.head(self.norm(h[:, 0, :]))


class ProgressiveLayerPruner:
    """Identical logic to the pruning script's pruner."""

    def __init__(
        self,
        model,
        threshold:   float = 0.5,
        check_every: int   = 100,
        min_layers:  int   = 4,
        min_gap:     float = 0.10,
        min_std:     float = 0.10,
        cooldown:    int   = 300,
    ):
        self.model        = model
        self.threshold    = threshold
        self.check_every  = check_every
        self.min_layers   = min_layers
        self.min_gap      = min_gap
        self.min_std      = min_std
        self.cooldown     = cooldown
        self.drop_history = []
        self._last_drop   = -cooldown

    def step(self, global_step: int) -> bool:
        if global_step % self.check_every != 0:
            return False

        active = [b for b in self.model.blocks
                  if isinstance(b, AlphaGatedBlock) and b.active]
        if len(active) <= self.min_layers:
            return False
        if (global_step - self._last_drop) < self.cooldown:
            return False

        alphas   = torch.tensor([b.alpha.item() for b in active])
        mean_a   = alphas.mean().item()
        std_a    = alphas.std().item()
        weakest  = active[alphas.argmin().item()]
        weak_a   = weakest.alpha.item()

        if std_a < self.min_std:
            return False
        if weak_a >= self.threshold * mean_a:
            return False
        if (mean_a - weak_a) < self.min_gap:
            return False

        self._last_drop = global_step
        self.drop_history.append((global_step, weakest.layer_idx, weak_a))
        weakest.drop()

        # Notify the model to deactivate the exit at this layer (if any)
        self.model._on_layer_dropped(weakest.layer_idx)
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

# ── main model ────────────────────────────────────────────────────────────────

class JointEnViT(nn.Module):
    """
    Joint pruning + early-exit ViT.

    Parameters
    ----------
    timm_model_name  : any timm ViT
    pretrained       : load ImageNet weights
    num_classes      : downstream classes
    exit_every       : initial exit placement (every N layers)
    init_alpha       : starting alpha for all gates
    p_max            : max structured dropout prob (EnViT Eq.10)
    alpha            : distillation weight (EnViT)
    temperature      : KD temperature
    exit_threshold   : confidence threshold for inference
    lambda_bimodal   : weight of bimodal regularisation on alphas
    lambda_budget    : weight of budget pressure regularisation
    target_keep      : target fraction of active layers (budget pressure)
    pruner_kwargs    : passed directly to ProgressiveLayerPruner
    """

    def __init__(
        self,
        timm_model_name: str   = "vit_base_patch16_224",
        pretrained:      bool  = True,
        num_classes:     int   = 100,
        exit_every:      int   = 2,
        init_alpha:      float = 0.9,
        p_max:           float = 0.3,
        alpha:           float = 0.5,
        temperature:     float = 4.0,
        exit_threshold:  float = 0.5,
        lambda_bimodal:  float = 0.1,
        lambda_budget:   float = 0.5,
        target_keep:     float = 0.7,
        pruner_kwargs:   dict  = None,
    ):
        super().__init__()
        self.num_classes    = num_classes
        self.alpha          = alpha
        self.temperature    = temperature
        self.exit_threshold = exit_threshold
        self.lambda_bimodal = lambda_bimodal
        self.lambda_budget  = lambda_budget
        self.target_keep    = target_keep

        # ---- backbone ----
        base = timm.create_model(timm_model_name, pretrained=pretrained,
                                 num_classes=num_classes)
        # Replace head for num_classes (timm may have 1000-class head)
        if base.head.out_features != num_classes:
            base.head = nn.Linear(base.head.in_features, num_classes)

        # Wrap every block with an alpha gate
        layers = list(base.blocks.children())
        base.blocks = nn.Sequential(
            *[AlphaGatedBlock(blk, idx, init_alpha) for idx, blk in enumerate(layers)]
        )
        self.backbone   = base
        self.blocks     = base.blocks
        self.num_layers = len(self.blocks)
        self.hidden_size = base.embed_dim

        # ---- initial exit placement (at active layers) ----
        self._exit_every = exit_every
        self._p_max      = p_max
        self._rebuild_exits()   # sets self.exit_layers, self.M, self.classifiers,
                                # self.layer_dropout_probs

        # ---- pruner ----
        pkw = pruner_kwargs or {}
        self.pruner = ProgressiveLayerPruner(self, **pkw)

    # ------------------------------------------------------------------
    # exit management — called whenever topology changes
    # ------------------------------------------------------------------

    def _active_idxs(self) -> list:
        return [i for i, b in enumerate(self.blocks)
                if isinstance(b, AlphaGatedBlock) and b.active]

    def _rebuild_exits(self):
        """
        Re-compute exit_layers and rebuild classifiers list.
        Called at init and after every layer drop.
        Preserves classifiers for exits that survive.
        """
        active = self._active_idxs()
        n      = len(active)

        # Place exits at every exit_every-th active layer; always include last
        candidates = active[self._exit_every - 1 :: self._exit_every]
        last       = active[-1] if active else 0
        if last not in candidates:
            candidates.append(last)
        new_exits = sorted(candidates)

        # Carry over existing classifiers where exit_layer matches
        old_map = {}
        if hasattr(self, "_exit_to_classifier"):
            old_map = self._exit_to_classifier   # {layer_idx → ExitClassifier}

        # Infer current device from backbone so new classifiers land on the
        # right device whether called at init (CPU) or mid-training (GPU).
        try:
            current_device = next(self.backbone.parameters()).device
        except StopIteration:
            current_device = torch.device("cpu")

        new_classifiers = nn.ModuleList()
        new_map = {}
        for ell in new_exits:
            if ell in old_map:
                clf = old_map[ell]
            else:
                clf = ExitClassifier(self.hidden_size, self.num_classes).to(current_device)
            new_classifiers.append(clf)
            new_map[ell] = clf

        self.exit_layers         = new_exits
        self.M                   = len(new_exits)
        self.classifiers         = new_classifiers
        self._exit_to_classifier = new_map
        self.layer_dropout_probs = self._compute_dropout_probs(self._p_max)

    def _on_layer_dropped(self, layer_idx: int):
        """
        Called by ProgressiveLayerPruner after a drop.
        If the dropped layer had an exit, remove it and rebuild.
        """
        if layer_idx in self.exit_layers:
            print(f"[JointEnViT] Exit at dropped layer {layer_idx} deactivated. Rebuilding exits.")
            self._rebuild_exits()
        else:
            # Dropout probs change (fewer active layers → segments shift)
            self.layer_dropout_probs = self._compute_dropout_probs(self._p_max)

    def _compute_dropout_probs(self, p_max: float) -> list:
        probs  = [0.0] * self.num_layers
        active = self._active_idxs()
        for ell in range(self.num_layers):
            if ell not in active:
                probs[ell] = 0.0
                continue
            j = next((idx for idx, s in enumerate(self.exit_layers) if ell <= s),
                     self.M - 1)
            probs[ell] = 0.0 if j == 0 else (j / max(self.M - 1, 1)) * p_max
        return probs

    # ------------------------------------------------------------------
    # embedding / norm helpers
    # ------------------------------------------------------------------

    def _embed(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone.patch_embed(x)
        x = self.backbone._pos_embed(x)
        x = self.backbone.patch_drop(x)
        x = self.backbone.norm_pre(x)
        return x

    def _final_norm(self, h: torch.Tensor) -> torch.Tensor:
        return self.backbone.norm(h)

    # ------------------------------------------------------------------
    # alpha regularisation loss
    # ------------------------------------------------------------------

    def alpha_reg_loss(self) -> torch.Tensor:
        """
        Bimodal pressure + budget pressure on active alpha gates.
        Returned as a scalar tensor (with grad) to add to the main loss.
        """
        device = next(self.parameters()).device
        active_alphas = torch.stack([
            b.alpha for b in self.blocks
            if isinstance(b, AlphaGatedBlock) and b.active
        ])
        if active_alphas.numel() == 0:
            return torch.zeros(1, device=device)

        bimodal  = (active_alphas * (1.0 - active_alphas)).mean()
        budget   = F.relu(active_alphas.mean() - self.target_keep) ** 2

        return self.lambda_bimodal * bimodal + self.lambda_budget * budget

    # ------------------------------------------------------------------
    # training forward
    # ------------------------------------------------------------------

    def forward_train(self, pixel_values: torch.Tensor, labels: torch.Tensor):
        B      = pixel_values.size(0)
        device = pixel_values.device

        hidden = self._embed(pixel_values)

        # Sample per-layer structured dropout masks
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

            # block handles inactive (pruned) layers as identity
            if remain_idx.numel() == 0:
                pass
            elif drop_idx.numel() == 0:
                hidden = block(hidden)
            else:
                r_h    = block(hidden[remain_idx])
                merged = hidden.clone()
                merged[remain_idx] = r_h
                hidden = merged

            if ell in self.exit_layers:
                exit_j           = self.exit_layers.index(ell)
                exit_remain_mask = ~layer_masks[ell]
                remain_for_exit  = exit_remain_mask.nonzero(as_tuple=True)[0]

                if remain_for_exit.numel() > 0:
                    h_n    = self._final_norm(hidden[remain_for_exit])
                    logits = self.classifiers[exit_j](h_n)
                else:
                    logits = torch.zeros(0, self.num_classes, device=device)

                exit_logits.append(logits)
                exit_masks.append(exit_remain_mask)

        # Teacher soft labels from full model
        full_logits = self.classifiers[-1](self._final_norm(hidden))
        soft_labels = F.softmax(full_logits / self.temperature, dim=-1)

        # EnViT loss
        envit_loss  = torch.tensor(0.0, device=device)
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

            envit_loss  = envit_loss + weight * loss_j
            valid_exits += 1

        if valid_exits > 0:
            envit_loss = envit_loss / valid_exits

        # Alpha regularisation
        reg_loss = self.alpha_reg_loss()

        total_loss = envit_loss + reg_loss

        return total_loss, exit_logits, exit_masks, {
            "envit_loss": envit_loss.item(),
            "reg_loss":   reg_loss.item(),
            "active_layers": len(self._active_idxs()),
            "num_exits":  self.M,
        }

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
            hidden = block(hidden)   # identity if dropped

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

    def describe(self) -> str:
        active = self._active_idxs()
        lines = [
            f"JointEnViT",
            f"  Total layers  : {self.num_layers}",
            f"  Active layers : {active}  ({len(active)} remaining)",
            f"  Exit layers   : {self.exit_layers}",
            f"  M (exits)     : {self.M}",
            f"  Drop history  : {self.pruner.drop_history}",
        ]
        return "\n".join(lines)
