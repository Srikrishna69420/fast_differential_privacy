"""
EnViT: Enhancing the Performance of Early-Exit Vision Transformers
via Exit-Aware Structured Dropout-Enabled Self-Distillation

Paper: https://ojs.aaai.org/index.php/AAAI/article/view/39225
AAAI 2026 — Dong et al., Huazhong University of Science and Technology

Backbone: timm vit_base_patch16_224
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from typing import Optional


# ---------------------------------------------------------------------------
# Exit classifier head
# ---------------------------------------------------------------------------

class ExitClassifier(nn.Module):
    """Linear classifier head attached to an intermediate ViT layer."""

    def __init__(self, hidden_size: int, num_classes: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.head = nn.Linear(hidden_size, num_classes)

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        # hidden_state: (B, seq_len, hidden_size)
        # Use CLS token (index 0) — timm ViT uses num_prefix_tokens=1
        cls_token = hidden_state[:, 0, :]
        return self.head(self.norm(cls_token))


# ---------------------------------------------------------------------------
# EnViT (timm backbone)
# ---------------------------------------------------------------------------

class EnViT(nn.Module):
    """
    Early-exit Vision Transformer with exit-aware structured dropout
    and self-distillation (EnViT).

    Backbone: timm vit_base_patch16_224 (or any timm ViT).

    Architecture:
        - M classifiers placed at exit_layers (every other layer by default)
        - The LAST classifier is always at the final layer (full model)

    Training:
        - Sample-level per-layer Bernoulli dropout masks → virtual sub-models
        - Final exit (full model) provides soft labels as teacher
        - Loss = (1/M) * sum_j [ (1/(1-p_j)) * ((1-α)*CE + α*KL) ]

    Inference:
        - No dropout; samples exit when confidence > threshold
        - Returns (logits, exit_layer_index) per sample
    """

    def __init__(
        self,
        timm_model_name: str = "vit_base_patch16_224",
        pretrained: bool = True,
        num_classes: int = 100,
        exit_every_n_layers: int = 2,
        p_max: float = 0.3,
        alpha: float = 0.5,
        temperature: float = 4.0,
        exit_threshold: float = 0.5,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.alpha = alpha
        self.temperature = temperature
        self.exit_threshold = exit_threshold

        # ---- backbone (timm) ----
        # num_classes=0 removes the original head; we attach our own classifiers
        self.backbone = timm.create_model(
            timm_model_name,
            pretrained=pretrained,
            num_classes=0,   # removes head, forward_features returns tokens
        )

        self.hidden_size = self.backbone.embed_dim
        self.blocks = self.backbone.blocks          # nn.Sequential of transformer blocks
        self.num_layers = len(self.blocks)          # L (12 for ViT-B)

        # ---- exit layer indices (0-indexed into self.blocks) ----
        # e.g. for L=12, exit_every=2: [1, 3, 5, 7, 9, 11]
        candidate = list(range(exit_every_n_layers - 1, self.num_layers - 1, exit_every_n_layers))
        final = self.num_layers - 1
        if final not in candidate:
            candidate.append(final)
        self.exit_layers = sorted(candidate)
        # self.exit_layers = [1, 2, 3, 7, 9, 11]
        self.M = len(self.exit_layers)

        # ---- exit classifiers ----
        self.classifiers = nn.ModuleList([
            ExitClassifier(self.hidden_size, num_classes)
            for _ in range(self.M)
        ])

        # ---- per-layer structured dropout probabilities (Eq. 10) ----
        self.layer_dropout_probs = self._compute_dropout_probs(p_max)

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _compute_dropout_probs(self, p_max: float) -> list:
        """
        Eq. 10: layers in segment j get probability (j-1)/(M-1) * p_max.
        Segment 0 (up to first exit) always gets p=0.
        """
        probs = [0.0] * self.num_layers
        for ell in range(self.num_layers):
            j = next((idx for idx, s in enumerate(self.exit_layers) if ell <= s), self.M - 1)
            probs[ell] = 0.0 if j == 0 else (j / (self.M - 1)) * p_max
        return probs

    def _embed(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Replicate timm ViT embedding: patch_embed → pos_embed → patch_drop → norm_pre."""
        x = self.backbone.patch_embed(pixel_values)
        x = self.backbone._pos_embed(x)
        x = self.backbone.patch_drop(x)
        x = self.backbone.norm_pre(x)
        return x

    def _final_norm(self, hidden: torch.Tensor) -> torch.Tensor:
        """Apply the backbone's final LayerNorm (timm: self.backbone.norm)."""
        return self.backbone.norm(hidden)

    # ------------------------------------------------------------------
    # training forward
    # ------------------------------------------------------------------

    def forward_train(self, pixel_values: torch.Tensor, labels: torch.Tensor):
        """
        Training pass with exit-aware structured dropout (Sec. 3 of paper).

        Returns:
            loss        – scalar
            exit_logits – list of M tensors, shape (B_remain, num_classes)
            exit_masks  – list of M bool tensors, shape (B,)
        """
        B = pixel_values.size(0)
        device = pixel_values.device

        hidden_states = self._embed(pixel_values)   # (B, seq_len, H)

        # Sample per-layer binary dropout masks: True → skip this layer
        layer_masks = []
        for ell in range(self.num_layers):
            p = self.layer_dropout_probs[ell]
            if p > 0.0:
                mask = torch.bernoulli(torch.full((B,), p, device=device)).bool()
            else:
                mask = torch.zeros(B, dtype=torch.bool, device=device)
            layer_masks.append(mask)

        exit_logits: list[torch.Tensor] = []
        exit_masks:  list[torch.Tensor] = []

        for ell, block in enumerate(self.blocks):
            m = layer_masks[ell]                              # (B,) True=skip
            remain_idx = (~m).nonzero(as_tuple=True)[0]
            drop_idx   = m.nonzero(as_tuple=True)[0]

            if remain_idx.numel() == 0:
                pass  # all skipped — passthrough
            elif drop_idx.numel() == 0:
                hidden_states = block(hidden_states)          # all go through
            else:
                remain_h = hidden_states[remain_idx]
                remain_h = block(remain_h)
                merged = torch.empty_like(hidden_states)
                merged[remain_idx] = remain_h
                merged[drop_idx]   = hidden_states[drop_idx]  # passthrough for dropped
                hidden_states = merged

            # Collect exit logits at each exit layer
            if ell in self.exit_layers:
                exit_j = self.exit_layers.index(ell)
                exit_remain_mask = ~layer_masks[ell]          # (B,) True=remaining
                remain_for_exit  = exit_remain_mask.nonzero(as_tuple=True)[0]

                if remain_for_exit.numel() > 0:
                    # Apply backbone norm at ALL exits (matches inference exactly)
                    h_normed = self._final_norm(hidden_states[remain_for_exit])
                    logits = self.classifiers[exit_j](h_normed)
                else:
                    logits = torch.zeros(0, self.num_classes, device=device)

                exit_logits.append(logits)
                exit_masks.append(exit_remain_mask)

        # ---- teacher soft labels: full model on ALL samples (Eq. 11) ----
        # _final_norm applied here for the full batch (exit_logits[-1] only
        # covers the subset that wasn't dropped at the last exit layer)
        full_logits = self.classifiers[-1](self._final_norm(hidden_states))  # (B, C)
        soft_labels   = F.softmax(full_logits / self.temperature, dim=-1)

        # ---- compute combined loss (Eqs. 13–17) ----
        total_loss  = torch.tensor(0.0, device=device)
        valid_exits = 0

        for j in range(self.M):
            p_j    = self.layer_dropout_probs[self.exit_layers[j]]
            weight = 1.0 / max(1.0 - p_j, 1e-6)

            remain_idx = exit_masks[j].nonzero(as_tuple=True)[0]
            if remain_idx.numel() == 0:
                continue

            logits_j = exit_logits[j]               # (B_r, C)
            labels_j = labels[remain_idx]            # (B_r,)
            loss_hard = F.cross_entropy(logits_j, labels_j)

            if j < self.M - 1:
                soft_j        = soft_labels[remain_idx]
                student_log   = F.log_softmax(logits_j / self.temperature, dim=-1)
                loss_distill  = (self.temperature ** 2) * F.kl_div(
                    student_log, soft_j, reduction="batchmean"
                )
                loss_j = (1 - self.alpha) * loss_hard + self.alpha * loss_distill
            else:
                loss_j = loss_hard   # final exit: CE only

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
        threshold: Optional[float] = None,
    ):
        """
        Adaptive early-exit inference.

        Returns:
            final_logits  – (B, num_classes)
            final_exit_idx – (B,) which exit index was used per sample
        """
        if threshold is None:
            threshold = self.exit_threshold

        B = pixel_values.size(0)
        device = pixel_values.device

        hidden_states  = self._embed(pixel_values)
        pending        = torch.ones(B, dtype=torch.bool, device=device)
        final_logits   = torch.zeros(B, self.num_classes, device=device)
        final_exit_idx = torch.full((B,), self.M - 1, dtype=torch.long, device=device)

        exit_ptr = 0

        for ell, block in enumerate(self.blocks):
            if not pending.any():
                break

            hidden_states = block(hidden_states)

            if ell == self.exit_layers[exit_ptr]:
                classifier = self.classifiers[exit_ptr]

                # Apply norm only at last exit (earlier exits use raw hidden in train,
                # but for inference we apply norm for all for best accuracy)
                h = self._final_norm(hidden_states)
                logits     = classifier(h)
                confidence = F.softmax(logits, dim=-1).max(dim=-1).values

                should_exit = (confidence > threshold) & pending
                if should_exit.any():
                    idx = should_exit.nonzero(as_tuple=True)[0]
                    final_logits[idx]   = logits[idx]
                    final_exit_idx[idx] = exit_ptr
                    pending[idx]        = False

                exit_ptr += 1
                if exit_ptr >= self.M:
                    break

        # Remaining samples → last exit
        if pending.any():
            idx            = pending.nonzero(as_tuple=True)[0]
            h              = self._final_norm(hidden_states)
            logits_last    = self.classifiers[-1](h)
            final_logits[idx]   = logits_last[idx]
            final_exit_idx[idx] = self.M - 1

        return final_logits, final_exit_idx

    # ------------------------------------------------------------------
    # standard forward
    # ------------------------------------------------------------------

    def forward(
        self,
        pixel_values: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        threshold: Optional[float] = None,
    ):
        if self.training and labels is not None:
            return self.forward_train(pixel_values, labels)
        return self.forward_inference(pixel_values, threshold)