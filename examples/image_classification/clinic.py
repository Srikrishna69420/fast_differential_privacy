"""
SLM Fine-tuning with Alpha-Gated Progressive Layer Pruning
+ Optional SiNGER Feature Distillation on Banking77
=====================================================================

TWO-PHASE TRAINING STRATEGY
-----------------------------
Phase 1  — ACCURACY FIRST
  • Full fine-tuning of BERT on Banking77 until the model converges.
  • Alpha gates are present but alpha_reg is set very low so layers
    are NOT dropped yet. The goal is a strong starting checkpoint.
  • SiNGER is NOT active in Phase 1.

Phase 2  — STRUCTURED PRUNING
  • Loads the Phase-1 checkpoint and begins progressive layer dropping
    using the alpha gates.
  • SiNGER distillation is optionally added to maintain accuracy while
    pruning (controlled by `use_singer` flag).
  • Alpha L1 regularisation is turned up to push weak layers toward 0.

RUN WITHOUT SINGER (pure alpha-gate pruning):
  python slm_banking77_train.py --mode phase1
  python slm_banking77_train.py --mode phase2 --no_singer

RUN WITH SINGER (distillation-guided pruning):
  python slm_banking77_train.py --mode phase1
  python slm_banking77_train.py --mode phase2 --teacher_checkpoint <path>

You can also run both phases back-to-back:
  python slm_banking77_train.py --mode both --teacher_checkpoint <path>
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
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

# ── transformers & datasets ───────────────────────────────────────────────────
from datasets import load_dataset
from transformers import AutoTokenizer, BertForSequenceClassification, BertConfig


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
#  Alpha-Gated Transformer Block (Adapted for HF)
# ══════════════════════════════════════════════════════════════════════════════

class AlphaGatedBlock(nn.Module):
    """
    Residual wrapper for HF BERT blocks: out = x + sigmoid(alpha_raw) * block(x)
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

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs):
        if not self.active:
            return (hidden_states,)
        
        a = self.alpha
        outputs = self.block(hidden_states, *args, **kwargs)
        # BERT layers return a tuple: (layer_output, optional_attention, ...)
        out_hidden = (1 - a) * hidden_states + a * outputs[0]
        
        if len(outputs) > 1:
            return (out_hidden,) + outputs[1:]
        return (out_hidden,)

    def drop(self):
        self.active = False
        for p in self.block.parameters():
            p.requires_grad = False
        self.alpha_raw.requires_grad = False
        log.info(
            f"  ✂  Layer {self.layer_idx} dropped  "
            f"(alpha={self.alpha.item():.4f})"
        )


def wrap_slm_with_alpha_gates(model: nn.Module, init_alpha: float = 0.9) -> nn.Module:
    layers = list(model.bert.encoder.layer.children())
    model.bert.encoder.layer = nn.ModuleList(
        [AlphaGatedBlock(blk, idx, init_alpha) for idx, blk in enumerate(layers)]
    )
    log.info(f"Wrapped {len(layers)} BERT blocks with AlphaGatedBlock.")
    return model


def count_active(model: nn.Module) -> int:
    return sum(
        1 for m in model.bert.encoder.layer
        if isinstance(m, AlphaGatedBlock) and m.active
    )


# ══════════════════════════════════════════════════════════════════════════════
#  Progressive Layer Pruner
# ══════════════════════════════════════════════════════════════════════════════

class ProgressiveLayerPruner:
    def __init__(
        self,
        model:        nn.Module,
        threshold:    float = 0.5,
        check_every:  int   = 100,
        min_layers:   int   = 4,
        min_gap:      float = 0.10,
        min_std:      float = 0.10,
        cooldown:     int   = 300,
    ):
        self.model        = model
        self.threshold    = threshold
        self.check_every  = check_every
        self.min_layers   = min_layers
        self.min_gap      = min_gap
        self.min_std      = min_std
        self.cooldown     = cooldown
        self.drop_history = []
        self._last_drop_step: int = -cooldown

    def step(self, global_step: int) -> bool:
        if global_step % self.check_every != 0:
            return False

        active_blocks = [
            m for m in self.model.bert.encoder.layer
            if isinstance(m, AlphaGatedBlock) and m.active
        ]

        if len(active_blocks) <= self.min_layers:
            return False
        if (global_step - self._last_drop_step) < self.cooldown:
            return False

        alphas = torch.tensor([m.alpha.item() for m in active_blocks], dtype=torch.float32)
        mean_alpha    = alphas.mean().item()
        std_alpha     = alphas.std().item()
        weakest_block = active_blocks[alphas.argmin().item()]
        weakest_alpha = weakest_block.alpha.item()

        if std_alpha < self.min_std:
            return False
        if weakest_alpha >= self.threshold * mean_alpha:
            return False
        if (mean_alpha - weakest_alpha) < self.min_gap:
            return False

        self._last_drop_step = global_step
        self.drop_history.append((global_step, weakest_block.layer_idx, weakest_alpha))
        weakest_block.drop()
        log.info(
            f"[pruner] step={global_step}  DROP layer {weakest_block.layer_idx}  "
            f"alpha={weakest_alpha:.4f}  mean={mean_alpha:.4f}  "
            f"std={std_alpha:.4f}  remaining={len(active_blocks) - 1}"
        )
        return True

    def alpha_table(self) -> str:
        rows = []
        for m in self.model.bert.encoder.layer:
            if isinstance(m, AlphaGatedBlock):
                a       = m.alpha.item()
                bar_len = int(a * 20)
                bar     = "█" * bar_len + "░" * (20 - bar_len)
                status  = "active " if m.active else "DROPPED"
                rows.append(f"  Layer {m.layer_idx:>2d} │ {bar} │ α={a:.4f} │ {status}")
        return "\n".join(rows)

    def summary(self):
        log.info(f"Active layers remaining : {count_active(self.model)}")
        log.info(f"Drop history            : {self.drop_history}")


# ══════════════════════════════════════════════════════════════════════════════
#  SiNGER Components
# ══════════════════════════════════════════════════════════════════════════════

class SiNGERAdapter(nn.Module):
    def __init__(self, W: torch.Tensor, rank: int = 32, threshold: float = 0.1):
        super().__init__()
        with torch.no_grad():
            U, S, Vh   = torch.linalg.svd(W.float(), full_matrices=False)
            s_norm     = S / (S[0] + 1e-8)
            keep       = (s_norm > threshold) & (torch.arange(len(S), device=S.device) < rank)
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
        h   = x @ self.Vh.T
        h   = h * self.scale.unsqueeze(0).unsqueeze(0)
        out = h @ self.U.T
        return out


class SimpleAdapter(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim, bias=False)
        nn.init.orthogonal_(self.proj.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class TeacherWithFeatures(nn.Module):
    def __init__(self, model: nn.Module, layers_to_capture: List[int]):
        super().__init__()
        self.model             = model
        self.layers_to_capture = layers_to_capture
        self._feats: Dict[int, torch.Tensor] = {}
        self._hooks            = []
        self._register_hooks()

    def _register_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        
        for idx in self.layers_to_capture:
            block = self.model.bert.encoder.layer[idx]
            def make_hook(i):
                def hook(module, inp, out):
                    self._feats[i] = out[0] if isinstance(out, tuple) else out
                return hook
            self._hooks.append(block.register_forward_hook(make_hook(idx)))

    @property
    def blocks(self):
        return self.model.bert.encoder.layer

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask)

    def forward_wohead(self, input_ids, attention_mask):
        self._feats.clear()
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        feats  = {i: self._feats.get(i) for i in self.layers_to_capture}
        return outputs.logits, {"feats": feats}


class StudentWithFeatures(nn.Module):
    def __init__(self, model: nn.Module, layers_to_capture: List[int]):
        super().__init__()
        self.model             = model
        self.layers_to_capture = layers_to_capture
        self._feats: Dict[int, torch.Tensor] = {}
        self._hooks            = []
        self._register_hooks()

    def _register_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        
        for idx in self.layers_to_capture:
            if idx < len(self.model.bert.encoder.layer):
                block = self.model.bert.encoder.layer[idx]
                def make_hook(i):
                    def hook(module, inp, out):
                        self._feats[i] = out[0] if isinstance(out, tuple) else out
                    return hook
                self._hooks.append(block.register_forward_hook(make_hook(idx)))

    def refresh_hooks(self):
        self._register_hooks()

    def get_layers(self):
        return list(self.model.bert.encoder.layer)

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask)

    def forward_wohead(self, input_ids, attention_mask):
        self._feats.clear()
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        feats  = {i: self._feats.get(i) for i in self.layers_to_capture}
        return outputs.logits, {"feats": feats}


class SiNGERDistillation(nn.Module):
    def __init__(
        self,
        teacher_model,
        m_layers: List[int],
        m_layers_stu: List[int],
        teacher_dim: int        = 768,
        student_dim: int        = 768,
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

        self.adapter_list = nn.ModuleList([
            SimpleAdapter(student_dim, teacher_dim) for _ in m_layers
        ])

        singer_modules = {}
        last_layer     = m_layers[-1]
        teacher_blocks = teacher_model.blocks

        for l in m_layers:
            ref_block = teacher_blocks[l] if l == last_layer else teacher_blocks[l + 1]
            # BERT intermediate vs output dense layers:
            W = (
                ref_block.output.dense.weight @ ref_block.intermediate.dense.weight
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
        device       = next(f for f in student_feats if f is not None).device
        loss_kd      = torch.zeros(1, device=device)
        loss_outlier = torch.zeros(1, device=device)
        loss_info    = torch.zeros(1, device=device)
        inter_feat   = None

        for idx, (m_l_stu, m_l) in enumerate(zip(self.m_layers_stu, self.m_layers)):
            f_s = student_feats[idx]
            f_t = teacher_feats[idx]
            if f_s is None or f_t is None:
                continue

            f_t_singer = self._apply_singer(f_t, m_l)
            proj_norm  = F.normalize(self.adapter_list[idx](f_s), dim=-1)
            tgt_norm   = F.normalize(f_t_singer, dim=-1)
            loss_kd    = loss_kd + F.mse_loss(proj_norm, tgt_norm)

            patch_norms = f_t_singer[:, 1:].norm(dim=-1)
            q_thresh    = torch.quantile(patch_norms, self.outlier_q, dim=1, keepdim=True).detach()
            mask        = patch_norms > q_thresh
            outlier_n   = patch_norms[mask]
            target_n    = q_thresh.expand_as(patch_norms)[mask]
            if outlier_n.numel() > 0:
                loss_outlier = loss_outlier + F.mse_loss(outlier_n, target_n)

            is_last = (m_l == self.m_layers[-1])
            if not is_last:
                teacher_model.blocks[m_l + 1].eval()
                with torch.no_grad():
                    f_t_next = teacher_model.blocks[m_l + 1](f_t)[0]
                f_t_singer_next = teacher_model.blocks[m_l + 1](f_t_singer)[0]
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
    active_indices = sorted([
        m.layer_idx for m in student_model.bert.encoder.layer
        if isinstance(m, AlphaGatedBlock) and m.active
    ])
    if not active_indices:
        return

    m_layers  = singer.m_layers
    n_pairs   = len(m_layers)
    n_active  = len(active_indices)

    if n_active < n_pairs:
        active_indices = active_indices + [active_indices[-1]] * (n_pairs - n_active)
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


def get_text_loaders(arch_name: str, batch_size: int = 32, num_workers: int = 4):
    # Load the "plus" config which includes the 150 intents + out-of-scope intent
    dataset = load_dataset("clinc_oos", "plus")
    tokenizer = AutoTokenizer.from_pretrained(arch_name)
    
    def tokenize_function(examples):
        return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=128)
    
    tokenized_datasets = dataset.map(tokenize_function, batched=True, remove_columns=["text"])
    
    # HuggingFace CLINC150 uses 'intent' as the target column. 
    # We must rename it to 'label' so the Trainer and loss functions catch it automatically.
    tokenized_datasets = tokenized_datasets.rename_column("intent", "label")
    tokenized_datasets.set_format("torch")
    
    train_loader = DataLoader(
        tokenized_datasets["train"], batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        tokenized_datasets["test"], batch_size=batch_size * 2, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    
    return train_loader, val_loader


# ══════════════════════════════════════════════════════════════════════════════
#  Training Utils
# ══════════════════════════════════════════════════════════════════════════════

def build_optimizer(
    model: nn.Module,
    singer_distill: Optional[nn.Module] = None,
    lr: float           = 2e-5,
    alpha_lr: float     = 1e-3,
    singer_lr: float    = 1e-4,
    weight_decay: float = 1e-2,
) -> AdamW:
    alpha_p, classifier_p, backbone_p = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "alpha_raw" in name:
            alpha_p.append(p)
        elif "classifier" in name or "pooler" in name:
            classifier_p.append(p)
        else:
            backbone_p.append(p)

    groups = [
        {"params": backbone_p,   "lr": lr,       "weight_decay": weight_decay},
        {"params": classifier_p, "lr": lr,       "weight_decay": weight_decay},
        {"params": alpha_p,      "lr": alpha_lr, "weight_decay": 0.0},
    ]
    if singer_distill is not None:
        singer_p = [p for p in singer_distill.parameters() if p.requires_grad]
        if singer_p:
            groups.append(
                {"params": singer_p, "lr": singer_lr, "weight_decay": weight_decay}
            )
    return AdamW(groups)


def entropy_alignment_loss(
    model:     nn.Module,
    input_ids: torch.Tensor,
    att_mask:  torch.Tensor,
    device:    torch.device,
    n_bins:    int   = 64,
    weight:    float = 0.1,
) -> torch.Tensor:
    hidden = {}
    hooks  = []

    def make_hook(idx):
        def hook(m, inp, out):
            x = out[0] if isinstance(out, tuple) else out
            hidden[idx] = x.detach().float()
        return hook

    hooks.append(
        model.bert.encoder.layer[0].register_forward_pre_hook(
            lambda m, inp: hidden.__setitem__(
                -1, inp[0][0].detach().float() if isinstance(inp[0], tuple) else inp[0].detach().float()
            )
        )
    )
    for i, blk in enumerate(model.bert.encoder.layer):
        hooks.append(blk.register_forward_hook(make_hook(i)))

    with torch.no_grad():
        model(input_ids=input_ids, attention_mask=att_mask)

    for h in hooks:
        h.remove()

    def fast_entropy(x: torch.Tensor) -> float:
        vals         = x.flatten()
        min_v, max_v = vals.min().item(), vals.max().item()
        if max_v <= min_v: return 0.0
        counts = torch.histc(vals, bins=n_bins, min=min_v, max=max_v)
        probs  = counts / counts.sum()
        probs  = probs[probs > 0]
        return -(probs * probs.log()).sum().item()

    n_layers = len(list(model.bert.encoder.layer))
    delta_H  = torch.zeros(n_layers, device=device)

    for i in range(n_layers):
        if i in hidden and (i - 1) in hidden:
            delta_H[i] = fast_entropy(hidden[i]) - fast_entropy(hidden[i - 1])

    dh_min = delta_H.min()
    dh_max = delta_H.max()
    alpha_targets = 0.05 + 0.90 * (delta_H - dh_min) / (dh_max - dh_min + 1e-8)

    loss = torch.zeros(1, device=device)
    n_active_layers = 0
    for blk in model.bert.encoder.layer:
        if isinstance(blk, AlphaGatedBlock) and blk.active:
            i      = blk.layer_idx
            target = alpha_targets[i].detach()
            loss   = loss + F.mse_loss(blk.alpha, target)
            n_active_layers += 1

    return weight * loss / max(n_active_layers, 1)


# ══════════════════════════════════════════════════════════════════════════════
#  PHASE 1: Accuracy-first
# ══════════════════════════════════════════════════════════════════════════════

def train_epoch_phase1(
    model: nn.Module,
    loader: DataLoader,
    optimizer: AdamW,
    device: torch.device,
    epoch: int,
    alpha_reg: float = 1e-5,
    log_every: int   = 50,
) -> tuple:
    model.train()
    total_loss = correct = total = 0

    for step, batch in enumerate(loader):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits  = outputs.logits
        ce_loss = F.cross_entropy(logits, labels)

        active_alphas = torch.stack([
            m.alpha for m in model.bert.encoder.layer
            if isinstance(m, AlphaGatedBlock) and m.active
        ])
        reg  = alpha_reg * active_alphas.mean()
        loss = ce_loss + reg

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        with torch.no_grad():
            for m in model.bert.encoder.layer:
                if isinstance(m, AlphaGatedBlock) and m.active:
                    m.alpha_raw.clamp_(-6.0, 6.0)

        total_loss += loss.item()
        correct    += logits.argmax(1).eq(labels).sum().item()
        total      += labels.size(0)

        if step % log_every == 0:
            log.info(
                f"[phase1] Ep {epoch} | {step}/{len(loader)} | "
                f"loss={loss.item():.4f} ce={ce_loss.item():.4f}"
            )

    return total_loss / len(loader), 100.0 * correct / total


# ══════════════════════════════════════════════════════════════════════════════
#  PHASE 2: Pruning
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
    use_singer: bool               = False,
    teacher: Optional[TeacherWithFeatures]  = None,
    singer_distill: Optional[SiNGERDistillation]  = None,
    ce_weight: float               = 1.0,
    singer_weight: float           = 1.0,
    log_every: int                 = 50,
) -> tuple:
    student_wrapped.train()
    if singer_distill is not None:
        singer_distill.train()

    total_loss = correct = total = 0

    for step, batch in enumerate(loader):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        if use_singer and singer_distill is not None:
            student_logits, s_feats = student_wrapped.forward_wohead(input_ids, attention_mask)
            ce_loss = F.cross_entropy(student_logits, labels)
        else:
            outputs = student_wrapped(input_ids, attention_mask)
            student_logits = outputs.logits
            ce_loss = F.cross_entropy(student_logits, labels)

        singer_loss      = torch.zeros(1, device=device)
        singer_breakdown = {}

        if use_singer and teacher is not None and singer_distill is not None:
            with torch.no_grad():
                _, t_feats = teacher.forward_wohead(input_ids, attention_mask)

            s_list = [s_feats["feats"].get(l) for l in singer_distill.m_layers_stu]
            t_list = [t_feats["feats"].get(l) for l in singer_distill.m_layers]

            singer_breakdown = singer_distill(s_list, t_list, teacher)
            singer_loss = singer_breakdown["loss_singer_total"]

        active_alphas = torch.stack([
            m.alpha for m in student_wrapped.model.bert.encoder.layer
            if isinstance(m, AlphaGatedBlock) and m.active
        ])
        target_keep = 0.5 

        bimodal = (active_alphas * (1.0 - active_alphas)).mean()
        budget_pressure = F.relu(active_alphas.mean() - target_keep) ** 2

        reg = alpha_reg * bimodal + alpha_reg * 5.0 * budget_pressure

        # entropy_loss = entropy_alignment_loss(
        #     student_wrapped.model, input_ids, attention_mask, device, weight=0.1
        # )

        loss = ce_weight * ce_loss + singer_weight * singer_loss + reg

        # loss = ce_weight * ce_loss + singer_weight * singer_loss + alpha_reg * bimodal + entropy_loss

        optimizer.zero_grad()
        params_to_clip = list(student_wrapped.parameters())
        if singer_distill is not None:
            params_to_clip += list(singer_distill.parameters())
        loss.backward()
        nn.utils.clip_grad_norm_(params_to_clip, max_norm=1.0)
        optimizer.step()

        with torch.no_grad():
            for m in student_wrapped.model.bert.encoder.layer:
                if isinstance(m, AlphaGatedBlock) and m.active:
                    m.alpha_raw.clamp_(-6.0, 6.0)

        total_loss  += loss.item()
        correct     += student_logits.argmax(1).eq(labels).sum().item()
        total       += labels.size(0)
        global_step += 1

        dropped = pruner.step(global_step)
        if dropped and use_singer and singer_distill is not None:
            remap_singer_layers(singer_distill, student_wrapped.model, student_wrapped)

        if step % log_every == 0:
            active = count_active(student_wrapped.model)
            log.info(
                f"[phase2] Ep {epoch} | {step}/{len(loader)} | loss={loss.item():.4f} "
                f"ce={ce_loss.item():.4f} active={active}"
            )

    return total_loss / len(loader), 100.0 * correct / total, global_step


# ══════════════════════════════════════════════════════════════════════════════
#  Eval & Builds
# ══════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple:
    model.eval()
    total_loss = correct = total = 0
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)
        
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits  = outputs.logits
        total_loss += F.cross_entropy(logits, labels, reduction="sum").item()
        correct    += logits.argmax(1).eq(labels).sum().item()
        total      += labels.size(0)
    return total_loss / total, 100.0 * correct / total


def build_student(device: torch.device, init_alpha: float = 0.9, arch: str = "bert-base-uncased") -> nn.Module:
    log.info(f"Building student: {arch}")
    # CLINC150 has 151 classes (150 specific + 1 out-of-scope)
    model = BertForSequenceClassification.from_pretrained(arch, num_labels=151)
    model = wrap_slm_with_alpha_gates(model, init_alpha=init_alpha)
    return model.to(device)


def load_teacher(ckpt_path: str, device: torch.device, layers_to_capture: List[int], arch: str = "bert-base-uncased") -> TeacherWithFeatures:
    log.info(f"Loading teacher from: {ckpt_path}")
    # Update to 151 labels to match the checkpoint architecture
    base = BertForSequenceClassification.from_pretrained(arch, num_labels=151)
    ckpt = torch.load(ckpt_path, map_location=device)
    base.load_state_dict(ckpt.get("model_state", ckpt), strict=False)
    
    teacher = TeacherWithFeatures(base, layers_to_capture)
    teacher.to(device).eval()
    for p in teacher.parameters():
        p.requires_grad = False
    return teacher


def run_phase1(cfg: argparse.Namespace):
    setup_logging(cfg.log_file)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    log.info(f"=== PHASE 1: Accuracy-first (device={device}) ===")

    train_loader, val_loader = get_text_loaders(cfg.arch, cfg.batch_size, cfg.num_workers)
    model = build_student(device, cfg.init_alpha, arch=cfg.arch)

    optimizer = build_optimizer(model, lr=cfg.lr, alpha_lr=cfg.alpha_lr, weight_decay=cfg.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, cfg.phase1_epochs - cfg.warmup_epochs))

    best_acc = 0.0
    for epoch in range(1, cfg.phase1_epochs + 1):
        if epoch <= cfg.warmup_epochs:
            for pg in optimizer.param_groups:
                pg["lr"] = (cfg.alpha_lr if pg["weight_decay"] == 0.0 else cfg.lr) * (epoch / cfg.warmup_epochs)

        train_loss, train_acc = train_epoch_phase1(model, train_loader, optimizer, device, epoch, alpha_reg=1e-5)
        if epoch > cfg.warmup_epochs:
            scheduler.step()

        val_loss, val_acc = evaluate(model, val_loader, device)
        log.info(f"[phase1] Ep {epoch}  val_loss={val_loss:.4f} val_acc={val_acc:.2f}%")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({"epoch": epoch, "model_state": model.state_dict(), "val_acc": val_acc}, cfg.phase1_save)


def run_phase2(cfg: argparse.Namespace):
    setup_logging(cfg.log_file)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    log.info(f"=== PHASE 2: Progressive Pruning (SiNGER={cfg.use_singer}) ===")

    train_loader, val_loader = get_text_loaders(cfg.arch, cfg.batch_size, cfg.num_workers)
    model = build_student(device, cfg.init_alpha, arch=cfg.arch)
    model.load_state_dict(torch.load(cfg.phase1_save, map_location=device)["model_state"])

    n_layers = len(list(model.bert.encoder.layer))
    teacher, singer_distill, singer_m_layers = None, None, []

    if cfg.use_singer:
        singer_m_layers = cfg.singer_layers or list(range(3, n_layers, 4))
        if (n_layers - 1) not in singer_m_layers:
            singer_m_layers.append(n_layers - 1)

        teacher = load_teacher(cfg.teacher_checkpoint, device, singer_m_layers, arch=cfg.arch)
        singer_distill = SiNGERDistillation(
            teacher, singer_m_layers, singer_m_layers[:],
            teacher_dim=cfg.hidden_dim, student_dim=cfg.hidden_dim, rank=cfg.singer_rank
        ).to(device)

    student = StudentWithFeatures(model, singer_m_layers if cfg.use_singer else [])
    optimizer = build_optimizer(model, singer_distill, lr=cfg.lr, alpha_lr=cfg.alpha_lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, cfg.phase2_epochs - cfg.warmup_epochs))
    pruner = ProgressiveLayerPruner(model, threshold=cfg.alpha_threshold, check_every=cfg.prune_check_every, min_layers=cfg.min_layers)

    best_acc, global_step = 0.0, 0
    for epoch in range(1, cfg.phase2_epochs + 1):
        if epoch <= cfg.warmup_epochs:
            for pg in optimizer.param_groups:
                pg["lr"] = (cfg.alpha_lr if pg["weight_decay"] == 0.0 else cfg.lr) * (epoch / cfg.warmup_epochs)

        train_loss, train_acc, global_step = train_epoch_phase2(
            student, train_loader, optimizer, pruner, device, epoch, global_step,
            alpha_reg=cfg.alpha_reg, use_singer=cfg.use_singer, teacher=teacher, singer_distill=singer_distill
        )
        if epoch > cfg.warmup_epochs:
            scheduler.step()

        val_loss, val_acc = evaluate(student, val_loader, device)
        log.info(f"[phase2] Ep {epoch} val={val_acc:.2f}% active={count_active(model)}")
        log.info("Alpha table:\n" + pruner.alpha_table())

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({"epoch": epoch, "model_state": model.state_dict(), "val_acc": val_acc}, cfg.phase2_save)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["phase1", "phase2", "both"], default="both")
    p.add_argument("--use_singer", action="store_true", default=True)
    p.add_argument("--no_singer", dest="use_singer", action="store_false")
    p.add_argument("--arch", default="bert-large-uncased")
    p.add_argument("--hidden_dim", type=int, default=1024)
    p.add_argument("--init_alpha", type=float, default=0.9)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--phase1_epochs", type=int, default=10)
    p.add_argument("--phase1_save", default="checkpoints/slm_phase1_clinic150.pt")
    p.add_argument("--phase2_epochs", type=int, default=40)
    p.add_argument("--phase2_save", default="checkpoints/slm_phase2_clinic150.pt")
    p.add_argument("--alpha_reg", type=float, default=0.1)
    p.add_argument("--alpha_threshold", type=float, default=0.75)
    p.add_argument("--prune_check_every", type=int, default=100)
    p.add_argument("--min_layers", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--alpha_lr", type=float, default=0.01)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--warmup_epochs", type=int, default=1)
    p.add_argument("--teacher_checkpoint", default=None)
    p.add_argument("--singer_layers", type=int, nargs="*", default=None)
    p.add_argument("--singer_rank", type=int, default=32)
    p.add_argument("--device", default="cuda:1")
    p.add_argument("--log_file", default="logs/slm_training2_clinic150.log")
    return p.parse_args()


if __name__ == "__main__":
    cfg = parse_args()
    os.makedirs("checkpoints", exist_ok=True)
    if cfg.mode in ("phase1", "both"): run_phase1(cfg)
    if cfg.mode in ("phase2", "both"): run_phase2(cfg)