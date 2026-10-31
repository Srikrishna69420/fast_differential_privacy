"""
ViT Fine-tuning with Alpha-Gated Progressive Layer Pruning on CIFAR-100
=====================================================================

TWO-PHASE TRAINING STRATEGY
-----------------------------
Phase 1  — ACCURACY FIRST
  • Full fine-tuning on CIFAR-100 until the model converges.
  • Alpha gates are present but alpha_reg is set very low so layers
    are NOT dropped yet.  The goal is a strong starting checkpoint.

Phase 2  — STRUCTURED PRUNING
  • Loads the Phase-1 checkpoint and begins progressive layer dropping
    using the alpha gates.
  • Alpha L1 regularisation is turned up to push weak layers toward 0.

RUN PURE ALPHA-GATE PRUNING:
  python vit_cifar100_train.py --mode phase1   # train to convergence
  python vit_cifar100_train.py --mode phase2   # prune network

You can also run both phases back-to-back:
  python vit_cifar100_train.py --mode both
"""

# ── std ───────────────────────────────────────────────────────────────────────
import math
import argparse
import collections
import os
import logging
import logging.handlers
from typing import Dict, List, Optional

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
    """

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
        self.drop_history: list = []
        self._last_drop_step: int = -cooldown  

    def step(self, global_step: int) -> bool:
        if global_step % self.check_every != 0:
            return False

        active_blocks = [
            m for m in self.model.blocks
            if isinstance(m, AlphaGatedBlock) and m.active
        ]

        if len(active_blocks) <= self.min_layers:
            return False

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

        if std_alpha < self.min_std:
            log.debug(
                f"[pruner] step={global_step}  skip: std={std_alpha:.4f} "
                f"< min_std={self.min_std}"
            )
            return False

        if weakest_alpha >= self.threshold * mean_alpha:
            log.debug(
                f"[pruner] step={global_step}  skip: "
                f"weakest={weakest_alpha:.4f} >= "
                f"{self.threshold:.2f} * mean={mean_alpha:.4f}"
            )
            return False

        if (mean_alpha - weakest_alpha) < self.min_gap:
            log.debug(
                f"[pruner] step={global_step}  skip: "
                f"abs_gap={mean_alpha - weakest_alpha:.4f} "
                f"< min_gap={self.min_gap}"
            )
            return False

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
    lr: float           = 1e-4,
    alpha_lr: float     = 1e-3,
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
    return AdamW(groups)


# ══════════════════════════════════════════════════════════════════════════════
#  Training loop helpers
# ══════════════════════════════════════════════════════════════════════════════

def _log_step(
    phase: str, epoch: int, step: int, n_steps: int,
    loss: float, ce: float, active: int,
):
    log.info(
        f"[{phase}] Ep {epoch} | {step}/{n_steps} | "
        f"loss={loss:.4f} ce={ce:.4f} | "
        f"active={active}"
    )


def entropy_alignment_loss(
    model:     nn.Module,
    imgs:      torch.Tensor,
    device:    torch.device,
    n_bins:    int   = 64,      # fewer bins = faster during training
    weight:    float = 0.1,
) -> torch.Tensor:
    """
    Computes a soft loss that nudges each alpha toward the
    entropy-derived target without overriding the main CE loss.
    """
    # ── capture hidden states (no grad needed) ────────────────────
    hidden = {}
    hooks  = []

    def make_hook(idx):
        def hook(m, inp, out):
            x = out if isinstance(out, torch.Tensor) else out[0]
            hidden[idx] = x.detach().float()
        return hook

    hooks.append(
        model.blocks[0].register_forward_pre_hook(
            lambda m, inp: hidden.__setitem__(-1, inp[0].detach().float())
        )
    )
    for i, blk in enumerate(model.blocks):
        hooks.append(blk.register_forward_hook(make_hook(i)))

    with torch.no_grad():
        model(imgs)

    for h in hooks:
        h.remove()

    # ── bucket entropy helper (batch-level, fast) ─────────────────
    def fast_entropy(x: torch.Tensor) -> float:
        vals        = x.flatten()
        min_v, max_v = vals.min().item(), vals.max().item()
        if max_v <= min_v:
            return 0.0
        counts = torch.histc(vals, bins=n_bins, min=min_v, max=max_v)
        probs  = counts / counts.sum()
        probs  = probs[probs > 0]
        return -(probs * probs.log()).sum().item()

    # ── compute ΔH ────────────────────────────────────────────────
    n_layers = len(list(model.blocks))
    delta_H  = torch.zeros(n_layers, device=device)

    for i in range(n_layers):
        if i in hidden and (i - 1) in hidden:
            dh = fast_entropy(hidden[i]) - fast_entropy(hidden[i - 1])
            delta_H[i] = dh

    # ── soft target alphas from ΔH ────────────────────────────────
    dh_min = delta_H.min()
    dh_max = delta_H.max()
    # normalize ΔH → [0.05, 0.95] target alphas
    alpha_targets = 0.05 + 0.90 * (delta_H - dh_min) / (
        dh_max - dh_min + 1e-8
    )

    # ── loss: MSE between actual alphas and entropy targets ────────
    loss = torch.zeros(1, device=device)
    n_active_layers = 0
    for blk in model.blocks:
        if isinstance(blk, AlphaGatedBlock) and blk.active:
            i      = blk.layer_idx
            target = alpha_targets[i].detach()   # stop-gradient on target
            loss   = loss + F.mse_loss(blk.alpha, target)
            n_active_layers += 1

    return weight * loss / max(n_active_layers, 1)

def distillation_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor, temperature: float = 4.0) -> torch.Tensor:
    """
    Computes standard Knowledge Distillation loss (KL Divergence) 
    between student and teacher logits.
    """
    soft_targets = F.softmax(teacher_logits / temperature, dim=-1)
    soft_prob    = F.log_softmax(student_logits / temperature, dim=-1)
    
    kd_loss = F.kl_div(soft_prob, soft_targets, reduction='batchmean') * (temperature ** 2)
    return kd_loss

# ══════════════════════════════════════════════════════════════════════════════
#  PHASE 1:  Accuracy-first fine-tuning  (no pruning)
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
#  PHASE 2:  Pruning epoch
# ══════════════════════════════════════════════════════════════════════════════

def train_epoch_phase2(
    model: nn.Module,
    loader: DataLoader,
    optimizer: AdamW,
    pruner: ProgressiveLayerPruner,
    device: torch.device,
    epoch: int,
    global_step: int,
    alpha_reg: float               = 1e-3,
    label_smoothing: float         = 0.1,
    mixup_fn                       = None,
    teacher: Optional[nn.Module]   = None,
    kd_weight: float               = 1.0,
    kd_temp: float                 = 4.0,
    log_every: int                 = 50,
) -> tuple:
    model.train()
    total_loss = correct = total = 0

    for step, (imgs, labels) in enumerate(loader):
        imgs, labels = imgs.to(device), labels.to(device)
        hard_labels  = labels.clone()
        clean_images = imgs.clone()

        # ── Forward ────────────────────────────────────────
        if mixup_fn is not None:
            imgs, labels = mixup_fn(imgs, labels)
            logits = model(imgs)
            ce_loss = -torch.sum(
                F.log_softmax(logits, dim=-1) * labels, dim=-1
            ).mean()
        else:
            logits = model(imgs)
            ce_loss = F.cross_entropy(
                logits, labels, label_smoothing=label_smoothing
            )

        # ── Knowledge Distillation ─────────────────────────────────
        kd_loss_val = torch.zeros(1, device=device)
        if teacher is not None:
            with torch.no_grad():
                # Pass the exact same images (mixup applied) to the teacher
                teacher_logits = teacher(imgs)
            kd_loss_val = distillation_loss(logits, teacher_logits, temperature=kd_temp)

        # ── Alpha regularisation ───────────────────────────────────
        # Higher alpha_reg in phase 2 pushes weak layers toward 0.
        active_alphas = torch.stack([
            m.alpha for m in model.blocks
            if isinstance(m, AlphaGatedBlock) and m.active
        ])
        # Target: keep only `target_keep` fraction of layers active
        target_keep = 0.5  # e.g. keep ~50% of layers → tune this

        # Per-layer bimodal pressure (crisp 0/1 decisions)
        bimodal = (active_alphas * (1.0 - active_alphas)).mean()

        # Global budget: penalize if total "on-ness" exceeds the target
        budget_pressure = F.relu(active_alphas.mean() - target_keep) ** 2

        reg = alpha_reg * bimodal + alpha_reg * 5.0 * budget_pressure

        if len(active_alphas) <= pruner.min_layers:
            loss = (1- kd_weight)*ce_loss + kd_weight*kd_loss_val
        else:
            entropy_loss = entropy_alignment_loss(
                model, clean_images, device,
                weight=0.1,
            )

            loss = ce_loss + alpha_reg * bimodal + entropy_loss

            # loss = ce_loss + reg

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        with torch.no_grad():
            for m in model.blocks:
                if isinstance(m, AlphaGatedBlock) and m.active:
                    m.alpha_raw.clamp_(-6.0, 6.0)

        total_loss  += loss.item()
        ref_labels   = hard_labels if mixup_fn is not None else labels
        correct     += logits.argmax(1).eq(ref_labels).sum().item()
        total       += ref_labels.size(0)
        global_step += 1

        pruner.step(global_step)

        if step % log_every == 0:
            active = count_active(model)
            _log_step(
                "phase2", epoch, step, len(loader),
                loss.item(), ce_loss.item(),
                active,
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
    log.info(f"Building model: {arch}  pretrained={pretrained}")
    model = timm.create_model(arch, pretrained=pretrained, num_classes=num_classes)
    model = wrap_vit_with_alpha_gates(model, init_alpha=init_alpha)
    return model.to(device)


def load_teacher(
    checkpoint_path: str, 
    device: torch.device, 
    arch: str = "vit_large_patch16_224", 
    num_classes: int = 100
) -> nn.Module:
    
    log.info(f"Loading teacher from: {checkpoint_path}")
    teacher = timm.create_model(arch, pretrained=False, num_classes=num_classes)
    
    ckpt = torch.load(checkpoint_path, map_location=device)
    state_dict = ckpt.get("state_dict", ckpt.get("model_state", ckpt))
    teacher.load_state_dict(state_dict, strict=False)
    
    teacher.to(device).eval()
    for p in teacher.parameters():
        p.requires_grad = False
        
    return teacher


@torch.no_grad()
def init_alphas_from_entropy(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    n_bins: int    = 256,
    n_batches: int = 10,
) -> None:
    """
    Compute ΔH_l per block on a small calibration set,
    then map it to alpha_raw so high-ΔH layers start near 1
    and low-ΔH layers start near 0.
    """
    model.eval()

    # ── Step 1: capture hidden states at each block output ────────
    hidden: Dict[int, List[torch.Tensor]] = collections.defaultdict(list)
    hooks  = []

    # We also need the INPUT to block 0 (= output of patch embedding)
    # so we capture index -1 separately
    def make_hook(idx):
        def hook(module, inp, out):
            x = out if isinstance(out, torch.Tensor) else out[0]
            hidden[idx].append(x.cpu().float())
        return hook

    # Hook the input of the first block to get Z^0
    hooks.append(
        model.blocks[0].register_forward_pre_hook(
            lambda m, inp: hidden[-1].append(
                inp[0].cpu().float()
            )
        )
    )
    # Hook the output of every block to get Z^1 ... Z^L
    for i, blk in enumerate(model.blocks):
        hooks.append(blk.register_forward_hook(make_hook(i)))

    for batch_idx, (imgs, _) in enumerate(loader):
        if batch_idx >= n_batches:
            break
        model(imgs.to(device))

    for h in hooks:
        h.remove()

    # ── Step 2: compute bucket entropy for each captured state ────
    def bucket_entropy(tensors: List[torch.Tensor]) -> float:
        # pool across all batches → single flat vector
        vals   = torch.cat([t.flatten() for t in tensors])
        min_v, max_v = vals.min().item(), vals.max().item()
        if max_v <= min_v:
            return 0.0
        counts = torch.histc(vals, bins=n_bins, min=min_v, max=max_v)
        probs  = counts / counts.sum()
        probs  = probs[probs > 0]
        return -(probs * probs.log()).sum().item()

    H = {}
    H[-1] = bucket_entropy(hidden[-1])           # Z^0 (pre-block input)
    for i in range(len(list(model.blocks))):
        H[i] = bucket_entropy(hidden[i])         # Z^l

    # ── Step 3: compute ΔH_l = H(Z^l) - H(Z^{l-1}) ──────────────
    delta_H = {}
    for i in range(len(list(model.blocks))):
        delta_H[i] = H[i] - H[i - 1]

    log.info("Entropy increase per layer:")
    for i, dh in delta_H.items():
        log.info(f"  Layer {i:>2d}: ΔH = {dh:+.4f}")

    # ── Step 4: find S_start (first layer where ΔH turns positive) 
    # i.e. where Stage 2 begins
    S_start = 0
    for i in sorted(delta_H.keys()):
        if delta_H[i] > 0:
            S_start = i
            break
    log.info(f"S_start (Stage 2 begins) = {S_start}")

    # ── Step 5: map ΔH → alpha_raw ────────────────────────────────
    # Stage 1 layers: always keep → alpha starts near 1
    # Stage 2 layers: rank by ΔH, map to [0.05, 0.95]
    stage2 = {i: dh for i, dh in delta_H.items() if i >= S_start}

    if stage2:
        dh_min = min(stage2.values())
        dh_max = max(stage2.values())
        dh_range = dh_max - dh_min + 1e-8

    for blk in model.blocks:
        if not isinstance(blk, AlphaGatedBlock):
            continue
        i = blk.layer_idx

        if i < S_start:
            # Stage 1: force near 1 — these will never be pruned
            alpha_val = 0.95
        else:
            # Stage 2: linearly map ΔH to [0.05, 0.95]
            dh        = stage2[i]
            alpha_val = 0.05 + 0.90 * (dh - dh_min) / dh_range

        logit = math.log(alpha_val / (1.0 - alpha_val))
        blk.alpha_raw.data.fill_(logit)
        log.info(
            f"  Layer {i:>2d}: ΔH={delta_H[i]:+.4f} "
            f"→ alpha_init={alpha_val:.4f}"
        )

def run_phase1(cfg: argparse.Namespace):
    """Fine-tune to convergence. No pruning."""
    setup_logging(cfg.log_file)
    device = torch.device(
        cfg.device if torch.cuda.is_available() else "cpu"
    )
    if cfg.message:
        log.info(cfg.message)

    log.info(f"=== PHASE 1: Accuracy-first fine-tuning  (device={device}) ===")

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

    # ── model ──────────────────────────────────────────────────────
    model = build_student(device, cfg.init_alpha, arch=cfg.arch)

    # ── optimiser ──────────────────────────────────────────────────
    optimizer = build_optimizer(
        model, 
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
    Saves the best model for EACH active layer count.
    """
    setup_logging(cfg.log_file)
    device = torch.device(
        cfg.device if torch.cuda.is_available() else "cpu"
    )

    if cfg.message:
        log.info(cfg.message)

    log.info(
        f"=== PHASE 2: Progressive pruning  "
        f"(device={device}) ==="
    )

    # ── Data ───────────────────────────────────────────────────────
    train_loader, val_loader = get_cifar100_loaders(
        cfg.data_dir, cfg.batch_size, cfg.num_workers
    )

    # ── Model ──────────────────────────────────────────────────────
    model = build_student(device, cfg.init_alpha, arch=cfg.arch, pretrained=True)
    # ckpt  = torch.load(cfg.phase1_save, map_location=device)
    # model.load_state_dict(ckpt["model_state"], strict=True)

    # log.info(
    #     f"Phase-1 checkpoint loaded from {cfg.phase1_save}  "
    #     f"(val_acc={ckpt.get('val_acc', '?'):.2f}%)"
    # )

    log.info("Initialising alpha gates from entropy...")
    init_alphas_from_entropy(model, train_loader, device, n_batches=10)

    teacher = None
    if cfg.teacher_checkpoint:
        teacher = load_teacher(
            cfg.teacher_checkpoint, device, arch=cfg.arch
        )
        log.info(f"Knowledge Distillation active. Temp: {cfg.kd_temp}, Weight: {cfg.kd_weight}")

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
        model, 
        lr=cfg.lr, alpha_lr=cfg.alpha_lr, weight_decay=cfg.weight_decay,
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

    # Dictionary to track best accuracy per active layer count
    best_acc_per_layer = {}
    global_step = 0

    for epoch in range(1, cfg.phase2_epochs + 1):
        if epoch <= cfg.warmup_epochs:
            factor = epoch / cfg.warmup_epochs
            for pg in optimizer.param_groups:
                pg["lr"] = (
                    cfg.alpha_lr if pg["weight_decay"] == 0.0 else cfg.lr
                ) * factor

        train_loss, train_acc, global_step = train_epoch_phase2(
            model           = model,
            loader          = train_loader,
            optimizer       = optimizer,
            pruner          = pruner,
            device          = device,
            epoch           = epoch,
            global_step     = global_step,
            alpha_reg       = cfg.alpha_reg,   # higher than phase1
            label_smoothing = cfg.label_smoothing,
            mixup_fn        = mixup_fn,
            teacher         = teacher,            
            kd_weight       = cfg.kd_weight,
            kd_temp         = cfg.kd_temp,
        )

        if epoch > cfg.warmup_epochs:
            scheduler.step()

        val_loss, val_acc = evaluate(model, val_loader, device)
        active = count_active(model)
        
        log.info(
            f"[phase2][Ep {epoch:>3d}/{cfg.phase2_epochs}]  "
            f"train={train_loss:.4f}/{train_acc:.2f}%  "
            f"val={val_loss:.4f}/{val_acc:.2f}%  "
            f"active_layers={active}"
        )
        log.info("Alpha table:\n" + pruner.alpha_table())

        # Check if this is the best accuracy for THIS specific layer count
        current_best_for_layer = best_acc_per_layer.get(active, 0.0)
        
        if val_acc > current_best_for_layer:
            best_acc_per_layer[active] = val_acc
            
            # Inject the active layer count into the save filename
            base_name, ext = os.path.splitext(cfg.phase2_save)
            layer_specific_save_path = f"{base_name}_layers_{active}{ext}"
            
            save_dict = {
                "epoch":         epoch,
                "model_state":   model.state_dict(),
                "val_acc":       val_acc,
                "active_layers": active,
                "drop_history":  pruner.drop_history,
                "arch":          cfg.arch,
            }
            torch.save(save_dict, layer_specific_save_path)
            log.info(
                f"  ✔  New best for {active} layers saved → {layer_specific_save_path}  "
                f"(val={val_acc:.2f}%)"
            )

    pruner.summary()
    
    # Log the final Pareto frontier of checkpoints
    log.info("Phase 2 done. Best val acc per layer count:")
    for layers, acc in sorted(best_acc_per_layer.items(), reverse=True):
        log.info(f"  {layers} layers: {acc:.2f}%")
        
    return best_acc_per_layer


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
    p.add_argument("--phase1_epochs", type=int,   default=5)
    p.add_argument("--phase1_save",   default="checkpoints/phase1_entropy_base_best.pt")

    # ── phase 2 ───────────────────────────────────────────────────
    p.add_argument("--phase2_epochs",    type=int,   default=25)
    p.add_argument("--phase2_save",      default="checkpoints/phase2_entropy_base_best.pt")
    p.add_argument("--alpha_reg",        type=float, default=0.1,
                   help="Alpha L1 regularisation weight in Phase 2")
    p.add_argument("--alpha_threshold",  type=float, default=0.70,
                   help="Drop layer when alpha < this value")
    p.add_argument("--prune_check_every",type=int,   default=100)
    p.add_argument("--min_layers",       type=int,   default=9)

    # ── optimiser ─────────────────────────────────────────────────
    p.add_argument("--lr",           type=float, default=2e-5)
    p.add_argument("--alpha_lr",     type=float, default=0.01)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--warmup_epochs",type=int,   default=2)
    p.add_argument("--label_smoothing", type=float, default=0.1)

    # ── KD (Logit Matching) ───────────────────────────────────────
    p.add_argument("--teacher_checkpoint", default=None,
                   help="Path to the teacher .pt for logit distillation. If None, KD is disabled.")
    p.add_argument("--kd_weight", type=float, default=0.5,
                   help="Weight of the KL divergence loss")
    p.add_argument("--kd_temp", type=float, default=4.0,
                   help="Temperature for knowledge distillation")

    # ── misc ──────────────────────────────────────────────────────
    p.add_argument("--device",   default="cuda:0")
    p.add_argument("--log_file", default="logs/training_rev34.log")
    p.add_argument("--message", default=None)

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