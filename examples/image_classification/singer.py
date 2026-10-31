"""
ViT Fine-tuning with Alpha-Gated Progressive Layer Pruning on CIFAR-100
+ SiNGER (Singular Nullspace-Guided Energy Reallocation) Distillation
=======================================================================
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
        init_logit     = math.log(init_alpha / (1.0 - init_alpha))  # inverse sigmoid
        self.alpha_raw = nn.Parameter(torch.tensor(init_logit))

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
    layers = list(model.blocks.children())
    model.blocks = nn.Sequential(*[
        AlphaGatedBlock(blk, idx, init_alpha) for idx, blk in enumerate(layers)
    ])
    log.info(f"Wrapped {len(layers)} encoder blocks with AlphaGatedBlock.")
    return model


def replace_head_for_cifar100(model: nn.Module, num_classes: int = 100) -> nn.Module:
    # timm's native method handles the in_features mapping automatically
    model.reset_classifier(num_classes)
    log.info(f"Head replaced: → {num_classes} classes")
    return model


def freeze_backbone(model: nn.Module) -> None:
    for name, p in model.named_parameters():
        p.requires_grad = "alpha_raw" in name or "head" in name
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


def forward_with_features(model: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Extracts sequence tokens (B, N, D) alongside logits for distillation."""
    # 1. Patch and position embeddings
    x = model.patch_embed(x)
    x = model._pos_embed(x)
    
    # 2. Forward through your wrapped Alpha-gated blocks
    features = model.blocks(x)
    features = model.norm(features)
    
    # 3. Extract the class token (index 0) for the final classification head
    logits = model.head(features[:, 0])
    
    return logits, features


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
            log.info(
                f"[PhaseController] Phase 1 | epoch {epoch} | "
                f"waiting for min_discovery_epochs "
                f"({epoch}/{self.min_discovery_epochs})"
            )
            return False
        if len(self._alpha_history) < self.stability_window:
            return False

        min_len = min(len(s) for s in self._alpha_history)
        stacked = torch.stack([s[:min_len] for s in self._alpha_history])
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
    def is_discovery(self) -> bool: return self.phase == self.PHASE1
    @property
    def is_finetuning(self) -> bool: return self.phase == self.PHASE2

    def _snapshot(self) -> torch.Tensor:
        return torch.stack([
            m.alpha.detach().cpu()
            for m in self.model.blocks
            if isinstance(m, AlphaGatedBlock) and m.active
        ])

    def _trigger_phase2(self, epoch: int):
        self.phase            = self.PHASE2
        self.transition_epoch = epoch
        active = sum(1 for m in self.model.blocks if isinstance(m, AlphaGatedBlock) and m.active)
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

        active_blocks = [m for m in self.model.blocks if isinstance(m, AlphaGatedBlock) and m.active]
        if len(active_blocks) <= self.min_layers:
            return

        threshold = self._effective_threshold()
        weakest   = min(active_blocks, key=lambda m: m.alpha.item())

        if weakest.alpha.item() < threshold:
            phase = self.pc.phase if self.pc else "?"
            self.drop_history.append((global_step, weakest.layer_idx, weakest.alpha.item(), phase))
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
        active = sum(1 for m in self.model.blocks if isinstance(m, AlphaGatedBlock) and m.active)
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
#  6.  SiNGER Distillation Core
# ─────────────────────────────────────────────

class SingerTeacherWrapper(nn.Module):
    """
    Wraps the frozen teacher and injects a trainable LoRA adapter to refine 
    features based on the SiNGER (Nullspace-Guided) mechanism.
    """
    def __init__(self, teacher: nn.Module, rank: int = 8):
        super().__init__()
        self.teacher = teacher
        self.embed_dim = teacher.embed_dim
        
        # SiNGER LoRA Adapter
        self.adapter_down = nn.Linear(self.embed_dim, rank, bias=False)
        self.adapter_up = nn.Linear(rank, self.embed_dim, bias=False)

        # Initialize via SVD on the last FFN's fc2 to project into the nullspace
        target_weight = self.teacher.blocks[-1].mlp.fc2.weight.data
        with torch.no_grad():
            U, S, Vh = torch.linalg.svd(target_weight, full_matrices=False)
            null_vecs = U[:, -rank:]  # take smallest singular vectors
            # print(f"embed_dim shape: {self.embed_dim.shape}")
            print(f"null_vecs shape: {null_vecs.shape}")
            print(f"adapter_up.weight shape: {self.adapter_up.weight.shape}")
            self.adapter_up.weight.copy_(null_vecs)
            nn.init.normal_(self.adapter_down.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            # Guarantee (B, N, D) extraction to match the student exactly
            x_embed = self.teacher._pos_embed(self.teacher.patch_embed(x))
            features_raw = self.teacher.norm(self.teacher.blocks(x_embed))
            
            # timm uses .head for the classification layer
            logits = self.teacher.head(features_raw[:, 0])

        # Apply trainable nullspace perturbation to suppress artifacts
        perturbation = self.adapter_up(self.adapter_down(features_raw))
        features_refined = features_raw + perturbation

        return logits, features_refined, features_raw


def load_singer_teacher(checkpoint_path: str, device: torch.device, rank: int = 8) -> nn.Module:
    log.info(f"Loading teacher for SiNGER from: {checkpoint_path}")
    ckpt    = torch.load(checkpoint_path, map_location=device)
    teacher = timm.create_model("vit_base_patch16_224", pretrained=True, num_classes=100)
    state_dict = ckpt.get('state_dict', ckpt)
    teacher.load_state_dict(state_dict)
    
    # Freeze the base teacher
    teacher.to(device).eval()
    for p in teacher.parameters():
        p.requires_grad = False
        
    # Wrap with SiNGER adapter (adapter is trainable)
    wrapper = SingerTeacherWrapper(teacher, rank=rank).to(device)
    wrapper.train() # Wrapper needs to train its adapters
    
    n_frozen = sum(p.numel() for p in teacher.parameters()) / 1e6
    n_trainable = sum(p.numel() for p in wrapper.parameters() if p.requires_grad)
    log.info(f"SiNGER Teacher ready: {n_frozen:.1f}M frozen base, {n_trainable} trainable adapter params.")
    
    return wrapper


class SingerDistillationLoss(nn.Module):
    """
    Computes SiNGER loss: Feature KD + Outlier Suppression + Gram Matching.
    """
    def __init__(
        self, 
        lambda_kd: float = 2.0, 
        lambda_outlier: float = 0.5, 
        lambda_gram: float = 0.1,
        percentile: float = 0.95
    ):
        super().__init__()
        self.lambda_kd = lambda_kd
        self.lambda_outlier = lambda_outlier
        self.lambda_gram = lambda_gram
        self.percentile = percentile

    def forward(
        self,
        student_features: torch.Tensor,
        teacher_features_refined: torch.Tensor,
        teacher_features_raw: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        
        # 1. Feature Matching (MSE) between student and refined teacher tokens
        kd_loss = F.mse_loss(student_features, teacher_features_refined)

        # 2. Outlier Suppression Loss (on refined features)
        norms = teacher_features_refined.norm(dim=-1)
        thresh = torch.quantile(norms, self.percentile, dim=1, keepdim=True)
        outlier_mask = (norms > thresh).float()
        outlier_loss = (norms * outlier_mask).mean()

        # 3. Information Preservation / Gram Matching
        def compute_gram(x):
            x = x / (x.norm(dim=-1, keepdim=True) + 1e-8)
            return torch.bmm(x, x.transpose(1, 2))

        gram_raw = compute_gram(teacher_features_raw)
        gram_refined = compute_gram(teacher_features_refined)
        gram_loss = F.mse_loss(gram_refined, gram_raw)

        total_singer = (self.lambda_kd * kd_loss) + \
                       (self.lambda_outlier * outlier_loss) + \
                       (self.lambda_gram * gram_loss)

        return total_singer, kd_loss, outlier_loss


# ─────────────────────────────────────────────
#  8.  Optimiser helpers
# ─────────────────────────────────────────────

def build_optimizer(
    model: nn.Module,
    lr: float           = 1e-4,
    alpha_lr: float     = 1e-3,
    weight_decay: float = 1e-2,
    singer_params: Optional[list] = None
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

    groups = [
        {"params": backbone_params, "lr": lr,       "weight_decay": weight_decay},
        {"params": head_params,     "lr": lr,       "weight_decay": weight_decay},
        {"params": alpha_params,    "lr": alpha_lr, "weight_decay": 0.0},
    ]
    
    # Track SiNGER's trainable teacher adapter if provided
    if singer_params:
        groups.append({"params": singer_params, "lr": lr, "weight_decay": weight_decay})

    log.info(f"Optimizer | backbone={len(backbone_params)}, head={len(head_params)}, alpha={len(alpha_params)} params")
    if singer_params:
        log.info(f"Optimizer | SiNGER adapter params={len(singer_params)}")
        
    return AdamW(groups)


def rebuild_optimizer_for_phase2(
    model: nn.Module,
    old_optimizer: AdamW,
    lr: float           = 1e-4,
    alpha_lr: float     = 1e-3,
    weight_decay: float = 1e-2,
    singer_params: Optional[list] = None
) -> AdamW:
    old_state = {}
    for group in old_optimizer.param_groups:
        for p in group["params"]:
            if p in old_optimizer.state:
                old_state[p.data_ptr()] = old_optimizer.state[p]

    new_opt = build_optimizer(model, lr=lr, alpha_lr=alpha_lr, weight_decay=weight_decay, singer_params=singer_params)

    for group in new_opt.param_groups:
        for p in group["params"]:
            ptr = p.data_ptr()
            if ptr in old_state:
                new_opt.state[p] = old_state[ptr]

    log.info("[Phase 2] Optimizer rebuilt — Adam state preserved.")
    return new_opt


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
    singer_loss_fn: Optional[SingerDistillationLoss] = None,
) -> tuple[float, float, int]:

    model.train()
    total_loss = correct = total = 0

    for step, (imgs, labels) in enumerate(loader):
        imgs, labels = imgs.to(device), labels.to(device)

        # Use new feature-extraction forward
        student_logits, student_features = forward_with_features(model, imgs)

        # ── Loss ───────────────────────────────────────────────────
        ce_loss = F.cross_entropy(student_logits, labels)

        if teacher is not None and singer_loss_fn is not None:
            # SiNGER extraction
            t_logits, t_feat_ref, t_feat_raw = teacher(imgs)
            singer_total, kd_loss, out_loss = singer_loss_fn(student_features, t_feat_ref, t_feat_raw)
            combined_loss = ce_loss + singer_total
        else:
            combined_loss = ce_loss
            kd_loss = out_loss = torch.tensor(0.0)

        # Alpha L1 regularisation
        active_alphas = torch.stack([
            m.alpha for m in model.blocks
            if isinstance(m, AlphaGatedBlock) and m.active
        ])
        reg = active_alphas.mean() + (active_alphas*(1-active_alphas)).mean()
        # reg = 0
        loss = combined_loss + alpha_reg * reg

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        with torch.no_grad():
            for m in model.blocks:
                if isinstance(m, AlphaGatedBlock) and m.active:
                    m.alpha_raw.clamp_(-6.0, 6.0)

        total_loss += loss.item()
        correct    += student_logits.argmax(1).eq(labels).sum().item()
        total      += labels.size(0)
        global_step += 1
        
        pruner.step(global_step)

        if step % 50 == 0:
            active = sum(1 for m in model.blocks if isinstance(m, AlphaGatedBlock) and m.active)
            log.info(
                f"[{phase_label}] Epoch {epoch} | step {step}/{len(loader)} | "
                f"loss={loss.item():.4f} ce={ce_loss.item():.4f} "
                f"kd={kd_loss.item():.4f} outlier={out_loss.item():.4f} | "
                f"active_layers={active}"
            )

    return total_loss / len(loader), 100.0 * correct / total, global_step


# ─────────────────────────────────────────────
#  10.  Evaluation
# ─────────────────────────────────────────────

@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    total_loss = correct = total = 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        logits = model(imgs)
        total_loss += F.cross_entropy(logits, labels, reduction="sum").item()
        correct    += logits.argmax(1).eq(labels).sum().item()
        total      += labels.size(0)
    return total_loss / total, 100.0 * correct / total


# ─────────────────────────────────────────────
#  11.  Main
# ─────────────────────────────────────────────

def main(
    data_dir: str        = "./data",
    batch_size: int      = 64,
    num_workers: int     = 4,
    init_alpha: float    = 0.9,
    alpha_reg_p1: float       = 0.01,
    alpha_threshold_p1: float = 0.20,
    min_discovery_epochs: int = 5,
    stability_window: int     = 3,
    stability_eps: float      = 0.05,
    alpha_reg_p2: float       = 1e-5,
    alpha_threshold_p2: float = 0.05,
    prune_check_every: int = 100,
    min_layers: int        = 4,
    lr: float              = 2e-5,
    alpha_lr: float        = 1e-3,
    weight_decay: float    = 1e-2,
    epochs: int            = 40,
    warmup_epochs: int     = 2,
    device_str: str        = "cuda:0",
    save_path: str         = "vit_cifar100_pruned_singer.pt",
    log_file: str          = "logs/training_singer11.log",
    teacher_checkpoint: Optional[str] = None,
    # SiNGER Specific params
    singer_rank: int           = 8,
    singer_lambda_kd: float    = 2.0,
    singer_lambda_outlier: float = 0.5,
    singer_lambda_gram: float  = 0.1,
):
    setup_logging(log_file=log_file)
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device}")

    log.info(f"batch_size: {batch_size}")
    log.info(f"num_workers: {num_workers}")
    log.info(f"init_alpha: {init_alpha}")
    log.info(f"alpha_reg_p1: {alpha_reg_p1}")
    log.info(f"alpha_threshold_p1: {alpha_threshold_p1}")
    log.info(f"min_discovery_epochs: {min_discovery_epochs}")
    log.info(f"stability_window: {stability_window}")
    log.info(f"stability_eps: {stability_eps}")
    log.info(f"alpha_reg_p2: {alpha_reg_p2}")
    log.info(f"alpha_threshold_p2: {alpha_threshold_p2}")
    log.info(f"prune_check_every: {prune_check_every}")
    log.info(f"min_layers: {min_layers}")
    log.info(f"lr: {lr}")
    log.info(f"alpha_lr: {alpha_lr}")
    log.info(f"weight_decay: {weight_decay}")
    log.info(f"epochs: {epochs}")
    log.info(f"warmup_epochs: {warmup_epochs}")
    
    log.info(f"teacher_checkpoint: {teacher_checkpoint}")
    log.info(f"singer_rank: {singer_rank}")
    log.info(f"singer_lambda_kd: {singer_lambda_kd}")
    log.info(f"singer_lambda_outlier: {singer_lambda_outlier}")
    log.info(f"singer_lambda_gram: {singer_lambda_gram}")

    # ── Build model ────────────────────────────────────────────────
    log.info("Loading pretrained ViT-B/16 from timm …")
    model = timm.create_model("vit_base_patch16_224", pretrained=True)
    model = wrap_vit_with_alpha_gates(model, init_alpha=init_alpha)
    model = replace_head_for_cifar100(model, num_classes=100)
    model = model.to(device)

    # ── Phase 1: freeze backbone ───────────────────────────────────
    freeze_backbone(model)

    # ── Teacher & SiNGER (optional) ────────────────────────────────
    teacher_wrapper = None
    singer_loss_fn  = None
    singer_params   = None

    if teacher_checkpoint is not None:
        teacher_wrapper = load_singer_teacher(teacher_checkpoint, device, rank=singer_rank)
        singer_params = [p for p in teacher_wrapper.parameters() if p.requires_grad]
        
        singer_loss_fn = SingerDistillationLoss(
            lambda_kd=singer_lambda_kd,
            lambda_outlier=singer_lambda_outlier,
            lambda_gram=singer_lambda_gram
        )
        log.info(f"SiNGER enabled | rank={singer_rank} kd={singer_lambda_kd} outlier={singer_lambda_outlier}")
    else:
        log.info("No teacher provided — training with plain cross-entropy.")

    # ── Data ───────────────────────────────────────────────────────
    train_loader, val_loader = get_cifar100_loaders(data_dir, batch_size, num_workers)

    # ── Optimiser ─────────────────────────────────────────────────
    optimizer = build_optimizer(model, lr=lr, alpha_lr=alpha_lr, weight_decay=weight_decay, singer_params=singer_params)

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

    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, epochs - warmup_epochs))

    # ── Training loop ──────────────────────────────────────────────
    global_step = 0
    best_acc    = 0.0
    alpha_reg   = alpha_reg_p1

    for epoch in range(1, epochs + 1):

        if epoch <= warmup_epochs:
            factor = epoch / warmup_epochs
            for pg in optimizer.param_groups:
                base = alpha_lr if pg.get("weight_decay", 0) == 0.0 else lr
                pg["lr"] = base * factor

        phase_label = pc.phase
        train_loss, train_acc, global_step = train_one_epoch(
            model, train_loader, optimizer, pruner,
            device, epoch, global_step,
            alpha_reg      = alpha_reg,
            phase_label    = phase_label,
            teacher        = teacher_wrapper,
            singer_loss_fn = singer_loss_fn,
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

        just_transitioned = pc.record_epoch(epoch)
        if just_transitioned:
            unfreeze_backbone(model)
            
            optimizer = rebuild_optimizer_for_phase2(
                model, optimizer,
                lr=lr, alpha_lr=alpha_lr, weight_decay=weight_decay,
                singer_params=singer_params
            )

            remaining = max(1, epochs - epoch)
            scheduler = CosineAnnealingLR(optimizer, T_max=remaining)
            alpha_reg = alpha_reg_p2

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                "epoch":            epoch,
                "model_state":      model.state_dict(),
                "val_acc":          val_acc,
            }, save_path)
            log.info(f"  ✔  Best saved → {save_path}  (val_acc={val_acc:.2f}%)")

    pruner.summary()


if __name__ == "__main__":
    main(
        teacher_checkpoint="/home/gourish/work/ishan/fast-differential-privacy/examples/poolformer/logs/vit_base_20260110_124523/best_model.pth"
    )