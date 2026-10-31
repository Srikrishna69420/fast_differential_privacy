"""
Training script for:
  --mode task1  : load pruned checkpoint, train early-exit classifiers only
  --mode task2  : joint pruning + early-exit from scratch (one training run)

Both modes share the same data loading, evaluation, and CLI structure.

Quick start
-----------
# Task 1: add early exits to a pruned model
python train_combined.py --mode task1 \
    --pruning_ckpt checkpoints/phase2_best_layers_9.pt \
    --arch vit_large_patch16_224 \
    --epochs 10 --lr 1e-4

# Task 2: joint pruning + early exit
python train_combined.py --mode task2 \
    --arch vit_base_patch16_224 \
    --epochs 30 --lr 2e-5 --alpha_lr 1e-2
"""

import argparse
import logging
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from timm.data.mixup import Mixup

from pruned_envit import PrunedEnViT
from joint_envit  import JointEnViT, AlphaGatedBlock

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ── data ─────────────────────────────────────────────────────────────────────

def get_loaders(data_dir, batch_size, num_workers=4):
    mean = (0.485, 0.456, 0.406)
    std  = (0.229, 0.224, 0.225)
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.Resize(224),
        transforms.RandAugment(num_ops=2, magnitude=9),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
        transforms.RandomErasing(p=0.25),
    ])
    val_tf = transforms.Compose([
        transforms.Resize(224),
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


# ── optimizer ────────────────────────────────────────────────────────────────

def build_optimizer(model, lr, alpha_lr, weight_decay):
    """
    Three param groups:
      - backbone weights (low lr, has weight decay)
      - exit classifier weights (same lr as backbone)
      - alpha_raw gates (high lr, no weight decay)
    """
    alpha_params, classifier_params, backbone_params = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "alpha_raw" in name:
            alpha_params.append(p)
        elif "classifiers" in name:
            classifier_params.append(p)
        else:
            backbone_params.append(p)

    groups = [
        {"params": backbone_params,   "lr": lr,       "weight_decay": weight_decay},
        {"params": classifier_params, "lr": lr,       "weight_decay": weight_decay},
        {"params": alpha_params,      "lr": alpha_lr, "weight_decay": 0.0},
    ]
    log.info(f"Param groups: backbone={len(backbone_params)}, "
             f"classifiers={len(classifier_params)}, alpha={len(alpha_params)}")
    return AdamW(groups)


# ── evaluation ───────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model, loader, device, threshold=0.5):
    model.eval()
    correct = total = 0
    exit_counts = {}
    exit_misses = {}

    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        logits, exit_idx = model(imgs, threshold=threshold)
        
        preds = logits.argmax(1)
        correct_mask = preds.eq(labels)
        
        correct += correct_mask.sum().item()
        total   += labels.size(0)
        
        for i in range(labels.size(0)):
            e_idx = exit_idx[i].item()
            exit_counts[e_idx] = exit_counts.get(e_idx, 0) + 1
            if not correct_mask[i].item():
                exit_misses[e_idx] = exit_misses.get(e_idx, 0) + 1

    acc = 100.0 * correct / total

    # Determine which layers are actually active (executed) in this model.
    if hasattr(model, "_active_idxs"):
        active_idxs = model._active_idxs()           # JointEnViT
    elif hasattr(model, "active_idxs"):
        active_idxs = model.active_idxs              # PrunedEnViT
    else:
        active_idxs = list(range(model.num_layers))  # plain EnViT

    speedup = _compute_speedup(exit_counts, model.exit_layers, active_idxs, model.num_layers)
    
    return acc, speedup, exit_counts, exit_misses


def _compute_speedup(exit_counts, exit_layers, active_idxs, total_layers):
    """
    Speedup relative to the ORIGINAL uncompressed model (total_layers = 12).

    Baseline (denominator) = total_layers, always fixed.
    Cost at exit = number of active layers actually executed up to that exit.

    This means layer-10 in a model with [3,7,9] dropped maps to cost=8,
    giving speedup = 12/8 = 1.5x, correctly reflecting savings vs original.
    """
    n = sum(exit_counts.values())
    if n == 0:
        return 1.0

    active_set = sorted(active_idxs)

    def executed_up_to(layer_idx):
        return sum(1 for a in active_set if a <= layer_idx)

    weighted_cost = sum(
        count * executed_up_to(exit_layers[ei])
        for ei, count in exit_counts.items()
    )
    return (n * total_layers) / max(weighted_cost, 1)


# ── Task 1 training loop ─────────────────────────────────────────────────────

def train_task1(cfg):
    """Load pruned checkpoint → train only the exit classifiers."""
    log.info("=== TASK 1: Early-exit on pruned backbone ===")
    device = torch.device(cfg.device)

    train_loader, val_loader = get_loaders(cfg.data_dir, cfg.batch_size)

    model = PrunedEnViT.from_pruning_checkpoint(
        ckpt_path       = cfg.pruning_ckpt,
        arch            = cfg.arch,
        num_classes     = 100,
        exit_every      = cfg.exit_every,
        p_max           = cfg.p_max,
        alpha           = cfg.alpha,
        temperature     = cfg.temperature,
        exit_threshold  = cfg.threshold,
        freeze_backbone = False,
        device          = str(device),
    ).to(device)

    log.info(model.describe())

    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    best_acc = 0.0
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total_loss = 0.0
        for step, (imgs, labels) in enumerate(train_loader):
            imgs, labels = imgs.to(device), labels.to(device)
            loss, _, _ = model(imgs, labels)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

            if step % 100 == 0:
                log.info(f"[task1] Ep {epoch} {step}/{len(train_loader)} loss={loss.item():.4f}")

        scheduler.step()
        
        acc, speedup, dist, misses = evaluate(model, val_loader, device, cfg.threshold)
        log.info(f"[task1] Ep {epoch} | val_acc={acc:.2f}% | "
                 f"speedup={speedup:.2f}x | exits={dist} | misses={misses}")

        if acc > best_acc:
            best_acc = acc
            os.makedirs("checkpoints", exist_ok=True)
            torch.save({
                "epoch": epoch, "model_state": model.state_dict(),
                "val_acc": acc, "speedup": speedup,
            }, cfg.save_path)
            log.info(f"  ✔  Saved → {cfg.save_path}  (acc={acc:.2f}%)")

    log.info(f"Task 1 done. Best acc={best_acc:.2f}%")


# ── Task 2 training loop ─────────────────────────────────────────────────────

def train_task2(cfg):
    """Joint pruning + early-exit training."""
    log.info("=== TASK 2: Joint pruning + early-exit ===")
    log.info(f"Config: {cfg}")
    device = torch.device(cfg.device)

    train_loader, val_loader = get_loaders(cfg.data_dir, cfg.batch_size)
    mixup_fn = Mixup(
        mixup_alpha=0.2, cutmix_alpha=0.2, prob=0.3,
        switch_prob=0.5, label_smoothing=0.1, num_classes=100,
    )

    model = JointEnViT(
        timm_model_name = cfg.arch,
        pretrained      = True,
        num_classes     = 100,
        exit_every      = cfg.exit_every,
        init_alpha      = cfg.init_alpha,
        p_max           = cfg.p_max,
        alpha           = cfg.alpha,
        temperature     = cfg.temperature,
        exit_threshold  = cfg.threshold,
        lambda_bimodal  = cfg.lambda_bimodal,
        lambda_budget   = cfg.lambda_budget,
        target_keep     = cfg.target_keep,
        pruner_kwargs   = dict(
            threshold    = cfg.alpha_threshold,
            check_every  = cfg.prune_check_every,
            min_layers   = cfg.min_layers,
            cooldown     = cfg.prune_cooldown,
        ),
    ).to(device)

    log.info(model.describe())
    log.info(f"Total parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    log.info(f"Total trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.2f}M")
    log.info(f"Total non-trainable parameters: {sum(p.numel() for p in model.parameters() if not p.requires_grad) / 1e6:.2f}M")
    log.info(f"Total parameters in exit classifiers: {sum(p.numel() for p in model.classifiers.parameters()) / 1e6:.2f}M")

    optimizer = build_optimizer(model, cfg.lr, cfg.alpha_lr, cfg.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    best_acc_per_layer = {}
    global_step        = 0

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total_loss = correct = total = 0

        for step, (imgs, labels) in enumerate(train_loader):
            imgs, labels = imgs.to(device), labels.to(device)
            hard_labels  = labels.clone()

            if mixup_fn is not None:
                imgs, labels = mixup_fn(imgs, labels)

            result = model(imgs, labels)
            loss, exit_logits, exit_masks, info = result

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            with torch.no_grad():
                for b in model.blocks:
                    if isinstance(b, AlphaGatedBlock) and b.active:
                        b.alpha_raw.clamp_(-6.0, 6.0)

            total_loss += loss.item()
            if exit_logits and exit_logits[-1].numel() > 0:
                remain = exit_masks[-1].nonzero(as_tuple=True)[0]
                preds  = exit_logits[-1].argmax(1)
                correct += preds.eq(hard_labels[remain]).sum().item()
                total   += remain.numel()

            global_step += 1
            model.pruner.step(global_step)

            if step % 100 == 0:
                log.info(
                    f"[task2] Ep {epoch} {step}/{len(train_loader)} | "
                    f"loss={loss.item():.4f} "
                    f"envit={info['envit_loss']:.4f} "
                    f"reg={info['reg_loss']:.4f} | "
                    f"active={info['active_layers']} exits={info['num_exits']}"
                )

        scheduler.step()

        acc, speedup, dist, misses = evaluate(model, val_loader, device, cfg.threshold)
        active = len(model._active_idxs())
        log.info(
            f"[task2] Ep {epoch} | val_acc={acc:.2f}% | "
            f"speedup={speedup:.2f}x | active_layers={active} | exits={dist} | misses={misses}"
        )
        log.info(model.describe())

        if acc > best_acc_per_layer.get(active, 0.0):
            best_acc_per_layer[active] = acc
            base, ext = os.path.splitext(cfg.save_path)
            path = f"{base}_layers{active}{ext}"
            os.makedirs("checkpoints", exist_ok=True)
            torch.save({
                "epoch": epoch, "model_state": model.state_dict(),
                "val_acc": acc, "speedup": speedup,
                "active_layers": active, "drop_history": model.pruner.drop_history,
            }, path)
            log.info(f"  ✔  Saved → {path}  (acc={acc:.2f}%)")
            log.info("Alpha table:\n" + model.pruner.alpha_table())

    log.info("Task 2 done. Pareto frontier:")
    for layers, acc in sorted(best_acc_per_layer.items(), reverse=True):
        log.info(f"  {layers} layers: {acc:.2f}%")


# ── CLI ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--mode", choices=["task1", "task2"], required=True)

    # shared
    p.add_argument("--arch",        default="vit_base_patch16_224")
    p.add_argument("--data_dir",    default="./data")
    p.add_argument("--batch_size",  type=int,   default=64)
    p.add_argument("--epochs",      type=int,   default=10)
    p.add_argument("--lr",          type=float, default=5e-5)
    p.add_argument("--alpha_lr",    type=float, default=5e-3)
    p.add_argument("--weight_decay",type=float, default=1e-2)
    p.add_argument("--exit_every",  type=int,   default=2)
    p.add_argument("--p_max",       type=float, default=0.3)
    p.add_argument("--alpha",       type=float, default=0.5)
    p.add_argument("--temperature", type=float, default=4.0)
    p.add_argument("--threshold",   type=float, default=0.5)
    p.add_argument("--save_path",   default="checkpoints/combined_best.pt")
    p.add_argument("--device",      default="cuda" if torch.cuda.is_available() else "cpu")

    # task 1 only
    p.add_argument("--pruning_ckpt", default=None,
                   help="[task1] Path to pruning phase-2 checkpoint")

    # task 2 only
    p.add_argument("--init_alpha",        type=float, default=0.9)
    p.add_argument("--lambda_bimodal",    type=float, default=0.1)
    p.add_argument("--lambda_budget",     type=float, default=0.5)
    p.add_argument("--target_keep",       type=float, default=0.7)
    p.add_argument("--alpha_threshold",   type=float, default=0.5)
    p.add_argument("--prune_check_every", type=int,   default=100)
    p.add_argument("--min_layers",        type=int,   default=9)
    p.add_argument("--prune_cooldown",    type=int,   default=300)

    return p.parse_args()


def main():
    cfg = parse_args()
    if cfg.mode == "task1":
        assert cfg.pruning_ckpt, "--pruning_ckpt required for task1"
        train_task1(cfg)
    else:
        train_task2(cfg)


if __name__ == "__main__":
    main()