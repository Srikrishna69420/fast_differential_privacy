"""
test.py — Evaluate a pruned ViT-B/16 checkpoint on CIFAR-100
=============================================================

Usage
-----
    python test.py --checkpoint vit_cifar100_pruned.pt
    python test.py --checkpoint vit_cifar100_pruned.pt --data_dir ./data --batch_size 128

What this script does
---------------------
1.  Rebuilds the exact same wrapped ViT architecture used during training.
2.  Restores dropped-layer flags from the checkpoint's drop_history so the
    model topology matches what was saved (active=False blocks become identity).
3.  Loads the saved weights (model_state_dict).
4.  Runs inference on the CIFAR-100 test set.
5.  Reports:
      • Top-1 and Top-5 accuracy
      • Per-class accuracy table
      • Alpha value for every layer (active and dropped)
      • Layer compression summary (how many layers were pruned and when)
"""

import argparse
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import vit_b_16

# ── Import shared components from the training script ──────────────────────
# AlphaGatedBlock and the model-building helpers are defined there; we reuse
# them directly so the architecture is guaranteed to be identical.
from compress import (
    AlphaGatedBlock,
    wrap_vit_with_alpha_gates,
    replace_head_for_cifar100,
)

# ─────────────────────────────────────────────
#  CIFAR-100 class names (for per-class table)
# ─────────────────────────────────────────────

CIFAR100_CLASSES = [
    "apple", "aquarium_fish", "baby", "bear", "beaver", "bed", "bee", "beetle",
    "bicycle", "bottle", "bowl", "boy", "bridge", "bus", "butterfly", "camel",
    "can", "castle", "caterpillar", "cattle", "chair", "chimpanzee", "clock",
    "cloud", "cockroach", "couch", "crab", "crocodile", "cup", "dinosaur",
    "dolphin", "elephant", "flatfish", "forest", "fox", "girl", "hamster",
    "house", "kangaroo", "keyboard", "lamp", "lawn_mower", "leopard", "lion",
    "lizard", "lobster", "man", "maple_tree", "motorcycle", "mountain", "mouse",
    "mushroom", "oak_tree", "orange", "orchid", "otter", "palm_tree", "pear",
    "pickup_truck", "pine_tree", "plain", "plate", "poppy", "porcupine",
    "possum", "rabbit", "raccoon", "ray", "road", "rocket", "rose", "sea",
    "seal", "shark", "shrew", "skunk", "skyscraper", "snail", "snake",
    "spider", "squirrel", "streetcar", "sunflower", "sweet_pepper", "table",
    "tank", "telephone", "television", "tiger", "tractor", "train", "trout",
    "tulip", "turtle", "wardrobe", "whale", "willow_tree", "wolf", "woman",
    "worm",
]


# ─────────────────────────────────────────────
#  Model loading
# ─────────────────────────────────────────────

def load_model(checkpoint_path: str, device: torch.device, num_classes: int = 100) -> tuple:
    """
    Rebuild the wrapped ViT, restore dropped-layer flags, and load weights.

    Returns
    -------
    model   : nn.Module  — ready for inference (eval mode)
    ckpt    : dict       — full checkpoint for metadata access
    """
    print(f"\nLoading checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device)

    # 1. Build the same architecture as training
    #    We use random init here — weights are overwritten by load_state_dict.
    model = vit_b_16()
    model = wrap_vit_with_alpha_gates(model, init_alpha=0.9)
    model = replace_head_for_cifar100(model, num_classes=num_classes)

    # 2. Restore which layers were dropped.
    #    drop_history entries: (global_step, layer_idx, alpha_at_drop, phase)
    #    We mark those blocks as inactive before loading weights so that the
    #    state_dict shape expectations are consistent.
    dropped_indices = {entry[1] for entry in ckpt.get("drop_history", [])}
    for m in model.encoder.layers:
        if isinstance(m, AlphaGatedBlock) and m.layer_idx in dropped_indices:
            m.active = False
            for p in m.parameters():
                p.requires_grad = False

    # 3. Load saved weights
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()

    return model, ckpt


# ─────────────────────────────────────────────
#  Data loader (test split only)
# ─────────────────────────────────────────────

def get_test_loader(
    data_dir: str   = "./data",
    batch_size: int = 128,
    num_workers: int = 4,
    image_size: int  = 224,
) -> DataLoader:
    mean = (0.5071, 0.4867, 0.4408)
    std  = (0.2675, 0.2565, 0.2761)

    tf = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    ds = datasets.CIFAR100(data_dir, train=False, transform=tf, download=True)
    return DataLoader(
        ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )


# ─────────────────────────────────────────────
#  Evaluation
# ─────────────────────────────────────────────

@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int = 100,
) -> dict:
    """
    Returns a results dict with:
      top1_acc, top5_acc, per_class_correct, per_class_total, loss
    """
    model.eval()
    total_loss    = 0.0
    total         = 0
    top1_correct  = 0
    top5_correct  = 0

    per_class_correct = torch.zeros(num_classes, dtype=torch.long)
    per_class_total   = torch.zeros(num_classes, dtype=torch.long)

    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        logits = model(imgs)

        total_loss += F.cross_entropy(logits, labels, reduction="sum").item()
        total      += labels.size(0)

        # Top-1
        pred1 = logits.argmax(dim=1)
        top1_correct += pred1.eq(labels).sum().item()

        # Top-5
        top5_preds = logits.topk(5, dim=1).indices          # (B, 5)
        top5_correct += top5_preds.eq(labels.unsqueeze(1)).any(dim=1).sum().item()

        # Per-class
        for cls in range(num_classes):
            mask = labels == cls
            per_class_correct[cls] += pred1[mask].eq(labels[mask]).sum().item()
            per_class_total[cls]   += mask.sum().item()

    print(f"Top-1 correct: {top1_correct}, Total: {total}")
    print(f"Top-5 correct: {top5_correct}, Total: {total}")
    return {
        "loss":              total_loss / total,
        "top1_acc":          100.0 * top1_correct  / total,
        "top5_acc":          100.0 * top5_correct  / total,
        "per_class_correct": per_class_correct,
        "per_class_total":   per_class_total,
    }


# ─────────────────────────────────────────────
#  Report helpers
# ─────────────────────────────────────────────

def print_alpha_report(model: nn.Module, drop_history: list):
    """Print a visual table of alpha values and layer status."""
    print("\n" + "="*62)
    print("  Alpha / Layer Report")
    print("="*62)

    dropped_at = {entry[1]: entry for entry in drop_history}  # layer_idx → entry

    for m in model.encoder.layers:
        if not isinstance(m, AlphaGatedBlock):
            continue

        a       = m.alpha.item()
        bar_len = int(a * 20)
        bar     = "█" * bar_len + "░" * (20 - bar_len)

        if m.active:
            status = "active"
            detail = ""
        else:
            entry  = dropped_at.get(m.layer_idx, ())
            phase  = entry[3] if len(entry) > 3 else "?"
            step   = entry[0] if entry else "?"
            status = "DROPPED"
            detail = f"  ← step {step}, phase={phase}"

        print(f"  Layer {m.layer_idx:>2d} │ {bar} │ α={a:.4f} │ {status}{detail}")

    active  = sum(1 for m in model.encoder.layers
                  if isinstance(m, AlphaGatedBlock) and m.active)
    total   = sum(1 for m in model.encoder.layers if isinstance(m, AlphaGatedBlock))
    dropped = total - active
    print(f"\n  Total layers : {total}")
    print(f"  Active       : {active}  ({100*active/total:.1f}%)")
    print(f"  Dropped      : {dropped}  ({100*dropped/total:.1f}% compression)")
    print("="*62)


def print_accuracy_report(results: dict, top_n: int = 20):
    """Print overall accuracy and the top_n best/worst per-class results."""
    print("\n" + "="*62)
    print("  Accuracy Report")
    print("="*62)
    print(f"  Loss      : {results['loss']:.4f}")
    print(f"  Top-1 Acc : {results['top1_acc']:.2f}%")
    print(f"  Top-5 Acc : {results['top5_acc']:.2f}%")

    # Per-class accuracy
    per_class_acc = []
    for cls in range(len(CIFAR100_CLASSES)):
        n = results["per_class_total"][cls].item()
        c = results["per_class_correct"][cls].item()
        acc = 100.0 * c / n if n > 0 else 0.0
        per_class_acc.append((cls, CIFAR100_CLASSES[cls], acc, c, n))

    per_class_acc.sort(key=lambda x: x[2], reverse=True)

    print(f"\n  Top-{top_n} best classes:")
    print(f"  {'Class':<22} {'Acc':>7}  {'Correct':>8} / {'Total':>5}")
    print(f"  {'-'*50}")
    for cls, name, acc, c, n in per_class_acc[:top_n]:
        print(f"  {name:<22} {acc:>6.2f}%  {c:>8d} / {n:>5d}")

    print(f"\n  Bottom-{top_n} worst classes:")
    print(f"  {'Class':<22} {'Acc':>7}  {'Correct':>8} / {'Total':>5}")
    print(f"  {'-'*50}")
    for cls, name, acc, c, n in per_class_acc[-top_n:]:
        print(f"  {name:<22} {acc:>6.2f}%  {c:>8d} / {n:>5d}")

    print("="*62)


def print_checkpoint_metadata(ckpt: dict):
    """Print training metadata stored in the checkpoint."""
    print("\n" + "="*62)
    print("  Checkpoint Metadata")
    print("="*62)
    print(f"  Saved at epoch       : {ckpt.get('epoch', 'N/A')}")
    print(f"  Val acc at save      : {ckpt.get('val_acc', 'N/A'):.2f}%")
    print(f"  Training phase       : {ckpt.get('phase', 'N/A')}")
    print(f"  Transition epoch     : {ckpt.get('transition_epoch', 'N/A')}")

    drop_history = ckpt.get("drop_history", [])
    if drop_history:
        print(f"\n  Drop history ({len(drop_history)} layers dropped):")
        for step, layer_idx, alpha_val, phase in drop_history:
            print(f"    Layer {layer_idx:>2d}  α={alpha_val:.4f}  "
                  f"step={step}  phase={phase}")
    else:
        print("\n  No layers were dropped.")

    alpha_values = ckpt.get("alpha_values", {})
    if alpha_values:
        print(f"\n  Saved alpha snapshot (at best checkpoint):")
        for idx, val in sorted(alpha_values.items()):
            bar = "█" * int(val * 20) + "░" * (20 - int(val * 20))
            print(f"    Layer {idx:>2d} │ {bar} │ {val:.4f}")

    print("="*62)


# ─────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a pruned ViT-B/16 checkpoint on CIFAR-100"
    )
    parser.add_argument(
        "--checkpoint", type=str, default="vit_cifar100_pruned.pt",
        help="Path to the .pt checkpoint file",
    )
    parser.add_argument(
        "--data_dir", type=str, default="./data",
        help="Directory where CIFAR-100 is stored (or will be downloaded)",
    )
    parser.add_argument(
        "--batch_size", type=int, default=128,
        help="Batch size for inference",
    )
    parser.add_argument(
        "--num_workers", type=int, default=4,
        help="DataLoader worker processes",
    )
    parser.add_argument(
        "--device", type=str, default="cuda",
        help="Device: 'cuda' or 'cpu'",
    )
    parser.add_argument(
        "--top_n", type=int, default=10,
        help="How many best/worst per-class results to show",
    )
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load model + checkpoint
    model, ckpt = load_model(args.checkpoint, device)

    # Print checkpoint metadata first so context is clear
    print_checkpoint_metadata(ckpt)

    # Alpha / layer structure report
    print_alpha_report(model, ckpt.get("drop_history", []))

    # Run evaluation
    print("\nRunning evaluation on CIFAR-100 test set …")
    loader  = get_test_loader(args.data_dir, args.batch_size, args.num_workers)
    results = evaluate(model, loader, device)

    # Accuracy report
    print_accuracy_report(results, top_n=args.top_n)


if __name__ == "__main__":
    main()