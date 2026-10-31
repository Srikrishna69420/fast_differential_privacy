"""
evaluate_cls_layers.py
----------------------
Post-training evaluation: apply the trained classifier head (from the final
transformer block) to the CLS token of each of the last k blocks individually.

This tests whether the CLS consistency loss succeeded in aligning intermediate
representations with the final layer's representation space — if it did, the
final head should transfer to earlier layers with little accuracy drop.

Usage
-----
python evaluate_cls_layers.py \
    --checkpoint best_model.pth \
    --model deit_base_patch16_224 \
    --data CIFAR100 \
    --cls_k 4 \
    --dimension 224

No training happens here. The script is read-only w.r.t. the model.
"""

import argparse
import csv
import json
import logging
import os
import sys
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import timm
from opacus.validators import ModuleValidator
from tqdm import tqdm
from torch.utils.data import Dataset
import pandas as pd
from PIL import Image

class EyePACSDataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None):
        self.labels_df = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.labels_df)

    def __getitem__(self, idx):
        img_name = os.path.join(self.img_dir, self.labels_df.iloc[idx, 0] + ".jpeg")
        label = int(self.labels_df.iloc[idx, 1])
        img = Image.open(img_name)
        if self.transform:
            img = self.transform(img)
            
        return img, label

def setup_logging(args):
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_dir = f'eval_results/{args.model}_{args.data}_k{args.cls_k}_{timestamp}'
    os.makedirs(log_dir, exist_ok=True)
    
    log_filename = (
        f'{log_dir}/eval_{args.model}_{args.data}'
        f'_k{args.cls_k}_{timestamp}.log'
    )
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.handlers = []

    fh = logging.FileHandler(log_filename)
    fh.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(fh)

    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(logging.Formatter('%(message)s'))
    logger.addHandler(ch)

    return logger, log_filename, log_dir


# ---------------------------------------------------------------------------
# CLS token extraction — no hooks needed at eval, we use a wrapper instead
# ---------------------------------------------------------------------------

class CLSExtractorModel(nn.Module):
    """
    Wraps a timm ViT-style model and exposes the CLS token from each of the
    last k transformer blocks alongside the normal final logits.

    How it works
    ------------
    timm ViT forward is roughly:
        x = patch_embed(x) + pos_embed          # (B, N+1, D)
        x = blocks[0](x) ... blocks[-1](x)      # sequential transformer blocks
        x = norm(x)
        logits = head(x[:, 0])                  # CLS token → classifier

    We replicate this manually so we can grab x[:, 0] after each of the last k
    blocks, before the final norm + head.  Then we apply norm + head to each
    intermediate CLS token to get per-layer logits.

    Supported layouts
    -----------------
    - timm ViT / DeiT  (model.blocks, model.norm, model.head)
    - Partial support for Swin-style via fallback; extend _decompose() as needed.
    """

    def __init__(self, model: nn.Module, k: int):
        super().__init__()
        self.k = k
        self._decompose(model)

    def _decompose(self, model):
        """Split the model into pre-blocks, blocks, post-norm, and head."""
        if hasattr(model, 'blocks'):
            # Standard timm ViT / DeiT layout
            self.patch_embed   = model.patch_embed
            self.cls_token     = model.cls_token
            self.pos_embed     = model.pos_embed
            self.pos_drop      = getattr(model, 'pos_drop', nn.Identity())
            self.patch_drop    = getattr(model, 'patch_drop', nn.Identity())
            self.norm_pre      = getattr(model, 'norm_pre', nn.Identity())
            self.blocks        = model.blocks          # nn.Sequential or ModuleList
            self.norm          = model.norm
            self.head          = model.head            # Linear(D, num_classes)
            self._layout       = 'vit'
        else:
            raise ValueError(
                "Model layout not recognised. Only timm ViT/DeiT models are "
                "supported out of the box. Subclass CLSExtractorModel and "
                "override _decompose() for other architectures."
            )

        total_blocks = len(self.blocks)
        if self.k > total_blocks:
            raise ValueError(
                f"k={self.k} exceeds total blocks ({total_blocks}). "
                f"Reduce --cls_k."
            )
        self.monitor_start = total_blocks - self.k   # first block index to record
        logging.info(
            f"Model has {total_blocks} blocks. "
            f"Monitoring blocks {self.monitor_start} to {total_blocks - 1} "
            f"(last {self.k} blocks, 0-indexed)."
        )

    def forward(self, x):
        """
        Returns
        -------
        logits_final : Tensor (B, num_classes)  — normal model output
        per_layer    : list of k Tensors (B, num_classes), one per monitored block,
                       ordered from earliest (block monitor_start) to latest (final block).
                       per_layer[-1] is identical to logits_final (sanity check).
        """
        # --- Stem ---
        x = self.patch_embed(x)                         # (B, N, D)
        # Prepend CLS token
        cls = self.cls_token.expand(x.shape[0], -1, -1) # (B, 1, D)
        x = torch.cat((cls, x), dim=1)                  # (B, N+1, D)
        x = x + self.pos_embed
        x = self.pos_drop(x)
        x = self.patch_drop(x)
        x = self.norm_pre(x)

        # --- Transformer blocks ---
        per_layer_cls = []
        for i, blk in enumerate(self.blocks):
            x = blk(x)
            if i >= self.monitor_start:
                # Extract CLS token, apply final norm + head
                # Normalise before passing to head so scale differences across
                # layers don't artificially inflate or deflate logit magnitudes.
                cls_i = x[:, 0, :]                      # (B, D)
                cls_i_normed = self.norm(cls_i)          # layer norm over D
                logits_i = self.head(cls_i_normed)       # (B, num_classes)
                per_layer_cls.append(logits_i)

        # --- Final output (normal path) ---
        # timm applies norm to the full sequence then indexes CLS
        x_normed = self.norm(x)
        logits_final = self.head(x_normed[:, 0, :])

        # per_layer[-1] ≈ logits_final  (small diff: norm(x[:,0]) vs norm(x)[:,0])
        # Both are valid; logits_final follows the exact trained path.
        return logits_final, per_layer_cls


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(model_wrapper, dataloader, device, num_classes, k, logger):
    """
    Run the test set through the wrapper and collect per-layer accuracy.

    Returns
    -------
    results : list of dicts, one per layer, keys:
        layer_index   — absolute block index (0-based from start of model)
        layer_from_end — 1 = final block, k = earliest monitored block
        correct        — number of correct predictions
        total          — total samples
        accuracy       — percentage accuracy
    final_result : dict for the true final-layer output (sanity reference)
    """
    monitor_start = model_wrapper.monitor_start
    total_blocks  = len(model_wrapper.blocks)

    # Accumulators: k entries for per_layer logits + 1 for logits_final
    layer_correct = [0] * k
    layer_total   = [0] * k
    final_correct = 0
    final_total   = 0

    model_wrapper.eval()

    for inputs, targets in tqdm(dataloader, desc="Evaluating"):
        inputs, targets = inputs.to(device), targets.to(device)

        logits_final, per_layer = model_wrapper(inputs)

        # Final layer
        pred_final = logits_final.argmax(dim=1)
        final_correct += pred_final.eq(targets).sum().item()
        final_total   += targets.size(0)

        # Per monitored layer
        for j, logits_j in enumerate(per_layer):
            pred_j = logits_j.argmax(dim=1)
            layer_correct[j] += pred_j.eq(targets).sum().item()
            layer_total[j]   += targets.size(0)

    results = []
    for j in range(k):
        abs_idx       = monitor_start + j          # absolute block index
        from_end      = total_blocks - abs_idx     # 1 = last block, k = earliest
        acc           = 100.0 * layer_correct[j] / layer_total[j]
        results.append({
            'layer_index'   : abs_idx,
            'layer_from_end': from_end,
            'correct'       : layer_correct[j],
            'total'         : layer_total[j],
            'accuracy'      : round(acc, 3),
        })
        logger.info(
            f"  Block {abs_idx:3d}  (last-{from_end:2d})  "
            f"Acc: {acc:.3f}%  ({layer_correct[j]}/{layer_total[j]})"
        )

    final_acc = 100.0 * final_correct / final_total
    final_result = {
        'layer_index'   : total_blocks - 1,
        'layer_from_end': 1,
        'correct'       : final_correct,
        'total'         : final_total,
        'accuracy'      : round(final_acc, 3),
        'note'          : 'true final-layer output (exact trained path)',
    }
    logger.info(
        f"\n  [Reference] Final layer exact path  "
        f"Acc: {final_acc:.3f}%  ({final_correct}/{final_total})"
    )

    return results, final_result


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def save_csv(results, final_result, path, logger):
    fieldnames = ['layer_index', 'layer_from_end', 'accuracy', 'correct', 'total', 'note']
    rows = [{**r, 'note': ''} for r in results]
    rows.append(final_result)
    # Sort by layer_index ascending
    rows.sort(key=lambda r: r['layer_index'])
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    logger.info(f"CSV saved to: {path}")


def save_json(results, final_result, args, path, logger):
    payload = {
        'metadata': {
            'model'     : args.model,
            'data': args.data,
            'checkpoint': args.checkpoint,
            'cls_k'     : args.cls_k,
            'timestamp' : datetime.now().isoformat(),
        },
        'per_layer_results': sorted(results, key=lambda r: r['layer_index']),
        'final_layer_reference': final_result,
        'accuracy_drop_vs_final': [
            {
                'layer_index'   : r['layer_index'],
                'layer_from_end': r['layer_from_end'],
                'accuracy_drop' : round(final_result['accuracy'] - r['accuracy'], 3),
            }
            for r in results
        ],
    }
    with open(path, 'w') as f:
        json.dump(payload, f, indent=2)
    logger.info(f"JSON saved to: {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    logger, log_filename, log_dir = setup_logging(args)

    logger.info("=" * 80)
    logger.info("CLS LAYER EVALUATION")
    logger.info("=" * 80)
    logger.info(f"Arguments: {vars(args)}")
    logger.info("=" * 80)

    device = torch.device(
        f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    )
    logger.info(f"Using device: {device}")

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    logger.info('==> Preparing test data..')
    transform = torchvision.transforms.Compose([
        torchvision.transforms.Resize(args.dimension),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    if args.data == 'CIFAR10':
        testset = torchvision.datasets.CIFAR10(
            root='data/', train=False, download=True, transform=transform)
        num_classes = 10
    elif args.data == 'CIFAR100':
        testset = torchvision.datasets.CIFAR100(
            root='data/', train=False, download=True, transform=transform)
        num_classes = 100
    elif args.data == 'EYE_PACS':
        transformation = torchvision.transforms.Compose([
            torchvision.transforms.RandomResizedCrop(224, interpolation=torchvision.transforms.InterpolationMode.BICUBIC),
            torchvision.transforms.ToTensor(),
        ])
        num_classes = 5

        img_dir = '/home/gourish/work/ishan/cls_KD/data/diabetic/train'
        testset = EyePACSDataset(csv_file='/home/gourish/work/ishan/cls_KD/data/diabetic/test.csv', img_dir=img_dir, transform=transformation)

    else:
        raise ValueError("--data must be CIFAR10 or CIFAR100 or EYE_PACS")

    testloader = torch.utils.data.DataLoader(
        testset, batch_size=args.batch_size, shuffle=False, num_workers=4
    )
    logger.info(f"Test samples: {len(testset)}")

    # ------------------------------------------------------------------
    # Model — rebuild architecture then load checkpoint weights
    # ------------------------------------------------------------------
    logger.info(f'==> Rebuilding model: {args.model}')
    net = timm.create_model(args.model, pretrained=False, num_classes=num_classes)
    net = ModuleValidator.fix(net)

    logger.info(f'==> Loading checkpoint: {args.checkpoint}')
    state_dict = torch.load(args.checkpoint, map_location='cpu')
    net.load_state_dict(state_dict)
    net.eval()
    net = net.to(device)
    logger.info("Checkpoint loaded successfully.")

    # ------------------------------------------------------------------
    # Wrap model for per-layer CLS extraction
    # ------------------------------------------------------------------
    logger.info(f'==> Wrapping model for last-{args.cls_k} layer CLS extraction')
    wrapper = CLSExtractorModel(net, k=args.cls_k).to(device)

    # ------------------------------------------------------------------
    # Evaluate
    # ------------------------------------------------------------------
    logger.info(f'\n{"=" * 80}')
    logger.info('PER-LAYER CLS TOKEN ACCURACY (last k blocks, head reused from final layer)')
    logger.info(f'{"=" * 80}')

    results, final_result = evaluate(
        wrapper, testloader, device, num_classes, args.cls_k, logger
    )

    # ------------------------------------------------------------------
    # Summary table
    # ------------------------------------------------------------------
    logger.info(f'\n{"=" * 80}')
    logger.info('SUMMARY')
    logger.info(f'{"=" * 80}')
    logger.info(f'{"Block":>8}  {"From End":>10}  {"Accuracy":>10}  {"Drop vs Final":>14}')
    logger.info('-' * 50)
    final_acc = final_result['accuracy']
    for r in sorted(results, key=lambda x: x['layer_index']):
        drop = final_acc - r['accuracy']
        logger.info(
            f"{r['layer_index']:>8}  {'last-' + str(r['layer_from_end']):>10}  "
            f"{r['accuracy']:>9.3f}%  {drop:>+13.3f}%"
        )
    logger.info('-' * 50)
    logger.info(
        f"{'final':>8}  {'last-1':>10}  {final_acc:>9.3f}%  "
        f"{'(reference)':>14}  ← exact trained path"
    )
    logger.info(f'{"=" * 80}')

    # ------------------------------------------------------------------
    # Save outputs
    # ------------------------------------------------------------------
    base = f"{log_dir}/cls_eval_{args.model}_{args.data}_k{args.cls_k}"

    save_csv(results, final_result, base + '.csv', logger)
    save_json(results, final_result, args, base + '.json', logger)

    logger.info(f'\nLog saved to: {log_dir}')
    logger.info("Done.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Evaluate trained classifier head on last k CLS tokens'
    )
    parser.add_argument('--checkpoint', required=True, type=str,
                        help='Path to saved model state_dict (.pth)')
    parser.add_argument('--model', default='deit_base_patch16_224', type=str)
    parser.add_argument('--data', default='CIFAR100', type=str,
                        choices=['CIFAR10', 'CIFAR100', 'EYE_PACS'])
    parser.add_argument('--cls_k', type=int, default=4,
                        help='Number of last blocks to evaluate (must match training)')
    parser.add_argument('--dimension', type=int, default=224)
    parser.add_argument('--batch_size', type=int, default=50)
    parser.add_argument('--gpu', type=int, default=0,
                        help='GPU index to use (default: 0)')

    args = parser.parse_args()

    import warnings
    warnings.filterwarnings("ignore")

    main(args)