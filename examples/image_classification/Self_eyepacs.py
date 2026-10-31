import logging
import sys
from datetime import datetime
import os
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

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
    """Setup logging to both file and console"""
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_dir = f'logs/Eyepacs/distillation_{args.model}_{timestamp}'
    os.makedirs(log_dir, exist_ok=True)
    log_filename = f'{log_dir}/distillation_{args.model}_EYE_PACS_{args.clipping_mode}_eps{args.epsilon}_{timestamp}.log'
    best_model_path = os.path.join(log_dir, "best_model.pth")

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.handlers = []

    file_handler = logging.FileHandler(log_filename)
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(logging.Formatter('%(message)s'))
    logger.addHandler(console_handler)

    return logger, log_filename, best_model_path


# ---------------------------------------------------------------------------
# CLS-token hook infrastructure
# ---------------------------------------------------------------------------

class CLSHookManager:
    """
    Registers forward hooks on the last `k` transformer blocks of a timm ViT
    model and collects the CLS token (index 0) from each block's output.

    Privacy note
    ------------
    Hooks read activations in the *forward* pass only.  They never touch
    per-sample gradients, so they are fully compatible with DP-SGD (ghost
    clipping, mixed ghost clipping, etc.).  The consistency loss is added to
    the scalar loss before `.backward()`, so it flows through the normal
    gradient path and is subject to the same gradient clipping as the
    classification loss.
    """

    def __init__(self, model, k: int):
        self.k = k
        self.cls_tokens: list = []   # filled during each forward pass
        self._hooks: list = []
        self._enabled = True
        self._register(model)

    # ------------------------------------------------------------------
    def _find_blocks(self, model):
        """Return the transformer block list from common timm ViT layouts."""
        # timm ViT / DeiT
        if hasattr(model, 'blocks'):
            return list(model.blocks)
        # timm Swin / other hierarchical models with nested stages
        for attr in ['layers', 'stages']:
            if hasattr(model, attr):
                blocks = []
                for stage in getattr(model, attr):
                    if hasattr(stage, 'blocks'):
                        blocks.extend(list(stage.blocks))
                if blocks:
                    return blocks
        raise ValueError(
            "Cannot locate transformer blocks in the model. "
            "Please subclass CLSHookManager and override `_find_blocks`."
        )

    def _register(self, model):
        blocks = self._find_blocks(model)
        if self.k > len(blocks):
            raise ValueError(
                f"k={self.k} is larger than the total number of blocks "
                f"({len(blocks)}). Reduce --cls_k."
            )
        # Only hook the last k blocks
        target_blocks = blocks[-self.k:]
        for blk in target_blocks:
            h = blk.register_forward_hook(self._hook_fn)
            self._hooks.append(h)

    def _hook_fn(self, module, input, output):
        # `output` shape: (B, seq_len, hidden_dim)
        # CLS token is always position 0 for ViT/DeiT
        if not self._enabled:
            return
        self.cls_tokens.append(output[:, 0, :])   # (B, hidden_dim)

    def reset(self):
        """Call before each forward pass to clear stale activations."""
        self.cls_tokens = []

    def remove(self):
        """Remove all hooks (call when done training)."""
        for h in self._hooks:
            h.remove()
        self._hooks = []

    def enable(self):
        self._enabled = True

    def disable(self):
        self._enabled = False
        self.cls_tokens = [] # clear the buffer


# ---------------------------------------------------------------------------
# CLS consistency loss
# ---------------------------------------------------------------------------

def cls_consistency_loss(cls_tokens: list, loss_type: str = 'cosine'):
    """
    Compute pairwise consistency loss between consecutive CLS token
    representations collected from the last k layers.

    Args
    ----
    cls_tokens : list of Tensors, each (B, hidden_dim), length == k
                 ordered from earliest to latest block.
    loss_type  : 'cosine' | 'mse'
                 cosine  — 1 - cosine_similarity (encourages directional
                            alignment, scale-invariant).
                 mse     — mean squared error (encourages magnitude +
                            direction alignment).

    Returns
    -------
    Scalar tensor.

    Design rationale
    ----------------
    We penalise *consecutive* pairs (layer i vs layer i+1) rather than all
    pairs.  This creates a "smooth progression" constraint instead of forcing
    all layers to collapse to the same representation, which would destroy
    hierarchical feature learning.
    """
    import torch
    import torch.nn.functional as F

    if len(cls_tokens) < 2:
        return torch.tensor(0.0, device=cls_tokens[0].device)

    total = torch.tensor(0.0, device=cls_tokens[0].device)
    n_pairs = len(cls_tokens) - 1

    for i in range(n_pairs):
        h1, h2 = cls_tokens[i], cls_tokens[i + 1]
        h1 = F.normalize(h1, dim=-1)
        h2 = F.normalize(h2, dim=-1)
        if loss_type == 'cosine':
            # cosine similarity in [-1, 1]; loss = 1 - sim, so 0 means identical
            sim = F.cosine_similarity(h1, h2, dim=-1)   # (B,)
            total = total + (1.0 - sim).mean()
        elif loss_type == 'mse':
            total = total + F.mse_loss(h1, h2)
        else:
            raise ValueError(f"Unknown loss_type '{loss_type}'. Use 'cosine' or 'mse'.")

    return total / n_pairs   # average over pairs


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    logger, log_filename, best_model_path = setup_logging(args)

    logger.info("=" * 80)
    logger.info("TRAINING SESSION STARTED")
    logger.info("=" * 80)
    logger.info(f"Log file: {log_filename}")
    logger.info(f"Arguments: {vars(args)}")
    logger.info("=" * 80)

    if args.clipping_mode not in [
        'nonDP', 'BK-ghost', 'BK-MixGhostClip', 'BK-MixOpt',
        'nonDP-BiTFiT', 'BiTFiT'
    ]:
        logger.error(
            "Mode must be one of 'nonDP','BK-ghost','BK-MixGhostClip',"
            "'BK-MixOpt','nonDP-BiTFiT','BiTFiT'"
        )
        return None

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(
            f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB"
        )

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    logger.info('==> Preparing data..')
    transformation = torchvision.transforms.Compose([
        torchvision.transforms.RandomResizedCrop(224, interpolation=torchvision.transforms.InterpolationMode.BICUBIC),
        torchvision.transforms.ToTensor(),
    ])

    train_dir = '/home/gourish/work/ishan/cls_KD/data/diabetic/train'
    test_dir = '/home/gourish/work/ishan/cls_KD/data/diabetic/test'
    
    trainset = EyePACSDataset(csv_file='/home/gourish/work/ishan/cls_KD/data/diabetic/train.csv', img_dir=train_dir, transform=transformation)
    testset = EyePACSDataset(csv_file='/home/gourish/work/ishan/cls_KD/data/diabetic/test.csv', img_dir=test_dir, transform=transformation)
    
    logger.info(f"Training samples: {len(trainset)}")
    logger.info(f"Test samples: {len(testset)}")
    
    trainloader = torch.utils.data.DataLoader(
        trainset, batch_size=args.mini_bs, shuffle=True, num_workers=4)

    testloader = torch.utils.data.DataLoader(
        testset, batch_size=50, shuffle=False, num_workers=4)

    n_acc_steps = args.bs // args.mini_bs
    logger.info(f"Gradient accumulation steps: {n_acc_steps}")

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    logger.info(f'==> Building model: {args.model}')
    try:
        net = timm.create_model(
            args.model, pretrained=True, num_classes=5
        )
        net = ModuleValidator.fix(net)
        net = net.to(device)
        logger.info("Model created and moved to device successfully")

        logger.info("==> Freezing attention layers...")
        frozen_count = 0
        for name, param in net.named_parameters():
            if 'attn' in name:
                param.requires_grad = False
                frozen_count += 1
        logger.info(f"Froze {frozen_count} attention-related parameters.")
    except Exception as e:
        logger.error(f"Error creating model: {e}")
        raise

    total_params = sum(p.numel() for p in net.parameters())
    trainable_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    logger.info(f'Number of total parameters: {total_params:,}')
    logger.info(f'Number of trainable parameters: {trainable_params:,}')

    # ------------------------------------------------------------------
    # CLS hook manager  (registered AFTER ModuleValidator.fix so the
    # block structure is final; BEFORE PrivacyEngine wrapping so hooks
    # see the original module outputs — ghost-clipping works on the same
    # activations via its own hooks, no conflict)
    # ------------------------------------------------------------------
    logger.info(f"==> Registering CLS consistency hooks on last {args.cls_k} blocks")
    hook_manager = CLSHookManager(net, k=args.cls_k)
    logger.info(
        f"CLS consistency loss: type='{args.cls_loss_type}', "
        f"weight={args.cls_loss_weight}"
    )

    # ------------------------------------------------------------------
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(net.parameters(), lr=args.lr)
    logger.info(f"Optimizer: Adam with lr={args.lr}")

    if 'BiTFiT' in args.clipping_mode:
        bias_count = 0
        for name, param in net.named_parameters():
            if '.bias' not in name:
                param.requires_grad_(False)
            else:
                bias_count += 1
        logger.info(f"BiTFiT mode: Only training {bias_count} bias parameters")

    # ------------------------------------------------------------------
    # Privacy engine
    # ------------------------------------------------------------------
    if 'nonDP' not in args.clipping_mode:
        logger.info("==> Setting up Privacy Engine")
        sigma = get_noise_multiplier(
            target_epsilon=args.epsilon,
            target_delta=1e-5,
            sample_rate=args.bs / len(trainset),
            epochs=args.epochs,
        )
        logger.info(f"  Target epsilon: {args.epsilon}")
        logger.info(f"  Target delta: 1e-5")
        logger.info(f"  Noise multiplier (sigma): {sigma:.4f}")
        logger.info(f"  Sample rate: {args.bs / len(trainset):.6f}")

        clipping_mode = args.clipping_mode[3:] if 'BK' in args.clipping_mode else 'ghost'

        if args.clipping_style in [['all-layer'], ['layer-wise'], ['param-wise']]:
            args.clipping_style = args.clipping_style[0]

        logger.info(f"  Clipping mode: {clipping_mode}")
        logger.info(f"  Clipping style: {args.clipping_style}")

        privacy_engine = PrivacyEngine(
            net,
            batch_size=args.bs,
            sample_size=len(trainset),
            noise_multiplier=sigma,
            epochs=args.epochs,
            clipping_mode=clipping_mode,
            clipping_style=args.clipping_style,
            origin_params=args.origin_params,
        )
        privacy_engine.attach(optimizer)
        logger.info("Privacy engine attached successfully")
    else:
        logger.info("==> Training without differential privacy")

    # ------------------------------------------------------------------
    # Train / Test loops
    # ------------------------------------------------------------------

    def train(epoch):
        hook_manager.enable()
        net.train()
        train_loss = 0
        cls_loss_total = 0
        correct = 0
        total = 0

        logger.info(f"\n{'=' * 80}")
        logger.info(f"EPOCH {epoch + 1}/{args.epochs} - TRAINING")
        logger.info(f"{'=' * 80}")

        for batch_idx, (inputs, targets) in enumerate(
            tqdm(trainloader, desc=f"Epoch {epoch + 1} Train")
        ):
            inputs, targets = inputs.to(device), targets.to(device)

            # Reset CLS token buffer before each forward pass
            hook_manager.reset()

            outputs = net(inputs)

            # --- Classification loss ---
            ce_loss = criterion(outputs, targets)

            # --- CLS consistency loss ---
            # hook_manager.cls_tokens now holds k tensors: one per hooked block
            # Each tensor is (B, hidden_dim) — no per-sample info is exposed
            # beyond what already flows through the normal CE backward pass.
            c_loss = cls_consistency_loss(
                hook_manager.cls_tokens, loss_type=args.cls_loss_type
            )
            loss = ce_loss + args.cls_loss_weight * c_loss

            loss.backward()

            if ((batch_idx + 1) % n_acc_steps == 0) or (
                (batch_idx + 1) == len(trainloader)
            ):
                optimizer.step()
                optimizer.zero_grad()

            train_loss += ce_loss.item()
            cls_loss_total += c_loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

            if (batch_idx + 1) % 100 == 0:
                logger.info(
                    f'  Batch {batch_idx + 1}/{len(trainloader)} - '
                    f'CE Loss: {train_loss / (batch_idx + 1):.3f} | '
                    f'CLS Loss: {cls_loss_total / (batch_idx + 1):.4f} | '
                    f'Acc: {100. * correct / total:.2f}%'
                )

        logger.info(f'\nEpoch {epoch + 1}/{args.epochs} Training Summary:')
        logger.info(
            f'  CE Loss: {train_loss / (batch_idx + 1):.3f} | '
            f'CLS Consistency Loss: {cls_loss_total / (batch_idx + 1):.4f} | '
            f'Acc: {100. * correct / total:.3f}% ({correct}/{total})'
        )

    def test(epoch):
        nonlocal best_acc
        hook_manager.disable()        # ← hooks fire but immediately return
        net.eval()
        test_loss = 0
        correct = 0
        total = 0

        logger.info(f"\n{'-' * 80}")
        logger.info(f"EPOCH {epoch + 1}/{args.epochs} - TESTING")
        logger.info(f"{'-' * 80}")

        with torch.no_grad():
            for batch_idx, (inputs, targets) in enumerate(
                tqdm(testloader, desc=f"Epoch {epoch + 1} Test")
            ):
                inputs, targets = inputs.to(device), targets.to(device)
                # No need to reset hooks during eval — we don't use CLS loss
                outputs = net(inputs)
                loss = criterion(outputs, targets)

                test_loss += loss.item()
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()

        logger.info(f'\nEpoch {epoch + 1}/{args.epochs} Test Summary:')
        logger.info(
            f'  Test Loss: {test_loss / (batch_idx + 1):.3f} | '
            f'Acc: {100. * correct / total:.3f}% ({correct}/{total})'
        )

        acc = 100. * correct / total
        if acc > best_acc:
            logger.info(f'New Best Accuracy: {acc:.2f}%. Saving model...')
            torch.save(net.state_dict(), best_model_path)
            best_acc = acc

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    try:
        start_time = datetime.now()
        logger.info(f"\n{'=' * 80}")
        logger.info(f"STARTING TRAINING AT {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        logger.info(f"{'=' * 80}\n")

        best_acc = 0
        for epoch in range(args.epochs):
            epoch_start = datetime.now()
            train(epoch)
            test(epoch)
            epoch_duration = (datetime.now() - epoch_start).total_seconds()
            logger.info(f"\nEpoch {epoch + 1} completed in {epoch_duration:.2f} seconds")

        total_duration = (datetime.now() - start_time).total_seconds()
        logger.info(f"\n{'=' * 80}")
        logger.info("TRAINING COMPLETED")
        logger.info(f"{'=' * 80}")
        logger.info(
            f"Total training time: {total_duration:.2f}s ({total_duration / 60:.2f} min)"
        )
        logger.info(f"Log saved to: {log_filename}")
        logger.info(f"{'=' * 80}\n")

    except KeyboardInterrupt:
        logger.warning("\n\nTraining interrupted by user (Ctrl+C)")
        logger.info(f"Partial log saved to: {log_filename}")
    except Exception as e:
        logger.error(f"\n\nERROR during training: {e}", exc_info=True)
        logger.info(f"Log saved to: {log_filename}")
        raise
    finally:
        # Always clean up hooks to avoid memory leaks
        hook_manager.remove()
        logger.info("Forward hooks removed cleanly.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='PyTorch CIFAR Training with CLS Consistency')
    parser.add_argument('--lr', default=0.0005, type=float, help='learning rate')
    parser.add_argument('--epochs', default=10, type=int, help='number of epochs')
    parser.add_argument('--bs', default=1000, type=int, help='batch size')
    parser.add_argument('--mini_bs', type=int, default=50)
    parser.add_argument('--epsilon', default=3, type=float, help='target epsilon')
    parser.add_argument('--clipping_mode', default='BK-MixOpt', type=str)
    parser.add_argument('--clipping_style', default='all-layer', nargs='+', type=str)
    parser.add_argument('--model', default='deit_base_patch16_224', type=str)
    parser.add_argument('--cifar_data', type=str, default='CIFAR100')
    parser.add_argument('--dimension', type=int, default=224)
    parser.add_argument('--origin_params', nargs='+', default=None)
    # --- CLS consistency loss arguments ---
    parser.add_argument(
        '--cls_k', type=int, default=4,
        help='Enforce CLS consistency across the last k transformer blocks'
    )
    parser.add_argument(
        '--cls_loss_type', type=str, default='cosine', choices=['cosine', 'mse'],
        help='Loss type for CLS consistency: cosine (default) or mse'
    )
    parser.add_argument(
        '--cls_loss_weight', type=float, default=0.1,
        help='Weight (lambda) for the CLS consistency loss term'
    )
    parser.add_argument('--gpu', type=int, default=0,
                        help='GPU index to use (default: 0)')

    args = parser.parse_args()

    from fastDP import PrivacyEngine
    import torch
    import torchvision
    torch.manual_seed(2)
    import torch.nn as nn
    import torch.optim as optim
    import timm
    from opacus.validators import ModuleValidator
    from opacus.accountants.utils import get_noise_multiplier
    from tqdm import tqdm
    import warnings
    warnings.filterwarnings("ignore")

    main(args)