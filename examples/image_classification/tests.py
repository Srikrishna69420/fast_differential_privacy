import logging
import sys
from datetime import datetime
import torchvision.transforms as transforms
import os
import torch.nn as nn

class IdentityAttention(nn.Module):
    def __init__(self, dim=None):
        super().__init__()
        # keep dim for compatibility but we don't use it
        self.proj = nn.Identity()

    def forward(self, x, attn_mask=None):
        # Ignore attn_mask, just return x unchanged
        return x


def replace_bn_with_gn(module, num_groups=32):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.BatchNorm2d):
            # choose num_channels from the BatchNorm layer
            num_channels = child.num_features
            # use min(num_groups, num_channels) but ensure >=1
            groups = min(num_groups, num_channels)
            if groups == 0:
                groups = 1
            gn = nn.GroupNorm(num_groups=groups, num_channels=num_channels)
            setattr(module, name, gn)
        else:
            replace_bn_with_gn(child, num_groups=num_groups)


def replace_vit_patch_embed_with_conv_stem(net, embed_dim=None, patch_size=16):
    try:
        if hasattr(net, 'patch_embed') and hasattr(net.patch_embed, 'proj'):
            proj = net.patch_embed.proj
            in_ch = proj.in_channels
            out_ch = proj.out_channels if embed_dim is None else embed_dim
            # build stem
            stem = nn.Sequential(
                nn.Conv2d(in_ch, max(out_ch // 2, 8), kernel_size=3, stride=1, padding=1),
                nn.GroupNorm(num_groups=min(32, max(out_ch // 2, 1)), num_channels=max(out_ch // 2, 1)),
                nn.GELU(),
                nn.Conv2d(max(out_ch // 2, 8), out_ch, kernel_size=patch_size, stride=patch_size),
            )
            net.patch_embed.proj = stem
            # If timm has a flatten function or a projection linear, keep compatibility
            if hasattr(net.patch_embed, 'num_patches'):
                # nothing else to do; positional embeddings keep working
                pass
            return True
    except Exception:
        return False
    return False


def setup_logging(args):
    """Setup logging to both file and console"""
    os.makedirs('logs', exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    if args.identity:
        log_filename = f'logs/training_IdentityFormer_{args.cifar_data}_{args.clipping_mode}_eps{args.epsilon}_{timestamp}.log'
    else:
        log_filename = f'logs/training_{args.model}_{args.cifar_data}_{args.clipping_mode}_eps{args.epsilon}_{timestamp}.log'

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.handlers = []

    file_handler = logging.FileHandler(log_filename)
    file_handler.setLevel(logging.INFO)
    file_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(file_formatter)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_formatter = logging.Formatter('%(message)s')
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)

    return logger, log_filename


# def main(args):
    # Setup logging first
    logger, log_filename = setup_logging(args)

    logger.info("="*80)
    logger.info("TRAINING SESSION STARTED")
    logger.info("="*80)
    logger.info(f"Log file: {log_filename}")
    logger.info(f"Arguments: {vars(args)}")
    logger.info("="*80)

    if args.clipping_mode not in ['nonDP','BK-ghost', 'BK-MixGhostClip', 'BK-MixOpt','nonDP-BiTFiT','BiTFiT']:
        logger.error("Mode must be one of 'nonDP','BK-ghost', 'BK-MixGhostClip', 'BK-MixOpt','nonDP-BiTFiT','BiTFiT'")
        return None

    # Robust device selection
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    if device.type == 'cuda':
        logger.info(f"GPU: {torch.cuda.get_device_name(torch.cuda.current_device())}")
        logger.info(f"GPU Memory: {torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory / 1e9:.2f} GB")

    # Data
    logger.info('==> Preparing data..')

    transform_train = transforms.Compose([
        transforms.Resize(224),
        transforms.RandomHorizontalFlip(),
        transforms.RandAugment(num_ops=9, magnitude=5),
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408),
                            (0.2675, 0.2565, 0.2761)),
    ])

    transform_test = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408),
                            (0.2675, 0.2565, 0.2761)),
    ])

    if args.cifar_data=='CIFAR10':
        trainset = torchvision.datasets.CIFAR10(root='data/', train=True, download=True, transform=transform_train)
        testset = torchvision.datasets.CIFAR10(root='data/', train=False, download=True, transform=transform_test)
    elif args.cifar_data=='CIFAR100':
        trainset = torchvision.datasets.CIFAR100(root='data/', train=True, download=True, transform=transform_train)
        testset = torchvision.datasets.CIFAR100(root='data/', train=False, download=True, transform=transform_test)
    else:
        logger.error("Must specify datasets as CIFAR10 or CIFAR100")
        return None

    trainloader = torch.utils.data.DataLoader(
        trainset, batch_size=args.mini_bs, shuffle=True, num_workers=4)

    testloader = torch.utils.data.DataLoader(
        testset, batch_size=100, shuffle=False, num_workers=4)

    n_acc_steps = args.bs // args.mini_bs # gradient accumulation steps
    logger.info(f"Gradient accumulation steps: {n_acc_steps}")

    # Model
    logger.info(f'BatchNorm is replaced by GroupNorm. Mode: {args.clipping_mode}')

    try:
        net = timm.create_model(args.model, pretrained=args.pretrained, num_classes=int(args.cifar_data[5:]))

        # If user asked to use identity-attention, replace attention and also use conv stem
        if args.identity:
            # Try to replace patch embedding with a conv-stem (safer for small datasets and identity blocks)
            try:
                embed_dim = None
                # Many timm ViTs expose either net.embed_dim or net.patch_embed.proj.out_channels
                if hasattr(net, 'embed_dim'):
                    embed_dim = net.embed_dim
                elif hasattr(net, 'patch_embed') and hasattr(net.patch_embed, 'proj'):
                    try:
                        embed_dim = net.patch_embed.proj.out_channels
                    except Exception:
                        embed_dim = None

                replaced = replace_vit_patch_embed_with_conv_stem(net, embed_dim=embed_dim, patch_size=16)
                if replaced:
                    logger.info("Replaced ViT patch embedding with Conv Stem (good for IdentityFormer-like models)")
                else:
                    logger.info("Could not replace patch embed automatically; continuing without stem replacement")
            except Exception as e:
                logger.warning(f"Conv-stem replacement failed: {e}")

            # Replace attention modules with IdentityAttention for compatible blocks
            for _, block in enumerate(getattr(net, 'blocks', [])):
                if hasattr(block, 'attn'):
                    try:
                        dim = None
                        if hasattr(block.attn, 'qkv'):
                            # some implementations keep qkv linear with in_features
                            dim = getattr(block.attn.qkv, 'in_features', None)
                        block.attn = IdentityAttention(dim)
                    except Exception:
                        # best-effort; continue
                        block.attn = IdentityAttention(None)

        # Replace BatchNorm2d everywhere with GroupNorm (safer when using small batches / DP)
        replace_bn_with_gn(net, num_groups=32)

        # Validate and move to device
        net = ModuleValidator.fix(net)
        net = net.to(device)
        logger.info("Model created and moved to device successfully")
    except Exception as e:
        logger.error(f"Error creating model: {e}")
        raise

    total_params = sum([p.numel() for p in net.parameters()])
    trainable_params = sum([p.numel() for p in net.parameters() if p.requires_grad])
    logger.info(f'==> Building model: {net.__class__.__name__}')
    logger.info(f'Number of total parameters: {total_params:,}')
    logger.info(f'Number of trainable parameters: {trainable_params:,}')

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.05)
    logger.info(f"Optimizer: AdamW with lr={args.lr} and weight_decay={0.05}")

    if 'BiTFiT' in args.clipping_mode:
        bias_count = 0
        for name, param in net.named_parameters():
            if '.bias' not in name:
                param.requires_grad_(False)
            else:
                bias_count += 1
        logger.info(f"BiTFiT mode: Only training {bias_count} bias parameters")

    # Privacy engine
    scheduler = None
    if 'nonDP' not in args.clipping_mode:
        logger.info("==> Setting up Privacy Engine")
        sigma = get_noise_multiplier(
            target_epsilon=args.epsilon,
            target_delta=1e-5,
            sample_rate=args.bs/len(trainset),
            epochs=args.epochs,
        )
        logger.info(f"Privacy parameters:")
        logger.info(f"  Target epsilon: {args.epsilon}")
        logger.info(f"  Target delta: 1e-5")
        logger.info(f"  Noise multiplier (sigma): {sigma:.4f}")
        logger.info(f"  Sample rate: {args.bs/len(trainset):.6f}")

        if 'BK' in args.clipping_mode:
            clipping_mode = args.clipping_mode[3:]
        else:
            clipping_mode = 'ghost'

        if args.clipping_style in [['all-layer'],['layer-wise'],['param-wise']]:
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

    # Ensure we always have a scheduler object (used in training loop)
    try:
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=max(1, args.epochs * len(trainloader)),
            eta_min=0.1 * args.lr,  # optional
        )
    except Exception as e:
        logger.warning(f"Could not create scheduler: {e}")
        scheduler = None

    def train(epoch):
        net.train()
        train_loss = 0
        correct = 0
        total = 0

        logger.info(f"\n{'='*80}")
        logger.info(f"EPOCH {epoch+1}/{args.epochs} - TRAINING")
        logger.info(f"{'='*80}")

        for batch_idx, (inputs, targets) in enumerate(tqdm(trainloader, desc=f"Epoch {epoch+1} Train")):
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = net(inputs)
            loss = criterion(outputs, targets)

            loss.backward()

            if ((batch_idx + 1) % n_acc_steps == 0) or ((batch_idx + 1) == len(trainloader)):
                optimizer.step()
                optimizer.zero_grad()
                if scheduler is not None:
                    scheduler.step()

            train_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

            # Log every 100 batches
            if (batch_idx + 1) % 100 == 0:
                logger.info(f'  Batch {batch_idx+1}/{len(trainloader)} - '
                          f'Loss: {train_loss/(batch_idx+1):.3f} | '
                          f'Acc: {100.*correct/total:.2f}%')

        # Final epoch summary (same calculation as original)
        logger.info(f'\nEpoch {epoch+1}/{args.epochs} Training Summary:')
        logger.info(f'  Train Loss: {train_loss/(batch_idx+1):.3f} | '
                   f'Acc: {100.*correct/total:.3f}% ({correct}/{total})')

    def test(epoch):
        net.eval()
        test_loss = 0
        correct = 0
        total = 0

        logger.info(f"\n{'-'*80}")
        logger.info(f"EPOCH {epoch+1}/{args.epochs} - TESTING")
        logger.info(f"{'-'*80}")

        with torch.no_grad():
            for batch_idx, (inputs, targets) in enumerate(tqdm(testloader, desc=f"Epoch {epoch+1} Test")):
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = net(inputs)
                loss = criterion(outputs, targets)

                test_loss += loss.item()
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()

        # Final epoch summary (same calculation as original)
        logger.info(f'\nEpoch {epoch+1}/{args.epochs} Test Summary:')
        logger.info(f'  Test Loss: {test_loss/(batch_idx+1):.3f} | '
                   f'Acc: {100.*correct/total:.3f}% ({correct}/{total})')

    # Training loop
    try:
        start_time = datetime.now()
        logger.info(f"\n{'='*80}")
        logger.info(f"STARTING TRAINING AT {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        logger.info(f"{'='*80}\n")

        for epoch in range(args.epochs):
            epoch_start = datetime.now()
            train(epoch)
            test(epoch)
            epoch_end = datetime.now()
            epoch_duration = (epoch_end - epoch_start).total_seconds()
            logger.info(f"\nEpoch {epoch+1} completed in {epoch_duration:.2f} seconds")

        end_time = datetime.now()
        total_duration = (end_time - start_time).total_seconds()

        logger.info(f"\n{'='*80}")
        logger.info(f"TRAINING COMPLETED")
        logger.info(f"{'='*80}")
        logger.info(f"Total training time: {total_duration:.2f} seconds ({total_duration/60:.2f} minutes)")
        logger.info(f"Log saved to: {log_filename}")
        logger.info(f"{'='*80}\n")

    except KeyboardInterrupt:
        logger.warning("\n\nTraining interrupted by user (Ctrl+C)")
        logger.info(f"Partial log saved to: {log_filename}")
        sys.exit(0)
    except Exception as e:
        logger.error(f"\n\nERROR during training: {e}", exc_info=True)
        logger.info(f"Log saved to: {log_filename}")
        raise

def main():
    # model = timm.create_model('vit_small_patch16_224', pretrained=True, num_classes=100)
    model = metaformer_id_s24(num_classes=100, drop_path_rate=0.1)
    # Iterate over named modules
    total_params = sum([p.numel() for p in model.parameters()])
    trainable_params = sum([p.numel() for p in model.parameters() if p.requires_grad])
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    for name, module in model.named_modules():
        # Filter out the top-level container if you only want sub-layers
        if name != '': 
            print(f"Layer Name: **{name}**")
            print(f"  Type: {module.__class__.__name__}")
            # To get parameters, you can check if it's a sub-module
            if isinstance(module, nn.Module):
                param_count = sum(p.numel() for p in module.parameters() if p.requires_grad)
                print(f"  Trainable Parameters: {param_count:,}")

if __name__ == '__main__':
    # import argparse

    # parser = argparse.ArgumentParser(description='PyTorch CIFAR Training with Logging')
    # parser.add_argument('--lr', default=0.0005, type=float, help='learning rate')
    # parser.add_argument('--epochs', default=3, type=int, help='number of epochs')
    # parser.add_argument('--bs', default=1000, type=int, help='batch size')
    # parser.add_argument('--mini_bs', type=int, default=50)
    # parser.add_argument('--epsilon', default=2, type=float, help='target epsilon')
    # parser.add_argument('--clipping_mode', default='BK-MixOpt', type=str)
    # parser.add_argument('--clipping_style', default='all-layer', nargs='+', type=str)
    # parser.add_argument('--model', default='vit_small_patch16_224', type=str)
    # parser.add_argument('--cifar_data', type=str, default='CIFAR100')
    # parser.add_argument('--dimension', type=int, default=224)
    # parser.add_argument('--origin_params', nargs='+', default=None)
    # parser.add_argument('--identity',action='store_true',help='Use identity attention + conv stem')
    # parser.add_argument('--pretrained',action='store_true')

    # args = parser.parse_args()

    from fastDP import PrivacyEngine
    import torch
    import torchvision
    torch.manual_seed(2)
    import torch.nn as nn
    import torch.optim as optim
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from poolformer.models.metaformer import metaformer_id_s24, MetaFormer  # Import MetaFormer class
    torch.serialization.add_safe_globals([MetaFormer])  # Add the class, not the function
    import timm
    from torch.optim.lr_scheduler import CosineAnnealingLR
    from opacus.validators import ModuleValidator
    from opacus.accountants.utils import get_noise_multiplier
    from tqdm import tqdm
    import warnings
    warnings.filterwarnings("ignore")

    main()
