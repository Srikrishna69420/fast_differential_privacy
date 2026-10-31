import logging
import sys
from datetime import datetime
import os
import public_data
import pruning
import torchvision.transforms as T
from torchvision.transforms import InterpolationMode

def setup_logging(args):
    """Setup logging to both file and console"""
    # Create log filename with timestamp and parameters
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_dir = f'logs/CIFAR-100/training_{args.model}_{args.cifar_data}_{args.clipping_mode}_eps{args.epsilon}_{timestamp}'
    os.makedirs(log_dir, exist_ok=True)
    log_filename = f'{log_dir}/training_{args.model}_{args.cifar_data}_{args.clipping_mode}_eps{args.epsilon}_{timestamp}.log'
    best_model_path = os.path.join(log_dir, "best_model.pth")
    
    # Create logger
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    
    # Remove existing handlers
    logger.handlers = []
    
    # File handler - saves everything to file
    file_handler = logging.FileHandler(log_filename)
    file_handler.setLevel(logging.INFO)
    file_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(file_formatter)
    logger.addHandler(file_handler)
    
    # Console handler - prints to terminal
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_formatter = logging.Formatter('%(message)s')
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)
    
    return logger, log_filename, best_model_path

def main(args):
    # Setup logging first
    logger, log_filename, best_model_path = setup_logging(args)
    
    logger.info("="*80)
    logger.info("TRAINING SESSION STARTED")
    logger.info("="*80)
    logger.info(f"Log file: {log_filename}")
    logger.info(f"Arguments: {vars(args)}")
    logger.info("="*80)
    
    if args.clipping_mode not in ['nonDP','BK-ghost', 'BK-MixGhostClip', 'BK-MixOpt','nonDP-BiTFiT','BiTFiT']:
        logger.error("Mode must be one of 'nonDP','BK-ghost', 'BK-MixGhostClip', 'BK-MixOpt','nonDP-BiTFiT','BiTFiT'")
        return None

    device= torch.device(f"cuda:{args.gpu}")
    logger.info(f"Using device: {device}")
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

    # Data
    logger.info('==> Preparing data..')

    train_transform = T.Compose([
        T.RandomResizedCrop(224, interpolation=InterpolationMode.BICUBIC),
        T.RandomHorizontalFlip(p=0.5),
        T.RandAugment(num_ops=2, magnitude=9, interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        T.RandomErasing(p=0.25, scale=(0.02, 0.33), ratio=(0.3, 3.3), value=0)
    ])
    
    test_transform = T.Compose([
        T.Resize(256, interpolation=InterpolationMode.BICUBIC),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])


    if args.cifar_data=='CIFAR10':
        trainset = torchvision.datasets.CIFAR10(root='data/', train=True, download=True, transform=train_transform)
        testset = torchvision.datasets.CIFAR10(root='data/', train=False, download=True, transform=test_transform)
    elif args.cifar_data=='CIFAR100':
        trainset = torchvision.datasets.CIFAR100(root='data/', train=True, download=True, transform=train_transform)
        testset = torchvision.datasets.CIFAR100(root='data/', train=False, download=True, transform=test_transform)
    else:
        logger.error("Must specify datasets as CIFAR10 or CIFAR100")
        return "Must specify datasets as CIFAR10 or CIFAR100"
    
    logger.info(f"Training samples: {len(trainset)}")
    logger.info(f"Test samples: {len(testset)}")
    
    trainloader = torch.utils.data.DataLoader(
        trainset, batch_size=args.mini_bs, shuffle=True, num_workers=4)

    testloader = torch.utils.data.DataLoader(
        testset, batch_size=100, shuffle=False, num_workers=4)

    n_acc_steps = args.bs // args.mini_bs # gradient accumulation steps
    logger.info(f"Gradient accumulation steps: {n_acc_steps}")

    # Model
    logger.info(f'==> Building model: {args.model}')
    logger.info(f'BatchNorm is replaced by GroupNorm. Mode: {args.clipping_mode}')
    
    try:
        net = timm.create_model(args.model, pretrained=True, num_classes=int(args.cifar_data[5:]))
        net = ModuleValidator.fix(net)
        net = net.to(device)
        logger.info("Model created and moved to device successfully")
        if args.freeze_attention:
            logger.info("==> Freezing attention layers...")
            frozen_count = 0
            for name, param in net.named_parameters():
                if 'attn' in name:
                    param.requires_grad = False
                    frozen_count += 1
            logger.info(f"Froze {frozen_count} attention-related parameters.")

        if args.prune:
            logger.info("==> Pruning model...")
            public_loader = public_data.get_cifar100_loader(batch_size=32)
            net, drop_indices, scores = pruning.get_pruned_vit(args.model, 100, device, public_loader, args.layers_to_drop)
            logger.info(f"Dropped blocks: {drop_indices}")
            logger.info(f"Scores: {scores[:len(drop_indices)]}")
            logger.info("Model pruned successfully")

    except Exception as e:
        logger.error(f"Error creating model: {e}")
        raise

    total_params = sum([p.numel() for p in net.parameters()])
    trainable_params = sum([p.numel() for p in net.parameters() if p.requires_grad])
    logger.info(f'Number of total parameters: {total_params:,}')
    logger.info(f'Number of trainable parameters: {trainable_params:,}')
    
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

    # Privacy engine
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
        nonlocal best_acc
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

        acc = 100.*correct/total
        if acc > best_acc:
            logger.info(f'New Best Accuracy: {acc:.2f}%. Saving model...')
            # You can save just the state_dict for a smaller file
            torch.save(net.state_dict(), best_model_path)
            best_acc = acc 

    # Training loop
    try:
        start_time = datetime.now()
        logger.info(f"\n{'='*80}")
        logger.info(f"STARTING TRAINING AT {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        logger.info(f"{'='*80}\n")
        
        best_acc = 0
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


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='PyTorch CIFAR Training')
    parser.add_argument('--lr', default=0.0005, type=float, help='learning rate')
    parser.add_argument('--epochs', default=15, type=int, help='number of epochs')
    parser.add_argument('--bs', default=1000, type=int, help='batch size')
    parser.add_argument('--mini_bs', type=int, default=50)
    parser.add_argument('--epsilon', default=2, type=float, help='target epsilon')
    parser.add_argument('--clipping_mode', default='BK-MixOpt', type=str)
    parser.add_argument('--clipping_style', default='all-layer', nargs='+',type=str)
    parser.add_argument('--model', default='vit_base_patch16_224', type=str)
    parser.add_argument('--cifar_data', type=str, default='CIFAR100')
    parser.add_argument('--dimension', type=int,default=224)
    parser.add_argument('--origin_params', nargs='+', default=None)
    parser.add_argument('--gpu', type=int, default=1,
                        help='GPU index to use (default: 0)')
    parser.add_argument('--freeze_attention', action='store_true', help='freeze attention layers')
    parser.add_argument('--prune', action='store_true', help='prune model')
    parser.add_argument('--layers_to_drop', type=int, default=3, help='number of layers to drop')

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