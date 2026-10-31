import logging
import sys
from datetime import datetime
import os
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
import numpy as np
import pruning
import public_data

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
    log_dir = f'logs/Eyepacs/training_{args.model}_{timestamp}'
    os.makedirs(log_dir, exist_ok=True)
    
    log_filename = f'{log_dir}/training_{args.model}_EYE_PACS_{args.clipping_mode}_eps{args.epsilon}_{timestamp}.log'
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

def main(args):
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

    device = torch.device(f"cuda:{args.gpu}")
    logger.info(f"Using device: {device}")
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

    logger.info('==> Preparing data..')

    transformation = torchvision.transforms.Compose([
        torchvision.transforms.RandomResizedCrop(224, interpolation=torchvision.transforms.InterpolationMode.BICUBIC),
        torchvision.transforms.ToTensor(),
    ])

    train_dir = '/data/diabetic/train'
    test_dir = '/data/diabetic/t/test'

    trainset = EyePACSDataset(csv_file='/data/diabetic/trainLabels.csv', img_dir=train_dir, transform=transformation)
    testset = EyePACSDataset(csv_file='/home/gourish/work/ishan/fast-differential-privacy/retinopathy_solution.csv', img_dir=test_dir, transform=transformation)

    logger.info(f"Training samples: {len(trainset)}")
    logger.info(f"Test samples: {len(testset)}")

    labels = trainset.labels_df.iloc[:, 1].values
    class_counts = np.bincount(labels, minlength=5)

    # class_weights = 1.0 / np.sqrt(class_counts + 1e-6)

    class_weights = 1.0 / (class_counts + 1e-6)
    class_weights = class_weights / class_weights.sum() * len(class_counts)

    logger.info(f"Class counts: {class_counts}")
    logger.info(f"Class weights: {class_weights}")

    class_weights = torch.tensor(class_weights, dtype=torch.float32).to(device)

    trainloader = torch.utils.data.DataLoader(
        trainset, batch_size=args.mini_bs, shuffle=True, num_workers=4)
    testloader = torch.utils.data.DataLoader(
        testset, batch_size=100, shuffle=False, num_workers=4)

    n_acc_steps = args.bs // args.mini_bs
    logger.info(f"Gradient accumulation steps: {n_acc_steps}")

    logger.info(f'==> Building model: {args.model}')
    logger.info(f'BatchNorm is replaced by GroupNorm. Mode: {args.clipping_mode}')
    
    try:
        net = timm.create_model(args.model, pretrained=True, num_classes=5)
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
            public_loader = public_data.get_messidor_loader(batch_size=32)
            net, drop_indices, scores = pruning.get_pruned_vit(args.model, 5, device, public_loader, args.layers_to_drop)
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
    
    criterion = nn.CrossEntropyLoss(weight=class_weights)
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

            if (batch_idx + 1) % 100 == 0:
                logger.info(f'  Batch {batch_idx+1}/{len(trainloader)} - '
                          f'Loss: {train_loss/(batch_idx+1):.3f} | '
                          f'Acc: {100.*correct/total:.2f}%')

        logger.info(f'\nEpoch {epoch+1}/{args.epochs} Training Summary:')
        logger.info(f'  Train Loss: {train_loss/(batch_idx+1):.3f} | '
                   f'Acc: {100.*correct/total:.3f}% ({correct}/{total})')

    def test(epoch):
        nonlocal best_acc
        net.eval()
        test_loss = 0
        correct = 0
        total = 0

        # ── AUC: collect soft probabilities and ground-truth labels ──
        all_probs  = []   # list of (N, num_classes) tensors
        all_targets = []  # list of (N,) tensors
        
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

                # Softmax probabilities for AUC
                probs = torch.softmax(outputs, dim=1)
                all_probs.append(probs.cpu())
                all_targets.append(targets.cpu())

        # ── Compute AUC ──
        all_probs   = torch.cat(all_probs, dim=0).numpy()    # (N, num_classes)
        all_targets = torch.cat(all_targets, dim=0).numpy()  # (N,)

        try:
            # macro-averaged One-vs-Rest AUC; requires all classes present in test set
            auc = roc_auc_score(all_targets, all_probs, multi_class='ovr', average='macro')
            auc_weighted = roc_auc_score(all_targets, all_probs, multi_class='ovr', average='weighted')
        except ValueError as e:
            # Can happen if a class is missing from the test batch
            logger.warning(f"  AUC computation failed: {e}")
            auc = float('nan')
            auc_weighted = float('nan')

        acc = 100. * correct / total

        logger.info(f'\nEpoch {epoch+1}/{args.epochs} Test Summary:')
        logger.info(f'  Test Loss: {test_loss/(batch_idx+1):.3f} | '
                   f'Acc: {acc:.3f}% ({correct}/{total})')
        logger.info(f'  AUC (macro OvR):    {auc:.4f}')
        logger.info(f'  AUC (weighted OvR): {auc_weighted:.4f}')

        # Save best model based on AUC (swap to `acc` below if you prefer accuracy)
        if auc > best_acc:
            logger.info(f'  New Best AUC: {auc:.4f}. Saving model...')
            torch.save(net.state_dict(), best_model_path)
            best_acc = auc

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
        logger.info(f"Total training time: {total_duration:.2f} seconds ({total_duration/60:.2f} minutes)")
        logger.info(f"Best AUC achieved: {best_acc:.4f}")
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

    parser = argparse.ArgumentParser(description='PyTorch EyePACS Training')
    parser.add_argument('--lr', default=0.0005, type=float)
    parser.add_argument('--epochs', default=10, type=int)
    parser.add_argument('--bs', default=1000, type=int)
    parser.add_argument('--mini_bs', type=int, default=50)
    parser.add_argument('--epsilon', default=3, type=float)
    parser.add_argument('--clipping_mode', default='BK-MixOpt', type=str)
    parser.add_argument('--clipping_style', default='all-layer', nargs='+', type=str)
    parser.add_argument('--model', default='vit_base_patch16_224', type=str)
    parser.add_argument('--origin_params', nargs='+', default=None)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--freeze_attention', action='store_true')
    parser.add_argument('--prune', action='store_true')
    parser.add_argument('--layers_to_drop', type=int, default=3)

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
    from sklearn.metrics import roc_auc_score   # ← new import
    from tqdm import tqdm
    import warnings
    warnings.filterwarnings("ignore")

    main(args)