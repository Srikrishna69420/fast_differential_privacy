from datasets import load_dataset
from torch.utils.data import Dataset, DataLoader, Subset
from PIL import Image
import torchvision.transforms as transforms
import random
import torchvision
import torch

class MessidorDataset(Dataset):
    def __init__(self, hf_dataset, transform=None):
        self.dataset = hf_dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]

        img = item['image']
        label = item['label']

        # Ensure PIL Image
        if not isinstance(img, Image.Image):
            img = Image.fromarray(img)

        if self.transform:
            img = self.transform(img)

        return img, label

def get_scoring_loader(full_dataset, n_per_class=40, batch_size=32, seed=42):
    """
    Create a small balanced subset for angular distance scoring.
    Works with ANY number of classes automatically.
    """
    random.seed(seed)

    # Collect indices per class
    indices_by_class = {}

    for idx in range(len(full_dataset)):
        _, label = full_dataset[idx]
        indices_by_class.setdefault(label, []).append(idx)

    # Sample from each class
    selected_indices = []
    for cls, cls_indices in indices_by_class.items():
        k = min(n_per_class, len(cls_indices))
        selected_indices.extend(random.sample(cls_indices, k))

    subset = Subset(full_dataset, selected_indices)

    loader = DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    return loader

def get_messidor_loader(batch_size=32):
    """
    Returns a DataLoader over a small balanced subset of Messidor-2.
    Used as PUBLIC DATA for pruning (no privacy concerns).
    """

    # Load Hugging Face dataset
    hf_dataset = load_dataset("sngsfydy/Messidor2")['train']

    # ViT-compatible transforms
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.5, 0.5, 0.5),
            std=(0.5, 0.5, 0.5)
        ),
    ])

    # Wrap dataset FIRST
    full_dataset = MessidorDataset(hf_dataset, transform=transform)

    # THEN sample
    loader = get_scoring_loader(
        full_dataset,
        n_per_class=40,
        batch_size=batch_size
    )

    return loader

def get_cifar100_loader(batch_size=32):
    """
    Returns a DataLoader over a small balanced subset of CIFAR-100.
    Used as PUBLIC DATA for pruning (no privacy concerns).
    """

    # ViT-compatible transforms
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.5, 0.5, 0.5),
            std=(0.5, 0.5, 0.5)
        ),
    ])

    dataset = torchvision.datasets.CIFAR100(root='data/', train=True, download=True, transform=transform)
    loader = get_scoring_loader(dataset, n_per_class=5, batch_size=batch_size)

    return loader
