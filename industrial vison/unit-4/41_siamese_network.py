"""Program 41: Siamese Network for image similarity using MNIST.
Downloads MNIST automatically. Similarity means same digit class.
Run: python 41_siamese_network.py
"""
import random
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms

SEED = 42
BATCH_SIZE = 128
EPOCHS = 3
MAX_TRAIN_SAMPLES = 12000
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ROOT = Path("datasets")
RESULTS = Path("results")
MODELS = Path("models")

RESULTS.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)
random.seed(SEED)
torch.manual_seed(SEED)

class MNISTPairs(Dataset):
    def __init__(self, mnist_dataset, indices):
        self.dataset = mnist_dataset
        self.indices = list(indices)
        self.labels = [int(mnist_dataset.targets[i]) for i in self.indices]
        self.by_label = {c: [self.indices[j] for j, y in enumerate(self.labels) if y == c]
                         for c in range(10)}

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        first_idx = self.indices[index]
        first_label = int(self.dataset.targets[first_idx])
        same = random.random() < 0.5

        if same:
            choices = self.by_label[first_label]
            second_idx = first_idx
            while second_idx == first_idx and len(choices) > 1:
                second_idx = random.choice(choices)
            target = 1.0
        else:
            other_label = random.choice([c for c in range(10) if c != first_label])
            second_idx = random.choice(self.by_label[other_label])
            target = 0.0

        image1, _ = self.dataset[first_idx]
        image2, _ = self.dataset[second_idx]
        return image1, image2, torch.tensor(target, dtype=torch.float32)

class EmbeddingNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128), nn.ReLU(),
            nn.Linear(128, 64)
        )

    def forward(self, x):
        return F.normalize(self.features(x), p=2, dim=1)

class SiameseNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = EmbeddingNet()

    def forward(self, x1, x2):
        return self.embedding(x1), self.embedding(x2)

def contrastive_loss(z1, z2, same, margin=1.0):
    distance = F.pairwise_distance(z1, z2)
    return (same * distance.pow(2) +
            (1 - same) * F.relu(margin - distance).pow(2)).mean()

def main():
    transform = transforms.ToTensor()
    train_data = datasets.MNIST(ROOT, train=True, download=True, transform=transform)
    count = min(MAX_TRAIN_SAMPLES, len(train_data))
    train_pairs = MNISTPairs(train_data, range(count))
    loader = DataLoader(train_pairs, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    model = SiameseNetwork().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(EPOCHS):
        model.train()
        total = 0.0
        for x1, x2, same in loader:
            x1, x2, same = x1.to(DEVICE), x2.to(DEVICE), same.to(DEVICE)
            z1, z2 = model(x1, x2)
            loss = contrastive_loss(z1, z2, same)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
        print(f"Epoch {epoch + 1}/{EPOCHS} - loss: {total / len(loader):.4f}")

    model.eval()
    test_data = datasets.MNIST(ROOT, train=False, download=True, transform=transform)
    test_pairs = MNISTPairs(test_data, range(min(2000, len(test_data))))
    test_loader = DataLoader(test_pairs, batch_size=256, shuffle=False)
    distances, labels = [], []
    with torch.no_grad():
        for x1, x2, same in test_loader:
            z1, z2 = model(x1.to(DEVICE), x2.to(DEVICE))
            distances.extend(F.pairwise_distance(z1, z2).cpu().tolist())
            labels.extend(same.tolist())

    distances = torch.tensor(distances)
    labels = torch.tensor(labels)
    threshold = float(distances.median())
    predicted_same = distances < threshold
    accuracy = (predicted_same == labels.bool()).float().mean().item()
    print(f"Test pair accuracy (median-distance threshold): {accuracy:.3f}")
    print(f"Distance threshold used: {threshold:.4f}")

    torch.save(model.state_dict(), MODELS / "siamese_mnist.pth")
    
    
    
    print("Saved: models/siamese_mnist.pth")

    plt.figure(figsize=(7, 4))
    plt.hist(distances[labels == 1].numpy(), bins=35, alpha=0.6, label="Same digit")
    plt.hist(distances[labels == 0].numpy(), bins=35, alpha=0.6, label="Different digits")
    plt.xlabel("Embedding distance")
    plt.ylabel("Number of pairs")
    plt.title("Siamese Network: Pair Distance Distribution")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS / "siamese_distance_distribution.png")
    print(f"Saved: {RESULTS / 'siamese_distance_distribution.png'}")

if __name__ == "__main__":
    main()
