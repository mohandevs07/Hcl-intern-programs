"""Program 44: Educational PatchCore implementation using CIFAR-10.
Downloads CIFAR-10 automatically. CIFAR-10 'airplane' images are treated as
normal; other classes are treated as anomalies. This demonstrates PatchCore's
main steps (pretrained patch features, a normal-feature memory bank, coreset
subsampling, and nearest-neighbor anomaly scores). It is not an industrial
benchmark; use MVTec AD for a formal industrial evaluation.
Run: python 44_patchcore_anomaly_detection.py
"""
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.models import ResNet18_Weights, resnet18

SEED = 42
NORMAL_CLASS = 0  # CIFAR-10 class 0 = airplane
TRAIN_NORMAL_LIMIT = 120
TEST_LIMIT = 500
MEMORY_BANK_LIMIT = 3000
BATCH_SIZE = 16
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
Path("results").mkdir(exist_ok=True)
Path("models").mkdir(exist_ok=True)
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

class ResNetFeatureExtractor(nn.Module):
    """Extract spatial feature maps from two intermediate ResNet stages."""
    def __init__(self):
        super().__init__()
        backbone = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        for parameter in self.parameters():
            parameter.requires_grad = False

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        f2 = self.layer2(x)
        f3 = self.layer3(f2)
        # Resize deeper map to the layer2 spatial size and concatenate channels.
        f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        features = torch.cat([f2, f3], dim=1)
        # Normalize each patch descriptor.
        features = F.normalize(features, p=2, dim=1)
        return features

def get_patch_features(model, images):
    maps = model(images.to(DEVICE))
    # B,C,H,W -> (B*H*W),C
    return maps.permute(0, 2, 3, 1).reshape(-1, maps.shape[1])

def main():
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    train_data = datasets.CIFAR10("datasets", train=True, download=True, transform=transform)
    test_data = datasets.CIFAR10("datasets", train=False, download=True, transform=transform)

    normal_indices = [i for i, label in enumerate(train_data.targets) if label == NORMAL_CLASS]
    normal_indices = normal_indices[:TRAIN_NORMAL_LIMIT]
    train_loader = DataLoader(Subset(train_data, normal_indices),
                              batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # Balanced test subset: normal airplanes and anomalies from other classes.
    normal_test_indices = [i for i, label in enumerate(test_data.targets) if label == NORMAL_CLASS]
    anomaly_test_indices = [i for i, label in enumerate(test_data.targets) if label != NORMAL_CLASS]
    test_indices = normal_test_indices[:TEST_LIMIT // 2] + anomaly_test_indices[:TEST_LIMIT // 2]
    test_subset = Subset(test_data, test_indices)
    test_loader = DataLoader(test_subset, batch_size=BATCH_SIZE,
                             shuffle=False, num_workers=0)
    test_labels = np.array([0 if test_data.targets[i] == NORMAL_CLASS else 1
                            for i in test_indices])

    print(f"Device: {DEVICE}")
    print("Loading pretrained ResNet18 feature extractor...")
    feature_model = ResNetFeatureExtractor().to(DEVICE).eval()

    # Build memory bank using only normal training images.
    memory_parts = []
    with torch.inference_mode():
        for batch_images, _ in train_loader:
            memory_parts.append(get_patch_features(feature_model, batch_images).cpu())
    memory_bank = torch.cat(memory_parts, dim=0).numpy()

    # Random coreset selection keeps the demo light enough for a typical laptop.
    if len(memory_bank) > MEMORY_BANK_LIMIT:
        selected = np.random.choice(len(memory_bank), MEMORY_BANK_LIMIT, replace=False)
        memory_bank = memory_bank[selected]

    print(f"Memory bank contains {len(memory_bank)} normal patch descriptors.")
    # Exact nearest-neighbor search for a small educational memory bank.
    nn_search = NearestNeighbors(n_neighbors=1, algorithm="auto", metric="euclidean")
    nn_search.fit(memory_bank)

    image_scores = []
    with torch.inference_mode():
        for batch_images, _ in test_loader:
            patch_features = get_patch_features(feature_model, batch_images).cpu().numpy()
            patches_per_image = patch_features.shape[0] // batch_images.shape[0]
            distances, _ = nn_search.kneighbors(patch_features, return_distance=True)
            distances = distances.reshape(batch_images.shape[0], patches_per_image)
            # Image-level anomaly score = largest patch distance.
            image_scores.extend(distances.max(axis=1).tolist())

    image_scores = np.asarray(image_scores)
    auc = roc_auc_score(test_labels, image_scores)
    print(f"\nImage-level ROC-AUC: {auc:.4f}")
    print("Normal class: airplane. Anomaly classes: automobile, bird, cat, deer, dog, frog, horse, ship, truck.")
    print("This is a CIFAR-10 teaching experiment, not a real industrial-defect score.")

    np.savez("results/patchcore_cifar10_scores.npz",
             scores=image_scores, labels=test_labels)
    print("Saved: results/patchcore_cifar10_scores.npz")

    plt.figure(figsize=(7, 4))
    plt.hist(image_scores[test_labels == 0], bins=30, alpha=0.6, label="Normal: airplane")
    plt.hist(image_scores[test_labels == 1], bins=30, alpha=0.6, label="Anomaly: other classes")
    plt.xlabel("Maximum patch nearest-neighbor distance")
    plt.ylabel("Number of images")
    plt.title(f"PatchCore-style anomaly scores (ROC-AUC={auc:.3f})")
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/patchcore_score_distribution.png")
    print("Saved: results/patchcore_score_distribution.png")

if __name__ == "__main__":
    main()
