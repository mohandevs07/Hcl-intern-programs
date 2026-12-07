"""Program 43: Convolutional autoencoder anomaly detection using MNIST.
Digit 0 is treated as normal; digits 1-9 are treated as anomalies.
MNIST downloads automatically. This is a learning demonstration, not an
industrial-defect benchmark.
Run: python 43_autoencoder_anomaly_detection.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 128
EPOCHS = 5
Path("models").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)
torch.manual_seed(42)

class ConvAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(), nn.Linear(32 * 7 * 7, 64)
        )
        self.decoder = nn.Sequential(
            nn.Linear(64, 32 * 7 * 7), nn.ReLU(),
            nn.Unflatten(1, (32, 7, 7)),
            nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(16, 1, 4, stride=2, padding=1), nn.Sigmoid()
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))

def main():
    transform = transforms.ToTensor()
    train = datasets.MNIST("datasets", train=True, download=True, transform=transform)
    test = datasets.MNIST("datasets", train=False, download=True, transform=transform)

    normal_train = train.data[train.targets == 0].float().unsqueeze(1) / 255.0
    normal_train = normal_train[:6000]
    train_loader = DataLoader(TensorDataset(normal_train), batch_size=BATCH_SIZE, shuffle=True)

    model = ConvAutoencoder().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    for epoch in range(EPOCHS):
        model.train()
        total = 0.0
        for (images,) in train_loader:
            images = images.to(DEVICE)
            reconstructed = model(images)
            loss = criterion(reconstructed, images)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
        print(f"Epoch {epoch + 1}/{EPOCHS} | reconstruction loss={total/len(train_loader):.5f}")

    model.eval()
    with torch.no_grad():
        train_errors = []
        for start in range(0, len(normal_train), BATCH_SIZE):
            batch = normal_train[start:start+BATCH_SIZE].to(DEVICE)
            recon = model(batch)
            train_errors.extend(((recon - batch) ** 2).mean(dim=(1, 2, 3)).cpu().tolist())

        # Threshold = 95th percentile of normal training reconstruction errors.
        threshold = torch.tensor(train_errors).quantile(0.95).item()

        test_images = test.data.float().unsqueeze(1) / 255.0
        test_labels = (test.targets != 0).long()  # 0 = normal, 1 = anomaly
        test_errors = []
        for start in range(0, len(test_images), BATCH_SIZE):
            batch = test_images[start:start+BATCH_SIZE].to(DEVICE)
            recon = model(batch)
            test_errors.extend(((recon - batch) ** 2).mean(dim=(1, 2, 3)).cpu().tolist())

    errors = torch.tensor(test_errors)
    predictions = (errors > threshold).long()
    accuracy = (predictions == test_labels).float().mean().item()
    print(f"\nNormal/anomaly threshold: {threshold:.6f}")
    print(f"Test accuracy: {accuracy:.3f}")
    print("Class definition: digit 0 = normal; digits 1-9 = anomaly.")

    torch.save(model.state_dict(), "models/autoencoder_mnist.pth")
    print("Saved: models/autoencoder_mnist.pth")

    # Show normal and anomalous examples with their reconstructions.
    normal_idx = int((test.targets == 0).nonzero(as_tuple=True)[0][0])
    anomaly_idx = int((test.targets != 0).nonzero(as_tuple=True)[0][0])
    sample_ids = [normal_idx, anomaly_idx]
    fig, axes = plt.subplots(2, 2, figsize=(6, 5))
    with torch.no_grad():
        for row, idx in enumerate(sample_ids):
            image = test_images[idx:idx+1].to(DEVICE)
            reconstruction = model(image).cpu().squeeze().numpy()
            axes[row, 0].imshow(test_images[idx].squeeze(), cmap="gray")
            axes[row, 0].set_title("Input: " + ("normal" if row == 0 else "anomaly"))
            axes[row, 1].imshow(reconstruction, cmap="gray")
            axes[row, 1].set_title("Reconstruction")
            axes[row, 0].axis("off")
            axes[row, 1].axis("off")
    plt.tight_layout()
    plt.savefig("results/autoencoder_reconstructions.png")
    print("Saved: results/autoencoder_reconstructions.png")

    plt.figure(figsize=(7, 4))
    plt.hist(errors[test_labels == 0].numpy(), bins=40, alpha=0.6, label="Normal (digit 0)")
    plt.hist(errors[test_labels == 1].numpy(), bins=40, alpha=0.6, label="Anomaly (digits 1-9)")
    plt.axvline(threshold, linestyle="--", label="Threshold")
    plt.xlabel("Reconstruction error")
    plt.ylabel("Number of images")
    plt.title("Autoencoder Anomaly Scores")
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/autoencoder_error_distribution.png")
    print("Saved: results/autoencoder_error_distribution.png")

if __name__ == "__main__":
    main()
