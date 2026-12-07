"""Program 42: Few-shot Prototypical Networks using MNIST.
Downloads MNIST automatically. Trains episodically on 5-way, 1-shot tasks.
Run: python 42_prototypical_networks.py
"""
import random
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms

SEED = 42
EPISODES = 250
WAYS = 5
SHOTS = 1
QUERIES = 5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
Path("models").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)
random.seed(SEED)
torch.manual_seed(SEED)

class SmallEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU(),
            nn.Linear(128, 64)
        )

    def forward(self, x):
        return F.normalize(self.net(x), dim=1)

def make_index(labels):
    return {c: (labels == c).nonzero(as_tuple=True)[0] for c in range(10)}

def sample_episode(images, labels, index_by_class):
    classes = random.sample(range(10), WAYS)
    support_x, query_x, query_y = [], [], []
    for episodic_label, class_id in enumerate(classes):
        chosen = index_by_class[class_id][torch.randperm(len(index_by_class[class_id]))[:SHOTS + QUERIES]]
        support_x.append(images[chosen[:SHOTS]])
        query_x.append(images[chosen[SHOTS:]])
        query_y.extend([episodic_label] * QUERIES)
    return (torch.cat(support_x).to(DEVICE),
            torch.cat(query_x).to(DEVICE),
            torch.tensor(query_y, dtype=torch.long, device=DEVICE))

def episode_logits(model, support_x, query_x):
    support_embeddings = model(support_x)
    query_embeddings = model(query_x)
    support_embeddings = support_embeddings.view(WAYS, SHOTS, -1)
    prototypes = support_embeddings.mean(dim=1)
    distances = torch.cdist(query_embeddings, prototypes).pow(2)
    return -distances

def main():
    transform = transforms.ToTensor()
    train = datasets.MNIST("datasets", train=True, download=True, transform=transform)
    test = datasets.MNIST("datasets", train=False, download=True, transform=transform)

    # Keep images in memory for quick episodic sampling.
    train_images = train.data.float().unsqueeze(1) / 255.0
    train_labels = train.targets
    test_images = test.data.float().unsqueeze(1) / 255.0
    test_labels = test.targets
    train_index = make_index(train_labels)
    test_index = make_index(test_labels)

    model = SmallEncoder().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses, accuracies = [], []

    for episode in range(EPISODES):
        model.train()
        sx, qx, qy = sample_episode(train_images, train_labels, train_index)
        logits = episode_logits(model, sx, qx)
        loss = F.cross_entropy(logits, qy)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        accuracies.append((logits.argmax(1) == qy).float().mean().item())
        if (episode + 1) % 25 == 0:
            print(f"Episode {episode + 1}/{EPISODES} | loss={loss.item():.4f} "
                  f"| query accuracy={accuracies[-1]:.3f}")

    model.eval()
    eval_acc = []
    with torch.no_grad():
        for _ in range(100):
            sx, qx, qy = sample_episode(test_images, test_labels, test_index)
            logits = episode_logits(model, sx, qx)
            eval_acc.append((logits.argmax(1) == qy).float().mean().item())

    print(f"\nMean few-shot test accuracy over 100 episodes: {sum(eval_acc)/len(eval_acc):.3f}")
    torch.save(model.state_dict(), "models/prototypical_mnist.pth")
    print("Saved: models/prototypical_mnist.pth")

    plt.figure(figsize=(7, 4))
    plt.plot(losses)
    plt.xlabel("Training episode")
    plt.ylabel("Cross-entropy loss")
    plt.title("Prototypical Network Training")
    plt.tight_layout()
    plt.savefig("results/prototypical_training_loss.png")
    print("Saved: results/prototypical_training_loss.png")

if __name__ == "__main__":
    main()
