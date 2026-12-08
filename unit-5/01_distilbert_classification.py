
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)
from torch.optim import AdamW
from sklearn.model_selection import train_test_split
import os

MODEL_NAME = "distilbert/distilbert-base-uncased"
SAVE_PATH = "saved_distilbert"

texts = [
    "This product is excellent",
    "I love this product",
    "Very useful and amazing",
    "The quality is fantastic",
    "Really happy with the purchase",
    "This is a wonderful product",
    "The product works perfectly",
    "Excellent value for money",
    "I am very satisfied",
    "Amazing experience",
    "This product is terrible",
    "I hate this product",
    "Very poor quality",
    "Completely useless",
    "I am disappointed",
    "Worst purchase ever",
    "The product stopped working",
    "Not worth the money",
    "Very bad experience",
    "I am unhappy with this"
]

labels = [
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0
]

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

class ReviewDataset(Dataset):

    def __init__(self, texts, labels):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=64,
            return_tensors="pt"
        )
        self.labels = torch.tensor(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        item = {
            key: value[index]
            for key, value in self.encodings.items()
        }
        item["labels"] = self.labels[index]
        return item


train_texts, val_texts, train_labels, val_labels = train_test_split(
    texts,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

train_data = ReviewDataset(train_texts, train_labels)
val_data = ReviewDataset(val_texts, val_labels)

train_loader = DataLoader(
    train_data,
    batch_size=4,
    shuffle=True
)

val_loader = DataLoader(
    val_data,
    batch_size=4
)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2
)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model.to(device)

optimizer = AdamW(model.parameters(), lr=2e-5)

print("Training DistilBERT...")

for epoch in range(3):

    model.train()
    total_loss = 0

    for batch in train_loader:

        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        optimizer.zero_grad()

        outputs = model(**batch)

        loss = outputs.loss
        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    print(
        f"Epoch {epoch + 1}, "
        f"Loss: {total_loss / len(train_loader):.4f}"
    )

model.eval()
correct = 0
total = 0

with torch.no_grad():

    for batch in val_loader:

        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        outputs = model(**batch)

        predictions = torch.argmax(
            outputs.logits,
            dim=1
        )

        correct += (
            predictions == batch["labels"]
        ).sum().item()

        total += batch["labels"].size(0)

print("Validation accuracy:", correct / total)

os.makedirs(SAVE_PATH, exist_ok=True)

model.save_pretrained(SAVE_PATH)
tokenizer.save_pretrained(SAVE_PATH)

print("Model saved successfully!")
