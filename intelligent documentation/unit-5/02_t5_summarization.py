
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM
)
from torch.optim import AdamW
import os

MODEL_NAME = "google-t5/t5-small"
SAVE_PATH = "saved_t5"

articles = [
    "Artificial intelligence allows computers to perform tasks that normally require human intelligence. It is used in healthcare, education and business.",
    "Machine learning is a branch of artificial intelligence. It enables computers to learn patterns from data and make predictions.",
    "Cloud computing provides computing services over the internet. Users can access storage, servers and software without owning physical infrastructure.",
    "Renewable energy comes from natural sources such as sunlight, wind and water. It helps reduce pollution and dependence on fossil fuels.",
    "Cybersecurity protects computer systems, networks and information from digital attacks. It uses encryption, authentication and security monitoring."
]

summaries = [
    "Artificial intelligence enables computers to perform intelligent tasks.",
    "Machine learning learns patterns from data to make predictions.",
    "Cloud computing provides internet-based computing services.",
    "Renewable energy uses natural resources to reduce pollution.",
    "Cybersecurity protects systems and information from digital attacks."
]

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

class SummaryDataset(Dataset):

    def __init__(self, articles, summaries):
        self.articles = articles
        self.summaries = summaries

    def __len__(self):
        return len(self.articles)

    def __getitem__(self, index):

        source = tokenizer(
            "summarize: " + self.articles[index],
            max_length=128,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        target = tokenizer(
            self.summaries[index],
            max_length=64,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        labels = target["input_ids"].squeeze(0)
        labels[labels == tokenizer.pad_token_id] = -100

        return {
            "input_ids": source["input_ids"].squeeze(0),
            "attention_mask": source["attention_mask"].squeeze(0),
            "labels": labels
        }


dataset = SummaryDataset(articles, summaries)

loader = DataLoader(
    dataset,
    batch_size=2,
    shuffle=True
)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
model.to(device)

optimizer = AdamW(model.parameters(), lr=3e-4)

print("Fine-tuning T5-small...")

for epoch in range(3):

    model.train()
    total_loss = 0

    for batch in loader:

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
        f"Loss: {total_loss / len(loader):.4f}"
    )

os.makedirs(SAVE_PATH, exist_ok=True)

model.save_pretrained(SAVE_PATH)
tokenizer.save_pretrained(SAVE_PATH)

print("T5 model saved successfully!")


# Test summarization

model.eval()

text = (
    "Artificial intelligence is transforming many industries. "
    "It helps businesses automate tasks, analyze information "
    "and improve decision making."
)

inputs = tokenizer(
    "summarize: " + text,
    return_tensors="pt",
    max_length=128,
    truncation=True
).to(device)

with torch.no_grad():

    output = model.generate(
        **inputs,
        max_length=50
    )

print("\nGenerated Summary:")
print(tokenizer.decode(output[0], skip_special_tokens=True))
