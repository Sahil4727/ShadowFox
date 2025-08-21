import pandas as pd
import re
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import DistilBertTokenizer, DistilBertForMaskedLM, DataCollatorForLanguageModeling
from torch.optim import AdamW
from tqdm import tqdm

# ---------------- Read Datasets ----------------
bali_df = pd.read_csv("bali_tourist_attractions.csv", encoding="utf-8")
tourism_df = pd.read_csv("tourism_dataset.csv", encoding="utf-8")

print("Bali dataset shape:", bali_df.shape)
print("Tourism dataset shape:", tourism_df.shape)

# ---------------- Combine Text ----------------
bali_df['combined_text'] = (
    bali_df['nama'].astype(str) + " - " +
    bali_df['kategori'].astype(str) + " - " +
    bali_df['kabupaten_kota'].astype(str)
)

tourism_df['combined_text'] = tourism_df.apply(
    lambda row: f"{row['Location']} in {row['Country']} is a {row['Category']} destination visited by {row['Visitors']} people, rated {row['Rating']}.",
    axis=1
)

# ---------------- Clean Text ----------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

bali_df['combined_text'] = bali_df['combined_text'].apply(clean_text)
tourism_df['combined_text'] = tourism_df['combined_text'].apply(clean_text)

# Remove empty
bali_df = bali_df[bali_df['combined_text'] != ""]
tourism_df = tourism_df[tourism_df['combined_text'] != ""]

# ---------------- Create Corpus ----------------
corpus = pd.concat(
    [bali_df['combined_text'], tourism_df['combined_text']],
    ignore_index=True
).tolist()

print("Total combined tourism texts:", len(corpus))
print("\nSample corpus entries:")
for i in range(5):
    print("-", corpus[i])

# ---------------- Tokenizer ----------------
tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")

# ---------------- Dataset Class ----------------
class TourismDataset(Dataset):
    def __init__(self, texts, tokenizer, max_length=128):
        self.encodings = tokenizer(texts, padding="max_length", truncation=True, max_length=max_length)

    def __len__(self):
        return len(self.encodings["input_ids"])

    def __getitem__(self, idx):
        return {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}

dataset = TourismDataset(corpus, tokenizer)

# ---------------- Train/Val Split ----------------
train_size = int(0.9 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

# ---------------- Data Collator ----------------
data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=True, mlm_probability=0.15)
train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, collate_fn=data_collator)  # Smaller batch size for CPU
val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, collate_fn=data_collator)

# ---------------- Model ----------------
model = DistilBertForMaskedLM.from_pretrained("distilbert-base-uncased")
device = torch.device("cpu")  # Force CPU
model.to(device)

# ---------------- Optimizer ----------------
optimizer = AdamW(model.parameters(), lr=5e-5)

# ---------------- Training ----------------
epochs = 2  # Fewer epochs for CPU speed
for epoch in range(epochs):
    model.train()
    total_loss = 0
    loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
    for batch in loop:
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        total_loss += loss.item()
        loop.set_postfix(loss=loss.item())

    avg_train_loss = total_loss / len(train_loader)

    # Validation
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for batch in val_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            val_loss += outputs.loss.item()

    avg_val_loss = val_loss / len(val_loader)
    print(f"Epoch {epoch+1} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

# ---------------- Save Model ----------------
model.save_pretrained("./tourism-distilbert-mlm")
tokenizer.save_pretrained("./tourism-distilbert-mlm")
print("✅ Model fine-tuning complete and saved to ./tourism-distilbert-mlm")
