"""
Run this script ONCE in PyCharm to train and save the LSTM baseline.
Output: lstm_baseline.pth  (same folder as your notebook)
"""

import os, re, math, time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from collections import Counter
from transformers import get_linear_schedule_with_warmup

# ── Config (must match notebook) ─────────────────────────────────────────
CLEANED_FILE     = "cleaned_headlines.txt"
MODEL_PATH       = "lstm_baseline.pth"
LSTM_EPOCHS      = 3          # increase if you want better quality
BATCH_SIZE       = 16
MAX_LEN          = 20
LSTM_EMBED_SIZE  = 256
LSTM_HIDDEN_SIZE = 512
LSTM_NUM_LAYERS  = 2
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ── Load & split data ─────────────────────────────────────────────────────
with open(CLEANED_FILE, 'r', encoding='utf-8') as f:
    all_headlines = [line.strip() for line in f if line.strip()]

train_size  = int(0.9 * len(all_headlines))
train_texts = all_headlines[:train_size]
val_texts   = all_headlines[train_size:]
print(f"Train: {len(train_texts)} | Val: {len(val_texts)}")

# ── Build vocabulary ──────────────────────────────────────────────────────
word_counts = Counter()
for text in train_texts:
    word_counts.update(text.split())

SPECIAL   = {'<PAD>': 0, '<UNK>': 1, '<|startoftext|>': 2, '<|endoftext|>': 3}
vocab     = dict(SPECIAL)
for word, _ in word_counts.most_common():
    if word not in vocab:
        vocab[word] = len(vocab)

idx2word   = {idx: word for word, idx in vocab.items()}
VOCAB_SIZE = len(vocab)
print(f"Vocabulary size: {VOCAB_SIZE}")

# ── Dataset ───────────────────────────────────────────────────────────────
class HeadlineDataset(Dataset):
    def __init__(self, texts, vocab, max_len=MAX_LEN):
        self.texts   = texts
        self.vocab   = vocab
        self.max_len = max_len

    def encode(self, text):
        words = text.split()
        if len(words) > self.max_len:
            words = words[:self.max_len]
        else:
            words += ['<PAD>'] * (self.max_len - len(words))
        return [self.vocab.get(w, self.vocab['<UNK>']) for w in words]

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        seq = self.encode(self.texts[idx])
        x = torch.tensor(seq[:-1], dtype=torch.long)
        y = torch.tensor(seq[1:],  dtype=torch.long)
        return x, y

train_loader = DataLoader(HeadlineDataset(train_texts, vocab), batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(HeadlineDataset(val_texts,   vocab), batch_size=BATCH_SIZE)

# ── Model ─────────────────────────────────────────────────────────────────
class LSTMHeadlineModel(nn.Module):
    def __init__(self, vocab_size, embed_size=LSTM_EMBED_SIZE,
                 hidden_size=LSTM_HIDDEN_SIZE, num_layers=LSTM_NUM_LAYERS, dropout=0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.lstm      = nn.LSTM(embed_size, hidden_size, num_layers,
                                 batch_first=True, dropout=dropout)
        self.fc        = nn.Linear(hidden_size, vocab_size)

    def forward(self, x):
        x      = self.embedding(x)
        out, _ = self.lstm(x)
        return self.fc(out)

model     = LSTMHeadlineModel(vocab_size=VOCAB_SIZE).to(device)
criterion = nn.CrossEntropyLoss(ignore_index=vocab['<PAD>'])
optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps   = len(train_loader),
    num_training_steps = LSTM_EPOCHS * len(train_loader),
)

total_params = sum(p.numel() for p in model.parameters())
print(f"\nLSTM parameters: {total_params:,}")
print("="*55)

# ── Training loop ─────────────────────────────────────────────────────────
train_losses, val_losses, val_perps = [], [], []

for epoch in range(1, LSTM_EPOCHS + 1):
    # Train
    model.train()
    total_loss = 0.0
    t0 = time.time()
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss   = criterion(logits.view(-1, logits.size(-1)), y.view(-1))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        total_loss += loss.item()
    avg_train = total_loss / len(train_loader)

    # Validate
    model.eval()
    total_val = 0.0
    with torch.no_grad():
        for x, y in val_loader:
            x, y   = x.to(device), y.to(device)
            logits = model(x)
            loss   = criterion(logits.view(-1, logits.size(-1)), y.view(-1))
            total_val += loss.item()
    avg_val = total_val / len(val_loader)
    ppl     = math.exp(min(avg_val, 20))

    train_losses.append(avg_train)
    val_losses.append(avg_val)
    val_perps.append(ppl)

    print(f"Epoch [{epoch:2d}/{LSTM_EPOCHS}] | "
          f"Train Loss: {avg_train:.4f} | "
          f"Val Loss: {avg_val:.4f} | "
          f"Val PPL: {ppl:7.2f} | "
          f"Time: {time.time()-t0:.1f}s")

# ── Save ──────────────────────────────────────────────────────────────────
torch.save({
    "model_state_dict": model.state_dict(),
    "train_losses":     train_losses,
    "val_losses":       val_losses,
    "val_perps":        val_perps,
}, MODEL_PATH)

print(f"\nSaved to '{MODEL_PATH}'")
print(f"Final LSTM Perplexity: {val_perps[-1]:.2f}")