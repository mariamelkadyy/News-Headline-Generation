"""
Run this script ONCE in PyCharm to fine-tune GPT-2 and save it.
Output folder: gpt2_headline_model/   (same folder as your notebook)
Also saves:    gpt2_metrics.pt        (train/val losses and perplexities)
"""

import math, time, torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader
from transformers import (
    GPT2Tokenizer, GPT2LMHeadModel, get_linear_schedule_with_warmup
)
from datasets import Dataset as HFDataset

# ── Config (must match notebook) ─────────────────────────────────────────
CLEANED_FILE  = "cleaned_headlines.txt"
SAVE_DIR      = "gpt2_headline_model"
METRICS_PATH  = "gpt2_metrics.pt"
GPT2_EPOCHS   = 3
BATCH_SIZE    = 16
MAX_LEN_GPT2  = 64
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ── Load headlines ────────────────────────────────────────────────────────
raw_headlines = []
with open(CLEANED_FILE, 'r', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if line:
            line = line.replace('<|startoftext|>', '').replace('<|endoftext|>', '').strip()
            raw_headlines.append(line)

gpt2_train = raw_headlines[:int(0.9 * len(raw_headlines))]
gpt2_val   = raw_headlines[int(0.9 * len(raw_headlines)):]
print(f"Train: {len(gpt2_train)} | Val: {len(gpt2_val)}")

# ── Tokenise ──────────────────────────────────────────────────────────────
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token

def tokenize(batch):
    return tokenizer(
        batch["text"],
        truncation=True,
        max_length=MAX_LEN_GPT2,
        padding="max_length",
        return_tensors=None,
    )

train_hf = HFDataset.from_dict({"text": gpt2_train})
val_hf   = HFDataset.from_dict({"text": gpt2_val})
train_tok = train_hf.map(tokenize, batched=True, remove_columns=["text"])
val_tok   = val_hf.map(tokenize,   batched=True, remove_columns=["text"])
train_tok.set_format(type="torch", columns=["input_ids", "attention_mask"])
val_tok.set_format(type="torch",   columns=["input_ids", "attention_mask"])

train_loader = DataLoader(train_tok, batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_tok,   batch_size=BATCH_SIZE)
print(f"Batches — Train: {len(train_loader)} | Val: {len(val_loader)}")

# ── Model ─────────────────────────────────────────────────────────────────
model = GPT2LMHeadModel.from_pretrained("gpt2").to(device)
print(f"GPT-2 parameters: {sum(p.numel() for p in model.parameters()):,}")

optimizer = optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)
scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps   = len(train_loader),
    num_training_steps = GPT2_EPOCHS * len(train_loader),
)

# ── Training loop ─────────────────────────────────────────────────────────
train_losses, val_losses, val_perps = [], [], []

print("\n" + "="*55)
print("Fine-tuning GPT-2")
print("="*55)

for epoch in range(1, GPT2_EPOCHS + 1):
    # Train
    model.train()
    total_train = 0.0
    t0 = time.time()
    for batch in train_loader:
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        outputs = model(input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=input_ids)
        outputs.loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        total_train += outputs.loss.item()
    avg_train = total_train / len(train_loader)

    # Validate
    model.eval()
    total_val = 0.0
    with torch.no_grad():
        for batch in val_loader:
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            outputs = model(input_ids=input_ids,
                            attention_mask=attention_mask,
                            labels=input_ids)
            total_val += outputs.loss.item()
    avg_val = total_val / len(val_loader)
    ppl     = math.exp(min(avg_val, 20))

    train_losses.append(avg_train)
    val_losses.append(avg_val)
    val_perps.append(ppl)

    print(f"Epoch [{epoch:2d}/{GPT2_EPOCHS}] | "
          f"Train Loss: {avg_train:.4f} | "
          f"Val Loss: {avg_val:.4f} | "
          f"Val PPL: {ppl:7.2f} | "
          f"Time: {time.time()-t0:.1f}s")

# ── Save model + metrics ──────────────────────────────────────────────────
model.save_pretrained(SAVE_DIR)
tokenizer.save_pretrained(SAVE_DIR)
print(f"\nModel saved to './{SAVE_DIR}/'")

torch.save({
    "train_losses": train_losses,
    "val_losses":   val_losses,
    "val_perps":    val_perps,
}, METRICS_PATH)
print(f"Metrics saved to '{METRICS_PATH}'")
print(f"Final GPT-2 Perplexity: {val_perps[-1]:.2f}")