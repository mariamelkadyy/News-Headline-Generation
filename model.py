"""
model.py  –  loads the 3 trained models and exposes generate_headline()
Put this file in the same folder as app.py and your .pth files.
"""

import os, re, math, warnings
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
from collections import Counter
from transformers import GPT2Tokenizer, GPT2LMHeadModel

# ── Config (must match notebook) ──────────────────────────────────────────
MAX_LEN          = 20
D_MODEL          = 128
N_HEADS          = 4
N_LAYERS         = 2
FF_HIDDEN        = 512
DROPOUT          = 0.1
LSTM_EMBED_SIZE  = 256
LSTM_HIDDEN_SIZE = 512
LSTM_NUM_LAYERS  = 2
TOP_K            = 50
CLEANED_FILE     = "cleaned_headlines.txt"
TRANSFORMER_PATH = "transformer_scratch.pth"
LSTM_PATH        = "lstm_baseline.pth"
GPT2_DIR         = "gpt2_headline_model"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ══════════════════════════════════════════════════════════════════════════
# Model definitions (identical to notebook)
# ══════════════════════════════════════════════════════════════════════════
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512, dropout=DROPOUT):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class MultiHeadCausalAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=DROPOUT):
        super().__init__()
        self.n_heads  = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj   = nn.Linear(d_model, d_model)
        self.k_proj   = nn.Linear(d_model, d_model)
        self.v_proj   = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout  = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        def split(t): return t.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q, k, v = split(self.q_proj(x)), split(self.k_proj(x)), split(self.v_proj(x))
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask   = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
        scores = scores.masked_fill(mask, float("-inf"))
        attn   = self.dropout(torch.softmax(scores, dim=-1))
        out    = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)


class TransformerBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn  = MultiHeadCausalAttention(D_MODEL, N_HEADS)
        self.norm1 = nn.LayerNorm(D_MODEL)
        self.ff    = nn.Sequential(nn.Linear(D_MODEL, FF_HIDDEN), nn.GELU(),
                                   nn.Linear(FF_HIDDEN, D_MODEL), nn.Dropout(DROPOUT))
        self.norm2 = nn.LayerNorm(D_MODEL)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ff(self.norm2(x))
        return x


class HeadlineGeneratorModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding    = nn.Embedding(vocab_size, D_MODEL)
        self.pos_encoding = PositionalEncoding(D_MODEL)
        self.layers       = nn.ModuleList([TransformerBlock() for _ in range(N_LAYERS)])
        self.norm         = nn.LayerNorm(D_MODEL)
        self.fc_out       = nn.Linear(D_MODEL, vocab_size, bias=False)
        self.fc_out.weight = self.embedding.weight

    def forward(self, x):
        x = self.pos_encoding(self.embedding(x))
        for layer in self.layers: x = layer(x)
        return self.fc_out(self.norm(x))


class LSTMHeadlineModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, LSTM_EMBED_SIZE)
        self.lstm      = nn.LSTM(LSTM_EMBED_SIZE, LSTM_HIDDEN_SIZE,
                                 LSTM_NUM_LAYERS, batch_first=True, dropout=0.2)
        self.fc        = nn.Linear(LSTM_HIDDEN_SIZE, vocab_size)

    def forward(self, x):
        out, _ = self.lstm(self.embedding(x))
        return self.fc(out)


# ══════════════════════════════════════════════════════════════════════════
# Load vocab + all models once at import time
# ══════════════════════════════════════════════════════════════════════════
def _build_vocab():
    with open(CLEANED_FILE, "r", encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip()]
    train = lines[:int(0.9 * len(lines))]
    counts = Counter()
    for t in train: counts.update(t.split())
    vocab = {"<PAD>": 0, "<UNK>": 1, "<|startoftext|>": 2, "<|endoftext|>": 3}
    for w, _ in counts.most_common():
        if w not in vocab: vocab[w] = len(vocab)
    return vocab, {v: k for k, v in vocab.items()}


vocab, idx2word = _build_vocab()
VOCAB_SIZE      = len(vocab)

# Transformer
trans_model = None
if os.path.exists(TRANSFORMER_PATH):
    trans_model = HeadlineGeneratorModel(VOCAB_SIZE).to(device)
    trans_model.load_state_dict(torch.load(TRANSFORMER_PATH, map_location=device))
    trans_model.eval()

# LSTM
lstm_model = None
if os.path.exists(LSTM_PATH):
    lstm_model = LSTMHeadlineModel(VOCAB_SIZE).to(device)
    lstm_model.load_state_dict(torch.load(LSTM_PATH, map_location=device)["model_state_dict"])
    lstm_model.eval()

# GPT-2
try:
    # tokenizer from base GPT2
    gpt2_tok = GPT2Tokenizer.from_pretrained("gpt2")
    gpt2_tok.pad_token = gpt2_tok.eos_token

    # load your fine-tuned model
    gpt2_mdl = GPT2LMHeadModel.from_pretrained(GPT2_DIR)
    gpt2_mdl = gpt2_mdl.to(device)
    gpt2_mdl.eval()

except Exception as e:
    print("GPT2 loading error:", e)

# ══════════════════════════════════════════════════════════════════════════
# Generation functions
# ══════════════════════════════════════════════════════════════════════════
@torch.no_grad()
def _gen_transformer(prompt, temperature=0.8, greedy=True, max_tokens=15):
    if trans_model is None: return "Transformer not loaded"
    ids = [vocab.get("<|startoftext|>", 2)] + [vocab.get(w, vocab["<UNK>"]) for w in prompt.lower().split()]
    for _ in range(max_tokens):
        x      = torch.tensor([ids[-(MAX_LEN - 1):]], dtype=torch.long).to(device)
        logits = trans_model(x)[0, -1, :]
        nid    = torch.argmax(logits).item() if greedy else torch.multinomial(torch.softmax(logits / temperature, -1), 1).item()
        ids.append(nid)
        if nid == vocab.get("<|endoftext|>", 3): break
    skip = {0, 1, 2, 3}
    return " ".join(idx2word.get(i, "") for i in ids if i not in skip)


@torch.no_grad()
def _gen_lstm(prompt, max_tokens=15):
    if lstm_model is None: return "LSTM not loaded"
    ids = [vocab.get(w, vocab["<UNK>"]) for w in prompt.lower().split()]
    for _ in range(max_tokens):
        x   = torch.tensor([ids], dtype=torch.long).to(device)
        nid = torch.argmax(lstm_model(x)[0, -1, :]).item()
        ids.append(nid)
        if nid == vocab.get("<|endoftext|>", 3): break
    skip = {0, 1, 2, 3}
    return " ".join(idx2word.get(i, "") for i in ids if i not in skip)


@torch.no_grad()
def _gen_gpt2(prompt, temperature=0.8, greedy=True, top_k=TOP_K, max_tokens=20):
    if gpt2_mdl is None: return "GPT-2 not loaded"
    inp = gpt2_tok(prompt, return_tensors="pt").to(device)
    if greedy:
        out = gpt2_mdl.generate(inp["input_ids"], max_new_tokens=max_tokens,
                                 do_sample=False, pad_token_id=gpt2_tok.eos_token_id)
    else:
        out = gpt2_mdl.generate(inp["input_ids"], max_new_tokens=max_tokens,
                                 do_sample=True, temperature=temperature,
                                 top_k=top_k, pad_token_id=gpt2_tok.eos_token_id)
    return gpt2_tok.decode(out[0][inp["input_ids"].shape[-1]:], skip_special_tokens=True).strip()


# ══════════════════════════════════════════════════════════════════════════
# PUBLIC function called by app.py
# ══════════════════════════════════════════════════════════════════════════
def generate_headline(prompt, model="GPT-2", strategy="Greedy", temperature=0.8):
    """
    Parameters
    ----------
    prompt      : str   e.g. "climate change"
    model       : str   "GPT-2" | "Transformer" | "LSTM"
    strategy    : str   "Greedy" | "Sampling"
    temperature : float only used when strategy="Sampling"

    Returns
    -------
    str  – the generated headline
    """
    greedy = (strategy == "Greedy")

    if model == "GPT-2":
        return _gen_gpt2(prompt, temperature=temperature, greedy=greedy)
    elif model == "Transformer":
        return _gen_transformer(prompt, temperature=temperature, greedy=greedy)
    else:  # LSTM always greedy
        return _gen_lstm(prompt)