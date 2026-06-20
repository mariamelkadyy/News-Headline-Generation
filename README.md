# News Headline Generation with GPT-2

A comparative study of three language model architectures for generating realistic NYT-style news headlines from a short topic prompt.

## Overview

This project (NLP Course — Project 9) trains and compares three models on the **NYT 2021 Headlines dataset** (Kaggle):

| Model | Architecture | Decoding | Val Perplexity |
|---|---|---|---|
| Custom Transformer | Decoder-only, built from scratch | Greedy + Temperature (T=0.8) | ~904 |
| LSTM Baseline | 2-layer LSTM | Greedy | ~760 |
| GPT-2 Fine-tuned | 124M-parameter pre-trained model | Greedy + Top-k (k=50, T=0.8) | ~2.20 |

### Sample Outputs (prompt: `"the economy"`)

| Strategy | Output |
|---|---|
| Transformer (greedy) | `the economy of the new york` |
| LSTM (greedy) | `the economy of the pandemic` |
| GPT-2 (greedy) | `is booming but theres a problem` |
| GPT-2 (top-k, T=0.8) | `is slowing again as a broad range of businesses grows more optimistic` |

---

## Architecture

```
Dataset (NYT 2021 Headlines)
       │
       ▼
Preprocessing & Tokenization
       │
       ├──────────────────────┬───────────────────────────┐
       ▼                      ▼                           ▼
 Custom Transformer      LSTM Baseline             Fine-tune GPT-2
  (decoder-only)         (comparison)              (HuggingFace)
       │                      │                           │
Greedy + Temperature    Greedy decoding          Greedy + Top-k sampling
       └──────────────────────┴───────────────────────────┘
                              │
                   Evaluate Perplexity
                   Generate 10 Headlines per strategy
                   Qualitative Human Evaluation Table
```

**Custom Transformer (GPT-style)**
`Input tokens → Embedding → Positional Encoding → [Causal Self-Attention → LayerNorm → FFN → LayerNorm] × 2 layers → Linear → vocab logits`

**LSTM Baseline**
`Input tokens → Embedding → LSTM (2 layers) → Linear → vocab logits`

---

## Files

```
├── newsHeadline_FIXED.ipynb   # Main notebook — full pipeline end-to-end
├── traingpt2.py               # Standalone GPT-2 fine-tuning script (run once)
├── trainlstm.py               # Standalone LSTM training script (run once)
├── app.py                     # Streamlit demo app
├── model.py                   # Model loading logic for Streamlit
├── requirements.txt
└── README.md
```

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Get the dataset

Download `nyt_articles_2021.csv` from [Kaggle — NYT Comments / Articles Dataset](https://www.kaggle.com/datasets/aashita/nyt-comments) and place it in the project root.

### 3. Train the models

The notebook checks for saved `.pth` files and loads them if they exist. To train from scratch:

**LSTM** (can run locally or on Colab):
```bash
python trainlstm.py
```

**GPT-2** (recommended: GPU — Google Colab T4):
```bash
python traingpt2.py
```

Both scripts save their outputs to the project root. Then run the notebook top-to-bottom.

### 4. Run the Streamlit demo

```bash
streamlit run app.py
```

---

## Key Findings

- **GPT-2's massive perplexity advantage (~2.20 vs ~900)** comes from pre-training on a huge corpus — fine-tuning adjusts writing *style*, not language from scratch.
- **Greedy decoding causes repetition** in the custom Transformer (e.g. `"of the new york"` across prompts), linked to dataset frequency bias and the model's limited capacity.
- **Temperature and top-k sampling** produce more varied and realistic headlines, especially for GPT-2.
- **LSTM greedy outputs** occasionally collapse to nonsensical token repetition (e.g. `"cautions cautions cautions..."`), a classic mode-collapse failure.

---

## Metrics

Perplexity is computed on a held-out 10% validation split:

```
PPL = exp(cross-entropy loss)
```

Lower is better — a model with low perplexity assigns high probability to real headlines.

---

## Requirements

- Python 3.8+
- PyTorch 2.0+
- HuggingFace Transformers & Datasets
- GPU recommended for GPT-2 fine-tuning (Colab T4 works fine)
