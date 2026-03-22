# miniGPT — Build the Smallest LLM From Scratch

A complete GPT-style Transformer language model built entirely from scratch using **Python and NumPy only**. No PyTorch, no TensorFlow — every operation (forward pass, backpropagation, Adam optimizer) is implemented by hand.

Built for learning. Every component of a modern LLM is here, exposed and readable.

## What This Is

A **decoder-only Transformer** for next-token prediction. It now supports both character-level tokens and subword tokens (BPE), so you can compare tokenization quality and generated output with the same model code.

The architecture is the same one used by GPT-2, GPT-4, and Claude. The difference is scale: ~5,000 parameters instead of billions.

## Quick Start

```bash
# Install the only dependency
pip install numpy

# Sanity check — memorize a single sentence with char tokenizer
python3 train.py data/tiny.txt

# Real training — char tokenizer
python3 train.py data/small.txt

# Real training — BPE tokenizer
python3 train.py data/small.txt --tokenizer bpe --bpe-vocab-size 200

# Compare char vs BPE on a 10,000-line dataset
python3 compare_tokenizers.py --data-path data/small_10000.txt
```

For the interactive walkthrough with visualizations:

```bash
pip install matplotlib jupyter
jupyter notebook walkthrough.ipynb
```

## Project Structure

```
miniGPT/
├── GPT/                        # All model components
│   ├── tokenizer.py            # Character and BPE tokenizers
│   ├── embedding.py            # Token + positional embeddings
│   ├── attention.py            # Scaled dot-product attention + causal mask
│   ├── multihead_attention.py  # Multi-head wrapper
│   ├── feedforward.py          # 2-layer MLP (Linear → ReLU → Linear)
│   ├── layernorm.py            # Layer normalization
│   ├── transformer_block.py    # Pre-norm Transformer block with residuals
│   ├── model.py                # Full GPT model assembly
│   ├── loss.py                 # Softmax + cross-entropy loss
│   ├── optimizer.py            # Adam optimizer with gradient clipping
│   └── generate.py             # Autoregressive text generation
├── data/
│   ├── tiny.txt                # Single sentence (sanity check)
│   ├── small.txt               # Nursery rhymes (real training)
│   └── small_10000.txt         # 10,000-line repeated corpus for scaling checks
├── train.py                    # Training script
├── compare_tokenizers.py       # Side-by-side char vs BPE experiment runner
├── walkthrough.ipynb           # Interactive notebook with visualizations
└── docs/superpowers/
    ├── specs/                  # Design specification
    └── plans/                  # Implementation plan
```

## Architecture

```
Input: "Twinkle, twinkle"
         │
         ▼
┌─────────────────┐
│    Tokenizer     │  Characters → integers: [T,w,i,n,k,l,e] → [20,33,15,22,17,18,11]
└────────┬────────┘
         ▼
┌─────────────────┐
│    Embedding     │  Token embed + positional embed → (seq_len, d_model)
└────────┬────────┘
         ▼
┌─────────────────────────────────────┐
│        Transformer Block (×N)       │
│                                     │
│  ┌──────────┐    ┌──────────────┐   │
│  │ LayerNorm │───▶│  Multi-Head  │   │
│  └──────────┘    │  Attention   │   │
│       │          └──────┬───────┘   │
│       └──── + ◀─────────┘  residual │
│             │                       │
│  ┌──────────┐    ┌──────────────┐   │
│  │ LayerNorm │───▶│ Feed-Forward │   │
│  └──────────┘    │    (MLP)     │   │
│       │          └──────┬───────┘   │
│       └──── + ◀─────────┘  residual │
└────────┬────────────────────────────┘
         ▼
┌─────────────────┐
│   Final LN +    │  → logits (seq_len, vocab_size)
│   Projection    │  → softmax → probability of next character
└─────────────────┘
```

## Components In Detail

### Tokenizer (`GPT/tokenizer.py`)
Includes:
- `CharTokenizer`: maps each unique character to an integer.
- `BPETokenizer`: learns merge rules over frequent adjacent symbols and produces subword tokens.
- `build_tokenizer(...)`: factory used by `train.py` for `--tokenizer char|bpe`.

### Embedding (`GPT/embedding.py`)
Two learned matrices: **token embedding** (what character?) and **positional embedding** (where in the sequence?). Added together to give each token a dense vector representation. Backward pass uses scatter-add since embeddings are lookup tables, not matrix multiplications.

### Attention (`GPT/attention.py`)
The mathematical core. For each position, computes:
- **Query**: "What am I looking for?"
- **Key**: "What do I contain?"
- **Value**: "What information do I carry?"

Attention score = `dot(Q, K) / sqrt(d)`. A **causal mask** prevents each position from seeing future tokens — this is what makes the model autoregressive. Softmax converts scores to weights (each row sums to 1).

### Multi-Head Attention (`GPT/multihead_attention.py`)
Runs multiple attention heads in parallel, each operating on a slice of the embedding dimension. Different heads learn different patterns (one might attend to the previous character, another to vowels). Outputs are concatenated and projected.

### Feed-Forward Network (`GPT/feedforward.py`)
A 2-layer MLP: expand from `d_model` to `4×d_model` with ReLU, then project back. Attention gathers information from other positions; the FFN processes it.

### Layer Norm (`GPT/layernorm.py`)
Normalizes each vector to mean=0, variance=1, then applies learned scale and shift. Prevents values from exploding or vanishing during training.

### Transformer Block (`GPT/transformer_block.py`)
Wires together: LayerNorm → Attention → Residual → LayerNorm → FFN → Residual. Uses **pre-norm** architecture (normalize before each sub-layer). Residual connections let gradients flow directly backward.

### Loss (`GPT/loss.py`)
Numerically stable softmax (subtract max before exp) + cross-entropy (clip before log). The combined softmax+CE gradient has an elegant form: `dlogits = probs - one_hot(target)`.

### Optimizer (`GPT/optimizer.py`)
Adam with bias-corrected first and second moments, plus global gradient norm clipping (max_norm=1.0) to prevent gradient explosion.

### Generate (`GPT/generate.py`)
Autoregressive loop: feed context through model, sample next character from probability distribution (with temperature control), append, repeat. Temperature < 1 = conservative, > 1 = creative.

## Backpropagation

Every module has `forward()` and `backward()` methods. Forward caches intermediate values. Backward receives the upstream gradient and computes:
1. Gradients for its own parameters (stored internally)
2. Gradient w.r.t. its input (returned to the caller)

The full backward chain mirrors the forward chain in reverse. Notable gradients:
- **Softmax**: Per-row Jacobian — `dscore_i = weight_i × (dupstream_i - Σ(dupstream × weights))`
- **Residual**: Gradient splits — one path straight through (dx += dupstream), one through the sub-layer
- **Embedding**: Scatter-add — accumulate gradients at looked-up indices

## Configurable Hyperparameters

All hyperparameters are passed as arguments to `train.py`. You can also modify them directly in the `train()` function or in the notebook.

### Via `train.py`

Edit the `train()` call at the bottom of `train.py`:

```python
train(
    data_path="data/small.txt",
    d_model=64,          # try 16, 32, 64
    n_heads=2,           # try 1, 2, 4 (must divide d_model evenly)
    n_layers=2,          # try 1, 2, 3
    context_length=32,   # how many characters the model sees at once
    learning_rate=3e-4,
    epochs=500,
    temperature=0.8,     # generation: < 1.0 = conservative, > 1.0 = creative
)
```

### Via Python directly

```python
from GPT.tokenizer import build_tokenizer
from GPT.model import MiniGPT
from GPT.generate import generate

text = open("data/small.txt").read()
tokenizer = build_tokenizer(text, tokenizer_type="bpe", bpe_vocab_size=200)

# Create a model with your own config
model = MiniGPT(
    vocab_size=tokenizer.vocab_size,
    d_model=64,
    n_heads=2,
    n_layers=2,
    context_length=32,
)
```

### What to experiment with

| Parameter | Default | Try | What changes |
|---|---|---|---|
| `d_model` | 16 | 32, 64 | Richer character representations, more capacity |
| `n_heads` | 1 | 2, 4 | Multiple attention patterns in parallel |
| `n_layers` | 1 | 2, 3 | Deeper model, captures longer-range dependencies |
| `context_length` | 32 | 16, 64 | How far back the model can look |
| `learning_rate` | 3e-4 | 1e-3, 1e-4 | Faster/slower learning (too high = unstable) |
| `temperature` | 0.8 | 0.2, 1.5 | Conservative vs. creative generation |

Start with 1 head / 1 block / dim 16 (~5K params). Scale up to 2 heads / 2 blocks / dim 64 (~50K params) to see how each addition improves learning.

## Interactive Notebook

`walkthrough.ipynb` has 8 sections:

1. **Tokenizer** — vocabulary visualization, character frequency distribution
2. **Embeddings** — token/position embedding matrices, combined output
3. **Single-Head Attention** — step-by-step Q/K/V computation, attention heatmaps, causal mask
4. **Multi-Head Attention** — side-by-side head comparison
5. **Transformer Block** — data shape at every step, residual connection visualization
6. **Sanity Check** — memorize one sentence, verify loss → 0
7. **Real Training** — learn nursery rhymes, watch progression from gibberish to text
8. **Scaling Experiments** — compare tiny vs. small model, head specialization heatmaps

## Training Results

**Sanity check** (tiny.txt — 1 sentence):
```
Epoch   1 | Loss: 3.60
Epoch  50 | Loss: 0.27
Epoch 100 | Loss: 0.05  → "The quick brown fox jumps over the lazy dog."
```

**Real training** (small.txt — nursery rhymes):
```
Epoch   1 | Loss: 3.22
Epoch 100 | Loss: 0.22  → "Twinky...Humpty Dumpty spcl..."
Epoch 300 | Loss: 0.14  → "Twinkle, little star, How I wonder what you are!..."
Epoch 500 | Loss: 0.13  → Near-perfect reproduction
```

## From Here to GPT-4

The gap between this and production LLMs is **scale, not architecture**. The core mechanism is identical. Real LLMs add:

| This Project | Production LLMs |
|---|---|
| ~5,000 parameters | Billions of parameters |
| Character-level tokens | Subword tokens (BPE) |
| 430 characters of training data | Trillions of tokens |
| Learned positional embeddings | Rotary (RoPE) embeddings |
| No batching | Distributed training across GPUs |
| Pure NumPy on CPU | CUDA/custom kernels |
| Raw next-token prediction | RLHF/Constitutional AI alignment |

But every building block — attention, layer norm, residual connections, transformer blocks, autoregressive generation — is the same.

## Requirements

- Python 3.8+
- NumPy
- matplotlib + jupyter (for the notebook only)
