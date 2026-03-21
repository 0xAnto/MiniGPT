# Mini GPT: Build the Smallest LLM From Scratch

## Goal

Build a minimal GPT-style decoder-only Transformer from scratch using only Python and NumPy to understand every component of a large language model. No deep learning frameworks — every operation (forward pass, backpropagation, optimization) is implemented by hand.

## Architecture

**GPT-style decoder-only Transformer** with causal (masked) self-attention for character-level next-character prediction.

### Configurable Hyperparameters

```python
config = {
    "d_model": 16,        # embedding dimension (scale to 32, 64)
    "n_heads": 1,          # attention heads (scale to 2, 4)
    "n_layers": 1,         # transformer blocks (scale to 2, 3)
    "context_length": 32,  # how many characters the model sees
    "learning_rate": 3e-4,
    "epochs": 500,
    "temperature": 0.8,    # for generation
}
```

Start with 1 head / 1 block / dim 16 (~1,000 params), scale up to 2 heads / 2 blocks / dim 64 (~10,000-20,000 params).

## Project Structure

```
llm1/
├── GPT/
│   ├── __init__.py
│   ├── tokenizer.py          # Character-level tokenizer (char <-> int)
│   ├── embedding.py           # Token embeddings + positional embeddings
│   ├── attention.py           # Scaled dot-product attention + causal mask
│   ├── multihead_attention.py # Multi-head wrapper around attention
│   ├── feedforward.py         # 2-layer MLP (Linear -> ReLU -> Linear)
│   ├── layernorm.py           # Layer normalization
│   ├── transformer_block.py   # One Transformer block (attn + FF + residuals + norms)
│   ├── model.py               # Full GPT model (embedding -> N blocks -> output projection)
│   ├── loss.py                # Softmax + cross-entropy loss
│   ├── optimizer.py           # Adam optimizer from scratch
│   └── generate.py            # Text generation with temperature sampling
├── data/
│   ├── tiny.txt               # Single sentence (sanity check)
│   └── small.txt              # Few paragraphs (real training)
├── walkthrough.ipynb           # Interactive notebook importing each module
└── train.py                    # Training script (can also run standalone)
```

## Component Details

### Tokenizer (`tokenizer.py`)

Scans training text, collects unique characters, assigns each an integer. Two dictionaries: `char_to_idx` and `idx_to_char`. `encode()` produces a list of ints, `decode()` converts back. Vocabulary size ~30-65 characters depending on training text.

**Methods:** `encode(text) -> list[int]`, `decode(ids) -> str`
**Attribute:** `vocab_size: int` (property, not a method)

### Embedding (`embedding.py`)

Two learnable weight matrices:
- **Token embedding:** shape `(vocab_size, d_model)` — each character gets a learned vector
- **Positional embedding:** shape `(max_seq_len, d_model)` — each position gets a learned vector

Uses learned positional embeddings (not sinusoidal) — simpler to implement and backprop through (same as GPT-2).

**Forward:** `input_ids` is a 1D array of shape `(seq_len,)`. Output: `token_embed[input_ids] + pos_embed[positions]` -> shape `(seq_len, d_model)`

**Backward:** Embedding layers are lookup tables, not matrix multiplications. The gradient is a scatter-add: for each position, accumulate the upstream gradient into the row corresponding to that position's token/position index. E.g., if token index 5 appears at positions 0 and 3, its gradient is `doutput[0] + doutput[3]`.

### Attention (`attention.py`)

Single-head scaled dot-product attention with causal masking:

```
Q = X @ W_q       # (seq_len, head_dim)
K = X @ W_k       # (seq_len, head_dim)
V = X @ W_v       # (seq_len, head_dim)

scores = (Q @ K.T) / sqrt(head_dim)
scores = scores + causal_mask        # -inf for future positions
weights = softmax(scores, axis=-1)   # each row sums to 1
output = weights @ V                 # weighted sum of values
```

The causal mask is an upper-triangular matrix of `-inf`. After softmax, future positions contribute zero.

### Multi-Head Attention (`multihead_attention.py`)

Splits embedding dimension into `n_heads` parallel attention heads, each operating on `head_dim = d_model // n_heads`. Outputs are concatenated and projected through a final linear layer. Different heads learn different attention patterns.

### Feed-Forward Network (`feedforward.py`)

Two linear layers with ReLU activation:

```
FF(x) = Linear2(ReLU(Linear1(x)))
```

`Linear1`: `d_model -> 4 * d_model` (expansion). `Linear2`: `4 * d_model -> d_model` (projection). Attention gathers information; FFN processes it.

### Layer Norm (`layernorm.py`)

Normalizes each vector to mean=0, variance=1, then applies learnable scale (gamma) and shift (beta):

```
x_norm = (x - mean(x)) / sqrt(var(x) + eps)
output = gamma * x_norm + beta
```

### Transformer Block (`transformer_block.py`)

Pre-norm architecture (norm before attention/FF, not after):

```
x_norm = layer_norm(x)
attn_out = multihead_attention(x_norm, x_norm, x_norm, causal_mask)
x = x + attn_out                    # residual connection

x_norm = layer_norm(x)
ff_out = feedforward(x_norm)
x = x + ff_out                      # residual connection
```

### Model (`model.py`)

Full GPT model assembly:

```
token_embed + pos_embed
    -> N x transformer_block
    -> final_layer_norm
    -> linear projection to vocab_size
    -> logits (seq_len, vocab_size)
```

### Loss (`loss.py`)

Softmax converts logits to probabilities. Cross-entropy measures prediction error:

```
loss = -sum(log(predicted_probability_of_correct_char)) / num_predictions
```

### Optimizer (`optimizer.py`)

Adam optimizer from scratch. Tracks:
- First moment (mean of gradients)
- Second moment (mean of squared gradients)
- Bias correction for both moments
- Per-parameter adaptive learning rates

**Hyperparameters:** beta1=0.9, beta2=0.999, eps=1e-8 (standard defaults). Learning rate from config.

### Generate (`generate.py`)

Autoregressive generation loop:
1. Start with a prompt string
2. Encode, feed through model, get logits for last position
3. Apply temperature scaling
4. Sample next character from probability distribution
5. Append and repeat

Temperature < 1.0 = more conservative, > 1.0 = more creative.

## Backpropagation

Every module has `forward()` and `backward()` methods. Forward caches intermediate values. Backward receives upstream gradient and returns:
1. Gradients for own parameters (weights, biases)
2. Gradient w.r.t. input (to pass further backward)

### Backward Chain (reverse of forward)

```
loss.backward()           -> dlogits
model output projection   -> dx, dW_proj, db_proj
final_layer_norm.backward -> dx, dgamma, dbeta
transformer_block.backward (N times, reverse order)
  # Second residual: x = x_after_attn + ff(layernorm2(x_after_attn))
  ├── gradient splits at second residual addition:
  │   ├── dx_after_attn = dupstream              (straight-through path)
  │   ├── dff_input = dupstream                  (through FF path)
  │       ├── feedforward.backward -> dW1, db1, dW2, db2
  │       └── layernorm2.backward  -> dgamma2, dbeta2, dx_after_attn_2
  │   └── dx_after_attn += dx_after_attn_2       (merge paths)
  # First residual: x_after_attn = x_input + attn(layernorm1(x_input))
  ├── gradient splits at first residual addition:
  │   ├── dx_input = dx_after_attn               (straight-through path)
  │   ├── dattn_input = dx_after_attn            (through attention path)
  │       ├── multihead_attention.backward
  │       │   ├── output projection -> dW_o, db_o
  │       │   ├── per-head attention.backward
  │       │   │   ├── dV, dweights, dsoftmax (per-row Jacobian)
  │       │   │   ├── causal mask (masked positions get 0 grad)
  │       │   │   └── dQ, dK -> dW_q, dW_k, dW_v
  │       │   └── concatenate head gradients
  │       └── layernorm1.backward  -> dgamma1, dbeta1, dx_input_2
  │   └── dx_input += dx_input_2                 (merge paths)
embedding.backward        -> dtoken_embed, dpos_embed
```

### Notable Gradient Derivations
- **Softmax backward (applied per-row):** For each row independently: `dscore_i = weight_i * (dupstream_i - sum(dupstream * weights))` where `weights` is that row's softmax output and `dupstream` is the upstream gradient for that row.
- **Layer norm backward:** chain rule through mean and variance — requires caching `x_norm` from forward pass.
- **Residual connections:** at `x = x + f(x)`, the gradient splits: `dx += dupstream` (straight-through) and `df_input = dupstream` (through the sub-layer). This is why residuals help — gradients flow unimpeded through the addition.

## Training

### Training Loop (`train.py`)

1. Load text, build vocabulary via tokenizer
2. Create training examples with sliding window (stride=1):
   - Slide a window of `context_length + 1` one character at a time
   - Input: first `context_length` characters, Target: shifted by 1
   - Example: "hello" -> input "hell", target "ello"
   - Stride of 1 maximizes training examples from limited data
3. For each epoch:
   - Shuffle training examples
   - Single-sequence processing (no mini-batching initially)
   - Forward pass -> logits -> loss
   - Backward pass -> gradients
   - Optimizer step -> update parameters
   - Log loss, generate sample text every N steps
4. No mini-batching to keep tensor shapes simple (2D not 3D)

### Training Data

**`data/tiny.txt`** (sanity check):
```
The quick brown fox jumps over the lazy dog.
```
45 chars, ~27 unique chars. Any working model memorizes this in <100 steps.

**`data/small.txt`** (real training):
```
Twinkle, twinkle, little star,
How I wonder what you are!
Up above the world so high,
Like a diamond in the sky.

Humpty Dumpty sat on a wall,
Humpty Dumpty had a great fall;
All the king's horses and all the king's men
Couldn't put Humpty together again.

Jack and Jill went up the hill
To fetch a pail of water;
Jack fell down and broke his crown,
And Jill came tumbling after.
```
~430 chars, ~40 unique chars. Repetitive structure and rhyming patterns.

## Notebook (`walkthrough.ipynb`)

8 interactive sections:

1. **Tokenizer** — visualize vocabulary, encode/decode round-trip, character distribution
2. **Embeddings** — initial random embeddings, token + position combination, PCA visualization before/after training
3. **Single-Head Attention** — step through Q/K/V, heatmap of attention scores, causal mask application, final attention weights
4. **Multi-Head Attention** — 2 heads side by side, compare patterns, show specialization
5. **Full Transformer Block** — wire all sub-components, show data shape at every step, visualize residual connections
6. **Sanity Check Training** — train on `tiny.txt`, plot loss curve (should drop to ~0), generate text (should reproduce sentence)
7. **Real Training** — train on `small.txt`, plot loss curve, generate samples every 50 steps (watch progression: garbage -> character frequencies -> word fragments -> words -> phrases), attention pattern evolution
8. **Scaling Experiments** — compare configs (1h/1b/d16 vs 2h/2b/d64), overlaid loss curves, generated text quality comparison, head specialization visualization

## Weight Initialization

All weight matrices use Xavier (Glorot) uniform initialization: `W ~ Uniform(-sqrt(6 / (fan_in + fan_out)), sqrt(6 / (fan_in + fan_out)))`. All biases initialized to zero. Embedding matrices initialized from `Normal(0, 0.02)` (same as GPT-2). Proper initialization is critical — without it, values explode or vanish and training fails.

## Numerical Stability

Two critical safeguards that must be implemented:

1. **Softmax:** Subtract the max value before exponentiation to prevent overflow:
   ```
   x_stable = x - max(x, axis=-1, keepdims=True)
   exp_x = exp(x_stable)
   softmax = exp_x / sum(exp_x, axis=-1, keepdims=True)
   ```

2. **Cross-entropy:** Clip probabilities before taking log to prevent log(0) = -inf:
   ```
   log_probs = log(clip(probs, 1e-8, 1.0))
   ```

## Gradient Clipping

Apply global gradient norm clipping with max_norm=1.0 before each optimizer step. This prevents gradient explosion during early training. Compute the global norm across all parameters and scale all gradients down if it exceeds the threshold.

## Weight Tying

The output projection matrix is **not** tied to the token embedding matrix. Keeping them separate is simpler to implement and backprop through, and the parameter count is small enough that the duplication doesn't matter. The notebook will mention that real GPTs often tie these weights.

## Overfitting

This model is intentionally designed to overfit. With ~1,000-20,000 parameters training on ~430 characters, there is no generalization — the goal is to memorize the training data. The notebook will explicitly explain this: low training loss does not mean the model "understands" language, just that it has memorized character patterns in this specific text.

## Implementation Constraints

- **Python + NumPy only.** No PyTorch, TensorFlow, JAX, or any ML framework.
- **NumPy math primitives allowed:** `np.exp`, `np.log`, `np.matmul`, `np.sqrt`, etc.
- **Everything else from scratch:** softmax, layer norm, cross-entropy, attention, Adam optimizer, backpropagation.
- **No mini-batching initially.** Single sequence at a time to keep shapes simple.
- **CPU only.** Dataset and model are small enough that this trains in seconds to minutes.
