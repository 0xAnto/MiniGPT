# Mini GPT Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a minimal GPT from scratch with NumPy to learn every LLM component.

**Architecture:** Decoder-only Transformer with causal self-attention, character-level tokenization, manual backprop through all layers.

**Tech Stack:** Python, NumPy, Jupyter/matplotlib for notebook.

---

### Task 1: Project Setup + Data + Tokenizer

**Files:**
- Create: `GPT/__init__.py`
- Create: `GPT/tokenizer.py`
- Create: `data/tiny.txt`
- Create: `data/small.txt`
- Create: `tests/test_tokenizer.py`

- [ ] Create data files, __init__.py, and tokenizer with encode/decode/vocab_size
- [ ] Write and run tokenizer tests (round-trip encode/decode, vocab_size correctness)
- [ ] Commit

### Task 2: Layer Norm

**Files:**
- Create: `GPT/layernorm.py`
- Create: `tests/test_layernorm.py`

- [ ] Implement LayerNorm with forward() and backward(), learnable gamma/beta
- [ ] Test: forward output has mean~0 std~1, backward gradients via numerical gradient check
- [ ] Commit

### Task 3: Attention

**Files:**
- Create: `GPT/attention.py`
- Create: `tests/test_attention.py`

- [ ] Implement single-head scaled dot-product attention with causal mask, forward() and backward()
- [ ] Implement numerically stable softmax (subtract max trick)
- [ ] Test: causal mask blocks future positions, output shapes correct, numerical gradient check for backward
- [ ] Commit

### Task 4: Multi-Head Attention

**Files:**
- Create: `GPT/multihead_attention.py`
- Create: `tests/test_multihead_attention.py`

- [ ] Implement MultiHeadAttention: split into heads, run attention per head, concat, output projection
- [ ] Test: output shape, gradient check, multiple heads produce different outputs
- [ ] Commit

### Task 5: Feed-Forward Network

**Files:**
- Create: `GPT/feedforward.py`
- Create: `tests/test_feedforward.py`

- [ ] Implement FFN: Linear1 (d_model -> 4*d_model) -> ReLU -> Linear2 (4*d_model -> d_model), forward/backward
- [ ] Test: output shape, ReLU zeros negative values, gradient check
- [ ] Commit

### Task 6: Embedding

**Files:**
- Create: `GPT/embedding.py`
- Create: `tests/test_embedding.py`

- [ ] Implement token + positional embeddings with forward/backward (scatter-add for gradients)
- [ ] Test: output shape (seq_len, d_model), different positions give different outputs, gradient check
- [ ] Commit

### Task 7: Transformer Block

**Files:**
- Create: `GPT/transformer_block.py`
- Create: `tests/test_transformer_block.py`

- [ ] Wire: LayerNorm -> MultiHeadAttention -> residual -> LayerNorm -> FFN -> residual
- [ ] Implement forward/backward with proper gradient splitting at residuals
- [ ] Test: output shape preserved, gradient check through full block
- [ ] Commit

### Task 8: Loss Function

**Files:**
- Create: `GPT/loss.py`
- Create: `tests/test_loss.py`

- [ ] Implement softmax + cross-entropy with numerical stability (clip before log)
- [ ] Test: probabilities sum to 1, loss=0 for perfect predictions, gradient check
- [ ] Commit

### Task 9: Adam Optimizer

**Files:**
- Create: `GPT/optimizer.py`
- Create: `tests/test_optimizer.py`

- [ ] Implement Adam with moment tracking, bias correction, gradient clipping (max_norm=1.0)
- [ ] Test: parameters update in correct direction, gradient clipping activates when norms are large
- [ ] Commit

### Task 10: Full Model

**Files:**
- Create: `GPT/model.py`
- Create: `tests/test_model.py`

- [ ] Assemble: Embedding -> N x TransformerBlock -> final LayerNorm -> output projection
- [ ] Implement forward/backward, parameters() method for optimizer, Xavier/Normal init
- [ ] Test: output shape (seq_len, vocab_size), full forward-backward runs without error
- [ ] Commit

### Task 11: Text Generation

**Files:**
- Create: `GPT/generate.py`
- Create: `tests/test_generate.py`

- [ ] Implement autoregressive generation with temperature sampling
- [ ] Test: generates correct number of characters, temperature=0.01 is near-deterministic
- [ ] Commit

### Task 12: Training Script

**Files:**
- Create: `train.py`

- [ ] Implement: load data, build tokenizer, create sliding window examples, training loop with loss logging and periodic text generation
- [ ] Test manually: run on tiny.txt, verify loss decreases
- [ ] Commit

### Task 13: Interactive Notebook

**Files:**
- Create: `walkthrough.ipynb`

- [ ] Sections 1-5: Component walkthroughs with visualizations (tokenizer, embeddings, attention heatmaps, multi-head comparison, transformer block data flow)
- [ ] Section 6: Sanity check training on tiny.txt
- [ ] Section 7: Real training on small.txt with inline generation samples
- [ ] Section 8: Scaling experiments (1h/1b/d16 vs 2h/2b/d64)
- [ ] Commit
