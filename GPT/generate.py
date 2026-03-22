import numpy as np


def generate(model, tokenizer, prompt, max_new_tokens=100, temperature=0.8, max_new_chars=None):
    """Autoregressive text generation with temperature sampling.

    Args:
        model: MiniGPT instance
        tokenizer: tokenizer with encode/decode methods
        prompt: string to start generation from
        max_new_tokens: how many tokens to generate
        temperature: < 1.0 more conservative, > 1.0 more creative

    Returns:
        Generated string (prompt + sampled continuations)
    """
    # Backward compatibility for older callsites.
    if max_new_chars is not None:
        max_new_tokens = max_new_chars

    ids = list(tokenizer.encode(prompt))

    for _ in range(max_new_tokens):
        # Crop to context length
        context = np.array(ids[-model.context_length:], dtype=np.int64)

        # Forward pass
        logits = model.forward(context)

        # Take logits for last position
        last_logits = logits[-1]  # (vocab_size,)

        # Temperature scaling
        scaled = last_logits / temperature

        # Numerically stable softmax
        shifted = scaled - np.max(scaled)
        exp_vals = np.exp(shifted)
        probs = exp_vals / exp_vals.sum()

        # Sample from distribution
        next_id = np.random.choice(len(probs), p=probs)
        ids.append(int(next_id))

    return tokenizer.decode(ids)
