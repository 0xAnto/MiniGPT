import numpy as np
from GPT.tokenizer import CharTokenizer
from GPT.model import MiniGPT
from GPT.loss import CrossEntropyLoss
from GPT.optimizer import Adam
from GPT.generate import generate


def load_data(path):
    with open(path, "r") as f:
        return f.read()


def create_examples(encoded_text, context_length):
    """Create sliding window training examples with stride=1."""
    examples = []
    for i in range(len(encoded_text) - context_length):
        x = encoded_text[i : i + context_length]
        y = encoded_text[i + 1 : i + context_length + 1]
        examples.append((x, y))
    return examples


def train(
    data_path="data/small.txt",
    d_model=16,
    n_heads=1,
    n_layers=1,
    context_length=32,
    learning_rate=3e-4,
    epochs=500,
    temperature=0.8,
    print_every=50,
    sample_every=100,
):
    # Load and tokenize
    text = load_data(data_path)
    tokenizer = CharTokenizer(text)
    encoded = tokenizer.encode(text)
    print(f"Vocabulary size: {tokenizer.vocab_size}")
    print(f"Text length: {len(text)} characters")
    print(f"Unique chars: {''.join(sorted(set(text)))}")

    # Create training examples
    examples = create_examples(encoded, context_length)
    print(f"Training examples: {len(examples)}")

    # Build model
    np.random.seed(42)
    model = MiniGPT(
        vocab_size=tokenizer.vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        context_length=context_length,
    )
    loss_fn = CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=learning_rate)

    param_count = sum(p.size for p, _ in model.parameters())
    print(f"Parameters: {param_count:,}")
    print(f"Config: d_model={d_model}, n_heads={n_heads}, n_layers={n_layers}")
    print("-" * 50)

    # Training loop
    for epoch in range(1, epochs + 1):
        # Shuffle examples each epoch
        indices = np.random.permutation(len(examples))
        total_loss = 0.0

        for idx in indices:
            x, y = examples[idx]

            # Forward
            logits = model.forward(x)
            loss = loss_fn.forward(logits, y)
            total_loss += loss

            # Backward
            dlogits = loss_fn.backward()
            model.backward(dlogits)

            # Update
            optimizer.step(model.gradients())

        avg_loss = total_loss / len(examples)

        if epoch % print_every == 0 or epoch == 1:
            print(f"Epoch {epoch:4d} | Loss: {avg_loss:.4f}")

        if epoch % sample_every == 0:
            sample = generate(model, tokenizer, text[:5], max_new_chars=100, temperature=temperature)
            print(f"  Sample: {sample[:80]}...")
            print()

    return model, tokenizer


if __name__ == "__main__":
    import sys

    data_path = sys.argv[1] if len(sys.argv) > 1 else "data/small.txt"

    if data_path == "data/tiny.txt":
        # Sanity check: small model, more epochs, should memorize
        train(data_path=data_path, d_model=16, n_heads=1, n_layers=1,
              context_length=16, epochs=200, print_every=20, sample_every=50)
    else:
        train(data_path=data_path)
