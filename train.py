import numpy as np
from GPT.tokenizer import build_tokenizer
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
    sample_new_tokens=100,
    tokenizer_type="char",
    bpe_vocab_size=256,
    bpe_min_pair_freq=2,
    max_examples=None,
    sample_prompt=None,
):
    # Load and tokenize
    text = load_data(data_path)
    tokenizer = build_tokenizer(
        text=text,
        tokenizer_type=tokenizer_type,
        bpe_vocab_size=bpe_vocab_size,
        bpe_min_pair_freq=bpe_min_pair_freq,
    )
    encoded = tokenizer.encode(text)
    tokenized_length = len(encoded)
    compression = len(text) / max(1, tokenized_length)

    print(f"Tokenizer: {tokenizer_type}")
    print(f"Vocabulary size: {tokenizer.vocab_size}")
    print(f"Text length: {len(text)} characters")
    print(f"Encoded length: {tokenized_length} tokens (compression: {compression:.2f}x)")
    if tokenizer_type == "char":
        print(f"Unique chars: {''.join(sorted(set(text)))}")
    else:
        print(f"BPE merges learned: {len(getattr(tokenizer, 'merges', []))}")

    # Create training examples
    examples = create_examples(encoded, context_length)
    if len(examples) == 0:
        raise ValueError(
            "No training examples created. Reduce context_length or use a less aggressive "
            "BPE setup (smaller --bpe-vocab-size / larger --bpe-min-pair-freq)."
        )
    if max_examples is not None and max_examples < len(examples):
        selected = np.random.permutation(len(examples))[:max_examples]
        examples = [examples[i] for i in selected]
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
            prompt = sample_prompt if sample_prompt is not None else text[: min(5, len(text))]
            sample = generate(
                model,
                tokenizer,
                prompt,
                max_new_tokens=sample_new_tokens,
                temperature=temperature,
            )
            print(f"  Sample: {sample[:80]}...")
            print()

    return model, tokenizer


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train miniGPT from scratch.")
    parser.add_argument("data_path", nargs="?", default="data/small.txt")
    parser.add_argument("--tokenizer", choices=["char", "bpe"], default="char")
    parser.add_argument("--bpe-vocab-size", type=int, default=256)
    parser.add_argument("--bpe-min-pair-freq", type=int, default=2)
    parser.add_argument("--d-model", type=int, default=None)
    parser.add_argument("--n-heads", type=int, default=None)
    parser.add_argument("--n-layers", type=int, default=None)
    parser.add_argument("--context-length", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--print-every", type=int, default=None)
    parser.add_argument("--sample-every", type=int, default=None)
    parser.add_argument("--sample-new-tokens", type=int, default=100)
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--sample-prompt", type=str, default=None)
    args = parser.parse_args()

    if args.data_path == "data/tiny.txt":
        defaults = {
            "d_model": 16,
            "n_heads": 1,
            "n_layers": 1,
            "context_length": 16,
            "epochs": 200,
            "print_every": 20,
            "sample_every": 50,
        }
    else:
        defaults = {
            "d_model": 16,
            "n_heads": 1,
            "n_layers": 1,
            "context_length": 32,
            "epochs": 500,
            "print_every": 50,
            "sample_every": 100,
        }

    train(
        data_path=args.data_path,
        d_model=args.d_model if args.d_model is not None else defaults["d_model"],
        n_heads=args.n_heads if args.n_heads is not None else defaults["n_heads"],
        n_layers=args.n_layers if args.n_layers is not None else defaults["n_layers"],
        context_length=(
            args.context_length
            if args.context_length is not None
            else defaults["context_length"]
        ),
        learning_rate=args.learning_rate,
        epochs=args.epochs if args.epochs is not None else defaults["epochs"],
        temperature=args.temperature,
        print_every=args.print_every if args.print_every is not None else defaults["print_every"],
        sample_every=args.sample_every if args.sample_every is not None else defaults["sample_every"],
        sample_new_tokens=args.sample_new_tokens,
        tokenizer_type=args.tokenizer,
        bpe_vocab_size=args.bpe_vocab_size,
        bpe_min_pair_freq=args.bpe_min_pair_freq,
        max_examples=args.max_examples,
        sample_prompt=args.sample_prompt,
    )
