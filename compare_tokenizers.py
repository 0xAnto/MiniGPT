import argparse
from train import train


def run_experiment(name, **kwargs):
    print("=" * 72)
    print(f"Run: {name}")
    model, tokenizer = train(**kwargs)
    return model, tokenizer


def main():
    parser = argparse.ArgumentParser(description="Compare char vs BPE tokenizer runs.")
    parser.add_argument("--data-path", default="data/small_10000.txt")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-examples", type=int, default=2500)
    parser.add_argument("--sample-prompt", default="Twinkle, ")
    parser.add_argument("--sample-new-tokens", type=int, default=80)
    parser.add_argument("--bpe-vocab-size", type=int, default=220)
    parser.add_argument("--bpe-min-pair-freq", type=int, default=2)
    args = parser.parse_args()

    base_kwargs = {
        "data_path": args.data_path,
        "d_model": 16,
        "n_heads": 1,
        "n_layers": 1,
        "context_length": 32,
        "learning_rate": 3e-4,
        "epochs": args.epochs,
        "temperature": 0.8,
        "print_every": 1,
        "sample_every": args.epochs,
        "sample_new_tokens": args.sample_new_tokens,
        "max_examples": args.max_examples,
        "sample_prompt": args.sample_prompt,
    }

    run_experiment("char", tokenizer_type="char", **base_kwargs)
    run_experiment(
        "bpe",
        tokenizer_type="bpe",
        bpe_vocab_size=args.bpe_vocab_size,
        bpe_min_pair_freq=args.bpe_min_pair_freq,
        **base_kwargs,
    )


if __name__ == "__main__":
    main()
