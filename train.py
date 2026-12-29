import argparse
from pathlib import Path


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Configure GPT training.")
    modes = parser.add_subparsers(dest="mode", required=True)

    new = modes.add_parser("new", help="Start training from scratch.", allow_abbrev=False)
    new.add_argument("--block-size", type=positive_int, required=True, help="Maximum sequence length.")
    new.add_argument("--n-embd", type=positive_int, required=True, help="Embedding dimension.")
    new.add_argument("--n-heads", type=positive_int, required=True, help="Number of attention heads.")
    new.add_argument("--n-layers", type=positive_int, required=True, help="Number of transformer blocks.")
    new.add_argument("--dropout", type=float, required=True, help="Dropout probability in [0, 1).")

    resume = modes.add_parser("resume", help="Resume from a checkpoint.", allow_abbrev=False)
    resume.add_argument("--checkpoint", type=Path, required=True, help="Path to an existing checkpoint.")

    args = parser.parse_args(argv)
    if args.mode == "new":
        if args.n_embd % args.n_heads:
            new.error("--n-embd must be divisible by --n-heads")
        if not 0 <= args.dropout < 1:
            new.error("--dropout must be in [0, 1)")
        # vocab_size will come from the tokenizer.
        args.model_config = {
            "block_size": args.block_size,
            "n_embd": args.n_embd,
            "n_heads": args.n_heads,
            "n_layers": args.n_layers,
            "dropout": args.dropout,
        }
    elif not args.checkpoint.is_file():
        resume.error(f"checkpoint file not found: {args.checkpoint}")

    return args


if __name__ == "__main__":
    args = parse_args()

