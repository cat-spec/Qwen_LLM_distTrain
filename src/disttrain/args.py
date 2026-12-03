"""Command line configuration for the single device training entry point."""
import argparse


def positive_int(value):
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def nonnegative_int(value):
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return parsed


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Single device SFT training and diagnostics")
    parser.add_argument("--mode", choices=("train", "benchmark", "profile"), default="profile")
    parser.add_argument("--model-path", default="./src/disttrain/model")
    parser.add_argument("--data-path", default="./src/disttrain/data/Belle_open_source_0.5M.json")
    parser.add_argument("--output-dir", default="./output/signal/v1")
    parser.add_argument("--run-name", help="Unique run directory name; required for --resume")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--samples", type=positive_int, default=1000)
    parser.add_argument("--max-length", type=positive_int, default=512)
    parser.add_argument("--min-prompt-length", type=nonnegative_int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=positive_int, default=2)
    parser.add_argument("--epochs", type=positive_int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="bf16")
    parser.add_argument('--every-csv',type=int,default=10)
    parser.add_argument('--every-epoch', type=int, default=5)
    parser.add_argument("--num-workers", type=nonnegative_int, default=2)
    parser.add_argument("--warmup-steps", type=nonnegative_int, default=5)
    parser.add_argument("--benchmark-steps", type=positive_int, default=50)
    parser.add_argument("--profile-wait", type=nonnegative_int, default=1)
    parser.add_argument("--profile-warmup", type=nonnegative_int, default=2)
    parser.add_argument("--profile-active", type=positive_int, default=5)
    args = parser.parse_args(argv)
    if args.max_length < 2 or args.min_prompt_length >= args.max_length:
        parser.error("min-prompt-length must be smaller than max-length")
    if args.lr <= 0:
        parser.error("lr must be positive")
    if args.resume and (args.mode != "train" or not args.run_name):
        parser.error("--resume requires --mode train and --run-name")
    return args
