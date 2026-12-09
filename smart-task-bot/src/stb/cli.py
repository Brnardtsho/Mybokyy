"""Command-line interface: train / ask / chat."""
from __future__ import annotations

import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="smart-task-bot", description="Smart Task Bot v0.2")
    sub = p.add_subparsers(dest="command")

    t = sub.add_parser("train", help="train the causal LM from scratch and save a checkpoint")
    t.add_argument("--epochs", type=int, default=3)
    t.add_argument("--d-model", type=int, default=128)
    t.add_argument("--n-layer", type=int, default=4)
    t.add_argument("--n-head", type=int, default=8)
    t.add_argument("--vocab-size", type=int, default=4096)
    t.add_argument("--block-size", type=int, default=128)
    t.add_argument("--batch-size", type=int, default=8)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--seed", type=int, default=1337)
    t.add_argument("--out", default="outputs/smoke.pt", help="checkpoint output path")
    t.add_argument("--corpus-file", default=None,
                   help="extra UTF-8 text file appended to the built-in corpus")

    a = sub.add_parser("ask", help="ask one question and print the answer")
    a.add_argument("message", nargs="+", help="question text")
    a.add_argument("--checkpoint", default=None)
    a.add_argument("--mode", choices=["auto", "fast", "deep"], default="auto")

    c = sub.add_parser("chat", help="interactive chat loop")
    c.add_argument("--checkpoint", default=None)
    c.add_argument("--mode", choices=["auto", "fast", "deep"], default="auto")
    return p


def cmd_train(args: argparse.Namespace) -> int:
    from .train import train_and_save

    extra = None
    if args.corpus_file:
        extra = [Path(args.corpus_file).read_text(encoding="utf-8")]
    stats = train_and_save(
        out_path=args.out,
        epochs=args.epochs,
        d_model=args.d_model,
        n_layer=args.n_layer,
        n_head=args.n_head,
        vocab_size=args.vocab_size,
        block_size=args.block_size,
        batch_size=args.batch_size,
        lr=args.lr,
        extra_texts=extra,
        seed=args.seed,
    )
    print(f"saved checkpoint: {stats['checkpoint']}")
    print(f"params={stats['params']:,} tokens={stats['tokens']} "
          f"final_loss={stats['final_loss']:.4f} eval_loss={stats['eval_loss']:.4f}")
    return 0


def _make_bot(checkpoint: str | None):
    from .bot import SmartTaskBot

    return SmartTaskBot(checkpoint=checkpoint) if checkpoint else SmartTaskBot()


def cmd_ask(args: argparse.Namespace) -> int:
    bot = _make_bot(args.checkpoint)
    print(bot.respond(" ".join(args.message), mode=args.mode))
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    bot = _make_bot(args.checkpoint)
    print("Smart Task Bot — اكتب سؤالك (exit / quit / خروج للخروج)")
    while True:
        try:
            line = input("أنت: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line.lower() in {"exit", "quit"} or line == "خروج":
            break
        print(f"البوت: {bot.respond(line, mode=args.mode)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "train":
        return cmd_train(args)
    if args.command == "ask":
        return cmd_ask(args)
    if args.command == "chat":
        return cmd_chat(args)
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
