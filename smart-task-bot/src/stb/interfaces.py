"""Optional interfaces: FastAPI HTTP API + Telegram bot.

These are deliberately kept out of the core dependencies. Importing this
module never requires fastapi/uvicorn/python-telegram-bot; they are loaded
lazily by the entry point you actually use.

Usage:
    SMART_TASK_BOT_CHECKPOINT=outputs/smoke.pt \\
        uvicorn stb.interfaces:app --port 8000
    # POST /chat  {"message": "...", "mode": "auto"}
    # GET  /health

    TELEGRAM_TOKEN=... python -m stb.interfaces telegram \\
        --checkpoint outputs/smoke.pt

Tokens are read from environment variables only — never hard-code them.
"""
from __future__ import annotations

import argparse
import os

from .bot import SmartTaskBot

_BOT: SmartTaskBot | None = None


def get_bot(checkpoint: str | None = None) -> SmartTaskBot:
    """Return the shared bot, optionally loading a checkpoint once."""
    global _BOT
    if checkpoint:
        return SmartTaskBot(checkpoint=checkpoint)
    if _BOT is None:
        env_ckpt = os.environ.get("SMART_TASK_BOT_CHECKPOINT") or None
        _BOT = SmartTaskBot(checkpoint=env_ckpt)
    return _BOT


# --------------------------------------------------------------------- FastAPI
def create_app(bot: SmartTaskBot | None = None, checkpoint: str | None = None):
    """Build the FastAPI app (imported lazily so core stays dependency-light)."""
    from fastapi import FastAPI

    app = FastAPI(title="Smart Task Bot", version="0.2.0")

    def active_bot() -> SmartTaskBot:
        return bot if bot is not None else get_bot(checkpoint)

    @app.get("/health")
    def health() -> dict:
        try:
            b = active_bot()
            return {
                "status": "ok",
                "model_loaded": b.has_model,
                "checkpoint": checkpoint
                or os.environ.get("SMART_TASK_BOT_CHECKPOINT"),
                "scheduled_tasks": len(b.tasks),
            }
        except Exception as exc:  # report, don't crash the probe
            return {"status": "degraded", "error": f"{type(exc).__name__}: {exc}"}

    @app.post("/chat")
    def chat(payload: dict) -> dict:
        message = str(payload.get("message", ""))
        mode = str(payload.get("mode", "auto"))
        if mode not in {"auto", "fast", "deep"}:
            mode = "auto"
        return {"answer": active_bot().respond(message, mode=mode)}

    return app


try:
    app = create_app()
except Exception:  # fastapi not installed -> module still importable
    app = None


def run_api(host: str = "127.0.0.1", port: int = 8000,
            checkpoint: str | None = None) -> None:
    import uvicorn

    uvicorn.run(create_app(checkpoint=checkpoint), host=host, port=port)


# --------------------------------------------------------------------- Telegram
def run_telegram(checkpoint: str | None = None, mode: str = "auto",
                 token: str | None = None) -> None:
    token = (
        token
        or os.environ.get("TELEGRAM_TOKEN")
        or os.environ.get("TELEGRAM_BOT_TOKEN")
    )
    if not token:
        raise RuntimeError(
            "TELEGRAM_TOKEN is not set. Export it in your environment first, "
            "e.g.: TELEGRAM_TOKEN=... python -m stb.interfaces telegram"
        )
    from telegram import Update
    from telegram.ext import (
        Application,
        CommandHandler,
        ContextTypes,
        MessageHandler,
        filters,
    )

    bot = get_bot(checkpoint)

    async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        await update.message.reply_text(
            "مرحبا! أنا بوت المهام الذكي. أرسل سؤالك أو طلبك وسأساعدك."
        )

    async def on_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        text = update.message.text if update.message else ""
        answer = bot.respond(text or "", mode=mode)
        await update.message.reply_text(answer)

    application = Application.builder().token(token).build()
    application.add_handler(CommandHandler("start", start))
    application.add_handler(
        MessageHandler(filters.TEXT & ~filters.COMMAND, on_message)
    )
    application.run_polling()


# --------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="stb-interfaces")
    sub = parser.add_subparsers(dest="command")

    serve = sub.add_parser("serve", help="run the FastAPI server")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--checkpoint", default=None)

    tg = sub.add_parser("telegram", help="run the Telegram bot (needs TELEGRAM_TOKEN)")
    tg.add_argument("--checkpoint", default=None)
    tg.add_argument("--mode", choices=["auto", "fast", "deep"], default="auto")

    args = parser.parse_args(argv)
    if args.command == "serve":
        run_api(host=args.host, port=args.port, checkpoint=args.checkpoint)
        return 0
    if args.command == "telegram":
        run_telegram(checkpoint=args.checkpoint, mode=args.mode)
        return 0
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
