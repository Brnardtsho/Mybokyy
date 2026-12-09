"""Hourly supervision report for the Smart Task Bot training pipeline.

Run by CI after tests + training. It:
- loads the trained checkpoint (if present),
- asks a fixed acceptance set (tools, KB retrieval, LM fallback),
- writes a Markdown report with the supervision task table.

Usage:
    python scripts/supervise.py --checkpoint outputs/smoke.pt \
        --stats outputs/training-stats.json --report outputs/REPORT.md
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stb.bot import SmartTaskBot  # noqa: E402

SAMPLES = [
    "مرحبا",
    "ماذا تعرف عن القمر",
    "احسب 12*8+3",
    "احسب بارامترات نموذج d=768 layers=12 vocab=42256",
    "ترجم مرحبا كيف حالك",
    "ذكرني كل يوم الساعة 9 بمراجعة الدرس",
    "اكتب كود بايثون للجمع",
]


def _truncate(text: str, limit: int = 600) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit] + "…"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="outputs/smoke.pt")
    parser.add_argument("--stats", default=None)
    parser.add_argument("--report", default="outputs/REPORT.md")
    args = parser.parse_args()

    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    branch = os.environ.get("GITHUB_REF_NAME", "feat/smart-task-bot-day1")
    sha = (os.environ.get("GITHUB_SHA", "") or "")[:7]
    event = os.environ.get("GITHUB_EVENT_NAME", "manual")
    run_url = ""
    server = os.environ.get("GITHUB_SERVER_URL", "https://github.com")
    repo = os.environ.get("GITHUB_REPOSITORY", "Brnardtsho/Mybokyy")
    run_id = os.environ.get("GITHUB_RUN_ID", "")
    if run_id:
        run_url = f"{server}/{repo}/actions/runs/{run_id}"

    stats: dict = {}
    if args.stats and Path(args.stats).exists():
        try:
            stats = json.loads(Path(args.stats).read_text(encoding="utf-8"))
        except Exception as exc:
            stats = {"error": f"{type(exc).__name__}: {exc}"}

    model_loaded = False
    load_error = ""
    bot = SmartTaskBot()
    ckpt = Path(args.checkpoint) if args.checkpoint else None
    if ckpt is not None and ckpt.exists():
        try:
            bot = SmartTaskBot(checkpoint=str(ckpt))
            model_loaded = bot.has_model
        except Exception as exc:  # supervision must never crash on a bad ckpt
            load_error = f"{type(exc).__name__}: {exc}"
            bot = SmartTaskBot()
    elif ckpt is not None:
        load_error = f"checkpoint not found: {ckpt}"

    answers: list[tuple[str, str]] = []
    for q in SAMPLES:
        try:
            answers.append((q, _truncate(bot.respond(q))))
        except Exception as exc:
            answers.append((q, f"ERROR {type(exc).__name__}: {exc}"))

    lines = [
        "# تقرير إشراف Smart Task Bot",
        "",
        f"- الوقت (UTC): {now}",
        f"- الفرع: `{branch}` | Commit: `{sha}` | الحدث: `{event}`",
        f"- الحالة: {'النموذج محمّل وجاهز' if model_loaded else 'يعمل بدون نموذج (أدوات + استرجاع فقط)'}",
    ]
    if load_error:
        lines.append(f"- ملاحظة التحميل: {load_error}")
    if run_url:
        lines.append(f"- تشغيل CI: {run_url}")
    if stats:
        lines += [
            "",
            "## إحصائيات التدريب",
            "",
            f"- الأجهزة: {stats.get('device', '—')}",
            f"- البارامترات: {stats.get('params', '—')}",
            f"- التوكنات: {stats.get('tokens', '—')}",
            f"- خسارة أخيرة: {stats.get('final_loss', '—')}",
            f"- خسارة التقييم: {stats.get('eval_loss', '—')}",
            f"- checkpoint: `{stats.get('checkpoint', args.checkpoint)}`",
        ]
    lines += [
        "",
        "## جدول المهام والإشراف",
        "",
        "| # | المهمة | التكرار | الحالة |",
        "|---|---|---|---|",
        "| 1 | الاختبارات (pytest) | عند كل push/PR | خطوة CI مستقلة |",
        "| 2 | تدريب النموذج (smoke) | عند push/PR + كل ساعة | `outputs/smoke.pt` كـ Artifact |",
        "| 3 | تقرير الإشراف هذا | كل ساعة (`17 * * * *`) | `outputs/REPORT.md` كـ Artifact |",
        "| 4 | فحص عيّنة قبول (أسئلة ثابتة) | كل تشغيل | القسم التالي |",
        "",
        "## عيّنة القبول",
        "",
    ]
    for q, a in answers:
        lines.append(f"- **س:** {q}")
        lines.append(f"  **ج:** {a}")
    lines += [
        "",
        "ملاحظة: جدول GitHub (`schedule`) يعمل على الفرع الافتراضي `main` فقط؛ "
        "بعد دمج هذا الفرع يبدأ الإشراف الساعي تلقائيًا، ويمكن أيضًا «Run workflow» يدويًا في أي وقت.",
        "",
    ]
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"supervision report written to {report_path} (model_loaded={model_loaded})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
