"""Safe, deterministic tools used by the bot orchestrator.

Security contract:
- The calculator NEVER uses eval/exec. It parses the expression with
  `ast` and evaluates only a whitelist of node types (numbers, + - * / // %
  ** and unary +/-). Anything else (names, calls, attributes...) is rejected.
- GitHub analysis uses only the public REST API via urllib; an optional
  token is read from the GITHUB_TOKEN/GH_TOKEN environment variables and
  is never logged or returned.
"""
from __future__ import annotations

import ast
import json
import math
import os
import re
import urllib.request
from datetime import datetime, timedelta
from typing import Callable

_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def _normalize_digits(text: str) -> str:
    return text.translate(_AR_DIGITS)


def _fmt(n: float) -> str:
    return f"{n:,.0f}" if float(n).is_integer() else f"{n:,.6g}"


# --------------------------------------------------------------------- calc
def safe_calc(expr: str) -> float:
    """Evaluate an arithmetic expression safely (AST whitelist, no eval)."""
    expr = (
        _normalize_digits(expr)
        .strip()
        .replace("×", "*")
        .replace("÷", "/")
        .replace("^", "**")
        .replace(",", "")
    )
    if not expr or len(expr) > 200:
        raise ValueError("expression is empty or too long")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"invalid expression: {expr!r}") from exc

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ValueError("only numeric constants are allowed")
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            val = ev(node.operand)
            return val if isinstance(node.op, ast.UAdd) else -val
        if isinstance(node, ast.BinOp):
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Add):
                result = left + right
            elif isinstance(node.op, ast.Sub):
                result = left - right
            elif isinstance(node.op, ast.Mult):
                result = left * right
            elif isinstance(node.op, ast.Div):
                result = left / right
            elif isinstance(node.op, ast.FloorDiv):
                result = left // right
            elif isinstance(node.op, ast.Mod):
                result = left % right
            elif isinstance(node.op, ast.Pow):
                if abs(right) > 1000 or abs(left) > 1e9:
                    raise ValueError("exponentiation is too large")
                result = left ** right
            else:
                raise ValueError(f"operator not allowed: {type(node.op).__name__}")
            if isinstance(result, complex) or not math.isfinite(result):
                raise ValueError("result is not a finite number")
            return float(result)
        raise ValueError(f"disallowed expression element: {type(node).__name__}")

    try:
        return ev(tree)
    except ZeroDivisionError as exc:
        raise ValueError("division by zero") from exc
    except OverflowError as exc:
        raise ValueError("numeric overflow") from exc


def extract_calculation(text: str) -> tuple[str, float] | None:
    """Find and evaluate the first arithmetic expression in free text."""
    cleaned = _normalize_digits(text).replace("×", "*").replace("÷", "/")
    cleaned = re.sub(r"احسب|calculate|compute|calc", " ", cleaned, flags=re.I)
    m = re.search(r"\(?\s*\d[\d\s.+*/%()\-]*", cleaned)
    if not m:
        return None
    expr = m.group(0).strip().rstrip(" \t+-*/%.(")
    if not expr or not any(op in expr for op in "+-*/%"):
        return None
    try:
        return expr, safe_calc(expr)
    except ValueError:
        return None


# --------------------------------------------------------------------- params
def params_calc(text: str) -> str:
    """Approximate parameter count for a decoder-only Transformer."""
    t = _normalize_digits(text)

    def grab(pattern: str, default: int) -> int:
        m = re.search(pattern, t, flags=re.I)
        if m:
            val = int(m.group(1))
            if val > 0:
                return val
        return default

    d = grab(r"d(?:_model)?\s*=\s*(\d+)", 768)
    layers = grab(r"(?:layers?|n_layer|طبقات|الطبقات)\s*=?\s*(\d+)", 12)
    vocab = grab(r"(?:vocab(?:_size)?|المفردات)\s*=?\s*(\d+)", 50257)
    core = 12 * layers * d * d          # per layer: attention 4d^2 + MLP 8d^2
    emb = vocab * d                     # tied input/output embeddings
    total = core + emb
    return (
        f"حساب بارامترات Transformer (d_model={d}، layers={layers}، vocab={vocab}):\n"
        f"- الجزء المتكرر لكل الطبقات: 12 × {layers} × {d}² = {_fmt(core)}\n"
        f"- التضمينات (مربوطة بالإخراج، weight tying): {vocab} × {d} = {_fmt(emb)}\n"
        f"- المجموع التقريبي: {_fmt(core)} + {_fmt(emb)} = {_fmt(total)} بارامتر.\n"
        "ملاحظة: هذا تقريب دون معايير LayerNorm والانحيازات وتضمينات المواضع؛ "
        "وبدون الربط يُضاف حجم تضمين آخر مماثل."
    )


# --------------------------------------------------------------------- schedule
def parse_schedule(text: str, now: datetime | None = None) -> dict:
    """Parse an Arabic reminder request into {title, recurrence, scheduled_at}."""
    now = now or datetime.now()
    t = _normalize_digits(text)
    if re.search(r"كل يوم|يوميًا|يوميا|يومي", t):
        recurrence = "daily"
    elif re.search(r"كل أسبوع|كل اسبوع|أسبوعيًا|اسبوعيا", t):
        recurrence = "weekly"
    elif re.search(r"كل شهر|شهريًا|شهريا", t):
        recurrence = "monthly"
    else:
        recurrence = "once"

    when = now.replace(second=0, microsecond=0)
    if "بعد غد" in t:
        when += timedelta(days=2)
    elif "غدًا" in t or "غدا" in t:
        when += timedelta(days=1)
    elif "اليوم" not in t:
        when += timedelta(days=1)  # default: tomorrow

    tm = re.search(r"الساعة\s*(\d{1,2})(?::(\d{2}))?", t) or re.search(r"\b(\d{1,2}):(\d{2})\b", t)
    if tm:
        hour, minute = int(tm.group(1)), int(tm.group(2) or 0)
        if 0 <= hour <= 23 and 0 <= minute <= 59:
            when = when.replace(hour=hour, minute=minute)

    title = re.sub(r"الساعة\s*\d{1,2}(?::\d{2})?\s*", " ", t)
    title = re.sub(r"كل يوم|كل أسبوع|كل اسبوع|كل شهر|يوميًا|يوميا|بعد غد|غدًا|غدا|اليوم", " ", title)
    title = re.sub(r"^.*?(?:ذكرني|ذكّرني|ذكر|تذكير|نبهني)\s+", "", title, count=1)
    title = " ".join(title.split()).strip(" .، ")
    if title.startswith("ب") and len(title) > 1 and not title[1].isspace():
        title = title[1:]  # leading preposition: بمراجعة -> مراجعة
    if not title:
        title = text.strip()
    return {"title": title, "recurrence": recurrence,
            "scheduled_at": when.isoformat(timespec="minutes")}


# --------------------------------------------------------------------- translate
_PHRASES = [
    ("مرحبا كيف حالك", "Hello, how are you?"),
    ("hello how are you", "مرحبا، كيف حالك؟"),
    ("صباح الخير", "Good morning"),
    ("مساء الخير", "Good evening"),
    ("شكرا لك", "Thank you"),
    ("thank you", "شكرًا لك"),
]
_DICT = [
    ("مرحبا", "hello"), ("كيف", "how"), ("حالك", "are you"), ("سلام", "peace"),
    ("شكرا", "thank you"), ("نعم", "yes"), ("أنا", "i am"), ("أنت", "you"),
    ("هذا", "this"), ("القمر", "the moon"), ("الشمس", "the sun"),
    ("كتاب", "book"), ("مدرسة", "school"), ("اليوم", "today"), ("غدا", "tomorrow"),
]


def _norm_simple(s: str) -> str:
    s = re.sub(r"[?؟!.,،:;]", " ", s.lower())
    return " ".join(s.split())


def translate_text(raw: str) -> str:
    """Dictionary/phrase translation (honest fallback: unknown words pass through)."""
    t = re.sub(r"^(ترجم|ترجمة|translate)[:：]?\s*", "", raw.strip(), flags=re.I)
    n = _norm_simple(t)
    for ar, en in _PHRASES:
        if n == _norm_simple(ar):
            return en
        if n == _norm_simple(en):
            return ar
    is_ar = bool(re.search(r"[\u0600-\u06FF]", t))
    out = []
    for w in t.split():
        clean = w.strip("?؟!.,،:;")
        hit = None
        for ar, en in _DICT:
            if is_ar and _norm_simple(clean) == _norm_simple(ar):
                hit = en
                break
            if not is_ar and _norm_simple(clean) == _norm_simple(en):
                hit = ar
                break
        out.append(hit if hit is not None else clean)
    return " ".join(out)


# --------------------------------------------------------------------- GitHub
def parse_github_url(text: str) -> tuple[str, str] | None:
    m = re.search(r"github\.com/([A-Za-z0-9_.\-]+)/([A-Za-z0-9_.\-]+)", text)
    if not m:
        return None
    owner, repo = m.group(1), m.group(2)
    if repo.endswith(".git"):
        repo = repo[:-4]
    return owner, repo.rstrip("/")


def _fetch_json(url: str, timeout: float = 10.0):
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "smart-task-bot"}
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (fixed GitHub API host)
        return json.loads(resp.read().decode("utf-8"))


def analyze_github_url(
    text: str, fetcher: Callable[[str], object] | None = None
) -> str:
    """Fetch basic facts about a public GitHub repo and summarize them."""
    parsed = parse_github_url(text)
    if parsed is None:
        return ("لم أجد رابط مستودع في رسالتك — أرسل رابط GitHub "
                "(https://github.com/owner/repo) وسأحلله.")
    owner, repo = parsed
    fetch = fetcher or _fetch_json
    base = f"https://api.github.com/repos/{owner}/{repo}"
    try:
        info = fetch(base)
    except Exception as exc:  # network/HTTP errors are reported, never hidden
        return f"تعذّر جلب بيانات المستودع {owner}/{repo}: {exc}"
    if not isinstance(info, dict):
        return f"تعذّر قراءة بيانات المستودع {owner}/{repo}."
    lines = [
        f"تحليل المستودع {owner}/{repo}:",
        f"- الوصف: {info.get('description') or '—'}",
        f"- اللغة الأساسية: {info.get('language') or '—'}",
        f"- النجوم: {info.get('stargazers_count', '—')} | التفرعات: {info.get('forks_count', '—')}",
        f"- الفرع الافتراضي: {info.get('default_branch') or '—'}",
    ]
    try:
        contents = fetch(base + "/contents")
        if isinstance(contents, list):
            names = [c.get("name") for c in contents if isinstance(c, dict) and c.get("name")]
            lines.append("- ملفات الجذر: " + (", ".join(names[:20]) if names else "—"))
    except Exception:
        lines.append("- ملفات الجذر: تعذّر جلبها.")
    try:
        langs = fetch(base + "/languages")
        if isinstance(langs, dict) and langs:
            lines.append("- لغات المستودع: " + ", ".join(langs.keys()))
    except Exception:
        pass
    lines.append(
        "- الخطوة التالية الممكنة: أرسل ملفًا أو مجلدًا محددًا لتنزيله وتحليله بعمق."
    )
    return "\n".join(lines)


__all__ = [
    "safe_calc", "extract_calculation", "params_calc", "parse_schedule",
    "translate_text", "parse_github_url", "analyze_github_url",
]
