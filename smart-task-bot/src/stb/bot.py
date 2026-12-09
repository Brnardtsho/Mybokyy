"""Bot orchestrator: deterministic tools -> BM25 retrieval -> causal LM.

Order is deliberate and honest:
1. Safe tools (calculator / params / schedule / translate / GitHub API)
   give exact answers where a rule-based tool is genuinely correct.
2. BM25 knowledge retrieval gives grounded facts (no hallucination).
3. The trained causal LM generates free-form text (code, articles, plans).
4. If nothing matches and no model is loaded, say so plainly instead of
   inventing an answer.
"""
from __future__ import annotations

import re

from .knowledge import KnowledgeBase, normalize_ar
from .tools import (
    analyze_github_url,
    extract_calculation,
    params_calc,
    parse_github_url,
    parse_schedule,
    translate_text,
)

_GREETINGS = {
    "مرحبا", "مرحبا كيف حالك", "اهلا", "سلام", "سلام عليكم",
    "صباح الخير", "مساء الخير", "كيف حالك",
    "hello", "hi", "hello how are you", "how are you",
}
_SCHEDULE_RE = re.compile(r"ذكرني|ذكّرني|تذكير|نبهني")


def _fmt_number(v: float) -> str:
    return f"{v:,.0f}" if float(v).is_integer() else f"{v:,.6g}"


class SmartTaskBot:
    def __init__(self, kb: KnowledgeBase | None = None, tokenizer=None,
                 model=None, checkpoint: str | None = None):
        self.kb = kb if kb is not None else KnowledgeBase()
        self.tokenizer = tokenizer
        self.model = model
        self.tasks: list[dict] = []
        if checkpoint is not None:
            self.load_checkpoint(checkpoint)

    # ------------------------------------------------------------------ load
    def load_checkpoint(self, path: str) -> None:
        from .train import load_checkpoint  # lazy: keeps torch out of imports

        self.model, self.tokenizer = load_checkpoint(path)

    @classmethod
    def from_checkpoint(cls, path: str) -> "SmartTaskBot":
        return cls(checkpoint=path)

    @property
    def has_model(self) -> bool:
        return self.model is not None and self.tokenizer is not None

    # ------------------------------------------------------------------ LM
    def _generate_with_lm(self, text: str, mode: str) -> str | None:
        if not self.has_model:
            return None
        prompt = f"المستخدم: {text.strip()}\nالمساعد:"
        prompt_ids = self.tokenizer.encode(prompt, add_bos=True)
        if mode == "fast":
            max_new, temperature, top_k = 40, 0.7, 20
        elif mode == "deep":
            max_new, temperature, top_k = 90, 0.8, 40
        else:
            max_new, temperature, top_k = 60, 0.8, 40
        new_ids = self.model.generate(
            prompt_ids, max_new_tokens=max_new,
            temperature=temperature, top_k=top_k,
        )
        suffix = new_ids[len(prompt_ids):]
        eos_id = self.tokenizer.specials_to_id.get("<eos>")
        if eos_id is not None and eos_id in suffix:
            suffix = suffix[: suffix.index(eos_id)]
        answer = self.tokenizer.decode(suffix).strip()
        return answer or None

    # ------------------------------------------------------------------ main
    def respond(self, text: str, mode: str = "auto") -> str:
        raw = (text or "").strip()
        if not raw:
            return "اكتب سؤالك أو طلبك وسأساعدك."
        norm = normalize_ar(raw)
        low = raw.lower()

        # Greetings / identity / thanks (exact short forms only).
        if norm in _GREETINGS:
            return "مرحبا صديقي، أنا بخير، كيف أقدر أساعدك اليوم؟"
        if norm in {"من انت", "من انتي"} or "who are you" in low:
            return ("أنا بوت المهام الذكي: نموذج لغوي (Transformer) قابل للتدريب "
                    "مدمج مع استرجاع معرفة وأدوات آمنة للحساب والجدولة والترجمة وتحليل المستودعات.")
        if norm.startswith("شكرا") or norm.startswith("thank"):
            return "عفوًا، سعيد بخدمتك دائمًا."

        # Scheduling tool.
        if _SCHEDULE_RE.search(raw) or ("كل يوم" in raw and "الساعة" in raw):
            task = parse_schedule(raw)
            self.tasks.append(task)
            rec_ar = {"once": "مرة واحدة", "daily": "كل يوم",
                      "weekly": "كل أسبوع", "monthly": "كل شهر"}[task["recurrence"]]
            return (f'تم إنشاء مهمة مجدولة: "{task["title"]}" — '
                    f'{task["scheduled_at"]} (تكرار: {rec_ar}).')

        # Deterministic explanations.
        if "fp16" in low and "fp32" in low:
            return ("الفرق بين FP16 و FP32:\n"
                    "- FP16: 16 بت = 2 بايت لكل معامل، ذاكرة أقل وسرعة أعلى غالبًا.\n"
                    "- FP32: 32 بت = 4 بايت لكل معامل، دقة أعلى.\n"
                    "- مثال: 108,000,000 معامل ← FP16 نحو 216 MB، وFP32 نحو 432 MB "
                    "(أي بدون حالات التدريب مثل Adam).")
        if "بارامترات" in raw or "parameters" in low or "params" in low:
            return params_calc(raw)

        # Translation tool.
        if re.match(r"\s*(ترجم|ترجمة|translate)\b", raw, flags=re.I):
            return translate_text(raw)

        # Calculator tool (safe AST evaluation; never eval).
        if ("احسب" in raw or "calculate" in low or "compute" in low
                or re.search(r"\d\s*[-+*/%×÷]\s*\d", raw)):
            calc = extract_calculation(raw)
            if calc is not None:
                expr, value = calc
                return f"الحساب: {expr} = {_fmt_number(value)}"

        # GitHub analysis tool (real API; needs a URL).
        if parse_github_url(raw) is not None or (
            ("github" in low or "جيتهوب" in raw or "جيت هب" in raw)
            and any(w in raw for w in ("حلل", "تحليل", "افتح", "مستودعي", "رابط"))
        ):
            return analyze_github_url(raw)

        # Grounded knowledge retrieval.
        hits = self.kb.search(raw, top_k=1)
        if hits and hits[0][1] >= 1.0:
            entry = hits[0][0]
            facts = entry["facts"][:2] if mode == "fast" else entry["facts"]
            answer = f"{entry['title']} ({entry.get('en', '')}):\n" + \
                "\n".join(f"- {f}" for f in facts)
            return answer

        # Generative model (only if a trained checkpoint is loaded).
        try:
            generated = self._generate_with_lm(raw, mode)
        except Exception as exc:  # never crash the chat on generation errors
            return f"تعذّر توليد إجابة من النموذج ({type(exc).__name__}: {exc})."
        if generated:
            return generated

        # Honest fallback.
        if any(w in raw for w in ("اكتب كود", "كود", "مقال", "خطط", "خطة", "اكتب")):
            return ("أستطيع تنفيذ الحساب والاسترجاع والترجمة والجدولة وتحليل روابط GitHub الآن، "
                    "لكن توليد النصوص والكود والخطط يحتاج نموذجًا مدرّبًا. درّب واحدًا بـ "
                    "`python -m stb.cli train ...` ثم شغّلني مع `--checkpoint`.")
        return (f'لا أعرف إجابة دقيقة عن هذا بعد. فهمت طلبك: "{raw}". '
                "جرّب صياغة الموضوع باسم أوضح، أو أضفه إلى قاعدة المعرفة في "
                "`knowledge.py`، أو درّب النموذج على بيانات متعلقة به.")

    # Aliases used by interfaces.
    def chat(self, text: str, mode: str = "auto") -> str:
        return self.respond(text, mode=mode)

    ask = chat
