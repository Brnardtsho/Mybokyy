"""Knowledge base + BM25 retrieval with Arabic normalization.

Answers that need facts come from here (grounded, verifiable) instead of
being hallucinated by the LM. Add entries by appending dicts to KB_ENTRIES.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

_DIACRITICS = re.compile(r"[\u064b-\u065f\u0670]")
_PUNCT = re.compile(r"[?؟!.,،:;\"'()\[\]{}<>]")


def normalize_ar(text: str) -> str:
    """Normalize Arabic (strip diacritics/punctuation, unify alef/ya/ta)."""
    text = _DIACRITICS.sub("", text.lower())
    text = text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    text = text.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    text = _PUNCT.sub(" ", text)
    return " ".join(text.split())


def tokenize(text: str) -> list[str]:
    return normalize_ar(text).split()


KB_ENTRIES: list[dict] = [
    {"title": "القمر", "en": "Moon",
     "keywords": ["القمر", "قمر", "moon", "luna"],
     "facts": ["يبعد القمر عن الأرض 384,400 km في المتوسط.",
               "قطر القمر 3,474 km.",
               "يدور حول الأرض كل 27.3 يومًا تقريبًا، وسطحه مليء بالفوهات من اصطدام النيازك.",
               "هبط أول إنسان على القمر عام 1969 ضمن مهمة أبولو 11."]},
    {"title": "الشمس", "en": "Sun",
     "keywords": ["الشمس", "شمس", "sun"],
     "facts": ["تبعد الشمس عن الأرض نحو 149.6 مليون km.",
               "قطرها نحو 1.39 مليون km، وهي نجم من النوع G2V.",
               "ضوؤها يصل إلى الأرض في نحو 8 دقائق و20 ثانية."]},
    {"title": "الأرض", "en": "Earth",
     "keywords": ["الأرض", "ارض", "earth", "كوكبنا"],
     "facts": ["قطر الأرض نحو 12,742 km.",
               "تغطي المحيطات نحو 71% من سطحها.",
               "تدور حول الشمس مرة كل 365.25 يومًا تقريبًا."]},
    {"title": "الذكاء الاصطناعي", "en": "AI",
     "keywords": ["الذكاء الاصطناعي", "ذكاء اصطناعي", "ai"],
     "facts": ["الذكاء الاصطناعي فرع من علوم الحاسوب يهدف إلى جعل الآلات تتعلم وتستنتج وتحلّ المشكلات.",
               "يعتمد على نماذج تتعلم من البيانات، مثل الشبكات العصبية والنماذج اللغوية الكبيرة.",
               "من تطبيقاته: الترجمة، توليد النصوص والكود، الرؤية الحاسوبية، والروبوتات."]},
    {"title": "تعلم الآلة", "en": "Machine Learning",
     "keywords": ["تعلم الآلة", "التعلم الآلي", "machine learning"],
     "facts": ["تعلم الآلة يجعل البرنامج يستخرج الأنماط من البيانات بدل برمجتها يدويًا.",
               "ينقسم إلى تعلم موجّه وغير موجّه وتعزيزي.",
               "التعلم العميق يستخدم شبكات عميقة متعددة الطبقات."]},
    {"title": "بايثون", "en": "Python",
     "keywords": ["بايثون", "python"],
     "facts": ["بايثون (Python) لغة برمجة عالية المستوى سهلة القراءة والتعلم.",
               "تُستخدم في الذكاء الاصطناعي وتحليل البيانات وتطوير الويب والأتمتة.",
               "تتميز بمكتبات ضخمة مثل NumPy وPandas وPyTorch."]},
    {"title": "الشبكات العصبية", "en": "Neural Networks",
     "keywords": ["الشبكات العصبية", "شبكة عصبية", "neural"],
     "facts": ["الشبكة العصبية طبقات من الوحدات الحسابية المرتبطة بأوزان قابلة للتعلم.",
               "تُدرَّب بتقليل الخطأ عبر الانتشار العكسي والنزول المتدرج.",
               "هي أساس التعلم العميق ونماذج التحويل الحديثة."]},
    {"title": "جيت هب", "en": "GitHub",
     "keywords": ["جيتهوب", "جيت هب", "github"],
     "facts": ["GitHub منصة لاستضافة المستودعات وتتبع النسخ والتعاون عبر Git.",
               "يمكن تحليل المستودع من رابط: البنية والملفات والتبعيات والمشكلات والتحسينات.",
               "التحليل الجيّد يحتاج رابط المستودع أو صلاحية وصول على الخادم."]},
    {"title": "جافا سكريبت", "en": "JavaScript",
     "keywords": ["جافا سكريبت", "javascript", "js"],
     "facts": ["JavaScript لغة تشغيل صفحات الويب التفاعلية في المتصفح.",
               "تُستخدم أيضًا على الخادم عبر Node.js.",
               "تدعم البرمجة غير المتزامنة عبر Promise وasync/await."]},
    {"title": "المحولات", "en": "Transformers",
     "keywords": ["المحولات", "transformer", "transformers"],
     "facts": ["المحول (Transformer) معمارية تعتمد على آلية الانتباه (Attention) دون تسلسل متكرر.",
               "ظهرت عام 2017 في ورقة Attention Is All You Need.",
               "هي أساس نماذج GPT وBERT الحديثة."]},
    {"title": "البيانات الضخمة", "en": "Big Data",
     "keywords": ["البيانات الضخمة", "big data"],
     "facts": ["البيانات الضخمة هي مجموعات بيانات ضخمة الحجم أو السرعة أو التنوع بحيث تعجز الطرق التقليدية عن معالجتها.",
               "أبعادها الشائعة: الحجم والسرعة والتنوع والمصداقية."]},
    {"title": "الأمن السيبراني", "en": "Cybersecurity",
     "keywords": ["الأمن السيبراني", "امن سيبراني", "cybersecurity", "اختراق"],
     "facts": ["الأمن السيبراني هو حماية الأنظمة والشبكات والبيانات من الهجمات الرقمية.",
               "يشمل التشفير وإدارة الهوية والاستجابة للحوادث والاختبار الأمني."]},
]


class KnowledgeBase:
    """BM25 index over KB_ENTRIES (title + keywords + facts)."""

    def __init__(self, entries: list[dict] | None = None,
                 k1: float = 1.5, b: float = 0.75):
        self.entries = entries if entries is not None else KB_ENTRIES
        self.k1, self.b = k1, b
        self._docs: list[list[str]] = []
        self._df: Counter = Counter()
        self._avg_len = 0.0
        self._build()

    def _build(self) -> None:
        for e in self.entries:
            text = " ".join([e["title"], e.get("en", ""), *e["keywords"], *e["facts"]])
            toks = tokenize(text)
            self._docs.append(toks)
            self._df.update(set(toks))
        if self._docs:
            self._avg_len = sum(len(d) for d in self._docs) / len(self._docs)

    def _bm25(self, query_tokens: list[str]) -> list[float]:
        scores = [0.0] * len(self._docs)
        n = len(self._docs)
        if n == 0 or self._avg_len == 0:
            return scores
        for idx, doc in enumerate(self._docs):
            tf = Counter(doc)
            dl = len(doc)
            s = 0.0
            for tok in set(query_tokens):
                f = tf.get(tok, 0)
                if f == 0:
                    continue
                df = self._df.get(tok, 0)
                idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
                denom = f + self.k1 * (1.0 - self.b + self.b * dl / self._avg_len)
                s += idf * (f * (self.k1 + 1.0) / denom)
            scores[idx] = s
        return scores

    def search(self, query: str, top_k: int = 3) -> list[tuple[dict, float]]:
        qtoks = tokenize(query)
        if not qtoks:
            return []
        scores = self._bm25(qtoks)
        ranked = sorted(zip(self.entries, scores), key=lambda x: -x[1])
        return [(e, s) for e, s in ranked if s > 0][:top_k]

    def answer(self, query: str, mode: str = "auto") -> str | None:
        hits = self.search(query, top_k=1)
        if not hits:
            return None
        entry, _ = hits[0]
        # Keyword shortcut: strong keyword match always answers.
        facts = entry["facts"][:2] if mode == "fast" else entry["facts"]
        return f"{entry['title']} ({entry.get('en', '')}):\n" + \
            "\n".join(f"- {f}" for f in facts)
