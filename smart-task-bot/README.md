# Smart Task Bot — v0.2

**نموذج حقيقي قابل للتدريب من الصفر** (وليس قواعد متنكّرة في صورة ذكاء):

- **Causal Transformer LM** في PyTorch (`src/stb/model.py`) — انتباه ذاتي سببي، ت embedding للمواضع، ربط أوزان التضمين والمخرجات (weight tying)، توليد Greedy/Temperature/Top-k.
- **BPE Tokenizer** مدرّب من الصفر على العربية + الإنجليزية (`src/stb/tokenizer.py`) — يُحفظ مع الـ checkpoint (المفردات وعمليات الدمج).
- **استرجاع معرفة BM25** (`src/stb/knowledge.py`) — إجابات مبنية على حقائق موثّقة بدل اختلاقها.
- **أدوات آمنة** (`src/stb/tools.py`) — حاسبة عبر تحليل AST بقائمة بيضاء (رفض أي كود)، حساب بارامترات، تحليل رابط GitHub عبر API، جدولة تذكيرات، ترجمة قاموسية.
- **منسّق** (`src/stb/bot.py`): أداة ← استرجاع ← نموذج لغوي ← اعتراف صريح بعدم المعرفة.
- واجهات: CLI + FastAPI + Telegram (`src/stb/interfaces.py`).

> **أمانة علمية:** هذا معمارية حديثة حقيقية، لكن جودة إجابات النموذج اللغوي تعتمد على بيانات التدريب والحوسبة. النصوص المرفقة للتدريب التجريبي (smoke/demo) صغيرة عمدًا؛ لتصل إلى مستوى متقدم درّب على بيانات عربية/إنجليزية أكبر وكبّر الإعدادات (انظر «التوسيع»). الاسترجاع والأدوات يضمنان دقة الحقائق والحسابات مهما كان حجم النموذج.

## التشغيل السريع

```bash
cd smart-task-bot
python -m pip install -r requirements.txt
python -m pip install -e .

# 1) بدون أي تدريب: الاسترجاع + الأدوات تعمل فورًا
python -m stb.cli ask "ماذا تعرف عن القمر"
python -m stb.cli ask "احسب 12*8+3"
python -m stb.cli ask "احسب بارامترات نموذج d=768 layers=12 vocab=42256"

# 2) تدريب تجريبي صغير على الحوسبة العادية (دقائق)
python -m stb.cli train --epochs 3 --d-model 128 --n-layer 4 --vocab-size 4096 --out outputs/smoke.pt

# 3) محادثة بالنموذج المدرّب
python -m stb.cli chat --checkpoint outputs/smoke.pt

# 4) الاختبارات
pytest -q
```

## الواجهات الاختيارية (لا تدخل في التبعيات الأساسية)

```bash
pip install fastapi uvicorn python-telegram-bot
SMART_TASK_BOT_CHECKPOINT=outputs/smoke.pt uvicorn stb.interfaces:app --port 8000
# POST /chat {"message": "..."}   و   GET /health

TELEGRAM_TOKEN=... python -m stb.interfaces telegram --checkpoint outputs/smoke.pt
```

التوكنات تُقرأ من متغيرات البيئة فقط — لا تُكتب في الكود أبدًا.

## التوسيع إلى نموذج متقدم فعليًا

1. **البيانات:** اجمع نصوصًا عربية/إنجليزية عامة + حوارات تعليمية (instruction data) بصيغة `المستخدم: ... / المساعد: ...` ودرّب على `build_corpus` في `src/stb/train.py` (عدّلها أو مرّر ملفاتك النصية).
2. **الحجم:** كبّر `--d-model/--n-layer/--vocab-size` (مثال: 768/12/50257 ≈ 117M معامل) ودرب على GPU.
3. **التقييم:** راقب الـ loss/perplexity واختبر على أسئلة لم تُستخدم في التدريب.
4. **الاسترجاع:** استبدل BM25 بقاعدة متجهات (embeddings) عند نموّ قاعدة المعرفة.

## ملفات

| ملف | الوظيفة |
|---|---|
| `src/stb/model.py` | `ModelConfig` + `CausalLM` (Transformer سببي) |
| `src/stb/tokenizer.py` | BPE مدرّب من الصفر، حفظ/تحميل JSON |
| `src/stb/knowledge.py` | قاعدة معرفة + BM25 + تطبيع عربي |
| `src/stb/tools.py` | حاسبة AST آمنة، جدولة، بارامترات، GitHub API، ترجمة |
| `src/stb/bot.py` | المنسّق: أدوات ← استرجاع ← LM ← fallback صادق |
| `src/stb/train.py` | كورپَس + حلقة تدريب + حفظ checkpoint |
| `src/stb/cli.py` | `train` / `ask` / `chat` |
| `src/stb/interfaces.py` | FastAPI + Telegram |
| `tests/test_all.py` | اختبارات الموحّدات + النموذج (يُتخطى بلا torch) |
