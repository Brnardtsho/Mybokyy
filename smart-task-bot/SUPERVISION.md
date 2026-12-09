# جدول الإشراف والتدريب — Smart Task Bot

| الوقت (UTC) | المهمة | الأمر | المخرج | الحالة |
|---|---|---|---|---|
| كل ساعة `:17` | فحص + تدريب + تقرير إشراف | GitHub Actions cron | Artifact: نموذج + تقرير | بعد الدمج في `main` |
| كل push / PR | اختبارات + تدريب Smoke | Workflow | `outputs/smoke.pt` | جاهز |
| يدوي في أي وقت | إعادة تدريب | Actions → Run workflow | Artifact جديد | جاهز |
| محليًا | تدريب فوري | `python -m stb.cli train` | `outputs/smoke.pt` | جاهز |

## التشغيل المحلي (يبدأ التدريب فورًا)

```bash
cd smart-task-bot
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt pytest
PYTHONPATH=src python -m pytest -q
PYTHONPATH=src python -m stb.cli train --epochs 3 --out outputs/smoke.pt
PYTHONPATH=src python scripts/supervise.py --checkpoint outputs/smoke.pt --report outputs/REPORT.md
PYTHONPATH=src python -m stb.cli ask "ماذا تعرف عن القمر" --checkpoint outputs/smoke.pt
```

## تفعيل الجدولة الساعية

1. ادمج هذا الفرع في `main` (PR جاهز).
2. انسخ `smart-task-bot/workflows/smart-task-bot-train.yml.template`
   إلى `.github/workflows/smart-task-bot-train.yml` من واجهة GitHub
   (صلاحية `workflows` غير متاحة للتوكن الحالي — خطوة واحدة يدوية).
3. من هنا: كل ساعة `:17 UTC` يعمل: اختبارات ← تدريب ← تقرير إشراف ← رفع Artifact.

> ملاحظة منصّة: جدولة GitHub (`schedule`) تعمل فقط من الفرع الافتراضي `main`.
