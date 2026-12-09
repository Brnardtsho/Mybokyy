"""Tests for Smart Task Bot v0.2.

Most tests need no torch and no network. Torch-dependent tests are skipped
automatically when torch is unavailable, so `pytest -q` stays green in
minimal environments while CI (which installs torch) exercises everything.
"""
import pytest

from stb.bot import SmartTaskBot
from stb.knowledge import KnowledgeBase, normalize_ar
from stb.tokenizer import BPETokenizer
from stb.tools import (
    analyze_github_url,
    extract_calculation,
    params_calc,
    parse_github_url,
    parse_schedule,
    safe_calc,
    translate_text,
)

SAMPLE = (
    "مرحبا بالعالم hello world\n"
    "القمر يبعد عن الأرض the moon is far\n"
    "hello world hello moon hello world\n"
    "مرحبا بالعالم مرحبا بالقمر\n"
) * 6


# ---------------------------------------------------------------- tokenizer
def test_tokenizer_roundtrip_ar_en():
    tok = BPETokenizer(vocab_size=1024).train(SAMPLE)
    text = "مرحبا بالعالم hello world"
    decoded = tok.decode(tok.encode(text))
    assert decoded == text


def test_tokenizer_bpe_merges_shrink_tokens():
    tok = BPETokenizer(vocab_size=512).train(
        "hello world hello world hello moon hello\n" * 20
    )
    ids = tok.encode("hello")
    # Bytes alone would be 5 letters + end-of-word marker = 6 tokens.
    assert len(ids) < 6
    assert all(0 <= i < max(len(tok), tok.vocab_size) for i in ids)


def test_tokenizer_save_load(tmp_path):
    tok = BPETokenizer(vocab_size=1024).train(SAMPLE)
    path = tmp_path / "tok.json"
    tok.save(path)
    loaded = BPETokenizer.load(path)
    assert loaded.encode("hello world") == tok.encode("hello world")
    assert loaded.decode(loaded.encode("مرحبا")) == "مرحبا"


# ---------------------------------------------------------------- tools
def test_safe_calc_basic_and_rejects_code():
    assert safe_calc("12*8+3") == 99
    assert safe_calc("(15+27)/2") == 21
    assert safe_calc("2**10") == 1024
    with pytest.raises(ValueError):
        safe_calc("__import__('os').system('echo hi')")
    with pytest.raises(ValueError):
        safe_calc("open('file')")
    with pytest.raises(ValueError):
        safe_calc("1/0")


def test_extract_calculation_arabic():
    result = extract_calculation("احسب 12*8+3")
    assert result is not None
    expr, value = result
    assert value == 99


def test_params_calc():
    out = params_calc("احسب بارامترات نموذج d=768 layers=12 vocab=42256")
    assert "768" in out and "12" in out and "42256" in out
    assert "بارامتر" in out


def test_parse_schedule_daily():
    task = parse_schedule("ذكرني كل يوم الساعة 9 بمراجعة الدرس")
    assert task["recurrence"] == "daily"
    assert "09:00" in task["scheduled_at"]
    assert "مراجعة" in task["title"]


def test_translate_phrases():
    assert translate_text("ترجم مرحبا كيف حالك") == "Hello, how are you?"
    assert translate_text("ترجم hello how are you") == "مرحبا، كيف حالك؟"


def test_github_url_parsing_and_fake_analysis():
    assert parse_github_url("حلل https://github.com/Brnardtsho/Mybokyy") == (
        "Brnardtsho",
        "Mybokyy",
    )

    def fake_fetcher(url):
        if url.endswith("/contents"):
            return [{"name": "README.md"}, {"name": "src"}]
        if url.endswith("/languages"):
            return {"Python": 12345}
        return {
            "description": "test repo",
            "language": "Python",
            "stargazers_count": 3,
            "forks_count": 1,
            "default_branch": "main",
        }

    out = analyze_github_url(
        "https://github.com/Brnardtsho/Mybokyy", fetcher=fake_fetcher
    )
    assert "Brnardtsho/Mybokyy" in out
    assert "README.md" in out
    assert "Python" in out


# ---------------------------------------------------------------- knowledge / bot
def test_normalize_ar_unifies_letters():
    assert normalize_ar("الأرض الكبيرة") == "الارض الكبيره"


def test_knowledge_search_moon():
    kb = KnowledgeBase()
    hits = kb.search("ماذا تعرف عن القمر", top_k=1)
    assert hits, "expected a BM25 hit for the moon"
    entry, score = hits[0]
    assert entry["title"] == "القمر"
    assert score >= 1.0
    assert "384,400" in " ".join(entry["facts"])


def test_bot_without_model_answers_tools_and_kb():
    bot = SmartTaskBot()
    assert "مرحبا صديقي" in bot.respond("مرحبا")
    assert "القمر" in bot.respond("ماذا تعرف عن القمر")
    assert "384,400" in bot.respond("ماذا تعرف عن القمر")
    assert "99" in bot.respond("احسب 12*8+3")
    assert "بارامتر" in bot.respond(
        "احسب بارامترات نموذج d=768 layers=12 vocab=42256"
    )
    assert "Hello, how are you?" in bot.respond("ترجم مرحبا كيف حالك")


def test_bot_unknown_is_honest_without_model():
    bot = SmartTaskBot()
    out = bot.respond("اكتب لي مقالا طويلا عن شيء غير معروف إطلاقا ززز")
    assert "درّب" in out or "لا أعرف" in out


def test_bot_schedule_registers_task():
    bot = SmartTaskBot()
    out = bot.respond("ذكرني كل يوم الساعة 9 بمراجعة الدرس")
    assert "تم إنشاء مهمة مجدولة" in out
    assert len(bot.tasks) == 1
    assert bot.tasks[0]["recurrence"] == "daily"


# ---------------------------------------------------------------- model (torch)
def test_model_config_validation_and_params():
    torch = pytest.importorskip("torch")
    from stb.model import CausalLM, ModelConfig

    with pytest.raises(ValueError):
        ModelConfig(d_model=100, n_head=7)
    cfg = ModelConfig(vocab_size=1000, d_model=64, n_layer=2, n_head=4,
                      max_seq_len=64)
    model = CausalLM(cfg)
    assert model.num_params() > 0
    assert cfg.approx_params() > 0


def test_model_forward_and_generation():
    torch = pytest.importorskip("torch")
    from stb.model import CausalLM, ModelConfig

    cfg = ModelConfig(vocab_size=257, d_model=64, n_layer=2, n_head=4,
                      max_seq_len=32)
    model = CausalLM(cfg).eval()
    ids = torch.randint(0, 257, (2, 10))
    with torch.no_grad():
        logits, loss = model(ids, ids)
    assert logits.shape == (2, 10, 257)
    assert loss is not None and float(loss.item()) > 0

    generated = model.generate_greedy([1, 2, 3], max_new_tokens=5)
    assert len(generated) == 8
    sampled = model.generate([1, 2, 3], max_new_tokens=5, temperature=0.8)
    assert len(sampled) == 8


def test_training_smoke_and_checkpoint_roundtrip(tmp_path):
    torch = pytest.importorskip("torch")
    from stb.train import load_checkpoint, train_and_save

    corpus = (
        "المستخدم: مرحبا\nالمساعد: مرحبا صديقي كيف أقدر أساعدك\n"
        "hello world this is a small training corpus for testing\n"
        "القمر يبعد عن الأرض the moon orbits earth every month\n"
    ) * 30
    out = tmp_path / "smoke.pt"
    stats = train_and_save(
        out_path=out,
        epochs=1,
        d_model=64,
        n_layer=2,
        n_head=4,
        vocab_size=1024,
        block_size=32,
        batch_size=2,
        corpus_text=corpus,
    )
    assert out.exists()
    assert stats["params"] > 0
    assert stats["eval_loss"] < 20  # finite, sane loss after 1 epoch

    model, tokenizer = load_checkpoint(out)
    prompt = tokenizer.encode("hello", add_bos=True)
    generated = model.generate_greedy(prompt, max_new_tokens=3)
    assert len(generated) == len(prompt) + 3

    bot = SmartTaskBot(model=model, tokenizer=tokenizer)
    assert bot.has_model
    # Tools/KB still answer first, so the bot never breaks with a model loaded.
    assert "مرحبا صديقي" in bot.respond("مرحبا")
