"""Training loop for the causal Transformer + checkpoint I/O.

This is the entry point that turns the architecture into an actual model:
``train_and_save`` trains on a corpus (built-in demo corpus by default, or
your own text via ``extra_texts`` / ``corpus_text``), then saves ONE portable
checkpoint containing the weights, the ModelConfig and the full BPE
tokenizer, so ``load_checkpoint`` can rebuild everything anywhere.

Honesty note: the built-in demo corpus is intentionally small so a smoke
train finishes in minutes on CPU. Output quality scales with your data:
pass larger Arabic/English text files for a genuinely stronger model.
"""
from __future__ import annotations

from pathlib import Path

import torch

from .knowledge import KB_ENTRIES
from .model import CausalLM, ModelConfig
from .tokenizer import BPETokenizer


# --------------------------------------------------------------------- corpus
def _dialogues() -> list[str]:
    pairs = [
        ("مرحبا", "مرحبا صديقي، أنا بخير، كيف أقدر أساعدك اليوم؟"),
        ("كيف حالك", "أنا بخير، شكرا لسؤالك. كيف أقدر أساعدك؟"),
        ("من أنت", "أنا بوت المهام الذكي، نموذج لغوي قابل للتدريب مع استرجاع معرفة وأدوات."),
        ("ماذا تعرف عن القمر", "يبعد القمر عن الأرض 384,400 km في المتوسط، وقطره 3,474 km، ويدور حول الأرض كل 27.3 يوما."),
        ("ماذا تعرف عن الشمس", "تبعد الشمس عن الأرض نحو 149.6 مليون km، وقطرها نحو 1.39 مليون km، وضوؤها يصلنا في نحو 8 دقائق و20 ثانية."),
        ("ما هو الذكاء الاصطناعي", "الذكاء الاصطناعي فرع من علوم الحاسوب يهدف إلى جعل الآلات تتعلم وتستنتج وتحل المشكلات من البيانات."),
        ("ما هي الشبكات العصبية", "الشبكة العصبية طبقات من الوحدات الحسابية المرتبطة بأوزان قابلة للتعلم، وتدرب بتقليل الخطأ عبر الانتشار العكسي."),
        ("ما هي المحولات", "المحول معمارية تعتمد على آلية الانتباه، ظهرت عام 2017، وهي أساس نماذج GPT وBERT الحديثة."),
        ("علمني بايثون", "بايثون لغة برمجة عالية المستوى سهلة القراءة، وتستخدم في الذكاء الاصطناعي وتحليل البيانات وتطوير الويب والأتمتة."),
        ("احسب 12*8", "12*8 = 96"),
        ("احسب 15+27", "15+27 = 42"),
        ("شكرا لك", "عفوا، سعيد بخدمتك دائما."),
        ("صباح الخير", "صباح النور والسرور."),
        ("كيف أتعلم البرمجة", "ابدأ بلغة واحدة مثل بايثون، ثم مارس كتابة برامج صغيرة يوميا، وابن مشاريع وتدرج في الصعوبة."),
        ("اكتب كود بايثون للجمع", "اكتب الدالة كالتالي:\npython\ndef add(a, b):\n    return a + b\nprint(add(2, 3))"),
    ]
    lines: list[str] = []
    for q, a in pairs:
        lines.append(f"المستخدم: {q}")
        lines.append(f"المساعد: {a}")
    return lines


def _english_paragraphs() -> list[str]:
    return [
        "The Moon is about 384,400 kilometers from Earth and its diameter is 3,474 kilometers.",
        "The Sun is about 149.6 million kilometers from Earth and its light takes about 8 minutes and 20 seconds to reach us.",
        "Machine learning lets programs find patterns in data instead of being programmed by hand.",
        "A neural network is layers of computing units connected by learnable weights.",
        "The Transformer architecture uses the attention mechanism and appeared in 2017.",
        "Python is a high level programming language used in artificial intelligence and data analysis.",
        "User: hello\nAssistant: Hello, how can I help you today?",
        "User: what is the moon\nAssistant: The Moon orbits Earth every 27.3 days and its surface is full of craters.",
    ]


def build_corpus(extra_texts: list[str] | None = None, repeats: int = 12) -> str:
    """Build the training corpus: dialogues + KB facts + English, repeated."""
    parts: list[str] = []
    parts.extend(_dialogues())
    for entry in KB_ENTRIES:
        parts.append(
            f"المستخدم: ماذا تعرف عن {entry['title']}\n"
            f"المساعد: {entry['title']} ({entry.get('en', '')}): " + " ".join(entry["facts"])
        )
    parts.extend(_english_paragraphs())
    core = "\n".join(parts)
    corpus = "\n".join([core] * max(1, repeats))
    if extra_texts:
        corpus += "\n" + "\n".join(extra_texts)
    return corpus


# --------------------------------------------------------------------- data
def get_random_batch(data: torch.Tensor, batch_size: int, block_size: int,
                     device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix]).to(device)
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix]).to(device)
    return x, y


def estimate_loss(model: CausalLM, data: torch.Tensor, batch_size: int,
                  block_size: int, device: torch.device, eval_iters: int = 20) -> float:
    model.eval()
    losses = []
    with torch.no_grad():
        for _ in range(max(1, eval_iters)):
            xb, yb = get_random_batch(data, batch_size, block_size, device)
            _, loss = model(xb, yb)
            losses.append(float(loss.item()))
    model.train()
    return sum(losses) / len(losses)


# --------------------------------------------------------------------- checkpoint
def _tokenizer_to_dict(tok: BPETokenizer) -> dict:
    return {
        "vocab_size": tok.vocab_size,
        "merges": [[a.hex(), b.hex()] for a, b in tok.merges],
        "vocab": {t.hex(): i for t, i in tok.vocab.items()},
        "specials_to_id": tok.specials_to_id,
    }


def _tokenizer_from_dict(data: dict) -> BPETokenizer:
    tok = BPETokenizer(vocab_size=int(data["vocab_size"]))
    tok.merges = [(bytes.fromhex(a), bytes.fromhex(b)) for a, b in data["merges"]]
    tok.vocab = {bytes.fromhex(k): int(v) for k, v in data["vocab"].items()}
    tok.id_to_token = {i: t for t, i in tok.vocab.items()}
    tok.specials_to_id = {k: int(v) for k, v in data["specials_to_id"].items()}
    return tok


def save_checkpoint(path: str | Path, model: CausalLM, tokenizer: BPETokenizer,
                    config: ModelConfig, meta: dict | None = None) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state": model.state_dict(),
        "config": config.to_dict(),
        "tokenizer": _tokenizer_to_dict(tokenizer),
        "meta": meta or {},
    }
    torch.save(payload, path)
    # Human-inspectable sidecar copy of the tokenizer.
    try:
        tokenizer.save(path.parent / (path.stem + ".tokenizer.json"))
    except Exception:
        pass
    return str(path)


def load_checkpoint(path: str | Path) -> tuple[CausalLM, BPETokenizer]:
    path = Path(path)
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # very old torch without weights_only kwarg
        ckpt = torch.load(path, map_location="cpu")
    cfg = ModelConfig.from_dict(ckpt["config"])
    model = CausalLM(cfg)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    tokenizer = _tokenizer_from_dict(ckpt["tokenizer"])
    return model, tokenizer


# --------------------------------------------------------------------- train
def train_and_save(
    out_path: str | Path = "outputs/smoke.pt",
    epochs: int = 3,
    d_model: int = 128,
    n_layer: int = 4,
    n_head: int = 8,
    vocab_size: int = 4096,
    max_seq_len: int = 512,
    block_size: int = 128,
    batch_size: int = 8,
    lr: float = 1e-3,
    corpus_text: str | None = None,
    extra_texts: list[str] | None = None,
    seed: int = 1337,
) -> dict:
    """Train from scratch and save a portable checkpoint. Returns run stats."""
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    corpus = corpus_text if corpus_text is not None else build_corpus(extra_texts)
    if len(corpus.strip()) < 100:
        raise ValueError("corpus is too small to train on")

    tokenizer = BPETokenizer(vocab_size=vocab_size).train(corpus)
    actual_vocab = len(tokenizer)
    cfg = ModelConfig(
        vocab_size=max(vocab_size, actual_vocab),
        d_model=d_model, n_layer=n_layer, n_head=n_head,
        max_seq_len=max_seq_len, dropout=0.1,
    )
    model = CausalLM(cfg).to(device)
    print(f"device={device} tokens_corpus_chars={len(corpus)} "
          f"tokenizer_vocab={actual_vocab} model_vocab={cfg.vocab_size} "
          f"params={model.num_params():,}")

    data = torch.tensor(tokenizer.encode(corpus, add_bos=True, add_eos=True),
                        dtype=torch.long)
    if len(data) <= block_size + 2:
        raise ValueError("encoded corpus is shorter than block_size; provide more text")
    block = min(block_size, cfg.max_seq_len)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    tokens_per_epoch = max(batch_size * block, 1)
    steps_per_epoch = max(10, min(300, len(data) // tokens_per_epoch))

    final_loss = float("inf")
    model.train()
    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        for _step in range(steps_per_epoch):
            xb, yb = get_random_batch(data, batch_size, block, device)
            _, loss = model(xb, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += float(loss.item())
        final_loss = epoch_loss / steps_per_epoch
        print(f"epoch {epoch}/{epochs} loss={final_loss:.4f}")

    eval_loss = estimate_loss(model, data, batch_size, block, device)
    print(f"final eval loss={eval_loss:.4f}")

    saved = save_checkpoint(out_path, model, tokenizer, cfg, meta={
        "epochs": epochs, "final_loss": final_loss, "eval_loss": eval_loss,
        "tokens": int(len(data)),
    })
    return {
        "checkpoint": saved,
        "final_loss": final_loss,
        "eval_loss": eval_loss,
        "tokens": int(len(data)),
        "params": model.num_params(),
        "device": str(device),
        "config": cfg.to_dict(),
    }


# Alias with a friendlier name for CLI/tests.
train_model = train_and_save

__all__ = [
    "build_corpus", "get_random_batch", "estimate_loss",
    "save_checkpoint", "load_checkpoint", "train_and_save", "train_model",
]
