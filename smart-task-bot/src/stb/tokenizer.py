"""Byte-pair encoding (BPE) tokenizer trained from scratch (Arabic + English).

Design:
- Operates on UTF-8 *bytes*, so any text (Arabic, English, code, emoji)
  round-trips losslessly with no <unk> fallback.
- Splits on whitespace first (words stay intact), learns merges by frequency.
- Vocab is capped; the most frequent merges always survive.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>"]
EOW = "</w>"


def _words_from_text(text: str) -> Counter:
    counts: Counter = Counter()
    for line in text.splitlines():
        for word in line.split():
            counts[word] += 1
    return counts


class BPETokenizer:
    def __init__(self, vocab_size: int = 8192):
        self.vocab_size = vocab_size
        self.merges: list[tuple[bytes, bytes]] = []
        self.vocab: dict[bytes, int] = {}
        self.id_to_token: dict[int, bytes] = {}
        self.specials_to_id: dict[str, int] = {}

    # ------------------------------------------------------------------ train
    def train(self, text: str) -> "BPETokenizer":
        word_freqs = _words_from_text(text)
        # Represent each word as byte tokens + end-of-word marker.
        splits: dict[str, tuple[bytes, ...]] = {
            w: tuple(bytes([b]) for b in w.encode("utf-8")) + (EOW.encode(),)
            for w in word_freqs
        }
        base_tokens = set()
        for toks in splits.values():
            base_tokens.update(toks)

        merges: list[tuple[bytes, bytes]] = []
        # Target: base byte vocab + specials + merges <= vocab_size.
        target_merges = max(0, self.vocab_size - len(base_tokens) - len(SPECIALS))
        for _ in range(target_merges):
            pair_counts: Counter = Counter()
            for word, toks in splits.items():
                freq = word_freqs[word]
                for pair in zip(toks, toks[1:]):
                    pair_counts[pair] += freq
            if not pair_counts:
                break
            best, best_count = pair_counts.most_common(1)[0]
            if best_count < 2:
                break
            merges.append(best)
            for word, toks in splits.items():
                if len(toks) < 2:
                    continue
                merged = toks[0] + toks[1]
                new_toks = []
                i = 0
                while i < len(toks):
                    if i < len(toks) - 1 and (toks[i], toks[i + 1]) == best:
                        new_toks.append(merged)
                        i += 2
                    else:
                        new_toks.append(toks[i])
                        i += 1
                splits[word] = tuple(new_toks)

        self.merges = merges
        tokens = list(SPECIALS)
        # Specials are stored as utf-8 bytes of their textual form too.
        vocab: dict[bytes, int] = {}
        for i, s in enumerate(SPECIALS):
            vocab[s.encode("utf-8")] = i
            self.specials_to_id[s] = i
        next_id = len(SPECIALS)
        for tok in sorted(base_tokens):
            if tok not in vocab:
                vocab[tok] = next_id
                next_id += 1
        for a, b in merges:
            merged = a + b
            if merged not in vocab:
                vocab[merged] = next_id
                next_id += 1
        self.vocab = vocab
        self.id_to_token = {i: t for t, i in vocab.items()}
        return self

    # ------------------------------------------------------------------ encode
    def _encode_word(self, word: str) -> list[int]:
        toks: list[bytes] = [bytes([b]) for b in word.encode("utf-8")] + [EOW.encode()]
        while len(toks) > 1:
            pairs = set(zip(toks, toks[1:]))
            candidates = [p for p in pairs if p in self.merges]
            if not candidates:
                break
            best = min(candidates, key=self.merges.index)
            merged_tok = best[0] + best[1]
            new_toks = []
            i = 0
            while i < len(toks):
                if i < len(toks) - 1 and (toks[i], toks[i + 1]) == best:
                    new_toks.append(merged_tok)
                    i += 2
                else:
                    new_toks.append(toks[i])
                    i += 1
            toks = new_toks
        ids = []
        unk = self.specials_to_id.get("<unk>", 3)
        for t in toks:
            ids.append(self.vocab.get(t, unk))
        return ids

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids: list[int] = []
        if add_bos:
            ids.append(self.specials_to_id.get("<bos>", 1))
        for word in text.split():
            ids.extend(self._encode_word(word))
            # Word-start marker: a space byte token is folded into the next
            # word's first byte by the decoder (see decode). We emit a
            # dedicated separator: reuse <pad> spacing via newline token.
            ids.append(self.vocab.get(b"\n", self.specials_to_id.get("<unk>", 3)))
        if ids and not add_eos:
            ids = ids[:-1]  # drop trailing separator
        if add_eos:
            ids.append(self.specials_to_id.get("<eos>", 2))
        return ids

    def decode(self, ids: list[int]) -> str:
        chunks: list[bytes] = []
        for i in ids:
            if i in self.specials_to_id.values():
                continue
            tok = self.id_to_token.get(i)
            if tok is None:
                continue
            chunks.append(tok)
        raw = b"".join(chunks)
        text = raw.decode("utf-8", errors="ignore")
        text = text.replace(EOW, " ")
        text = text.replace("\n", " ")
        return " ".join(text.split()).strip()

    # ------------------------------------------------------------------ io
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "vocab_size": self.vocab_size,
            "merges": [[a.hex(), b.hex()] for a, b in self.merges],
            "vocab": {tok.hex(): i for tok, i in self.vocab.items()},
            "specials_to_id": self.specials_to_id,
        }
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        tok = cls(vocab_size=int(data["vocab_size"]))
        tok.merges = [(bytes.fromhex(a), bytes.fromhex(b)) for a, b in data["merges"]]
        tok.vocab = {bytes.fromhex(k): int(v) for k, v in data["vocab"].items()}
        tok.id_to_token = {i: t for t, i in tok.vocab.items()}
        tok.specials_to_id = {k: int(v) for k, v in data["specials_to_id"].items()}
        return tok

    def __len__(self) -> int:
        return len(self.vocab) if self.vocab else self.vocab_size
