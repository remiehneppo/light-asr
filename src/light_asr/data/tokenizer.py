"""Strict NFC Vietnamese text normalizer and SentencePiece BPE-256 tokenizer.

Fixes the linguistics & CTC ambiguity issues of the v2 manual 128-token design:
  - Exact Vietnamese NFC lowercase set: 29 base letters + 60 accented vowels (12 x 5) = 89 letters
  - Explicitly includes foreign letters (f, j, w, z) for modern Vietnamese / IoT loanwords
  - Standardizes Vietnamese tone placement (old/new style -> consistent modern style)
  - SentencePiece BPE-256 (0=<blank>, 1=<unk>, 2..255 subwords) aligned to RKNPU2 multiples of 32
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import sentencepiece as spm

# Exact 89 Vietnamese NFC lowercase letters + 4 foreign letters (f, j, w, z) = 93 letters
_BASE_CONSONANTS = "bcdđghklmnpqrstvx"
_FOREIGN_LETTERS = "fjwz"
_VOWEL_GROUPS = [
    "aáàảãạ",
    "ăắằẳẵặ",
    "âấầẩẫậ",
    "eéèẻẽẹ",
    "êếềểễệ",
    "iíìỉĩị",
    "oóòỏõọ",
    "ôốồổỗộ",
    "ơớờởỡợ",
    "uúùủũụ",
    "ưứừửữự",
    "yýỳỷỹỵ",
]
VIETNAMESE_ALPHABET_NFC: str = (
    _BASE_CONSONANTS + _FOREIGN_LETTERS + "".join(_VOWEL_GROUPS)
)
_ALLOWED_CHARS = set(VIETNAMESE_ALPHABET_NFC + " ")

# Normalize old-style Vietnamese tone placement to consistent modern orthography
_TONE_NORM_RULES: list[tuple[str, str]] = [
    ("òa", "oà"), ("óa", "oá"), ("ỏa", "oả"), ("õa", "oã"), ("ọa", "oạ"),
    ("òe", "oè"), ("óe", "oé"), ("ỏe", "oẻ"), ("õe", "oẽ"), ("ọe", "oẹ"),
    ("ùy", "uỳ"), ("úy", "uý"), ("ủy", "uỷ"), ("ũy", "uỹ"), ("ụy", "uỵ"),
]


def normalize_vietnamese_text(text: str) -> str:
    """Normalize text to strict NFC lowercase Vietnamese + f/j/w/z with single spaces."""
    s = unicodedata.normalize("NFC", text).lower()
    for old, new in _TONE_NORM_RULES:
        s = s.replace(old, new)
    # Strip punctuation/symbols to space
    chars = [ch if ch in _ALLOWED_CHARS else " " for ch in s]
    return re.sub(r"\s+", " ", "".join(chars)).strip()


class VietnameseBPETokenizer:
    """SentencePiece BPE-256 wrapper reserving ID 0 for CTC <blank>."""

    BLANK_ID = 0
    UNK_ID = 1

    def __init__(self, model_path: str | Path) -> None:
        self.model_path = Path(model_path)
        self.sp = spm.SentencePieceProcessor()
        self.sp.load(str(self.model_path))

    @property
    def vocab_size(self) -> int:
        return int(self.sp.get_piece_size())

    def encode(self, text: str) -> list[int]:
        norm = normalize_vietnamese_text(text)
        if not norm:
            return []
        return list(self.sp.encode(norm, out_type=int))

    def decode(self, ids: list[int]) -> str:
        clean = [i for i in ids if i != self.BLANK_ID]
        return str(self.sp.decode(clean)).strip()

    def id_to_piece(self, idx: int) -> str:
        if idx == self.BLANK_ID:
            return "<blank>"
        return str(self.sp.id_to_piece(idx))

    def export_vocab_txt(self, out_path: str | Path) -> None:
        """Export flat vocab file (`id<TAB>piece`) for C++ runtime."""
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            for i in range(self.vocab_size):
                f.write(f"{i}\t{self.id_to_piece(i)}\n")

    @classmethod
    def train(
        cls,
        corpus_paths: list[str | Path],
        model_prefix: str | Path,
        vocab_size: int = 256,
        character_coverage: float = 1.0,
    ) -> "VietnameseBPETokenizer":
        """Train SentencePiece BPE with ID 0=<blank>, ID 1=<unk> and full VN NFC alphabet."""
        prefix = Path(model_prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)

        # Write normalized temp corpus guaranteeing full Vietnamese + fjwz alphabet presence
        norm_corpus = prefix.with_suffix(".norm_corpus.txt")
        with open(norm_corpus, "w", encoding="utf-8") as out:
            # Seed alphabet coverage so every VN NFC char & f/j/w/z gets a token
            for ch in VIETNAMESE_ALPHABET_NFC:
                out.write(f"{ch}\n")
            for p in corpus_paths:
                with open(p, "r", encoding="utf-8") as src:
                    for line in src:
                        n = normalize_vietnamese_text(line)
                        if n:
                            out.write(n + "\n")

        spm.SentencePieceTrainer.train(
            input=str(norm_corpus),
            model_prefix=str(prefix),
            model_type="bpe",
            vocab_size=vocab_size,
            character_coverage=character_coverage,
            pad_id=cls.BLANK_ID,
            pad_piece="<blank>",
            unk_id=cls.UNK_ID,
            bos_id=-1,
            eos_id=-1,
            byte_fallback=False,
            split_by_whitespace=True,
            add_dummy_prefix=True,
            max_sentencepiece_length=6,
            user_defined_symbols=[],
        )
        return cls(prefix.with_suffix(".model"))
