"""Soft Lexicon Prefix Trie (Vietnamese syllables + common loanwords + OOV escape path).

Unlike a hard Trie that corrupts loanwords (e.g., "wifi", "zalo", "bluetooth"), this Soft Trie:
  - Scores valid syllables / loanwords with 0 penalty.
  - Allows an explicit OOV escape path with a tunable `oov_penalty` so proper nouns and
    unseen foreign words still survive beam search when acoustic confidence is strong.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from light_asr.data.tokenizer import normalize_vietnamese_text

# Built-in seed of common Vietnamese IoT/tech loanwords preserved alongside Vietnamese syllables
DEFAULT_LOANWORDS: tuple[str, ...] = (
    "wifi", "zalo", "facebook", "youtube", "bluetooth", "google", "app", "ok", "okay",
    "zoom", "tiktok", "shopee", "lazada", "grab", "gmail", "wifi", "camera", "sensor",
    "led", "usb", "hdmi", "tv", "radio", "video", "audio", "podcast", "mail", "chat",
    "link", "web", "file", "pdf", "excel", "word", "code", "ai", "iot", "smart",
    "home", "light", "fan", "ac", "mode", "auto", "manual", "start", "stop", "reset",
    "menu", "setting", "volume", "mute", "pause", "play", "next", "back", "cancel",
    "confirm", "admin", "user", "login", "logout", "password", "otp", "pin", "sim",
    "gps", "sms", "call", "vip", "pro", "max", "mini", "plus", "ultra", "lite",
    "iphone", "ipad", "android", "samsung", "xiaomi", "oppo", "apple", "windows",
    "linux", "mac", "laptop", "pc", "cpu", "gpu", "ram", "ssd", "router", "modem",
)


@dataclass
class TrieNode:
    children: dict[str, TrieNode] = field(default_factory=dict)
    is_word: bool = False


class SoftLexiconTrie:
    """Character-level prefix Trie supporting Vietnamese syllables + loanwords + OOV penalty."""

    def __init__(self, words: list[str] | None = None, include_loanwords: bool = True) -> None:
        self.root = TrieNode()
        self.vocab_set: set[str] = set()
        if include_loanwords:
            for w in DEFAULT_LOANWORDS:
                self.insert(w)
        if words:
            for w in words:
                self.insert(w)

    def insert(self, word: str) -> None:
        w = normalize_vietnamese_text(word)
        if not w or " " in w:
            return
        self.vocab_set.add(w)
        node = self.root
        for ch in w:
            nxt = node.children.get(ch)
            if nxt is None:
                nxt = TrieNode()
                node.children[ch] = nxt
            node = nxt
        node.is_word = True

    def is_valid_prefix(self, prefix: str) -> bool:
        node = self.root
        for ch in prefix:
            node = node.children.get(ch)
            if node is None:
                return False
        return True

    def is_valid_word(self, word: str) -> bool:
        return word in self.vocab_set

    def word_penalty(self, word: str, oov_penalty: float = -2.5) -> float:
        """Return 0.0 for in-lexicon syllables/loanwords, or oov_penalty for OOV words."""
        if not self.vocab_set:
            return 0.0
        return 0.0 if word in self.vocab_set else oov_penalty

    def prefix_penalty(self, prefix: str, oov_prefix_penalty: float = -0.35) -> float:
        if not self.vocab_set or not prefix:
            return 0.0
        return 0.0 if self.is_valid_prefix(prefix) else oov_prefix_penalty

    @classmethod
    def from_file(cls, path: str | Path, include_loanwords: bool = True) -> SoftLexiconTrie:
        words: list[str] = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                tok = line.strip().split()
                if tok:
                    words.append(tok[0])
        return cls(words=words, include_loanwords=include_loanwords)

    def save_txt(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.writelines(w + "\n" for w in sorted(self.vocab_set))
