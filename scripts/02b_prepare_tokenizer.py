"""Step 2B: Train SentencePiece BPE-256 tokenizer, Soft Lexicon Trie, and Global CMVN stats."""

from __future__ import annotations

import argparse
from pathlib import Path

from light_asr.audio.frontend import AudioFrontendConfig, compute_global_cmvn
from light_asr.data.manifest import read_manifest
from light_asr.data.tokenizer import VietnameseBPETokenizer, normalize_vietnamese_text
from light_asr.decoding.trie import SoftLexiconTrie


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, help="Labeled JSONL manifest")
    ap.add_argument("--out-dir", default="assets/tokenizer")
    ap.add_argument("--vocab-size", type=int, default=256)
    ap.add_argument("--cmvn-utts", type=int, default=3000)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    entries = read_manifest(args.manifest)
    corpus_txt = out_dir / "corpus_vi_nfc.txt"
    # Exclude bare single-letter consonants (e.g., 'b', 'c', 't') that are not valid VN syllables
    _invalid_single_chars = set("bcdfghjklmnpqrstvwxzđ")
    syllables: set[str] = set()
    with open(corpus_txt, "w", encoding="utf-8") as f:
        for e in entries:
            norm = normalize_vietnamese_text(e.text)
            if norm:
                f.write(norm + "\n")
                for w in norm.split():
                    if len(w) > 1 or w not in _invalid_single_chars:
                        syllables.add(w)

    tok = VietnameseBPETokenizer.train(
        corpus_paths=[corpus_txt],
        model_prefix=out_dir / f"vi_bpe_{args.vocab_size}",
        vocab_size=args.vocab_size,
    )
    tok.export_vocab_txt(out_dir / f"vi_bpe_{args.vocab_size}.vocab.txt")

    trie = SoftLexiconTrie(words=sorted(syllables), include_loanwords=True)
    trie.save_txt(out_dir / "soft_lexicon_vi.txt")

    mean, std = compute_global_cmvn(
        [e.audio_path for e in entries],
        cfg=AudioFrontendConfig(),
        max_utts=args.cmvn_utts,
        save_path=str(out_dir / "cmvn.npz"),
    )
    print(
        f"Assets ready: vocab_size={tok.vocab_size}, lexicon_words={len(trie.vocab_set)}, "
        f"cmvn_mean=[{mean.min():.2f}, {mean.max():.2f}], cmvn_std=[{std.min():.2f}, {std.max():.2f}] "
        f"-> {out_dir}"
    )


if __name__ == "__main__":
    main()
