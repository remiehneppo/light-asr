"""Tests for Vietnamese Tokenizer NFC, saw_blank CTC collapse, Soft Trie, ContextGraph & ITN."""

from __future__ import annotations

import numpy as np

from light_asr.data.tokenizer import VIETNAMESE_ALPHABET_NFC, normalize_vietnamese_text
from light_asr.decoding.beam_search import DecoderConfig, StreamingCTCPrefixBeamDecoder
from light_asr.decoding.context_graph import ContextGraph
from light_asr.decoding.itn_vi import apply_vietnamese_itn, parse_vietnamese_int
from light_asr.decoding.trie import SoftLexiconTrie


def test_vietnamese_nfc_alphabet_exact_count():
    # Exact 89 Vietnamese NFC lowercase letters + 4 foreign (f, j, w, z) = 93 unique letters
    assert len(VIETNAMESE_ALPHABET_NFC) == 93
    assert len(set(VIETNAMESE_ALPHABET_NFC)) == 93
    for ch in "fjwz":
        assert ch in VIETNAMESE_ALPHABET_NFC
    # Tone placement normalization
    assert normalize_vietnamese_text("Hòa bình và Thúy Kiều, mở Wi-Fi!") == "hoà bình và thuý kiều mở wi fi"


def test_blank_skipping_preserves_saw_blank_for_repeated_tokens():
    """Skipping blank frames (P(blank) > 0.98) MUST preserve `saw_blank` so repeated tokens
    like [tok_a, blank, blank, tok_a] decode as 'aa', NOT collapsed into 'a'!
    """
    vocab = ["<blank>", "<unk>", "\u2581a", "a", "\u2581b"]
    dec = StreamingCTCPrefixBeamDecoder(
        id_to_piece=vocab,
        cfg=DecoderConfig(beam_width=6, blank_skip_prob=0.95, blank_bias=0.0),
    )

    def _one_hot(idx: int, hi: float = 12.0) -> np.ndarray:
        v = np.full(len(vocab), -4.0, dtype=np.float32)
        v[idx] = hi
        return v

    # Frame 0: '▁a', Frame 1-2: strong blanks (>0.999 skipped!), Frame 3: '▁a' again -> "a a"
    frames = np.stack([_one_hot(2), _one_hot(0), _one_hot(0), _one_hot(2)], axis=0)
    dec.decode_chunk(frames)
    assert dec.finalize() == "a a"


def test_soft_trie_keeps_loanwords_and_oov():
    trie = SoftLexiconTrie(words=["mở", "kết", "nối", "đèn"], include_loanwords=True)
    assert trie.word_penalty("zalo") == 0.0
    assert trie.word_penalty("wifi") == 0.0
    assert trie.word_penalty("mở") == 0.0
    # Unseen proper name gets finite OOV penalty (not hard-blocked!)
    assert trie.word_penalty("kevin", oov_penalty=-2.5) == -2.5


def test_context_graph_failure_link_rollback():
    cg = ContextGraph(default_score=3.0)
    cg.build([("bật đèn phòng khách", 4.0)])

    # Partial match "bật" (+1.0), "đèn" (+1.0), then diverges to "pin" -> MUST roll back -2.0!
    st = cg.root
    d1, st = cg.forward_one_step(st, "bật")
    d2, st = cg.forward_one_step(st, "đèn")
    d3, st = cg.forward_one_step(st, "pin")
    assert abs((d1 + d2 + d3) - 0.0) < 1e-6, f"Expected full rollback to 0, got {d1+d2+d3}"

    # Complete match earns exact +4.0
    st = cg.root
    total = 0.0
    for w in ["bật", "đèn", "phòng", "khách"]:
        d, st = cg.forward_one_step(st, w)
        total += d
    assert abs(total - 4.0) < 1e-6


def test_vietnamese_itn_context_safe():
    assert parse_vietnamese_int("hai mốt") == 21
    assert parse_vietnamese_int("bốn lăm") == 45
    assert parse_vietnamese_int("một trăm lẻ năm") == 105
    assert parse_vietnamese_int("hai nghìn không trăm hai mươi sáu") == 2026

    assert (
        apply_vietnamese_itn("ngày mười sáu tháng mười một năm hai nghìn không trăm hai mươi sáu")
        == "ngày 16/11/2026"
    )
    assert (
        apply_vietnamese_itn("ngày năm tháng năm năm hai nghìn không trăm hai mươi sáu")
        == "ngày 05/05/2026"
    )
    assert apply_vietnamese_itn("bảy giờ kém mười lăm") == "6:45"
    assert apply_vietnamese_itn("tám giờ rưỡi") == "8:30"
    assert apply_vietnamese_itn("đặt điều hoà hai mươi lăm độ xê") == "đặt điều hoà 25°C"
    assert apply_vietnamese_itn("độ sáng năm mươi phần trăm") == "độ sáng 50%"
    assert (
        apply_vietnamese_itn("số không chín tám bảy sáu năm bốn ba hai một")
        == "số 0987654321"
    )
    # Context-safe guard: do NOT corrupt ordinary phrases
    assert apply_vietnamese_itn("mua một cái bàn vào thứ hai") == "mua một cái bàn vào thứ hai"


def test_beam_search_kenlm_rescored_and_no_unwanted_wib():
    """Verify KenLM integration (including EOS scoring) flips close acoustic homophones."""

    class _MockKenLM:
        def BeginSentenceWrite(self, state):
            pass

        def BaseScore(self, in_state, word, out_state):
            scores = {"hy": -0.5, "hình": -3.5, "sinh": -0.4, "</s>": -0.2}
            return scores.get(word, -4.0)

    # Also test that without KenLM, word_insertion_bonus is NOT applied
    vocab = ["<blank>", "<unk>", "\u2581hy", "\u2581hình", "\u2581sinh"]
    dec_no_lm = StreamingCTCPrefixBeamDecoder(
        id_to_piece=vocab,
        cfg=DecoderConfig(beam_width=6, blank_bias=0.0, word_insertion_bonus=1.0),
    )
    delta, _, _ = dec_no_lm._score_completed_syllable(dec_no_lm._beams[()], "hy")
    assert delta == 0.0

    # With KenLM mock (when kenlm package is available), 'hy sinh' must beat slightly higher-acoustic 'hình sinh'
    try:
        import kenlm  # noqa: F401
    except ImportError:
        return

    dec_lm = StreamingCTCPrefixBeamDecoder(
        id_to_piece=vocab,
        cfg=DecoderConfig(beam_width=6, blank_bias=0.0, lm_weight=0.5, word_insertion_bonus=0.5),
        kenlm_model=_MockKenLM(),
    )
    f0 = np.array([-4.0, -4.0, 2.0, 2.3, -4.0], dtype=np.float32)  # 'hình' slightly > 'hy'
    f1 = np.array([5.0, -4.0, -4.0, -4.0, -4.0], dtype=np.float32)  # blank
    f2 = np.array([-4.0, -4.0, -4.0, -4.0, 4.0], dtype=np.float32)  # 'sinh'
    dec_lm.decode_chunk(np.stack([f0, f1, f2], axis=0))
    assert dec_lm.finalize() == "hy sinh"
