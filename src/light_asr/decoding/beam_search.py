"""Streaming CTC Prefix Beam Search with:
  - INT8/Float Blank Frame Skipping that strictly preserves `saw_blank` (no CTC collapse bugs!)
  - Blank Logit Calibration (`blank_bias`) for INT8 quantized CTC models
  - Beam Width K=12-16 + Top-M Acoustic Pruning + Beam Threshold Pruning
  - Soft Lexicon Prefix Trie (VN syllables + loanwords + OOV escape path)
  - Optional Syllable-level 3-gram KenLM
  - Aho-Corasick ContextGraph with Failure Rollback
  - Local Agreement prefix stabilization (prevents Vietnamese tone flickering in partial output)
  - 3-Rule Hybrid Endpointing (VAD silence + CTC consecutive blanks + max utterance duration)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from light_asr.decoding.context_graph import ContextGraph, ContextNode
from light_asr.decoding.trie import SoftLexiconTrie

NEG_INF = -1e30


def _log_add(a: float, b: float) -> float:
    if a <= NEG_INF / 2:
        return b
    if b <= NEG_INF / 2:
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


@dataclass
class DecoderConfig:
    beam_width: int = 14
    top_m_tokens: int = 8
    beam_threshold: float = 7.0
    blank_id: int = 0
    blank_skip_prob: float = 0.98
    blank_bias: float = 0.0
    lm_weight: float = 0.45
    word_insertion_bonus: float = 2.8  # Applied ONLY when KenLM is active (offsets lm_weight * avg logP)
    oov_penalty: float = -0.8
    oov_prefix_penalty: float = 0.0
    local_agreement_n: int = 2
    # Hybrid Endpointing 3 rules
    rule1_silence_sec: float = 1.3
    rule2_silence_sec: float = 0.55
    rule2_blank_frames: int = 15
    rule3_max_utterance_sec: float = 18.0
    frame_shift_sec: float = 0.04  # 25Hz


@dataclass
class EndpointState:
    utterance_sec: float = 0.0
    trailing_vad_silence_sec: float = 0.0
    trailing_blank_frames: int = 0
    has_decoded_text: bool = False

    def should_endpoint(self, cfg: DecoderConfig) -> bool:
        if self.utterance_sec >= cfg.rule3_max_utterance_sec:
            return True
        if not self.has_decoded_text:
            return self.trailing_vad_silence_sec >= cfg.rule1_silence_sec
        return (
            self.trailing_vad_silence_sec >= cfg.rule2_silence_sec
            or self.trailing_blank_frames >= cfg.rule2_blank_frames
        )


@dataclass
class _BeamEntry:
    pb: float = NEG_INF      # log-prob ending in blank
    pnb: float = NEG_INF     # log-prob ending in non-blank
    lm_score: float = 0.0    # accumulated KenLM + Soft Trie + ContextGraph score
    ctx_node: ContextNode | None = None
    last_lm_state: Any = None
    scored_words: int = 0

    @property
    def acoustic_total(self) -> float:
        return _log_add(self.pb, self.pnb)

    @property
    def total_score(self) -> float:
        return self.acoustic_total + self.lm_score


class StreamingCTCPrefixBeamDecoder:
    """Production reference CTC Prefix Beam Decoder for Vietnamese BPE-256."""

    def __init__(
        self,
        id_to_piece: list[str],
        cfg: DecoderConfig | None = None,
        trie: SoftLexiconTrie | None = None,
        context_graph: ContextGraph | None = None,
        kenlm_model: Any = None,
    ) -> None:
        self.id_to_piece = id_to_piece
        self.vocab_size = len(id_to_piece)
        self.cfg = cfg or DecoderConfig()
        self.trie = trie
        self.context_graph = context_graph
        self.kenlm = kenlm_model
        # Precompute logit gap threshold for fast blank skipping: P(blank) > p => z_b - logsumexp > ln(p/(1-p))
        p = min(0.9999, max(0.5, self.cfg.blank_skip_prob))
        self._blank_skip_margin = math.log(p / (1.0 - p))
        self.reset()

    def reset(self) -> None:
        root_ctx = self.context_graph.root if self.context_graph is not None else None
        init_lm = None
        if self.kenlm is not None:
            import kenlm

            init_lm = kenlm.State()
            self.kenlm.BeginSentenceWrite(init_lm)

        self._beams: dict[tuple[int, ...], _BeamEntry] = {
            (): _BeamEntry(pb=0.0, pnb=NEG_INF, lm_score=0.0, ctx_node=root_ctx, last_lm_state=init_lm)
        }
        self._pending_blank = False
        self._prev_hyp_words: list[str] = []
        self._stable_runs: list[int] = []
        self._committed_words: list[str] = []
        self.endpoint = EndpointState()

    def _pieces_to_text(self, prefix: tuple[int, ...]) -> str:
        # SentencePiece uses U+2581 ('▁') for word boundaries
        raw = "".join(self.id_to_piece[i] for i in prefix)
        return raw.replace("\u2581", " ").strip()

    def _score_completed_syllable(
        self, entry: _BeamEntry, syllable: str
    ) -> tuple[float, Any, ContextNode | None]:
        delta = 0.0
        if self.trie is not None:
            delta += self.trie.word_penalty(syllable, oov_penalty=self.cfg.oov_penalty)

        next_lm = entry.last_lm_state
        if self.kenlm is not None and next_lm is not None:
            import kenlm

            out_state = kenlm.State()
            # KenLM returns log10 probability -> convert to natural log
            lm_ll = self.kenlm.BaseScore(next_lm, syllable, out_state) * math.log(10.0)
            delta += self.cfg.lm_weight * lm_ll + self.cfg.word_insertion_bonus
            next_lm = out_state

        next_ctx = entry.ctx_node
        if self.context_graph is not None and next_ctx is not None:
            ctx_delta, next_ctx = self.context_graph.forward_one_step(next_ctx, syllable)
            delta += ctx_delta

        return delta, next_lm, next_ctx

    def _flush_pending_blank(self) -> None:
        """Apply collapsed blank transition so consecutive identical tokens NEVER merge erroneously."""
        if not self._pending_blank:
            return
        for entry in self._beams.values():
            entry.pb = _log_add(entry.pb, entry.pnb)
            entry.pnb = NEG_INF
        self._pending_blank = False

    def decode_frame_int8(
        self,
        logits_int8: np.ndarray,
        scale: float,
        zero_point: int = 0,
        vad_is_speech: bool = True,
    ) -> None:
        """Fast INT8 path: skip blank frames BEFORE dequantization/softmax while keeping saw_blank."""
        b_id = self.cfg.blank_id
        z_blank = int(logits_int8[b_id])
        # Find max non-blank integer logit
        if b_id == 0:
            z_max_nb = int(logits_int8[1:].max())
        else:
            z_max_nb = int(max(logits_int8[:b_id].max(), logits_int8[b_id + 1 :].max()))

        # Conservative upper bound: logsumexp(non_blank) <= max_nb + ln(V - 1)
        margin_float = (z_blank - z_max_nb) * scale + self.cfg.blank_bias - math.log(self.vocab_size - 1)
        if margin_float > self._blank_skip_margin:
            self._pending_blank = True
            self.endpoint.utterance_sec += self.cfg.frame_shift_sec
            self.endpoint.trailing_blank_frames += 1
            if not vad_is_speech:
                self.endpoint.trailing_vad_silence_sec += self.cfg.frame_shift_sec
            else:
                self.endpoint.trailing_vad_silence_sec = 0.0
            return

        logits_fp32 = (logits_int8.astype(np.float32) - zero_point) * scale
        self.decode_frame(logits_fp32, vad_is_speech=vad_is_speech)

    def decode_frame(self, logits: np.ndarray, vad_is_speech: bool = True) -> None:
        """Advance streaming CTC prefix beam search by 1 frame (logits [V])."""
        c = self.cfg
        self.endpoint.utterance_sec += c.frame_shift_sec
        if not vad_is_speech:
            self.endpoint.trailing_vad_silence_sec += c.frame_shift_sec
        else:
            self.endpoint.trailing_vad_silence_sec = 0.0

        # Apply blank logit calibration
        adj = logits.astype(np.float64).copy()
        adj[c.blank_id] += c.blank_bias

        # Stable log-softmax
        m = float(adj.max())
        lse = m + math.log(float(np.exp(adj - m).sum()))
        log_probs = adj - lse
        p_blank = math.exp(float(log_probs[c.blank_id]))

        # Fast blank skipping (strictly preserving saw_blank!)
        if p_blank >= c.blank_skip_prob:
            self._pending_blank = True
            self.endpoint.trailing_blank_frames += 1
            return

        self.endpoint.trailing_blank_frames = 0
        self._flush_pending_blank()

        # Select Top-M acoustic tokens (always including blank_id)
        top_m = min(c.top_m_tokens, self.vocab_size)
        top_ids = np.argpartition(log_probs, -top_m)[-top_m:]
        cand_tokens = [int(i) for i in top_ids if int(i) != c.blank_id]
        lp_blank = float(log_probs[c.blank_id])

        next_beams: dict[tuple[int, ...], _BeamEntry] = {}

        def _get_or_init(
            key: tuple[int, ...],
            lm_score: float,
            ctx_node: ContextNode | None,
            lm_state: Any,
            scored_words: int,
        ) -> _BeamEntry:
            ent = next_beams.get(key)
            if ent is None:
                ent = _BeamEntry(
                    lm_score=lm_score,
                    ctx_node=ctx_node,
                    last_lm_state=lm_state,
                    scored_words=scored_words,
                )
                next_beams[key] = ent
            return ent

        for prefix, entry in self._beams.items():
            # 1. Extend with blank
            ent_b = _get_or_init(
                prefix, entry.lm_score, entry.ctx_node, entry.last_lm_state, entry.scored_words
            )
            ent_b.pb = _log_add(ent_b.pb, entry.acoustic_total + lp_blank)

            last_tok = prefix[-1] if prefix else -1
            for tok in cand_tokens:
                lp = float(log_probs[tok])
                if tok == last_tok:
                    # Stay on same prefix (from non-blank)
                    ent_same = _get_or_init(
                        prefix, entry.lm_score, entry.ctx_node, entry.last_lm_state, entry.scored_words
                    )
                    ent_same.pnb = _log_add(ent_same.pnb, entry.pnb + lp)

                    # Emit repeated token ONLY via previous blank!
                    if entry.pb > NEG_INF / 2:
                        new_pref = prefix + (tok,)
                        new_lm, new_state, new_ctx, new_sw = self._eval_extension(
                            prefix, new_pref, tok, entry
                        )
                        ent_rep = _get_or_init(new_pref, new_lm, new_ctx, new_state, new_sw)
                        ent_rep.pnb = _log_add(ent_rep.pnb, entry.pb + lp)
                else:
                    new_pref = prefix + (tok,)
                    new_lm, new_state, new_ctx, new_sw = self._eval_extension(
                        prefix, new_pref, tok, entry
                    )
                    ent_new = _get_or_init(new_pref, new_lm, new_ctx, new_state, new_sw)
                    ent_new.pnb = _log_add(ent_new.pnb, entry.acoustic_total + lp)

        # Prune by beam_width and beam_threshold
        ranked = sorted(next_beams.items(), key=lambda kv: kv[1].total_score, reverse=True)
        if ranked:
            best_score = ranked[0][1].total_score
            cutoff = best_score - c.beam_threshold
            pruned = [kv for kv in ranked[: c.beam_width] if kv[1].total_score >= cutoff]
            self._beams = dict(pruned)
            best_txt = self._pieces_to_text(ranked[0][0])
            if best_txt:
                self.endpoint.has_decoded_text = True

    def _eval_extension(
        self,
        old_prefix: tuple[int, ...],
        new_prefix: tuple[int, ...],
        new_tok: int,
        entry: _BeamEntry,
    ) -> tuple[float, Any, ContextNode | None, int]:
        """Score newly completed syllable when a SentencePiece word-boundary ('▁') arrives."""
        piece = self.id_to_piece[new_tok]
        lm_score = entry.lm_score
        lm_state = entry.last_lm_state
        ctx_node = entry.ctx_node
        scored_words = entry.scored_words

        # A new word begins with '▁' -> previous word (if any) is now complete!
        if piece.startswith("\u2581") and old_prefix:
            old_words = self._pieces_to_text(old_prefix).split()
            if len(old_words) > scored_words:
                completed_word = old_words[-1]
                delta, lm_state, ctx_node = self._score_completed_syllable(entry, completed_word)
                lm_score += delta
                scored_words = len(old_words)
        elif self.trie is not None and self.cfg.oov_prefix_penalty < 0.0:
            # Optional prefix guidance only when explicitly enabled
            cur_words = self._pieces_to_text(new_prefix).split()
            if cur_words:
                lm_score += self.trie.prefix_penalty(
                    cur_words[-1], oov_prefix_penalty=self.cfg.oov_prefix_penalty
                ) * 0.1

        return lm_score, lm_state, ctx_node, scored_words

    def decode_chunk(
        self, logits_chunk: np.ndarray, vad_is_speech: bool = True
    ) -> dict[str, Any]:
        """Decode [T, V] chunk and update Local Agreement committed/partial hypotheses."""
        for t in range(logits_chunk.shape[0]):
            self.decode_frame(logits_chunk[t], vad_is_speech=vad_is_speech)

        best_pref = max(self._beams.items(), key=lambda kv: kv[1].total_score)[0]
        full_text = self._pieces_to_text(best_pref)
        words = full_text.split()

        # Local Agreement: commit prefix words that remained unchanged for local_agreement_n chunks
        n_req = self.cfg.local_agreement_n
        common_len = 0
        for a, b in zip(self._prev_hyp_words, words):
            if a == b:
                common_len += 1
            else:
                break

        new_runs = []
        for i in range(len(words)):
            if i < common_len and i < len(self._stable_runs):
                new_runs.append(self._stable_runs[i] + 1)
            else:
                new_runs.append(1)

        commit_len = len(self._committed_words)
        # Never commit the very last trailing word until the next word starts (prevents tone flicker)
        max_committable = max(0, len(words) - 1)
        while commit_len < max_committable and new_runs[commit_len] >= n_req:
            self._committed_words.append(words[commit_len])
            commit_len += 1

        self._prev_hyp_words = words
        self._stable_runs = new_runs

        return {
            "committed_text": " ".join(self._committed_words),
            "partial_text": " ".join(words[len(self._committed_words) :]),
            "full_text": full_text,
            "endpoint": self.endpoint.should_endpoint(self.cfg),
        }

    def finalize(self) -> str:
        """Score final syllable, apply EOS KenLM & ContextGraph rollback, return best transcript."""
        best_score = NEG_INF
        best_text = ""
        for prefix, entry in self._beams.items():
            text = self._pieces_to_text(prefix)
            words = text.split()
            score = entry.total_score
            lm_state = entry.last_lm_state
            ctx_node = entry.ctx_node
            if len(words) > entry.scored_words:
                delta, lm_state, ctx_node = self._score_completed_syllable(entry, words[-1])
                score += delta
            if self.kenlm is not None and lm_state is not None and words:
                import kenlm

                end_state = kenlm.State()
                eos_ll = self.kenlm.BaseScore(lm_state, "</s>", end_state) * math.log(10.0)
                score += self.cfg.lm_weight * eos_ll
            if self.context_graph is not None and ctx_node is not None:
                score += self.context_graph.finalize(ctx_node)
            if score > best_score:
                best_score = score
                best_text = text
        return best_text
