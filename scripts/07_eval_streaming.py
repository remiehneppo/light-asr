"""Phase 3 Evaluation: Streaming WER, RTF, and sample predictions on x86 ONNX Runtime."""

from __future__ import annotations

import argparse
import time

import jiwer
import numpy as np
import onnxruntime as ort

from light_asr.audio.frontend import (
    AudioFrontendConfig,
    IncrementalMelExtractor,
    StreamingAudioFrontend,
    load_cmvn,
)
from light_asr.data.manifest import read_manifest
from light_asr.data.segment_audio import load_audio_16k_mono
from light_asr.data.tokenizer import VietnameseBPETokenizer, normalize_vietnamese_text
from light_asr.decoding.beam_search import DecoderConfig, StreamingCTCPrefixBeamDecoder
from light_asr.decoding.context_graph import ContextGraph
from light_asr.decoding.itn_vi import apply_vietnamese_itn
from light_asr.decoding.trie import SoftLexiconTrie


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--cmvn", default=None)
    ap.add_argument("--lexicon", default=None)
    ap.add_argument("--kenlm", default=None, help="Path to KenLM .bin/.arpa 3-gram model")
    ap.add_argument("--mode", choices=["beam", "greedy"], default="beam")
    ap.add_argument("--beam-width", type=int, default=14)
    ap.add_argument("--lm-weight", type=float, default=0.45)
    ap.add_argument("--word-bonus", type=float, default=2.8)
    ap.add_argument("--oov-penalty", type=float, default=-0.8)
    ap.add_argument("--blank-bias", type=float, default=0.0)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--hotwords", nargs="*", default=[])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--apply-itn", action="store_true")
    ap.add_argument("--show-samples", type=int, default=5)
    args = ap.parse_args()

    tok = VietnameseBPETokenizer(args.tokenizer)
    id_to_piece = [tok.id_to_piece(i) for i in range(tok.vocab_size)]
    trie = SoftLexiconTrie.from_file(args.lexicon) if args.lexicon else None
    kenlm_model = None
    if args.kenlm:
        import kenlm

        kenlm_model = kenlm.Model(args.kenlm)

    ctx = ContextGraph(default_score=2.0)
    if args.hotwords:
        ctx.build(args.hotwords)

    dec_cfg = DecoderConfig(
        beam_width=args.beam_width,
        lm_weight=args.lm_weight,
        word_insertion_bonus=args.word_bonus,
        oov_penalty=args.oov_penalty,
        blank_bias=args.blank_bias,
    )

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = args.threads
    sess = ort.InferenceSession(args.onnx, opts, providers=["CPUExecutionProvider"])
    state_shape = sess.get_inputs()[1].shape

    cmvn_mean, cmvn_std = load_cmvn(args.cmvn)
    fe = StreamingAudioFrontend(AudioFrontendConfig(), cmvn_mean=cmvn_mean, cmvn_std=cmvn_std)
    entries = read_manifest(args.manifest, max_items=args.max_samples)

    refs: list[str] = []
    hyps: list[str] = []
    total_audio_sec = 0.0
    total_proc_sec = 0.0

    for entry in entries:
        wav = load_audio_16k_mono(entry.audio_path)
        total_audio_sec += len(wav) / 16000.0

        inc = IncrementalMelExtractor(fe)
        dec = StreamingCTCPrefixBeamDecoder(
            id_to_piece=id_to_piece,
            cfg=dec_cfg,
            trie=trie,
            context_graph=ctx if args.hotwords else None,
            kenlm_model=kenlm_model,
        )
        state = np.zeros(state_shape, dtype=np.float32)

        t0 = time.perf_counter()
        mel_all = inc.push_pcm(wav)
        mel_padded = np.pad(mel_all, ((0, 0), (3, 8 + 16)), mode="constant")
        pos = 0
        greedy_ids: list[int] = []
        prev_id = -1
        while pos + 27 <= mel_padded.shape[1]:
            chunk = mel_padded[:, pos : pos + 27][None, None, :, :].astype(np.float32)
            logits, state = sess.run(["logits", "state_out"], {"mel_chunk": chunk, "state_in": state})
            frame_logits = logits[0, :, 0, :].T  # [4, V]
            if args.mode == "greedy":
                for idx in frame_logits.argmax(axis=-1).tolist():
                    if idx != 0 and idx != prev_id:
                        greedy_ids.append(idx)
                    prev_id = idx
            else:
                dec.decode_chunk(frame_logits)
            pos += 16
            if pos >= mel_all.shape[1] + 8:
                break

        hyp = tok.decode(greedy_ids) if args.mode == "greedy" else dec.finalize()
        if args.apply_itn:
            hyp = apply_vietnamese_itn(hyp)
        total_proc_sec += time.perf_counter() - t0

        refs.append(normalize_vietnamese_text(entry.text))
        hyps.append(hyp)

    wer = jiwer.wer(refs, hyps) * 100.0
    cer = jiwer.cer(refs, hyps) * 100.0
    rtf = total_proc_sec / max(1e-6, total_audio_sec)
    print(
        f"Evaluated {len(entries)} utterances ({total_audio_sec:.1f}s) | mode={args.mode} "
        f"| WER={wer:.2f}% | CER={cer:.2f}% | RTF={rtf:.4f}"
    )
    for i in range(min(args.show_samples, len(refs))):
        print(f"  [{i}] REF: {refs[i][:110]}")
        print(f"      HYP: {hyps[i][:110]}")


if __name__ == "__main__":
    main()
