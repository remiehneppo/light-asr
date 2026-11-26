"""Resumable shard-based pseudo-labeling with vinai/PhoWhisper-large + anti-hallucination filter."""

from __future__ import annotations

import ctypes
import gc
import zlib
from dataclasses import dataclass
from pathlib import Path

from light_asr.data.manifest import ManifestEntry, read_manifest, write_manifest
from light_asr.data.tokenizer import normalize_vietnamese_text


def _trim_cpu_memory() -> None:
    """Force Python GC and return freed glibc heap arenas back to Linux OS."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


@dataclass
class PseudoLabelConfig:
    model_id: str = "vinai/PhoWhisper-large"
    backend: str = "transformers"  # transformers | faster-whisper
    batch_size: int = 16
    shard_size: int = 2000
    max_compression_ratio: float = 2.4
    max_no_speech_prob: float = 0.6
    min_avg_logprob: float = -0.7
    min_syllables_per_sec: float = 1.0
    max_syllables_per_sec: float = 9.0


def text_compression_ratio(text: str) -> float:
    b = text.encode("utf-8")
    if not b:
        return 99.0
    return len(b) / max(1, len(zlib.compress(b)))


class AntiHallucinationFilter:
    """Filters repetitive/hallucinated Whisper pseudo-labels & assigns soft confidence weights."""

    def __init__(self, cfg: PseudoLabelConfig | None = None) -> None:
        self.cfg = cfg or PseudoLabelConfig()

    def score_and_validate(
        self,
        text: str,
        duration_sec: float,
        avg_logprob: float = -0.2,
        no_speech_prob: float = 0.0,
    ) -> tuple[bool, float, str]:
        norm = normalize_vietnamese_text(text)
        if not norm or duration_sec <= 0.2:
            return False, 0.0, ""

        cr = text_compression_ratio(norm)
        if cr > self.cfg.max_compression_ratio:
            return False, 0.0, norm
        if no_speech_prob > self.cfg.max_no_speech_prob:
            return False, 0.0, norm
        if avg_logprob < self.cfg.min_avg_logprob:
            return False, 0.0, norm

        syllables = len(norm.split())
        rate = syllables / duration_sec
        if rate < self.cfg.min_syllables_per_sec or rate > self.cfg.max_syllables_per_sec:
            return False, 0.0, norm

        # Check consecutive repeated 1/2/3-gram hallucination (e.g., "cảm ơn cảm ơn cảm ơn...")
        words = norm.split()
        for n in (1, 2, 3):
            if len(words) < n * 3:
                continue
            for i in range(len(words) - n * 3 + 1):
                gram = words[i : i + n]
                reps = 1
                j = i + n
                while j + n <= len(words) and words[j : j + n] == gram:
                    reps += 1
                    j += n
                if reps >= (4 if n == 1 else 3):
                    return False, 0.0, norm

        # Smooth confidence weight in [0.5, 1.0]
        conf = max(0.5, min(1.0, 1.0 + avg_logprob * 0.6)) * (1.0 - 0.5 * no_speech_prob)
        return True, round(float(conf), 4), norm


def run_pseudo_labeling(
    input_manifest: str | Path,
    output_manifest: str | Path,
    shard_dir: str | Path,
    cfg: PseudoLabelConfig | None = None,
    device: str = "cuda",
    audio_root: str | Path | None = None,
    split_filter: str | None = None,
    max_items: int | None = None,
    uniform_sample: bool = False,
    max_shards_per_run: int | None = None,
) -> list[ManifestEntry]:
    """Run resumable, low-RAM PhoWhisper-large pseudo-labeling over audio manifest."""
    import torch
    from tqdm import tqdm

    cfg = cfg or PseudoLabelConfig()
    if uniform_sample and max_items is not None:
        all_entries = read_manifest(
            input_manifest, audio_root=audio_root, split_filter=split_filter
        )
        if len(all_entries) > max_items:
            stride = len(all_entries) / max_items
            entries = [all_entries[int(i * stride)] for i in range(max_items)]
        else:
            entries = all_entries
    else:
        entries = read_manifest(
            input_manifest,
            audio_root=audio_root,
            split_filter=split_filter,
            max_items=max_items,
        )
    filt = AntiHallucinationFilter(cfg)
    shard_root = Path(shard_dir)
    shard_root.mkdir(parents=True, exist_ok=True)

    n_shards = (len(entries) + cfg.shard_size - 1) // cfg.shard_size
    pending_shards = [
        i for i in range(n_shards) if not (shard_root / f"labeled_shard_{i:04d}.jsonl").exists()
    ]

    if pending_shards:
        if cfg.backend == "faster-whisper":
            from faster_whisper import WhisperModel as FWModel

            fw_model = FWModel(cfg.model_id, device=device, compute_type="float16")
            asr_pipe = None
        else:
            from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

            dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
            processor = AutoProcessor.from_pretrained(cfg.model_id)
            model = AutoModelForSpeechSeq2Seq.from_pretrained(
                cfg.model_id,
                dtype=dtype,
                low_cpu_mem_usage=True,
                attn_implementation="sdpa",
            ).to(device)
            model.eval()
            _trim_cpu_memory()
            asr_pipe = (processor, model, dtype)
            fw_model = None
    else:
        asr_pipe = None
        fw_model = None

    target_shards = (
        pending_shards[:max_shards_per_run] if max_shards_per_run is not None else pending_shards
    )
    for s_idx in target_shards:
        shard_path = shard_root / f"labeled_shard_{s_idx:04d}.jsonl"
        chunk = entries[s_idx * cfg.shard_size : (s_idx + 1) * cfg.shard_size]
        shard_kept: list[ManifestEntry] = []

        if fw_model is not None:
            for e in tqdm(chunk, desc=f"PseudoLabel shard {s_idx+1}/{n_shards}"):
                segs, _ = fw_model.transcribe(e.audio_path, language="vi", beam_size=3)
                segs = list(segs)
                text = " ".join(seg.text.strip() for seg in segs)
                avg_lp = sum(seg.avg_logprob for seg in segs) / max(1, len(segs))
                no_sp = max((seg.no_speech_prob for seg in segs), default=0.0)
                ok, conf, norm = filt.score_and_validate(text, e.duration, avg_lp, no_sp)
                if ok:
                    e.text = norm
                    e.confidence = conf
                    e.avg_logprob = round(avg_lp, 4)
                    e.no_speech_prob = round(no_sp, 4)
                    e.compression_ratio = round(text_compression_ratio(norm), 3)
                    shard_kept.append(e)
        else:
            from light_asr.data.segment_audio import load_audio_16k_mono

            processor, model, dtype = asr_pipe  # type: ignore[misc]
            pad_id = processor.tokenizer.pad_token_id
            eos_id = processor.tokenizer.eos_token_id
            ordered_chunk = sorted(chunk, key=lambda item: item.duration)
            batches = [
                ordered_chunk[i : i + cfg.batch_size]
                for i in range(0, len(ordered_chunk), cfg.batch_size)
            ]

            for b_num, batch_e in enumerate(
                tqdm(batches, desc=f"PseudoLabel shard {s_idx+1}/{n_shards}")
            ):
                wavs = [load_audio_16k_mono(e.audio_path) for e in batch_e]
                inputs = processor(
                    wavs,
                    sampling_rate=16000,
                    return_tensors="pt",
                    return_attention_mask=True,
                )
                del wavs
                feats = inputs.input_features.to(device=device, dtype=dtype)
                attn_mask = inputs.attention_mask.to(device=device)
                del inputs
                with torch.inference_mode():
                    gen = model.generate(
                        feats,
                        attention_mask=attn_mask,
                        language="vi",
                        task="transcribe",
                        max_new_tokens=240,
                        return_dict_in_generate=True,
                        output_scores=True,
                    )
                    texts = processor.batch_decode(
                        gen.sequences,
                        skip_special_tokens=True,
                        clean_up_tokenization_spaces=False,
                    )
                    scores = getattr(gen, "scores", None)
                    if scores:
                        trans = model.compute_transition_scores(
                            gen.sequences, scores, normalize_logits=True
                        ).cpu()
                        n_gen = trans.shape[1]
                        gen_toks = gen.sequences[:, -n_gen:].cpu()
                    else:
                        trans = None
                        gen_toks = None
                del gen, scores, feats, attn_mask
                for idx_b, (e, txt) in enumerate(zip(batch_e, texts)):
                    if trans is not None and gen_toks is not None:
                        sc = trans[idx_b]
                        toks_b = gen_toks[idx_b]
                        eos_pos = (toks_b == eos_id).nonzero(as_tuple=True)[0]
                        end_idx = int(eos_pos[0].item()) + 1 if eos_pos.numel() > 0 else len(sc)
                        sc_valid = sc[:end_idx]
                        toks_valid = toks_b[:end_idx]
                        mask = torch.isfinite(sc_valid) & (toks_valid != pad_id)
                        avg_lp = float(sc_valid[mask].mean().item()) if mask.any() else -0.35
                    else:
                        avg_lp = -0.25
                    ok, conf, norm = filt.score_and_validate(txt, e.duration, avg_lp, 0.0)
                    if ok:
                        e.text = norm
                        e.confidence = conf
                        e.avg_logprob = round(avg_lp, 4)
                        e.compression_ratio = round(text_compression_ratio(norm), 3)
                        shard_kept.append(e)
                del trans, gen_toks, texts
                if b_num % 16 == 15:
                    _trim_cpu_memory()
                    if device.startswith("cuda"):
                        torch.cuda.empty_cache()

        write_manifest(shard_kept, shard_path)
        del shard_kept, chunk
        _trim_cpu_memory()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    # Only assemble final merged manifest once ALL shards exist
    remaining = [
        i for i in range(n_shards) if not (shard_root / f"labeled_shard_{i:04d}.jsonl").exists()
    ]
    all_kept: list[ManifestEntry] = []
    if not remaining:
        for s_idx in range(n_shards):
            all_kept.extend(read_manifest(shard_root / f"labeled_shard_{s_idx:04d}.jsonl"))
        write_manifest(all_kept, output_manifest)
    return all_kept
