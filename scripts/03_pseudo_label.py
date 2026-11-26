"""Step 3: Resumable shard-based pseudo-labeling with vinai/PhoWhisper-large."""

from __future__ import annotations

import argparse
import time

import yaml

from light_asr.distill.pseudo_label import PseudoLabelConfig, run_pseudo_labeling


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-manifest", required=True)
    ap.add_argument("--output-manifest", required=True)
    ap.add_argument("--shard-dir", default="data/pseudo_shards")
    ap.add_argument("--audio-root", default=None)
    ap.add_argument("--split", default=None, help="Optional split filter: train | val | test")
    ap.add_argument("--max-samples", type=int, default=None, help="Limit clips")
    ap.add_argument(
        "--uniform-sample",
        action="store_true",
        help="Uniformly stride across the split when --max-samples is set",
    )
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument(
        "--max-shards-per-run",
        type=int,
        default=None,
        help="Exit cleanly after N shards so OS reclaims 100% RAM between subprocess runs",
    )
    ap.add_argument("--config", default="configs/distill_phowhisper.yaml")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    p = raw["pseudo_label"]
    cfg = PseudoLabelConfig(
        model_id=raw["teacher"]["model_id"],
        backend=p["backend"],
        batch_size=int(args.batch_size or p["batch_size"]),
        shard_size=int(p["shard_size"]),
        max_compression_ratio=float(p["max_compression_ratio"]),
        max_no_speech_prob=float(p["max_no_speech_prob"]),
        min_avg_logprob=float(p["min_avg_logprob"]),
        min_syllables_per_sec=float(p["min_syllables_per_sec"]),
        max_syllables_per_sec=float(p["max_syllables_per_sec"]),
    )
    t0 = time.perf_counter()
    kept = run_pseudo_labeling(
        args.input_manifest,
        args.output_manifest,
        args.shard_dir,
        cfg=cfg,
        device=args.device,
        audio_root=args.audio_root,
        split_filter=args.split,
        max_items=args.max_samples,
        uniform_sample=args.uniform_sample,
        max_shards_per_run=args.max_shards_per_run,
    )
    dt = time.perf_counter() - t0
    kept_sec = sum(e.duration for e in kept)
    print(
        f"Pseudo-labeling complete in {dt:.1f}s ({kept_sec / max(1.0, dt):.1f}x RT): "
        f"kept {len(kept):,} utterances ({kept_sec / 3600:.2f} hours) -> {args.output_manifest}"
    )


if __name__ == "__main__":
    main()
