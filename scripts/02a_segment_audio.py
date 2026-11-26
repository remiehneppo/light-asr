"""Step 2A: VAD Pre-Segmentation of 800-900h raw unlabeled Vietnamese audio into 1.5s-15s clips."""

from __future__ import annotations

import argparse

from light_asr.data.segment_audio import SegmentConfig, segment_directory


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True, help="Directory with raw unlabeled audio files")
    ap.add_argument("--output-dir", required=True, help="Output directory for 16kHz mono segments")
    ap.add_argument("--manifest", required=True, help="Output JSONL manifest path")
    ap.add_argument("--min-sec", type=float, default=1.5)
    ap.add_argument("--max-sec", type=float, default=15.0)
    args = ap.parse_args()

    cfg = SegmentConfig(min_duration_sec=args.min_sec, max_duration_sec=args.max_sec)
    entries = segment_directory(args.input_dir, args.output_dir, args.manifest, cfg)
    total_hours = sum(e.duration for e in entries) / 3600.0
    print(f"Segmented {len(entries):,} utterances ({total_hours:.2f} hours) -> {args.manifest}")


if __name__ == "__main__":
    main()
