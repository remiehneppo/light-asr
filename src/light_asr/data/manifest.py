"""JSONL manifest utilities supporting both light-asr and external vi-voice-test schemas."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class ManifestEntry:
    audio_path: str
    duration: float
    text: str = ""
    confidence: float = 1.0
    avg_logprob: float = 0.0
    compression_ratio: float = 1.0
    no_speech_prob: float = 0.0
    start_sec: float = 0.0
    end_sec: float = 0.0
    topk_path: str = ""
    split: str = ""
    channel: str = ""
    clip_id: str = ""
    review_boundary: bool = False


def _resolve_audio_path(raw_path: str, manifest_path: Path, audio_root: Path | None) -> str:
    p = Path(raw_path)
    if p.is_absolute():
        return str(p)
    if audio_root is not None:
        cand = audio_root / p
        if cand.exists():
            return str(cand.resolve())
    for base in (manifest_path.parent, manifest_path.parent.parent):
        cand = base / p
        if cand.exists():
            return str(cand.resolve())
    return str((audio_root or manifest_path.parent) / p)


def read_manifest(
    path: str | Path,
    audio_root: str | Path | None = None,
    split_filter: str | None = None,
    max_items: int | None = None,
) -> list[ManifestEntry]:
    """Read JSONL manifest (supports both `audio_path` and `audio_filepath` schemas)."""
    mpath = Path(path).resolve()
    root = Path(audio_root).resolve() if audio_root is not None else None
    entries: list[ManifestEntry] = []

    with open(mpath, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            sp = str(raw.get("split", ""))
            if split_filter is not None and sp != split_filter:
                continue

            raw_audio = str(raw.get("audio_path") or raw.get("audio_filepath") or "")
            resolved = _resolve_audio_path(raw_audio, mpath, root)
            entries.append(
                ManifestEntry(
                    audio_path=resolved,
                    duration=float(raw.get("duration", 0.0)),
                    text=str(raw.get("text", "")),
                    confidence=float(raw.get("confidence", 1.0)),
                    avg_logprob=float(raw.get("avg_logprob", 0.0)),
                    compression_ratio=float(raw.get("compression_ratio", 1.0)),
                    no_speech_prob=float(raw.get("no_speech_prob", 0.0)),
                    start_sec=float(raw.get("start_sec", raw.get("start_s", 0.0))),
                    end_sec=float(raw.get("end_sec", raw.get("end_s", 0.0))),
                    topk_path=str(raw.get("topk_path", "")),
                    split=sp,
                    channel=str(raw.get("channel", "")),
                    clip_id=str(raw.get("clip_id", "")),
                    review_boundary=bool(raw.get("review_boundary", False)),
                )
            )
            if max_items is not None and len(entries) >= max_items:
                break
    return entries


def write_manifest(entries: list[ManifestEntry], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(asdict(e), ensure_ascii=False) + "\n" for e in entries)
