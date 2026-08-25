#!/usr/bin/env python
"""
Pre-render the effect previews the site ships.

The effect browser has to let people SEE an effect before spending minutes
rendering one. Doing that with live server renders on hover would be absurd, so
the previews are baked once, here, by running the REAL pipeline — these are
genuine output frames, not mock-ups or hand-made approximations.

Usage
-----
    python -m tools.make_previews SOURCE.mp4
    python -m tools.make_previews SOURCE.mp4 --effects blob_track,codenet_overlay
    python -m tools.make_previews SOURCE.mp4 --seconds 4 --height 480

Writes into web/public/previews/:
    <effect>.mp4    short silent loop, H.264, faststart
    <effect>.jpg    poster frame (first frame), so nothing pops in
    source.mp4      the untouched source, for the ORIGINAL state
    source.jpg
    manifest.json   what exists, with real durations and byte sizes

Re-run this whenever the source clip or an effect changes.
"""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.process_video import process_video  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "web" / "public" / "previews"

# The curated set the site leads with. Deliberately not all 26.
FLAGSHIP = [
    "blob_track",
    "codenet_overlay",
    "point_cloud",
    "binary_bloom",
    "crystallize",
    "ocular_overload",
    "data_body",
    "signal_bloom",
]

# Some effects are pathological for H.264. A dense field of single-pixel dots is
# essentially high-frequency noise: no spatial redundancy for the encoder to
# exploit, and every frame differs. Point Cloud came out 16x the size of
# Blob Track at identical settings. These get their own quality target so one
# effect cannot dominate the page weight.
CRF_OVERRIDES = {
    "point_cloud": 38,
    "signal_bloom": 34,
    "codenet_overlay": 33,
}


def run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True, capture_output=True)


def encode_web_loop(src: Path, dest: Path, height: int, seconds: float, crf: int) -> None:
    """
    Encode a small, silent, seekable loop.

    Silent because these play automatically — audio on a hover preview would be
    hostile. `+faststart` puts the moov atom first so playback can begin before
    the whole file arrives.

    High-frequency effects (dense dot fields, glyph grids) are expensive to
    compress, so CRF is tuned upward relative to normal footage. These are
    5-second previews at modest size, not the deliverable.
    """
    run([
        "ffmpeg", "-y", "-i", str(src),
        "-t", str(seconds),
        "-vf", f"scale=-2:{height}:flags=lanczos",
        "-an",
        "-c:v", "libx264",
        "-profile:v", "main",
        "-pix_fmt", "yuv420p",
        "-crf", str(crf),
        "-preset", "slow",
        "-movflags", "+faststart",
        str(dest),
    ])


def poster(src: Path, dest: Path, height: int) -> None:
    run([
        "ffmpeg", "-y", "-i", str(src),
        "-frames:v", "1",
        "-vf", f"scale=-2:{height}:flags=lanczos",
        "-q:v", "4",
        str(dest),
    ])


def probe_duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", str(path)],
        check=True, capture_output=True, text=True,
    )
    return round(float(out.stdout.strip()), 2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path)
    ap.add_argument("--effects", default=",".join(FLAGSHIP))
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--crf", type=int, default=30)
    args = ap.parse_args()

    if not args.source.exists():
        print(f"source not found: {args.source}")
        return 1

    effects = [e.strip() for e in args.effects.split(",") if e.strip()]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="aftertrace-previews-"))
    manifest: dict[str, dict] = {}

    try:
        # The untouched source, for the ORIGINAL state in the demo.
        src_loop = OUT_DIR / "source.mp4"
        encode_web_loop(args.source, src_loop, args.height, args.seconds, args.crf)
        poster(src_loop, OUT_DIR / "source.jpg", args.height)
        manifest["source"] = {
            "video": "/previews/source.mp4",
            "poster": "/previews/source.jpg",
            "duration": probe_duration(src_loop),
            "bytes": src_loop.stat().st_size,
        }
        print(f"  source  {src_loop.stat().st_size // 1024:>5} KB")

        for effect in effects:
            rendered = work / f"{effect}.mp4"
            print(f"rendering {effect} ...", flush=True)
            try:
                process_video(
                    input_path=str(args.source),
                    output_path=str(rendered),
                    preset=effect,
                    mode="single",
                )
            except Exception as exc:
                print(f"  SKIPPED {effect}: {exc}")
                continue

            if not rendered.exists():
                print(f"  SKIPPED {effect}: no output produced")
                continue

            dest = OUT_DIR / f"{effect}.mp4"
            crf = CRF_OVERRIDES.get(effect, args.crf)
            encode_web_loop(rendered, dest, args.height, args.seconds, crf)
            poster(dest, OUT_DIR / f"{effect}.jpg", args.height)
            manifest[effect] = {
                "video": f"/previews/{effect}.mp4",
                "poster": f"/previews/{effect}.jpg",
                "duration": probe_duration(dest),
                "bytes": dest.stat().st_size,
            }
            print(f"  {effect:20} {dest.stat().st_size // 1024:>5} KB")

        (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        total = sum(v["bytes"] for v in manifest.values())
        print(f"\n{len(manifest)} clips, {total // 1024} KB total -> {OUT_DIR}")
        return 0
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
