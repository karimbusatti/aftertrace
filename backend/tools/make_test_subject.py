#!/usr/bin/env python
"""
Generate ORIGINAL test footage of a figure, for the trace-field lab.

There is no human clip in this repository and none should be borrowed. This
draws an articulated figure from scratch — head, torso, arms, legs — and moves
it through the four behaviours the lab needs to exercise:

    0.0-1.5s   stands            (a stable subject to hold)
    1.5-3.5s   turns             (silhouette narrows to profile and back)
    3.5-6.0s   walks across      (centroid translates, limbs swing)
    6.0-7.0s   passes behind an occluder  (track should break here)
    7.0-8.0s   re-emerges                 (track should reacquire)

It is deliberately not photoreal. It needs to read as a BODY once reduced to a
character grid — a recognisable silhouette with internal tonal structure — and
to give the tracker something real to lose and refind.

Usage:
    python -m tools.make_test_subject            # writes web/public/lab/subject.mp4
    python -m tools.make_test_subject --seconds 8 --fps 25 --size 720x900
"""

import argparse
import math
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "web" / "public" / "lab"


def ease(t: float) -> float:
    """Smoothstep, so motion starts and stops rather than snapping."""
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def draw_figure(
    img: np.ndarray,
    cx: float,
    cy: float,
    scale: float,
    turn: float,
    phase: float,
) -> None:
    """
    Draw the figure at (cx, cy).

    `turn` in 0..1 rotates the body from front-on (1.0 wide) toward profile
    (~0.35 wide), which is what actually makes a rotation legible once the
    image is reduced to glyph density. `phase` drives the walk cycle.
    """
    # Body width collapses toward profile as the figure turns.
    w = scale * (0.35 + 0.65 * abs(math.cos(turn * math.pi)))

    shoulder_y = cy - scale * 0.55
    hip_y = cy + scale * 0.15
    head_r = scale * 0.20

    # Slight vertical bob in step with the walk.
    bob = math.sin(phase * 2) * scale * 0.02
    shoulder_y += bob
    hip_y += bob

    tone_torso = 210
    tone_limb = 170
    tone_head = 235

    # --- torso: a tapered quad, brighter at the chest -------------------
    torso = np.array([
        [cx - w * 0.50, shoulder_y],
        [cx + w * 0.50, shoulder_y],
        [cx + w * 0.38, hip_y],
        [cx - w * 0.38, hip_y],
    ], dtype=np.int32)
    cv2.fillConvexPoly(img, torso, tone_torso, lineType=cv2.LINE_AA)

    # A lighter chest panel gives the torso internal tonal structure, so the
    # glyph ramp has something to describe inside the silhouette.
    chest = np.array([
        [cx - w * 0.30, shoulder_y + scale * 0.06],
        [cx + w * 0.30, shoulder_y + scale * 0.06],
        [cx + w * 0.22, hip_y - scale * 0.10],
        [cx - w * 0.22, hip_y - scale * 0.10],
    ], dtype=np.int32)
    cv2.fillConvexPoly(img, chest, tone_torso + 30, lineType=cv2.LINE_AA)

    # --- head ------------------------------------------------------------
    cv2.circle(img, (int(cx), int(shoulder_y - head_r * 1.15)),
               int(head_r), tone_head, -1, lineType=cv2.LINE_AA)

    limb = max(2, int(scale * 0.085))

    # --- arms: swing opposite the legs -----------------------------------
    for side, sign in ((0, -1), (1, 1)):
        swing = math.sin(phase + (0 if side == 0 else math.pi)) * 0.42
        sx = cx + sign * w * 0.48
        ex = sx + sign * scale * 0.10 + swing * scale * 0.22
        ey = hip_y + scale * 0.10
        cv2.line(img, (int(sx), int(shoulder_y + scale * 0.04)),
                 (int(ex), int(ey)), tone_limb, limb, lineType=cv2.LINE_AA)

    # --- legs -------------------------------------------------------------
    for side, sign in ((0, -1), (1, 1)):
        swing = math.sin(phase + (math.pi if side == 0 else 0)) * 0.55
        sx = cx + sign * w * 0.20
        kx = sx + swing * scale * 0.18
        ky = hip_y + scale * 0.42
        fx = kx + swing * scale * 0.20
        fy = cy + scale * 0.92
        cv2.line(img, (int(sx), int(hip_y)), (int(kx), int(ky)),
                 tone_limb, limb, lineType=cv2.LINE_AA)
        cv2.line(img, (int(kx), int(ky)), (int(fx), int(fy)),
                 tone_limb - 20, limb, lineType=cv2.LINE_AA)


def build(width: int, height: int, fps: int, seconds: float) -> list[np.ndarray]:
    total = int(fps * seconds)
    frames: list[np.ndarray] = []

    # A soft vertical gradient ground keeps the background from being a flat
    # value — the sparse end of the ramp then has something to sit on.
    ground = np.zeros((height, width), dtype=np.float32)
    for y in range(height):
        ground[y, :] = 26 + 16 * (y / height)
    ground += np.random.default_rng(7).normal(0, 1.4, (height, width))

    for i in range(total):
        t = i / fps
        img = ground.copy()

        scale = height * 0.34
        cy = height * 0.56

        if t < 1.5:                       # stand
            cx, turn = width * 0.5, 0.0
            phase = math.sin(t * 1.2) * 0.10
        elif t < 3.5:                     # turn
            k = ease((t - 1.5) / 2.0)
            cx, turn = width * 0.5, k
            phase = math.sin(t * 1.2) * 0.10
        elif t < 6.0:                     # walk across
            k = ease((t - 3.5) / 2.5)
            cx = width * (0.5 - 0.34 * k)
            turn = 1.0
            phase = (t - 3.5) * 6.2
        elif t < 7.0:                      # behind the occluder
            cx = width * 0.16
            turn, phase = 1.0, (t - 3.5) * 6.2
        else:                              # re-emerge
            k = ease((t - 7.0) / 1.0)
            cx = width * (0.16 + 0.26 * k)
            turn, phase = 1.0, (t - 3.5) * 6.2

        draw_figure(img, cx, cy, scale, turn, phase)

        # A solid occluding column the figure passes behind. This is what makes
        # LOST / REACQUIRED a real event rather than a scripted caption.
        if t >= 5.4:
            x0, x1 = int(width * 0.06), int(width * 0.30)
            img[:, x0:x1] = 18.0

        frames.append(np.clip(img, 0, 255).astype(np.uint8))

    return frames


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="720x900")
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--name", default="subject")
    args = ap.parse_args()

    width, height = (int(v) for v in args.size.lower().split("x"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    frames = build(width, height, args.fps, args.seconds)
    work = Path(tempfile.mkdtemp(prefix="aftertrace-subject-"))
    raw = work / "raw.mp4"

    writer = cv2.VideoWriter(
        str(raw), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (width, height), False
    )
    for f in frames:
        writer.write(f)
    writer.release()

    dest = OUT_DIR / f"{args.name}.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-i", str(raw),
        "-an", "-c:v", "libx264", "-profile:v", "main",
        "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "slow",
        "-movflags", "+faststart", str(dest),
    ], check=True, capture_output=True)

    subprocess.run([
        "ffmpeg", "-y", "-i", str(dest), "-frames:v", "1", "-q:v", "4",
        str(OUT_DIR / f"{args.name}.jpg"),
    ], check=True, capture_output=True)

    print(f"{len(frames)} frames -> {dest} ({dest.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
