"""
Main video processing pipeline.

This module orchestrates the full Aftertrace effect:
1. Load video → extract frames
2. Extract audio → detect beats/onsets  
3. On each spawn frame → detect feature points
4. Track points across frames with optical flow
5. Draw effects based on preset (or composition sequence)
6. Write output video

Usage:
    from app.services.process_video import process_video
    
    # Single effect
    metadata = process_video(
        input_path="input.mp4",
        output_path="output.mp4",
        preset="grid_trace",
    )
    
    # Multi-effect composition
    composition = [
        {"effect_id": "clean", "start": 0.0, "end": 0.2},
        {"effect_id": "codenet_overlay", "start": 0.2, "end": 0.5},
        {"effect_id": "code_shadow", "start": 0.5, "end": 0.8},
        {"effect_id": "binary_bloom", "start": 0.8, "end": 1.0},
    ]
    metadata = process_video(
        input_path="input.mp4",
        output_path="output.mp4",
        composition=composition,
        crossfade_ratio=0.05,
    )
"""

import os
import sys
import time
import cv2
import numpy as np
from typing import Any, Callable

from .types import ProcessingMetadata, CompositionSegment
from .presets import apply_alter, get_preset, validate_preset
from .audio import extract_audio, analyze_audio, get_spawn_frames, get_amplitude_envelope
from .tracking import PointTracker
from .analysis import SourceAnalyzer
from .effects import draw_frame, reset_stateful_effects
from .face_detection import FaceDetector
from .encode import encode_h264, transcode_for_processing


# Cap the longest edge of the processed output. Keeps render time bounded and
# files light for fast web playback while staying visibly high quality.
MAX_OUTPUT_EDGE = 1080


# =============================================================================
# COMPOSITION HELPERS
# =============================================================================

def build_sequence_composition(
    effects: list[str],
    segment_duration_s: float,
    total_frames: int,
    fps: float,
) -> list[dict]:
    """
    Build composition segments from a list of effects that alternate over time.
    
    Args:
        effects: List of effect IDs to cycle through
        segment_duration_s: Duration of each segment in seconds
        total_frames: Total frames in the video
        fps: Video frame rate
    
    Returns:
        List of composition segments with effect_id, start, end (ratios 0-1)
    """
    if not effects:
        return []
    
    segment_frames = max(1, int(segment_duration_s * fps))
    composition = []
    frame_idx = 0
    effect_idx = 0
    
    while frame_idx < total_frames:
        start_ratio = frame_idx / total_frames
        end_frame = min(frame_idx + segment_frames, total_frames)
        end_ratio = end_frame / total_frames
        
        composition.append({
            "effect_id": effects[effect_idx % len(effects)],
            "start": start_ratio,
            "end": end_ratio,
        })
        
        frame_idx = end_frame
        effect_idx += 1
    
    return composition


def get_frame_effects(
    frame_ratio: float,
    composition: list[dict],
    crossfade: float,
) -> list[tuple[str, float]]:
    """
    Determine which effect(s) to apply at a given frame position.
    
    Args:
        frame_ratio: Current frame position (0.0 - 1.0)
        composition: List of {effect_id, start, end} segments
        crossfade: Crossfade ratio (e.g., 0.05 = 5% overlap)
    
    Returns:
        List of (effect_id, weight) tuples. Usually 1 effect at weight=1.0,
        or 2 effects during crossfade transition.
    """
    results = []
    
    for i, seg in enumerate(composition):
        seg_start = seg["start"]
        seg_end = seg["end"]
        
        if seg_start <= frame_ratio < seg_end:
            # We're in this segment
            fade_in_end = seg_start + crossfade
            
            # Check if in crossfade zone at start
            if frame_ratio < fade_in_end and i > 0:
                prev_seg = composition[i - 1]
                t = (frame_ratio - seg_start) / crossfade if crossfade > 0 else 1.0
                results.append((prev_seg["effect_id"], 1.0 - t))
                results.append((seg["effect_id"], t))
            else:
                results.append((seg["effect_id"], 1.0))
            break
    
    return results or [("clean", 1.0)]


def apply_composed_frame(
    frame: np.ndarray,
    effects_with_weights: list[tuple[str, float]],
    preset_cache: dict[str, dict],
    frame_idx: int,
    tracker: "PointTracker",
    face_data: dict | None,
    overlay_mode: bool,
) -> np.ndarray:
    """
    Apply one or more effects to a frame with blending.
    
    Args:
        frame: Original video frame
        effects_with_weights: List of (effect_id, weight) tuples
        preset_cache: Dict mapping effect_id to preset config
        frame_idx: Current frame index
        tracker: Point tracker for effects that need tracking data
        face_data: Face detection data if available
        overlay_mode: Whether to use overlay blending
    
    Returns:
        Blended output frame
    """
    if len(effects_with_weights) == 1:
        effect_id, _ = effects_with_weights[0]
        if effect_id == "clean":
            return frame.copy()
        
        preset = preset_cache.get(effect_id)
        if preset is None:
            return frame.copy()
        
        return draw_frame(
            frame,
            tracker.get_all_points(),
            preset,
            frame_idx,
            overlay_mode,
            face_data=face_data,
        )
    
    # Multiple effects: blend them
    outputs = []
    for effect_id, weight in effects_with_weights:
        if effect_id == "clean":
            outputs.append((frame.copy(), weight))
        else:
            preset = preset_cache.get(effect_id)
            if preset is None:
                outputs.append((frame.copy(), weight))
            else:
                effect_frame = draw_frame(
                    frame,
                    tracker.get_all_points(),
                    preset,
                    frame_idx,
                    overlay_mode,
                    face_data=face_data,
                )
                outputs.append((effect_frame, weight))
    
    # Weighted blend
    blended = np.zeros_like(frame, dtype=np.float32)
    for out, w in outputs:
        blended += out.astype(np.float32) * w
    
    return np.clip(blended, 0, 255).astype(np.uint8)


def process_video(
    input_path: str,
    output_path: str,
    preset: str | dict[str, Any] = "grid_trace",
    overlay_mode: bool = False,
    return_metadata: bool = True,
    original_output_path: str | None = None,
    composition: list[dict] | None = None,
    crossfade_ratio: float = 0.05,
    # New sequence mode parameters
    mode: str | None = "single",
    effects: list[str] | None = None,
    segment_duration_s: float | None = 0.5,
    progress_cb: "Callable[..., None] | None" = None,
    max_edge: int | None = None,
    max_seconds: float | None = None,
    crop_aspect: float | None = None,
    crop_zoom: float = 1.0,
    crop_fy: float = 0.5,
    out_edge: int | None = None,
    alter: float = 1.0,
) -> ProcessingMetadata:
    """
    Process a video with Aftertrace visual effects.
    
    Args:
        input_path: Path to input video file
        output_path: Path for output video file
        preset: Preset name (str) or custom preset dict (for single mode)
        overlay_mode: If True, blend effects at ~40% over original video
                      If False, replace background with darkened version (default)
        return_metadata: Whether to compute and return metadata
        original_output_path: If provided, save a re-encoded copy of original here
        composition: Optional list of effect segments for multi-effect mode (legacy)
                     Each segment: {"effect_id": str, "start": float, "end": float}
        crossfade_ratio: Overlap ratio at segment boundaries (default 5%)
        mode: "single" or "sequence"
        effects: List of effect IDs for sequence mode
        segment_duration_s: Duration of each segment in sequence mode (seconds)
        max_edge: Cap the output's longest edge below the normal ceiling. Used
                  for browsing proxies, which are watched at phone size and do
                  not need to carry a finished render's resolution.
        max_seconds: Stop after this much of the clip. Also for proxies: the
                  point of one is to answer "what does this effect do to my
                  footage", and two or three seconds answers it.

    Both default to None, in which case nothing about the render changes. The
    EFFECT IS NEVER SIMPLIFIED by either — same pipeline, same parameters, same
    measurements, fewer pixels and fewer frames.
    
    Returns:
        ProcessingMetadata with stats about the processing.
    
    Modes:
    ------
    - Single mode: Apply one effect to the entire video
    - Sequence mode: Alternate between effects every segment_duration_s seconds
    - Composition mode (legacy): Use explicit composition segments
    """
    start_time = time.time()
    metadata = ProcessingMetadata()

    def report(**fields: Any) -> None:
        """Publish real pipeline state. Never called with estimated values."""
        if progress_cb is not None:
            try:
                progress_cb(**fields)
            except Exception:
                # Progress reporting must never be able to fail a render.
                pass

    report(phase="preparing")

    # Reset temporal-effect buffers so state never leaks between jobs.
    reset_stateful_effects()

    # =========================================================================
    # STEP 0: Normalize the upload ONLY when needed. Phone clips are often
    # HEVC/.mov (OpenCV can't decode => "load failed") or 4K (slow/heavy). We
    # transcode just those cases. A normal <=1080p mp4 OpenCV can already read
    # skips the extra ffmpeg pass entirely, so typical renders stay fast and
    # don't time out on the free tier.
    # =========================================================================
    source_path = input_path
    norm_path = input_path
    did_transcode = False

    _probe = cv2.VideoCapture(input_path)
    _opened = _probe.isOpened()
    _longest = max(int(_probe.get(cv2.CAP_PROP_FRAME_WIDTH)),
                   int(_probe.get(cv2.CAP_PROP_FRAME_HEIGHT))) if _opened else 0
    _frames = int(_probe.get(cv2.CAP_PROP_FRAME_COUNT)) if _opened else 0
    _probe.release()

    if (not _opened) or _frames <= 0 or _longest > int(MAX_OUTPUT_EDGE * 1.1):
        norm_path, did_transcode = transcode_for_processing(input_path, MAX_OUTPUT_EDGE)
        if did_transcode:
            source_path = norm_path
            print(f"[process] Normalized input via ffmpeg -> {norm_path}")
        elif not _opened:
            raise ValueError(f"Could not open or transcode video: {input_path}")

    # =========================================================================
    # STEP 1: Open input video (need fps/frames for sequence mode)
    # =========================================================================
    cap = cv2.VideoCapture(source_path)
    if not cap.isOpened():
        if did_transcode and os.path.exists(norm_path):
            try:
                os.unlink(norm_path)
            except OSError:
                pass
        raise ValueError(f"Could not open video: {input_path}")

    # Pre-declare so the finally below can safely release/clean up whatever
    # got created before an exception, even if it's just cap -- e.g. an
    # exception during audio extraction (STEP 2) happens before the encoder
    # writers and raw output paths further down are ever assigned.
    out = None
    out_original = None
    face_detector = None
    raw_output_path = None
    raw_original_path = None

    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        in_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        in_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        frame_limit: int | None = None
        if max_seconds is not None and fps > 0:
            capped = int(round(max_seconds * fps))
            if capped > 0 and (total_frames <= 0 or capped < total_frames):
                frame_limit = capped
                total_frames = capped

        # ------------------------------------------------------------------
        # FRAMING.
        #
        # The browser shows every engine through one crop: the clip covers a
        # tall box and is then zoomed about a focus point just above centre,
        # because at 1:1 a pedestrian is a few cells across and the character
        # fields collapse into texture. A server render that ignored that crop
        # would hand back a differently framed picture than the one the visitor
        # chose, so the same rectangle is computed here and every frame is cut
        # to it before the effect ever sees it.
        #
        # `crop_aspect` is the box's width/height. Absent, nothing is cropped
        # and the render is the whole frame, as it always was.
        # ------------------------------------------------------------------
        crop_rect: tuple[int, int, int, int] | None = None
        src_w, src_h = in_width, in_height
        if crop_aspect is not None and crop_aspect > 0 and in_width > 0 and in_height > 0:
            zoom = max(1.0, float(crop_zoom))
            fy = min(1.0, max(0.0, float(crop_fy)))
            # `cover`: the largest rectangle of the box's aspect that fits.
            if in_width / in_height > crop_aspect:
                rh = float(in_height)
                rw = rh * crop_aspect
                rx, ry = (in_width - rw) * 0.5, 0.0
            else:
                rw = float(in_width)
                rh = rw / crop_aspect
                rx, ry = 0.0, (in_height - rh) * fy
            # Then the zoom, about the centre of that rectangle.
            cx, cy = rx + rw * 0.5, ry + rh * 0.5
            rw, rh = rw / zoom, rh / zoom
            rx, ry = cx - rw * 0.5, cy - rh * 0.5
            x0 = max(0, min(in_width - 2, int(round(rx))))
            y0 = max(0, min(in_height - 2, int(round(ry))))
            cw = max(2, min(in_width - x0, int(round(rw))))
            ch = max(2, min(in_height - y0, int(round(rh))))
            crop_rect = (x0, y0, cw, ch)
            src_w, src_h = cw, ch

        # ------------------------------------------------------------------
        # OUTPUT RESOLUTION.
        #
        # `max_edge` is a ceiling and only ever shrinks. `out_edge` is a TARGET
        # and is allowed to enlarge, which cropping makes necessary: a 1.45
        # zoom into a 540-square clip leaves a rectangle 172 pixels wide, and
        # every one of these effects has features measured in pixels — a
        # contour width, a glyph tile — so rendering at 172 and displaying at
        # 390 would not be the same effect softened, it would be a different
        # grain. The browser asks for the size it will actually show, and the
        # preview and the finished file are then the same picture.
        # ------------------------------------------------------------------
        longest_edge = max(src_w, src_h)
        if out_edge is not None and longest_edge > 0:
            target = max(64, min(MAX_OUTPUT_EDGE, int(out_edge)))
            scale = target / longest_edge
            width = int(round(src_w * scale))
            height = int(round(src_h * scale))
        else:
            edge_ceiling = MAX_OUTPUT_EDGE if max_edge is None else max(64, min(MAX_OUTPUT_EDGE, max_edge))
            if longest_edge > edge_ceiling:
                scale = edge_ceiling / longest_edge
                width = int(round(src_w * scale))
                height = int(round(src_h * scale))
            else:
                width, height = src_w, src_h
        width -= width % 2
        height -= height % 2
        width = max(2, width)
        height = max(2, height)
        needs_resize = (width, height) != (src_w, src_h)

        metadata.duration_seconds = total_frames / fps if fps > 0 else 0
    
        # =========================================================================
        # MODE SETUP: Single, Sequence, or Legacy Composition
        # =========================================================================
        preset_cache: dict[str, dict] = {}
        sequence_mode = False
        overlay_compose = False  # True when stacking multiple effects every frame
        composition_mode = False  # True if using legacy composition system
        sequence_effects: list[str] = []
        overlay_effects: list[str] = []
        segment_frames = 1

        if mode == "overlay" and effects and len(effects) > 0:
            # =================================================================
            # OVERLAY MODE: render every effect each frame and stack them
            # =================================================================
            overlay_compose = True
            overlay_effects = effects

            print(f"[process] === OVERLAY MODE ===")
            print(f"[process] effects={effects}")

            for eff_id in effects:
                if eff_id not in preset_cache:
                    preset_cache[eff_id] = validate_preset(get_preset(eff_id))

            preset_name = f"overlay({'+'.join(effects)})"
            preset_config = preset_cache[effects[0]]
            metadata.composition_mode = True
            metadata.preset_used = preset_name
            metadata.segments_applied = [
                {"effect": e, "start_frame": 0, "end_frame": total_frames} for e in effects
            ]

        elif mode == "sequence" and effects and len(effects) > 0:
            # =================================================================
            # SEQUENCE MODE: Direct frame-based effect alternation
            # =================================================================
            sequence_mode = True
            sequence_effects = effects
        
            # Smart default for segment_duration_s
            video_duration = total_frames / fps if fps > 0 else 10.0
            if not segment_duration_s or segment_duration_s <= 0:
                segment_duration_s = max(0.25, video_duration / len(effects))
        
            # Compute segment size in frames
            segment_frames = max(1, int(segment_duration_s * fps))
        
            print(f"[process] === SEQUENCE MODE ===")
            print(f"[process] effects={effects}")
            print(f"[process] segment_duration_s={segment_duration_s:.2f}s ({segment_frames} frames)")
            print(f"[process] total_frames={total_frames}, fps={fps:.1f}")
        
            # Pre-cache all effect presets
            for eff_id in effects:
                if eff_id not in preset_cache:
                    preset_cache[eff_id] = validate_preset(get_preset(eff_id))
        
            preset_name = f"sequence({','.join(effects)})"
            preset_config = preset_cache[effects[0]]  # Primary config from first effect
        
            metadata.composition_mode = True
            metadata.preset_used = preset_name
        
            # Record segments for frontend display
            metadata.segments_applied = []
            for i in range(0, total_frames, segment_frames):
                seg_idx = (i // segment_frames) % len(effects)
                metadata.segments_applied.append({
                    "effect": effects[seg_idx],
                    "start_frame": i,
                    "end_frame": min(i + segment_frames, total_frames),
                })
    
        elif composition is not None and len(composition) > 0:
            # =================================================================
            # LEGACY COMPOSITION MODE (for backward compatibility)
            # =================================================================
            composition_mode = True
            print(f"[process] === LEGACY COMPOSITION MODE ===")
        
            for seg in composition:
                eff_id = seg.get("effect_id", "clean")
                if eff_id != "clean" and eff_id not in preset_cache:
                    preset_cache[eff_id] = validate_preset(get_preset(eff_id))
        
            preset_name = "composition"
            preset_config = validate_preset(get_preset("grid_trace"))
            metadata.composition_mode = True
            metadata.preset_used = preset_name
    
        else:
            # =================================================================
            # SINGLE MODE: One effect for entire video
            # =================================================================
            print(f"[process] === SINGLE MODE ===")
        
            if isinstance(preset, str):
                # The one authored quantity, before validation so the result is
                # checked like any other preset.
                preset_config = validate_preset(apply_alter(get_preset(preset), preset, alter))
                preset_name = preset
            else:
                preset_config = validate_preset(preset)
                preset_name = preset_config.get("name", "custom")
        
            preset_cache[preset_name] = preset_config
            metadata.preset_used = preset_name
            print(f"[process] preset={preset_name}")
    
        print(f"[process] Input: {in_width}x{in_height} -> processing at {width}x{height} "
              f"@ {fps:.1f}fps, {total_frames} frames")
        print(f"[process] Mode: {mode}, Preset: {preset_name}, overlay: {overlay_mode}")

        # Frame count is now genuinely known — publish it so the client can show
        # a real denominator instead of a guess.
        report(total_frames=total_frames, frame=0)

        # =========================================================================
        # STEP 2: Extract and analyze audio (only if an active effect spawns points)
        # =========================================================================
        # Most "text_mode" effects don't track points (max_points == 0), so beat
        # analysis is pure overhead for them. Skipping it is a big render-time win.
        active_presets = list(preset_cache.values()) if preset_cache else [preset_config]
        needs_beats = any(
            p.get("max_points", 0) > 0 or p.get("spawn_per_beat", 0) > 0
            for p in active_presets
        )
        needs_audio_level = any(p.get("audio_reactive", False) for p in active_presets)

        audio_envelope = np.zeros(total_frames, dtype=np.float32)

        if needs_beats or needs_audio_level:
            report(phase="analysing_audio")
            print("[process] Extracting audio...")
            audio_path, _ = extract_audio(source_path)

            if needs_audio_level:
                audio_envelope = get_amplitude_envelope(audio_path, total_frames)
                print(f"[process] Computed audio envelope (peak frame "
                      f"{int(np.argmax(audio_envelope)) if total_frames else 0})")

            if needs_beats:
                print("[process] Analyzing audio for beats...")
                audio_data = analyze_audio(audio_path, fps)
                metadata.beats_detected = len(audio_data["beat_frames"])
                spawn_rate = max(10, int(fps / 2))  # Fallback: ~2 spawns per second
                spawn_frames = get_spawn_frames(audio_data, total_frames, spawn_rate)
                print(f"[process] Found {metadata.beats_detected} beats, {len(spawn_frames)} spawn frames")
            else:
                # analyze_audio cleans up the temp file; do it here when we skip it.
                metadata.beats_detected = 0
                spawn_frames = set()
                if audio_path and os.path.exists(audio_path):
                    try:
                        os.unlink(audio_path)
                    except OSError:
                        pass
        else:
            metadata.beats_detected = 0
            spawn_frames = set()
            print("[process] Skipping audio analysis (no beats / not audio-reactive)")
    
        # =========================================================================
        # STEP 3: Setup output video writer(s)
        # =========================================================================
        # OpenCV writes an intermediate mp4v file; we re-encode to web-optimized
        # H.264 at the very end (see STEP 8).
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        raw_output_path = output_path + ".raw.mp4"
        out = cv2.VideoWriter(raw_output_path, fourcc, fps, (width, height))

        if not out.isOpened():
            cap.release()
            raise ValueError(f"Could not create output video: {raw_output_path}")

        # Optional: also save a re-encoded copy of original for alternating playback
        out_original = None
        raw_original_path = None
        if original_output_path:
            raw_original_path = original_output_path + ".raw.mp4"
            out_original = cv2.VideoWriter(raw_original_path, fourcc, fps, (width, height))
            if out_original.isOpened():
                print(f"[process] Also saving original to: {original_output_path}")
            else:
                out_original.release()  # Release failed writer before discarding
                out_original = None  # Fallback: don't save original if failed
                raw_original_path = None
    
        # =========================================================================
        # STEP 4: Initialize tracker with preset config
        # =========================================================================
        tracker = PointTracker(preset_config)
        spawn_count = preset_config.get("spawn_per_beat", 30)
    
        # =========================================================================
        # STEP 4b: Initialize face detector if preset requests it
        # =========================================================================
        face_detector = None
        needs_faces = preset_config.get("detect_faces", False)
        needs_mesh = preset_config.get("detect_mesh", False)

        # Check every active preset (covers sequence mode too, where a face effect
        # may appear later in the chain without being the primary preset).
        for p in preset_cache.values():
            needs_faces = needs_faces or p.get("detect_faces", False)
            needs_mesh = needs_mesh or p.get("detect_mesh", False)
    
        if needs_faces or needs_mesh:
            print("[process] Initializing face detection...")
            face_detector = FaceDetector(
                detect_faces=needs_faces,
                detect_mesh=needs_mesh,
            )
    
        # =========================================================================
        # STEP 5: Main processing loop
        # =========================================================================
        prev_gray = None
        frame_idx = 0
        total_points_tracked = 0
        total_faces_detected = 0

        # Preset-independent analysis of the source clip. Runs on the same
        # decoded frames (no second decode pass) but with its own canonical
        # tracker, so the effect the user picked cannot change the numbers.
        analyzer = SourceAnalyzer(fps)

        print("[process] Processing frames...")
        report(phase="rendering")
    
        while True:
            # Only a proxy is bounded here. `total_frames` comes from the
            # container and is unreliable on some files — zero, or wrong — so
            # bounding every render by it would risk truncating a real one to
            # nothing. `frame_limit` is set only when a cap was asked for.
            if frame_limit is not None and frame_idx >= frame_limit:
                break
            ret, frame = cap.read()
            if not ret:
                break

            # Cut to the framing the visitor was actually looking at, before
            # anything measures or draws.
            if crop_rect is not None:
                x0, y0, cw, ch = crop_rect
                frame = frame[y0:y0 + ch, x0:x0 + cw]

            # Resize to the output resolution. INTER_AREA is right for
            # shrinking and blurs badly when enlarging, so the direction picks
            # the filter.
            if needs_resize:
                interp = cv2.INTER_AREA if width < src_w else cv2.INTER_CUBIC
                frame = cv2.resize(frame, (width, height), interpolation=interp)

            # Convert to grayscale for tracking
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
            # --- Spawn new points on beat/spawn frames ---
            if frame_idx in spawn_frames:
                spawned = tracker.spawn_points(gray, frame_idx, spawn_count)
                metadata.total_points_spawned += spawned
        
            # --- Track existing points ---
            if prev_gray is not None:
                alive_count = tracker.update(prev_gray, gray, frame_idx, (height, width))
                total_points_tracked += alive_count

                # Adaptive top-up: if tracked density drops too low, re-detect so
                # point-based effects stay continuous instead of flickering out.
                if spawn_count > 0 and tracker.max_points > 0:
                    alive_now = len(tracker.get_alive_points())
                    if alive_now < tracker.max_points * 0.5:
                        topped = tracker.spawn_points(
                            gray, frame_idx, tracker.max_points - alive_now
                        )
                        metadata.total_points_spawned += topped
        
            # --- Detect faces if enabled ---
            face_data = None
            if face_detector:
                face_data = face_detector.detect(frame)
                total_faces_detected = max(total_faces_detected, face_data["face_count"])

            # --- Source analysis (independent of the chosen effect) ---
            # Pass the face count only when detection actually ran; otherwise
            # None, so the analysis reports "not measured" instead of implying
            # that zero faces were present.
            analyzer.observe(
                gray,
                face_count=face_data["face_count"] if face_data else None,
            )

            # Per-frame audio loudness (0..1) for audio-reactive effects.
            audio_level = float(audio_envelope[frame_idx]) if frame_idx < len(audio_envelope) else 0.0

            # --- Draw the frame ---
            if overlay_compose:
                # =============================================================
                # OVERLAY MODE: the FIRST effect owns the background; each later
                # effect contributes only its marks (high-pass removes its own
                # background) lightened on top. So Point Cloud first => black bg
                # stays black with the other effects' lines/boxes/dots layered in.
                # =============================================================
                if frame_idx == 0:
                    print(f"[process] mode=overlay, effects={overlay_effects}")
                all_points = tracker.get_all_points()
                output_frame = None
                for i, eff_id in enumerate(overlay_effects):
                    layer = draw_frame(
                        frame, all_points, preset_cache[eff_id], frame_idx, overlay_mode,
                        face_data=face_data, audio_level=audio_level,
                    )
                    if i == 0:
                        output_frame = layer
                    else:
                        # High-pass keeps sharp marks (dots/lines/boxes), drops the
                        # layer's own smooth background (e.g. blob_track's video).
                        # Threshold zeros faint residual so the first effect's
                        # background (e.g. Point Cloud's black) stays clean.
                        marks = cv2.subtract(layer, cv2.GaussianBlur(layer, (0, 0), 21))
                        marks[marks < 30] = 0
                        output_frame = np.maximum(output_frame, marks)

            elif sequence_mode:
                # =============================================================
                # SEQUENCE MODE: Direct frame-based effect selection
                # =============================================================
                segment_idx = (frame_idx // segment_frames) % len(sequence_effects)
                current_effect_id = sequence_effects[segment_idx]
                current_preset = preset_cache[current_effect_id]

                # Log effect transitions
                if frame_idx == 0 or frame_idx % 30 == 0:
                    print(f"[process] mode=sequence, effect={current_effect_id}, frame={frame_idx}, segment={segment_idx}")

                all_points = tracker.get_all_points()
                output_frame = draw_frame(
                    frame, all_points, current_preset, frame_idx, overlay_mode,
                    face_data=face_data, audio_level=audio_level,
                )

            elif composition is not None and len(composition) > 0:
                # =============================================================
                # LEGACY COMPOSITION MODE
                # =============================================================
                frame_ratio = frame_idx / max(total_frames - 1, 1)
                frame_effects = get_frame_effects(frame_ratio, composition, crossfade_ratio)
            
                if frame_idx % 30 == 0:
                    effect_str = ", ".join([f"{e[0]}({e[1]:.0%})" for e in frame_effects])
                    print(f"[process] mode=composition, frame={frame_idx}: {effect_str}")
            
                output_frame = apply_composed_frame(
                    frame, frame_effects, preset_cache, frame_idx, tracker, face_data, overlay_mode
                )
        
            else:
                # =============================================================
                # SINGLE MODE: One effect for entire video
                # =============================================================
                if frame_idx == 0:
                    print(f"[process] mode=single, effect={preset_name}")
            
                all_points = tracker.get_all_points()
                output_frame = draw_frame(
                    frame, all_points, preset_config, frame_idx, overlay_mode,
                    face_data=face_data, audio_level=audio_level,
                )

            # --- Write output ---
            out.write(output_frame)
        
            # Also write original frame if requested
            if out_original is not None:
                out_original.write(frame)
        
            # --- Update state ---
            prev_gray = gray.copy()
            frame_idx += 1

            # Publish real counters. Every 5 frames keeps the readout alive
            # without making progress reporting a measurable cost.
            if frame_idx % 5 == 0 or frame_idx == 1:
                report(
                    frame=frame_idx,
                    tracks_active=len(tracker.get_alive_points()),
                    features_held=analyzer.features_held,
                )

            # Progress logging (every 30 frames)
            if frame_idx % 30 == 0:
                progress = (frame_idx / total_frames) * 100
                stats = tracker.get_stats()
                print(f"[process] {progress:.0f}% - {stats['alive']} active points")
    finally:
        # =====================================================================
        # STEP 6: Always release native resources, success or exception, so a
        # bad frame/effect never leaks file handles or leaves encoder temp
        # files (raw .mp4, normalized input) stranded in /tmp.
        # =====================================================================
        cap.release()
        if out is not None:
            out.release()

        if out_original is not None:
            out_original.release()

        if face_detector:
            face_detector.close()

        # Remove the normalized temp input now that decoding is done.
        if did_transcode and norm_path != input_path and os.path.exists(norm_path):
            try:
                os.unlink(norm_path)
            except OSError:
                pass

        # On the failure path (an exception is propagating through this
        # finally), the raw encoder outputs are incomplete/corrupt and STEP 8
        # below never runs to consume them -- delete them here so they don't
        # strand in /tmp indefinitely.
        if sys.exc_info()[0] is not None:
            for path in (raw_output_path, raw_original_path):
                if path and os.path.exists(path):
                    try:
                        os.unlink(path)
                    except OSError:
                        pass
    # =========================================================================
    # STEP 8: Re-encode to web-optimized H.264 (better quality, smaller, fast
    # to load and broadly browser-compatible). Falls back to the raw mp4v file
    # if ffmpeg is unavailable.
    # =========================================================================
    report(phase="encoding", frame=frame_idx)
    print("[process] Encoding output to H.264...")
    encode_h264(raw_output_path, output_path)
    if os.path.exists(raw_output_path):
        os.unlink(raw_output_path)

    if raw_original_path and os.path.exists(raw_original_path):
        encode_h264(raw_original_path, original_output_path)
        os.unlink(raw_original_path)
    
    # Basic stats
    metadata.frames_processed = frame_idx
    metadata.average_points_per_frame = (
        total_points_tracked / frame_idx if frame_idx > 0 else 0
    )
    metadata.processing_time_seconds = time.time() - start_time
    metadata.output_path = output_path
    metadata.original_path = original_output_path or ""
    
    # Composition mode: record which segments were applied
    if composition_mode and composition:
        for seg in composition:
            start_frame = int(seg["start"] * frame_idx)
            end_frame = int(seg["end"] * frame_idx)
            metadata.segments_applied.append({
                "effect": seg["effect_id"],
                "start_frame": start_frame,
                "end_frame": end_frame,
            })
    
    # =========================================================================
    # STEP 7: Source analysis
    # =========================================================================
    # This comes entirely from SourceAnalyzer, which ran with fixed canonical
    # parameters. It is NOT derived from the effect's tracker, so switching
    # effects cannot move the numbers. Nothing here is padded or invented: if
    # something was not measured we say so rather than substituting a guess.
    metadata.analysis = analyzer.result()

    # Face detection only runs when an effect asked for it. Saying "0 faces"
    # when we never looked would be a claim we cannot support.
    metadata.analysis["face_detection_ran"] = face_detector is not None
    if face_detector is None:
        metadata.analysis["peak_faces_visible"] = None
        metadata.analysis["frames_with_face_visible"] = None
        metadata.analysis["face_visible_ratio"] = None


    _a = metadata.analysis
    print(f"[process] Done! {frame_idx} frames in {metadata.processing_time_seconds:.1f}s")
    print(f"[process] Visual persistence: {_a['visual_persistence']}/100 "
          f"(median track {_a['median_track_seconds']}s, "
          f"longest {_a['longest_track_seconds']}s, "
          f"{_a['features_tracked_total']} features)")
    print(f"[process] Output: {output_path}")
    
    return metadata


# =============================================================================
# CLI for testing
# =============================================================================
if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python -m app.services.process_video <input> <output> [preset]")
        print("\nAvailable presets:")
        from .presets import list_presets
        for p in list_presets():
            print(f"  - {p['id']}: {p['description']}")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    preset_name = sys.argv[3] if len(sys.argv) > 3 else "grid_trace"
    
    result = process_video(input_file, output_file, preset_name)
    print("\nMetadata:")
    for k, v in result.to_dict().items():
        print(f"  {k}: {v}")
