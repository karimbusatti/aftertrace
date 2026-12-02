"""
API routes for Aftertrace.
"""

import asyncio
import logging
import uuid
import tempfile
from pathlib import Path
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response
from typing import Optional
import cv2

from app.services.process_video import process_video
from app.services.presets import list_presets, PRESETS
from app.services.lifecycle import TraceLifecycle, TRACE_TTL_SECONDS
from app.services.jobs import registry

logger = logging.getLogger("aftertrace")

router = APIRouter()

# Directory for temporary files
TEMP_DIR = Path(tempfile.gettempdir()) / "aftertrace"
TEMP_DIR.mkdir(exist_ok=True)

# Server-side expiry for temp files. Runs regardless of whether the browser
# ever calls /trace/{job_id} — see services/lifecycle.py.
lifecycle = TraceLifecycle(TEMP_DIR)

# Upload limits
MAX_DURATION_SECONDS = 60.0
MAX_DIMENSION = 4096  # Longest edge - up to 4K/DCI (downscaled to 1080p internally)
MAX_UPLOAD_BYTES = 500 * 1024 * 1024  # 500MB safety cap so one upload can't exhaust disk/memory
UPLOAD_CHUNK_BYTES = 1024 * 1024


async def save_upload_capped(file: UploadFile, dest: Path, max_bytes: int) -> None:
    """
    Stream an upload to disk in chunks (never buffering the whole file in
    memory) and abort with a 413 if it exceeds max_bytes.
    """
    size = 0
    try:
        with open(dest, "wb") as f:
            while chunk := await file.read(UPLOAD_CHUNK_BYTES):
                size += len(chunk)
                if size > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"file is too large (over {max_bytes // (1024 * 1024)}MB)",
                    )
                f.write(chunk)
    except HTTPException:
        dest.unlink(missing_ok=True)
        raise


def check_video_limits(video_path: str) -> dict | None:
    """
    Check if video exceeds duration or resolution limits.
    Returns None if OK, or a dict with error details if limits exceeded.
    """
    cap = cv2.VideoCapture(video_path)
    try:
        if not cap.isOpened():
            return {"error": "couldn't read your video. try a different format?"}
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = frame_count / fps if fps > 0 and frame_count > 0 else 0
        
        issues = []
        
        if duration > MAX_DURATION_SECONDS:
            issues.append(f"{duration:.0f}s is over the {MAX_DURATION_SECONDS:.0f}s limit")

        # Check if longest edge exceeds limit (handles both portrait and landscape)
        longest_edge = max(width, height)
        if longest_edge > MAX_DIMENSION:
            issues.append(f"{width}×{height} is larger than 4K")

        if issues:
            return {
                "error": f"this clip is a bit too heavy ({', '.join(issues)}). try a clip under {MAX_DURATION_SECONDS:.0f}s and up to 4K.",
                "validation": True,
                "duration": round(duration, 1),
                "width": width,
                "height": height,
            }
        
        return None
    finally:
        cap.release()


@router.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "ok"}


@router.get("/presets")
async def get_presets():
    """List available visual presets."""
    return {"presets": list_presets()}


@router.get("/presets/{preset_id}")
async def get_preset_detail(preset_id: str):
    """Get detailed configuration for a specific preset."""
    if preset_id not in PRESETS:
        raise HTTPException(
            status_code=404,
            detail=f"Preset '{preset_id}' not found"
        )
    
    preset = PRESETS[preset_id]
    return {
        "id": preset_id,
        "name": preset["name"],
        "description": preset["description"],
        "config": preset,
    }


@router.post("/process")
async def process_video_endpoint(
    file: UploadFile = File(...),
    preset: Optional[str] = Form(default="grid_trace"),
    overlay_mode: bool = Form(default=False),
    # New sequence mode parameters
    mode: Optional[str] = Form(default="single"),
    effects: Optional[str] = Form(default=None),  # JSON array of effect IDs
    segment_duration_s: Optional[float] = Form(default=0.5),
    # Browsing proxies. Both optional; omitting them renders exactly as before.
    max_edge: Optional[int] = Form(default=None),
    max_seconds: Optional[float] = Form(default=None),
    crop_aspect: Optional[float] = Form(default=None),
    crop_zoom: float = Form(default=1.0),
    crop_fy: float = Form(default=0.5),
    out_edge: Optional[int] = Form(default=None),
    alter: float = Form(default=1.0),
    # Legacy composition support
    composition: Optional[str] = Form(default=None),
):
    """
    Process a video with Aftertrace visual effects.
    
    Args:
        file: Video file (mp4, mov, webm, etc.)
        preset: Visual preset name (for single mode)
        overlay_mode: If true, blend effects at 40% over original video
        mode: "single" or "sequence"
        effects: JSON array of effect IDs (for sequence mode)
        segment_duration_s: Duration of each effect segment in sequence mode
        max_edge: Cap the output's longest edge. For browsing proxies only.
        max_seconds: Render only this much of the clip. For browsing proxies only.
        crop_aspect / crop_zoom / crop_fy: the framing the visitor chose. The
            browser shows every engine through one crop; passing it here is what
            keeps a server render from coming back framed differently from the
            preview it was chosen from.
        composition: Legacy JSON string of effect sequence (deprecated)
    
    Returns:
        Processing metadata and download info.
    """
    import json
    
    # Parse effects list for sequence mode
    effects_list = None
    if effects:
        try:
            effects_list = json.loads(effects)
        except json.JSONDecodeError:
            raise HTTPException(
                status_code=400,
                detail="Invalid effects format. Expected JSON array."
            )
    
    # Parse legacy composition if provided
    composition_list = None
    if composition:
        try:
            composition_list = json.loads(composition)
        except json.JSONDecodeError:
            raise HTTPException(
                status_code=400,
                detail="Invalid composition format. Expected JSON array."
            )
    
    # Validate based on mode
    if mode in ("sequence", "overlay"):
        # Sequence/overlay modes: require an effects array
        if not effects_list or len(effects_list) == 0:
            raise HTTPException(
                status_code=400,
                detail=f"{mode.capitalize()} mode requires 'effects' array with at least one effect ID."
            )

        # Validate all effects exist
        for eff in effects_list:
            if eff not in PRESETS:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unknown effect '{eff}' in {mode}. Available: {list(PRESETS.keys())}"
                )

        # Use first effect as primary preset for tracking config
        preset = effects_list[0]
        print(f"[API /process] {mode.upper()} MODE: effects={effects_list}, segment_duration_s={segment_duration_s}")

    elif mode == "single" and not composition_list:
        # Single mode: require valid preset
        if preset not in PRESETS:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown preset '{preset}'. Available: {list(PRESETS.keys())}"
            )
        print(f"[API /process] SINGLE MODE: preset={preset}")
    
    else:
        # Legacy composition mode
        print(f"[API /process] LEGACY MODE: composition={composition_list}")
    
    # Generate unique ID for this job
    job_id = str(uuid.uuid4())[:8]
    
    # Create temp paths
    input_ext = Path(file.filename).suffix if file.filename else ".mp4"
    input_path = TEMP_DIR / f"{job_id}_input{input_ext}"
    output_path = TEMP_DIR / f"{job_id}_output.mp4"
    original_path = TEMP_DIR / f"{job_id}_original.mp4"
    
    try:
        # Save uploaded file (streamed, capped -- never buffers the whole
        # upload in memory and can't exhaust disk on a huge file).
        await save_upload_capped(file, input_path, MAX_UPLOAD_BYTES)

        # Check video limits before processing
        limit_error = check_video_limits(str(input_path))
        if limit_error:
            input_path.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=limit_error["error"])

        # ------------------------------------------------------------------
        # Hand the render to a worker thread and return immediately.
        #
        # Rendering is heavy, blocking, CPU-bound OpenCV work. Running it
        # inline in this coroutine blocked the whole event loop for the
        # duration — nothing else could be served, including /health. It also
        # meant the client learned nothing until the render finished, which is
        # what forced the old UI to invent progress from a stopwatch.
        # ------------------------------------------------------------------
        registry.create(job_id)
        original_filename = file.filename

        def on_progress(**fields):
            registry.update(job_id, status="running", **fields)

        def run_render():
            try:
                metadata = process_video(
                    input_path=str(input_path),
                    output_path=str(output_path),
                    preset=preset,
                    overlay_mode=overlay_mode,
                    original_output_path=str(original_path),
                    composition=composition_list,
                    mode=mode,
                    effects=effects_list,
                    segment_duration_s=segment_duration_s,
                    progress_cb=on_progress,
                    max_edge=max_edge,
                    max_seconds=max_seconds,
                    crop_aspect=crop_aspect,
                    crop_zoom=crop_zoom,
                    crop_fy=crop_fy,
                    out_edge=out_edge,
                    alter=alter,
                )
            except Exception as exc:
                input_path.unlink(missing_ok=True)
                output_path.unlink(missing_ok=True)
                original_path.unlink(missing_ok=True)
                logger.exception("processing failed for job %s", job_id)
                registry.fail(
                    job_id,
                    "processing failed. try a different clip or a shorter one.",
                )
                return

            # The upload has been fully read; it is no longer needed.
            input_path.unlink(missing_ok=True)
            has_original = original_path.exists()

            # Start the server-side expiry clock only once there is something
            # to expire.
            expires_at = lifecycle.register(job_id)

            registry.finish(job_id, {
                "success": True,
                "job_id": job_id,
                "filename": original_filename,
                "preset": preset,
                "overlay_mode": overlay_mode,
                "metadata": metadata.to_dict(),
                "download_url": f"/download/{job_id}",
                "original_download_url": f"/download/{job_id}/original" if has_original else None,
                "expires_at": expires_at,
                "expires_in_seconds": lifecycle.seconds_remaining(job_id),
                "ttl_seconds": TRACE_TTL_SECONDS,
            })

        asyncio.create_task(asyncio.to_thread(run_render))

        # 202: accepted, not finished. Poll /progress/{job_id}.
        return JSONResponse(
            status_code=202,
            content={"job_id": job_id, "status": "queued", "poll": f"/progress/{job_id}"},
        )

    except HTTPException:
        # Let HTTPExceptions propagate (validation errors, etc.)
        raise
    except Exception as e:
        # Clean up on error
        input_path.unlink(missing_ok=True)
        output_path.unlink(missing_ok=True)
        original_path.unlink(missing_ok=True)

        # Log the real exception server-side; return a generic message so we
        # don't leak temp paths, library versions or stack details to clients.
        logger.exception("processing failed for job %s", job_id)
        raise HTTPException(
            status_code=500,
            detail="processing failed. try a different clip or a shorter one.",
        ) from e


# Stills run on worker threads, so they cannot stall the event loop — but each
# is still a full decode and render, and an unbounded number of them at once
# would starve the real renders. Two at a time is enough for one visitor
# browsing quickly; the browser only ever asks for the effect on screen.
_STILL_SLOTS = asyncio.Semaphore(2)


def _render_still_file(input_path: Path, output_path: Path, frames: int, **render) -> bytes | None:
    """Render the first `frames` frames and return the last as a JPEG. Blocking."""
    # Bound the decode by FRAMES, not by seconds: `max_seconds` is multiplied
    # by the container's declared rate, and a clip that claims 1000fps would
    # otherwise turn a ten-frame still into a ten-thousand-frame render.
    probe = cv2.VideoCapture(str(input_path))
    fps = probe.get(cv2.CAP_PROP_FPS) or 0.0
    probe.release()
    fps = fps if 1.0 <= fps <= 240.0 else 24.0
    process_video(
        input_path=str(input_path),
        output_path=str(output_path),
        return_metadata=False,
        max_seconds=frames / fps,
        **render,
    )
    cap = cv2.VideoCapture(str(output_path))
    last = None
    read = 0
    while read < frames + 2:
        ok, frame = cap.read()
        if not ok:
            break
        last = frame
        read += 1
    cap.release()
    if last is None:
        return None
    ok, buf = cv2.imencode(".jpg", last, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    return buf.tobytes() if ok else None


@router.post("/still")
async def render_still(
    file: UploadFile = File(...),
    preset: str = Form(...),
    warmup_frames: int = Form(default=10),
    max_edge: int = Form(default=480),
    crop_aspect: Optional[float] = Form(default=None),
    crop_zoom: float = Form(default=1.0),
    crop_fy: float = Form(default=0.5),
    out_edge: Optional[int] = Form(default=None),
    alter: float = Form(default=1.0),
):
    """
    One frame of an effect, rendered synchronously and returned as a JPEG.

    A server effect has no browser renderer, so between the moment a visitor
    focuses it and the moment its moving proxy arrives there is nothing to show
    but their untreated footage — which reads as the effect having done
    nothing. This is the fastest truthful thing that can go in that gap: not a
    spinner or a skeleton, but the actual effect, actually applied to their
    actual clip, for one frame.

    It runs THE SAME pipeline as every other render. There is no second visual
    implementation to keep in agreement, and no risk of a preview that flatters
    or misrepresents what MAKE VIDEO will produce.

    `warmup_frames` exists because several effects are temporal: crystallize
    tracks corners between frames, chromatic_ghost delays channels against each
    other, contour_trace blends edges over time. Handing back frame zero would
    show each of them in a state the visitor will never see again. Ten frames
    is under a fifth of a second of footage and is enough for them to settle.

    One request, one answer: a job id, a poll and a second request would cost
    more round trips than the render itself. The render itself runs on a
    worker thread, so the server keeps answering everything else meanwhile.
    """
    if preset not in PRESETS:
        raise HTTPException(status_code=404, detail=f"unknown preset: {preset}")

    job_id = uuid.uuid4().hex[:8]
    input_path = TEMP_DIR / f"{job_id}_still_input{Path(file.filename or '').suffix or '.mp4'}"
    output_path = TEMP_DIR / f"{job_id}_still.mp4"

    try:
        await save_upload_capped(file, input_path, MAX_UPLOAD_BYTES)
        # The same limits /process enforces: a still is no excuse to accept a
        # clip the real render would refuse.
        limit_error = check_video_limits(str(input_path))
        if limit_error:
            raise HTTPException(status_code=400, detail=limit_error["error"])
        frames = max(1, min(48, warmup_frames))
        async with _STILL_SLOTS:
            jpeg = await asyncio.to_thread(
                _render_still_file, input_path, output_path, frames,
                preset=preset,
                max_edge=max_edge,
                crop_aspect=crop_aspect,
                crop_zoom=crop_zoom,
                crop_fy=crop_fy,
                out_edge=out_edge,
                alter=alter,
            )
        if jpeg is None:
            raise HTTPException(status_code=500, detail="the frame could not be rendered")
        return Response(content=jpeg, media_type="image/jpeg")
    finally:
        input_path.unlink(missing_ok=True)
        output_path.unlink(missing_ok=True)
        for stray in TEMP_DIR.glob(f"{job_id}_still*"):
            stray.unlink(missing_ok=True)


@router.get("/download/{job_id}/original")
async def download_original_video(job_id: str):
    """Download the original video (for alternating playback comparison)."""
    original_path = TEMP_DIR / f"{job_id}_original.mp4"
    
    if not original_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Original video not found."
        )
    
    return FileResponse(
        path=original_path,
        media_type="video/mp4",
        filename=f"original_{job_id}.mp4",
    )


@router.get("/download/{job_id}")
async def download_video(job_id: str):
    """Download a processed video."""
    output_path = TEMP_DIR / f"{job_id}_output.mp4"
    
    if not output_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Video not found. It may have expired or the job ID is invalid."
        )
    
    return FileResponse(
        path=output_path,
        media_type="video/mp4",
        filename=f"aftertrace_{job_id}.mp4",
    )


@router.get("/progress/{job_id}")
async def job_progress(job_id: str):
    """
    Real render progress.

    Every field is a measurement taken inside the pipeline — current frame,
    total frames, live track count, features held by the analyser. Nothing is
    interpolated or estimated. A field is null until it is genuinely known.
    """
    state = registry.get(job_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Unknown job.")
    return state.to_dict()


@router.get("/trace/{job_id}")
async def trace_status(job_id: str):
    """
    Report what actually still exists on the server for this job.

    The UI uses this to show a truthful countdown instead of a vague promise.
    """
    files = lifecycle.job_files(job_id)
    remaining = lifecycle.seconds_remaining(job_id)

    return {
        "job_id": job_id,
        "exists_on_server": bool(files),
        "file_count": len(files),
        "bytes_on_server": sum(f.stat().st_size for f in files if f.exists()),
        "expires_in_seconds": remaining,
        "ttl_seconds": TRACE_TTL_SECONDS,
    }


@router.delete("/cleanup/{job_id}")
async def cleanup_job(job_id: str):
    """
    Destroy every server-side file for a job, and verify the deletion.

    Returns what was actually removed. The response deliberately reports
    verification separately from intent so the UI can only claim the trace is
    destroyed when the filesystem confirms it.
    """
    report = lifecycle.destroy(job_id)

    if report.failed:
        logger.warning("cleanup incomplete for job %s: %s", job_id, report.failed)

    return report.to_dict()
