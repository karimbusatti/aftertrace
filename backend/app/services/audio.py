"""
Audio processing module.
Extracts audio from video and detects beats/onsets using Librosa.
"""

import os
import tempfile
import numpy as np
import librosa
import cv2

# moviepy is noisy on import, suppress it
import logging
logging.getLogger("moviepy").setLevel(logging.ERROR)

# MoviePy moved VideoFileClip out of `moviepy.editor` in 2.0. requirements.txt
# pins `moviepy>=1.0.3`, which resolves to 2.x, so the 1.x-only import path was
# failing and audio extraction was silently degrading to "no audio": zero beats
# and a flat amplitude envelope for every audio-reactive effect.
#
# Try the modern path first, then the legacy one, so both major versions work.
try:
    from moviepy import VideoFileClip  # moviepy >= 2.0
    MOVIEPY_AVAILABLE = True
except ImportError:
    try:
        from moviepy.editor import VideoFileClip  # moviepy < 2.0
        MOVIEPY_AVAILABLE = True
    except ImportError:
        MOVIEPY_AVAILABLE = False
        VideoFileClip = None


def _get_duration_opencv(video_path: str) -> float:
    """Get video duration using OpenCV as fallback."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    duration = frame_count / fps if fps > 0 and frame_count > 0 else 0.0
    cap.release()
    return duration


def extract_audio(video_path: str) -> tuple[str | None, float]:
    """
    Extract audio track from video file.
    
    Returns:
        (audio_path, duration) - path to temp WAV file, video duration in seconds.
        audio_path is None if video has no audio.
    """
    if not MOVIEPY_AVAILABLE:
        print("[audio] MoviePy not available, cannot extract audio")
        return None, _get_duration_opencv(video_path)
    
    try:
        clip = VideoFileClip(video_path)
        duration = clip.duration
        
        if clip.audio is None:
            clip.close()
            return None, duration
        
        # Write to temp file. mkstemp (not mktemp) actually creates the file
        # up front, closing the TOCTOU window where another process could
        # claim the path between us picking a name and moviepy writing to it.
        fd, audio_path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        # `verbose` was removed in moviepy 2.0; `logger=None` silences both
        # versions. Passing verbose= raised TypeError on 2.x, which the broad
        # except below swallowed into "no audio".
        clip.audio.write_audiofile(audio_path, logger=None)
        clip.close()
        
        return audio_path, duration
    except Exception as e:
        print(f"[audio] Failed to extract audio: {e}")
        return None, _get_duration_opencv(video_path)


def analyze_audio(audio_path: str | None, fps: float) -> dict:
    """
    Analyze audio to detect beats and onsets.
    
    Args:
        audio_path: Path to audio file (WAV). None if no audio.
        fps: Video frame rate, used to convert times to frame indices.
    
    Returns:
        dict with:
            - beat_frames: list of frame indices where beats occur
            - onset_frames: list of frame indices where onsets occur
            - tempo: estimated BPM
    """
    if audio_path is None or not os.path.exists(audio_path):
        return {"beat_frames": [], "onset_frames": [], "tempo": 0.0}
    
    try:
        # Load audio
        y, sr = librosa.load(audio_path, sr=22050)
        
        # Detect tempo and beats
        tempo, beat_frames_audio = librosa.beat.beat_track(y=y, sr=sr)
        
        # Convert beat frames (in audio samples) to video frames
        beat_times = librosa.frames_to_time(beat_frames_audio, sr=sr)
        beat_frames = [int(t * fps) for t in beat_times]
        
        # Detect onsets (transients - more granular than beats)
        onset_frames_audio = librosa.onset.onset_detect(y=y, sr=sr)
        onset_times = librosa.frames_to_time(onset_frames_audio, sr=sr)
        onset_frames = [int(t * fps) for t in onset_times]
        
        return {
            "beat_frames": beat_frames,
            "onset_frames": onset_frames,
            "tempo": float(tempo) if np.isscalar(tempo) else float(tempo[0]),
        }
    except Exception as e:
        print(f"[audio] Analysis failed: {e}")
        return {"beat_frames": [], "onset_frames": [], "tempo": 0.0}
    finally:
        # Always clean up temp audio file
        if os.path.exists(audio_path):
            os.unlink(audio_path)


def get_amplitude_envelope(audio_path: str | None, total_frames: int) -> np.ndarray:
    """
    Per-video-frame loudness envelope in 0..1, for audio-reactive effects.

    Returns an array of length `total_frames`. All zeros if there's no audio.
    The envelope is RMS energy, smoothed slightly and normalized so the loudest
    moment maps to 1.0.
    """
    if total_frames <= 0:
        return np.zeros(0, dtype=np.float32)
    if audio_path is None or not os.path.exists(audio_path):
        return np.zeros(total_frames, dtype=np.float32)

    try:
        y, sr = librosa.load(audio_path, sr=22050, mono=True)
        if y.size == 0:
            return np.zeros(total_frames, dtype=np.float32)

        # One RMS value per video frame.
        hop = max(1, len(y) // total_frames)
        rms = librosa.feature.rms(y=y, frame_length=hop * 2, hop_length=hop)[0]

        # Resample RMS to exactly total_frames.
        if len(rms) < 2:
            env = np.full(total_frames, float(rms[0]) if len(rms) else 0.0, dtype=np.float32)
        else:
            env = np.interp(
                np.linspace(0, len(rms) - 1, total_frames),
                np.arange(len(rms)),
                rms,
            ).astype(np.float32)

        # Light smoothing + normalize to 0..1.
        kernel = np.ones(3, dtype=np.float32) / 3.0
        env = np.convolve(env, kernel, mode="same")
        peak = float(env.max())
        if peak > 1e-6:
            env = env / peak
        return np.clip(env, 0.0, 1.0).astype(np.float32)
    except Exception as e:
        print(f"[audio] Envelope failed: {e}")
        return np.zeros(total_frames, dtype=np.float32)


def get_spawn_frames(audio_data: dict, total_frames: int, spawn_rate: int = 15) -> set[int]:
    """
    Determine which frames should spawn new tracking points.
    
    Uses beat frames if available, otherwise falls back to regular intervals.
    
    Args:
        audio_data: Result from analyze_audio()
        total_frames: Total number of frames in video
        spawn_rate: Fallback spawn interval if no audio
    
    Returns:
        Set of frame indices where points should spawn.
    """
    if audio_data["beat_frames"]:
        # Use beats, plus occasional onsets for variation
        frames = set(audio_data["beat_frames"])
        # Add every 3rd onset for extra density
        frames.update(audio_data["onset_frames"][::3])
        return frames
    else:
        # No audio - spawn at regular intervals
        return set(range(0, total_frames, spawn_rate))
