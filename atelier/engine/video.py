"""Shared local video conversion and recovery helpers."""
from __future__ import annotations

import importlib
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable

from .. import settings
from . import sdcpp

OUTPUT_PREFIXES = ("ltx-2.5-", "h3-video-", "h3-video-pih3-", "fastwan-")


def _ffmpeg_exe(log: Callable[[str], None] | None = None) -> str:
    """Find a converter, repairing the portable Python when only it is missing.

    Code updates don't install newly added requirements. The first video
    generated after an update must be able to install its converter without
    asking the user to reinstall the whole application and its engines.
    """
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, OSError, RuntimeError):
        pass

    existing = shutil.which("ffmpeg")
    if existing:
        return existing

    if log:
        log("Installing the MP4 converter in the application Python (one time)…")
    try:
        installed = subprocess.run(
            [sys.executable, "-m", "pip", "install", "--no-input",
             "--disable-pip-version-check", "imageio-ffmpeg>=0.6,<1"],
            capture_output=True, text=True, errors="replace", timeout=300)
        if installed.returncode:
            raise RuntimeError((installed.stderr or installed.stdout)[-400:])
        importlib.invalidate_caches()
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except (OSError, RuntimeError, ImportError, subprocess.TimeoutExpired) as exc:
        raise sdcpp.EngineError(
            "The MP4 converter could not be installed in the application "
            f"Python: {exc}. Run install.bat (or ./install.sh) and then "
            "convert the saved AVI after reinstalling the converter.") from exc


def encode_mp4(
    avi: Path,
    log: Callable[[str], None] | None = None,
    *,
    keep_audio: bool = False,
) -> Path:
    """sd-cli writes AVI natively without FFmpeg; transcode to browser-playable H.264 MP4."""
    if not avi.is_file() or not avi.stat().st_size:
        raise sdcpp.EngineError(f"Video file not found: {avi}")
    try:
        ffmpeg = _ffmpeg_exe(log=log)
    except sdcpp.EngineError as exc:
        raise sdcpp.EngineError(f"Video saved as {avi}. {exc}") from exc
    mp4 = avi.with_suffix(".mp4")
    if keep_audio:
        codec_args = [
            "-map", "0:v:0", "-map", "0:a:0?",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart",
        ]
    else:
        codec_args = [
            "-an",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
        ]
    try:
        result = subprocess.run(
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
             "-i", str(avi), *codec_args, str(mp4)],
            capture_output=True, text=True, errors="replace",
        )
        if result.returncode or not mp4.is_file() or not mp4.stat().st_size:
            raise sdcpp.EngineError(
                f"Video saved as {avi}, but MP4 encoding failed: "
                f"{result.stderr[-400:]}")
    except OSError as exc:
        raise sdcpp.EngineError(f"Video saved as {avi}; MP4 encoding failed: {exc}") from exc
    avi.unlink()  # Keep only the playable result after a successful conversion.
    return mp4


def saved_avis() -> list[str]:
    """Offer only supported videos generated in the app's output folder."""
    return [p.name for p in sorted(
        (p for prefix in OUTPUT_PREFIXES
         for p in settings.OUTPUT_DIR.glob(f"{prefix}*.avi")),
        key=lambda p: p.stat().st_mtime, reverse=True) if p.is_file()]


def convert_saved_avi(name: str,
                      log: Callable[[str], None] | None = None) -> Path:
    """Recover a completed video run without loading the model or using the GPU."""
    if (not name or "/" in name or "\\" in name or Path(name).name != name
            or not name.startswith(OUTPUT_PREFIXES) or not name.endswith(".avi")):
        raise sdcpp.EngineError("Choose a saved AVI in System → Storage & help.")
    keep_audio = name.startswith(("h3-video-", "h3-video-pih3-", "ltx-2.5-"))
    return encode_mp4(settings.OUTPUT_DIR / name, log=log, keep_audio=keep_audio)


def probe_video(path: Path, log: Callable[[str], None] | None = None) -> dict:
    """Inspect duration, dimensions and audio presence using bundled FFmpeg."""
    ffmpeg = _ffmpeg_exe(log=log)
    res = subprocess.run(
        [ffmpeg, "-hide_banner", "-nostdin", "-i", str(path)],
        capture_output=True, text=True, errors="replace",
    )
    info = res.stderr or ""
    dur_m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", info)
    duration = (
        int(dur_m.group(1)) * 3600 + int(dur_m.group(2)) * 60 + float(dur_m.group(3))
        if dur_m else 0.0
    )
    size_m = re.search(r"Stream #.*Video:.*?,\s*(\d{2,5})x(\d{2,5})", info)
    width = int(size_m.group(1)) if size_m else 0
    height = int(size_m.group(2)) if size_m else 0
    has_audio = bool(re.search(r"Stream #.*Audio:", info))
    return {"duration": duration, "width": width, "height": height, "has_audio": has_audio}


def extract_avi_tail(
    source: Path,
    dest_avi: Path,
    *,
    frames: int,
    width: int,
    height: int,
    fps: int = 24,
    log: Callable[[str], None] | None = None,
) -> Path:
    """Extract the last `frames` frames + stereo PCM audio as an sd-cli-readable AVI."""
    ffmpeg = _ffmpeg_exe(log=log)
    meta = probe_video(source, log=log)
    tail_sec = frames / float(fps)
    start_sec = max(0.0, meta["duration"] - tail_sec) if meta["duration"] > 0 else 0.0
    pad_sec = max(0.0, tail_sec - meta["duration"] + 0.1) if meta["duration"] > 0 and meta["duration"] < tail_sec else 0.0
    vf = (
        f"fps={fps},scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,"
        f"crop={width}:{height},setsar=1"
    )
    if pad_sec > 0:
        vf += f",tpad=stop_mode=clone:stop_duration={pad_sec:.3f}"

    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y"]
    if start_sec > 0.01:
        cmd += ["-ss", f"{start_sec:.6f}"]
    cmd += ["-i", str(source)]
    if meta["has_audio"]:
        cmd += [
            "-vf", vf,
            "-frames:v", str(int(frames)),
            "-c:v", "mjpeg", "-q:v", "2",
            "-af", f"apad=whole_dur={tail_sec:.6f}",
            "-t", f"{tail_sec:.6f}",
            "-c:a", "pcm_s16le", "-ar", "44100", "-ac", "2",
            str(dest_avi),
        ]
    else:
        cmd += [
            "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo",
            "-map", "0:v:0", "-map", "1:a:0",
            "-vf", vf,
            "-frames:v", str(int(frames)),
            "-c:v", "mjpeg", "-q:v", "2",
            "-t", f"{tail_sec:.6f}",
            "-c:a", "pcm_s16le", "-ar", "44100", "-ac", "2",
            str(dest_avi),
        ]
    result = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    if result.returncode or not dest_avi.is_file() or not dest_avi.stat().st_size:
        raise sdcpp.EngineError(
            f"Could not extract video tail from {source.name}: {result.stderr[-400:]}"
        )
    return dest_avi


def concat_videos_mp4(
    part_a: Path,
    part_b: Path,
    output_mp4: Path,
    *,
    width: int,
    height: int,
    fps: int = 24,
    log: Callable[[str], None] | None = None,
) -> Path:
    """Seamlessly concatenate two video+audio segments into a browser-playable H.264/AAC MP4."""
    ffmpeg = _ffmpeg_exe(log=log)
    meta_a = probe_video(part_a, log=log)
    meta_b = probe_video(part_b, log=log)
    vf = (
        f"fps={fps},scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,"
        f"crop={width}:{height},setsar=1,format=yuv420p"
    )
    af = "aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,asetpts=PTS-STARTPTS"
    dur_a = max(0.05, meta_a["duration"] or 1.0)
    dur_b = max(0.05, meta_b["duration"] or 1.0)
    a0 = f"[0:a]{af}[a0]" if meta_a["has_audio"] else f"anullsrc=r=44100:cl=stereo,atrim=0:{dur_a:.6f},{af}[a0]"
    a1 = f"[1:a]{af}[a1]" if meta_b["has_audio"] else f"anullsrc=r=44100:cl=stereo,atrim=0:{dur_b:.6f},{af}[a1]"
    fc = (
        f"[0:v]{vf},setpts=PTS-STARTPTS[v0];"
        f"[1:v]{vf},setpts=PTS-STARTPTS[v1];"
        f"{a0};{a1};"
        "[v0][a0][v1][a1]concat=n=2:v=1:a=1[v][a]"
    )
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-i", str(part_a), "-i", str(part_b),
        "-filter_complex", fc,
        "-map", "[v]", "-map", "[a]",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart",
        str(output_mp4),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    if result.returncode or not output_mp4.is_file() or not output_mp4.stat().st_size:
        raise sdcpp.EngineError(
            f"Could not stitch extended video to MP4: {result.stderr[-400:]}"
        )
    return output_mp4

