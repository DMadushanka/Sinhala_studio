#!/usr/bin/env python3
"""
Sinhala Studio - Cloud GPU Video & GIF Burner Engine (Full Mobile WYSIWYG Parity)
=================================================================================
Renders a Sinhala Studio `manifest.json` + deduplicated media/font assets into a
high-quality H.264 MP4 (NVIDIA NVENC / Intel QSV / AMD AMF / libx264) or Animated GIF.

Matches Sinhala Studio Mobile's exact `buildNativeSceneSpec()` + `NativeSceneOverlayRenderer.kt`
schema 1:1:
  - Unified `layerOrder` (`effect_layer`, `shape:*`, `media:*`, `text:*`, `captions_layer`, `subtitles_layer`)
  - HarfBuzz-shaped Sinhala captions & secondary subtitles (`animType`, `animPattern`,
    `textColorArgb`, `strokeColorArgb`, `outlineStyle`, `glowStyle`, `colorWaveId`,
    `graphemeSteps`, word-level karaoke/highlight/underline/box/jump/reveal animations)
  - Overlay images (`scale`, `rotationDeg`, `flipHorizontal`, `flipVertical`, `isCircle`,
    `borderRadius`, `cropLeft/Top/Right/Bottom`, `chromaKeyColorArgb`, `maskShape`,
    `photoEffect`, `stylePreset`, and all 21 `ElementAnimationType` animations)
  - Overlay shapes (`width`, `height`, `type`, `vectorSpec.layers`, `badgeText`, gradients,
    `rotationDeg`, `flipHorizontal/Vertical`, `animationType`, `stylePreset`)
  - Background photo animations (`bgPhotoAnimation`), photo FX (`bgPhotoEffect`), & frames (`bgPhotoStyle`)
  - Edited/split background video segments & multi-clip timelines (`*Us` microsecond keys,
    crop, rotate, flip, speed, volume/mute, loop, fade) + Multi-video PIP overlays
  - All mobile visual effects (`loveEffect`, `heartEffect`, `sadEffect`, `happyEffect`,
    `rainingEffect`, `lightningEffect`, `snowfall`, `musicEffect`, `cyberGlitch`, `cinemaBars`,
    `vhsRetro`, `neonFrame`, `sparkleBokeh`, `matrixRain`, `sakuraPetals`, `starfieldWarp`, etc.)
  - Full Color Grading + Audio Studio multi-track mixing
"""

import bisect
import colorsys
import json
import math
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps, features as pil_features

try:
    import numpy as np
except Exception:
    np = None

try:
    from flutter_native_renderer import (
        ensure_nvidia_egl_ready,
        is_flutter_native_renderer_available,
        probe_gpu_embedder,
        stream_flutter_native_frames,
    )
except Exception:
    def ensure_nvidia_egl_ready(*args, **kwargs) -> Dict[str, str]:  # type: ignore
        return {}

    def probe_gpu_embedder(*args, **kwargs) -> Dict[str, Any]:  # type: ignore
        return {"available": False, "hwGpu": False}

    def is_flutter_native_renderer_available(*args, **kwargs) -> bool:  # type: ignore
        return False

    def stream_flutter_native_frames(*args, **kwargs) -> Dict[str, Any]:  # type: ignore
        raise RuntimeError("flutter_native_renderer module not available")

try:
    from flutter_web_renderer import (
        is_flutter_web_renderer_available,
        stream_flutter_web_frames,
    )
except Exception:
    def is_flutter_web_renderer_available(*args, **kwargs) -> bool:  # type: ignore
        return False

    def stream_flutter_web_frames(*args, **kwargs) -> Dict[str, Any]:  # type: ignore
        raise RuntimeError("flutter_web_renderer module not available")

ProgressCb = Optional[Callable[[float, str], None]]
CancelCb = Optional[Callable[[], bool]]


_GPU_CAPS_CACHE: Dict[str, Dict[str, Any]] = {}
_BTBN_FFMPEG_URL = (
    "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/"
    "ffmpeg-master-latest-linux64-gpl.tar.xz"
)
_PREFERRED_FFMPEG: Dict[str, str] = {"ffmpeg": "", "ffprobe": ""}


def _ffmpeg_has_filter(ffmpeg_bin: str, filter_name: str) -> bool:
    try:
        out = subprocess.check_output(
            [ffmpeg_bin, "-hide_banner", "-filters"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=8,
        )
        return filter_name in out
    except Exception:
        return False


def resolve_best_ffmpeg(
    ffmpeg_bin: str = "ffmpeg",
    ffprobe_bin: str = "ffprobe",
    worker_dir: Optional[str] = None,
) -> Tuple[str, str]:
    """Prefers BtbN CUDA-enabled FFmpeg if installed locally on Linux."""
    if ffmpeg_bin == "ffmpeg":
        if _PREFERRED_FFMPEG["ffmpeg"] and os.path.isfile(_PREFERRED_FFMPEG["ffmpeg"]):
            ff = _PREFERRED_FFMPEG["ffmpeg"]
            fp = _PREFERRED_FFMPEG["ffprobe"] if (ffprobe_bin == "ffprobe" and os.path.isfile(_PREFERRED_FFMPEG["ffprobe"])) else ffprobe_bin
            return ff, fp
        candidates = []
        if worker_dir:
            candidates.append(os.path.join(worker_dir, "ffmpeg_btbn"))
        here = os.path.dirname(os.path.abspath(__file__))
        candidates.append(os.path.join(here, "ffmpeg_btbn"))
        candidates.append("/content/sinhala_studio_worker/ffmpeg_btbn")
        for d in candidates:
            cand_ff = os.path.join(d, "ffmpeg")
            cand_fp = os.path.join(d, "ffprobe")
            if os.path.isfile(cand_ff):
                _PREFERRED_FFMPEG["ffmpeg"] = cand_ff
                if os.path.isfile(cand_fp):
                    _PREFERRED_FFMPEG["ffprobe"] = cand_fp
                return cand_ff, (cand_fp if (ffprobe_bin == "ffprobe" and os.path.isfile(cand_fp)) else ffprobe_bin)
    return ffmpeg_bin, ffprobe_bin


def ensure_btbn_cuda_ffmpeg(worker_dir: Optional[str] = None) -> Tuple[str, str]:
    """
    On Linux x64 with an NVIDIA GPU (Google Colab T4), ensures an FFmpeg build
    with full CUDA filters (`overlay_cuda`, `scale_cuda`, `h264_nvenc`) is installed.
    Stock Ubuntu `apt` FFmpeg lacks `overlay_cuda`, so this downloads BtbN's
    official static linux64-gpl build (~45 MB, ~1.5s on Colab) into `worker_dir/ffmpeg_btbn/`.
    """
    ff_cur, fp_cur = resolve_best_ffmpeg("ffmpeg", "ffprobe", worker_dir)
    if not sys.platform.startswith("linux"):
        return ff_cur, fp_cur

    # Skip download if no NVIDIA GPU is attached
    has_nv = False
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        has_nv = bool(out)
    except Exception:
        has_nv = False
    if not has_nv:
        return ff_cur, fp_cur

    if _ffmpeg_has_filter(ff_cur, "overlay_cuda"):
        return ff_cur, fp_cur

    base = worker_dir or os.path.dirname(os.path.abspath(__file__))
    dest_dir = os.path.join(base, "ffmpeg_btbn")
    os.makedirs(dest_dir, exist_ok=True)
    dest_ff = os.path.join(dest_dir, "ffmpeg")
    dest_fp = os.path.join(dest_dir, "ffprobe")
    if os.path.isfile(dest_ff) and _ffmpeg_has_filter(dest_ff, "overlay_cuda"):
        _PREFERRED_FFMPEG["ffmpeg"] = dest_ff
        if os.path.isfile(dest_fp):
            _PREFERRED_FFMPEG["ffprobe"] = dest_fp
        _GPU_CAPS_CACHE.clear()
        return dest_ff, (dest_fp if os.path.isfile(dest_fp) else fp_cur)

    import tarfile
    import urllib.request

    tar_path = os.path.join(dest_dir, "ffmpeg_btbn.tar.xz")
    try:
        req = urllib.request.Request(
            _BTBN_FFMPEG_URL,
            headers={"User-Agent": "SinhalaStudio-CloudBurner/1.0"},
        )
        with urllib.request.urlopen(req, timeout=90) as resp, open(tar_path, "wb") as out_f:
            shutil.copyfileobj(resp, out_f, length=1024 * 1024)
        with tarfile.open(tar_path, "r:xz") as tf:
            for member in tf.getmembers():
                bname = os.path.basename(member.name)
                if bname in ("ffmpeg", "ffprobe") and member.isfile():
                    out_p = os.path.join(dest_dir, bname)
                    src_f = tf.extractfile(member)
                    if src_f is not None:
                        with src_f, open(out_p, "wb") as dst_f:
                            shutil.copyfileobj(src_f, dst_f)
                        os.chmod(out_p, 0o755)
    finally:
        if os.path.exists(tar_path):
            try:
                os.remove(tar_path)
            except Exception:
                pass

    if os.path.isfile(dest_ff):
        _PREFERRED_FFMPEG["ffmpeg"] = dest_ff
        if os.path.isfile(dest_fp):
            _PREFERRED_FFMPEG["ffprobe"] = dest_fp
        _GPU_CAPS_CACHE.clear()
        return dest_ff, (dest_fp if os.path.isfile(dest_fp) else fp_cur)
    return ff_cur, fp_cur


def detect_gpu_capabilities(ffmpeg_bin: str = "ffmpeg") -> Dict[str, Any]:
    """
    Probes GPU encoder & CUDA filter capabilities once per process and caches them:
      - `encoder`, `gpuLabel`, `ffmpegBin`
      - `nvencPresetMode` ('p' for p1..p7 or 'legacy' for slow/hq/fast)
      - `nvencHasTuneHq`, `nvencHasSpatialAq`, `nvencHasTemporalAq`, `nvencHasLookahead`
      - `hasOverlayCuda`, `overlayCudaBaseFmt`, `overlayCudaOvlFmt`
        (live 1-frame smoke test of `-init_hw_device cuda` + `hwupload_cuda` + `overlay_cuda` -> `h264_nvenc`)
    """
    ffmpeg_bin, _ = resolve_best_ffmpeg(ffmpeg_bin, "ffprobe")
    cached = _GPU_CAPS_CACHE.get(ffmpeg_bin)
    if cached is not None:
        return cached

    gpu_name = ""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        if out:
            gpu_name = out.splitlines()[0].strip()
    except Exception:
        pass

    encoders_txt = ""
    try:
        encoders_txt = subprocess.check_output(
            [ffmpeg_bin, "-hide_banner", "-encoders"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=8,
        )
    except Exception:
        pass

    caps: Dict[str, Any] = {
        "ffmpegBin": ffmpeg_bin,
        "encoder": "libx264",
        "gpuLabel": f"{gpu_name} (CPU x264)" if gpu_name else "Cloud CPU (x264)",
        "nvencPresetMode": "p",
        "nvencHasTuneHq": False,
        "nvencHasSpatialAq": False,
        "nvencHasTemporalAq": False,
        "nvencHasLookahead": False,
        "hasOverlayCuda": False,
        "overlayCudaBaseFmt": "nv12",
        "overlayCudaOvlFmt": "rgba",
        "hasScaleCudaRgba": False,
        "hasDirectViaOverlayCuda": False,
    }

    if gpu_name and "h264_nvenc" in encoders_txt:
        try:
            # CRITICAL: NVIDIA Turing+ GPUs (Tesla T4 / L4 / RTX) enforce a strict
            # minimum width of 145 px for h264_nvenc! Using 64x64 ALWAYS fails on T4!
            probe = subprocess.run(
                [
                    ffmpeg_bin, "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", "color=c=black:s=320x240:r=24:d=0.1",
                    "-pix_fmt", "yuv420p",
                    "-c:v", "h264_nvenc", "-b:v", "0", "-f", "null", "-",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                timeout=12,
            )
            if probe.returncode != 0:
                err_txt = (probe.stderr or "").strip().splitlines()
                print(f"  [NVENC probe note] {' | '.join(err_txt[-3:])}")
            if probe.returncode == 0:
                caps["encoder"] = "h264_nvenc"
                caps["gpuLabel"] = f"{gpu_name} (NVENC GPU)"
                nv_help = ""
                try:
                    nv_help = subprocess.check_output(
                        [ffmpeg_bin, "-hide_banner", "-h", "encoder=h264_nvenc"],
                        stderr=subprocess.STDOUT,
                        text=True,
                        timeout=6,
                    )
                except Exception:
                    nv_help = ""
                caps["nvencPresetMode"] = "p" if (" p4 " in nv_help or "\tp4 " in nv_help or "p4 " in nv_help) else "legacy"
                caps["nvencHasTuneHq"] = "-tune" in nv_help and "hq" in nv_help
                caps["nvencHasSpatialAq"] = "-spatial-aq" in nv_help
                caps["nvencHasTemporalAq"] = "-temporal-aq" in nv_help
                caps["nvencHasLookahead"] = "-rc-lookahead" in nv_help

                # Live 1-frame smoke test for full NVIDIA T4 GPU overlay_cuda -> h264_nvenc
                # Uses 320x240 (>= 145px T4 NVENC min width) and explicit cuda:0 device init.
                last_cu_err = ""
                for base_fmt, ovl_fmt in (
                    ("nv12", "rgba"),
                    ("yuv420p", "rgba"),
                    ("yuv420p", "yuva420p"),
                    ("nv12", "yuva420p"),
                ):
                    try:
                        cu_probe = subprocess.run(
                            [
                                ffmpeg_bin, "-hide_banner", "-loglevel", "error",
                                "-init_hw_device", "cuda=cuda:0",
                                "-filter_hw_device", "cuda",
                                "-f", "lavfi", "-i", "color=c=black:s=320x240:r=24:d=0.1",
                                "-f", "lavfi", "-i", "color=c=red:s=320x240:r=24:d=0.1",
                                "-filter_complex",
                                f"[0:v]format={base_fmt},hwupload_cuda[b];"
                                f"[1:v]format={ovl_fmt},hwupload_cuda[o];"
                                f"[b][o]overlay_cuda=0:0:shortest=1[v]",
                                "-map", "[v]",
                                "-c:v", "h264_nvenc", "-rc", "vbr", "-cq", "18", "-b:v", "0",
                                "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                                "-f", "null", "-",
                            ],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.PIPE,
                            text=True,
                            timeout=12,
                        )
                        if cu_probe.returncode == 0:
                            caps["hasOverlayCuda"] = True
                            caps["overlayCudaBaseFmt"] = base_fmt
                            caps["overlayCudaOvlFmt"] = ovl_fmt
                            break
                        last_cu_err = (cu_probe.stderr or "").strip().splitlines()[-1:] if cu_probe.stderr else []
                        last_cu_err = last_cu_err[0] if last_cu_err else ""
                    except Exception as cu_exc:
                        last_cu_err = str(cu_exc)
                        continue
                if not caps["hasOverlayCuda"] and last_cu_err:
                    print(f"  [overlay_cuda probe note] {last_cu_err}")

                # Live 1-frame smoke test for GPU RGBA -> NV12 colorspace conversion (`scale_cuda=format=nv12`)
                # Used when Flutter renders full opaque BG+Overlay frames to avoid CPU swscale on 2 vCPUs!
                try:
                    sc_probe = subprocess.run(
                        [
                            ffmpeg_bin, "-hide_banner", "-loglevel", "error",
                            "-init_hw_device", "cuda=cuda:0",
                            "-filter_hw_device", "cuda",
                            "-f", "lavfi", "-i", "color=c=black:s=320x240:r=24:d=0.1",
                            "-filter_complex",
                            "[0:v]format=rgba,hwupload_cuda,scale_cuda=320:240:format=nv12,setsar=1[v]",
                            "-map", "[v]",
                            "-c:v", "h264_nvenc", "-rc", "vbr", "-cq", "20", "-b:v", "0",
                            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                            "-f", "null", "-",
                        ],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=12,
                    )
                    caps["hasScaleCudaRgba"] = sc_probe.returncode == 0
                except Exception:
                    caps["hasScaleCudaRgba"] = False

                # Live 1-frame smoke test for in-graph `color=...,hwupload_cuda` + `overlay_cuda`
                # (used when Flutter renders full opaque BG+Overlay RGBA frames & scale_cuda=OFF)
                if caps["hasOverlayCuda"] and caps["overlayCudaOvlFmt"] == "rgba" and not caps["hasScaleCudaRgba"]:
                    try:
                        base_cu_fmt = str(caps["overlayCudaBaseFmt"] or "yuv420p")
                        dvo_probe = subprocess.run(
                            [
                                ffmpeg_bin, "-hide_banner", "-loglevel", "error",
                                "-init_hw_device", "cuda=cuda:0",
                                "-filter_hw_device", "cuda",
                                "-f", "lavfi", "-i", "color=c=red:s=320x240:r=24:d=0.1",
                                "-filter_complex",
                                f"color=c=black:s=320x240:r=24,format={base_cu_fmt},setsar=1,hwupload_cuda[vblk_cu];"
                                f"[0:v]format=rgba,setsar=1,hwupload_cuda[vovl_cu];"
                                f"[vblk_cu][vovl_cu]overlay_cuda=0:0:shortest=1[v]",
                                "-map", "[v]",
                                "-c:v", "h264_nvenc", "-rc", "vbr", "-cq", "20", "-b:v", "0",
                                "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                                "-f", "null", "-",
                            ],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            timeout=12,
                        )
                        caps["hasDirectViaOverlayCuda"] = dvo_probe.returncode == 0
                    except Exception:
                        caps["hasDirectViaOverlayCuda"] = False
        except Exception as nv_exc:
            print(f"  [NVENC probe exception] {nv_exc}")
    elif "h264_qsv" in encoders_txt and os.name == "nt":
        caps["encoder"] = "h264_qsv"
        caps["gpuLabel"] = "Intel QuickSync GPU"
    elif "h264_amf" in encoders_txt and os.name == "nt":
        caps["encoder"] = "h264_amf"
        caps["gpuLabel"] = "AMD AMF GPU"

    _GPU_CAPS_CACHE[ffmpeg_bin] = caps
    return caps


def detect_gpu_and_encoder(ffmpeg_bin: str = "ffmpeg") -> Tuple[str, str]:
    """Returns (encoder_name, human_gpu_label), preferring NVIDIA NVENC on Colab T4."""
    caps = detect_gpu_capabilities(ffmpeg_bin)
    return str(caps["encoder"]), str(caps["gpuLabel"])


def _argb_to_rgba(argb: Any, default: Tuple[int, int, int, int] = (255, 255, 255, 255)) -> Tuple[int, int, int, int]:
    if argb is None:
        return default
    if isinstance(argb, str):
        s = argb.strip().lstrip("#")
        try:
            if len(s) == 6:
                return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16), 255)
            if len(s) == 8:
                return (int(s[2:4], 16), int(s[4:6], 16), int(s[6:8], 16), int(s[0:2], 16))
        except Exception:
            return default
        return default
    try:
        v = int(argb) & 0xFFFFFFFF
        a = (v >> 24) & 0xFF
        r = (v >> 16) & 0xFF
        g = (v >> 8) & 0xFF
        b = v & 0xFF
        return (r, g, b, a)
    except Exception:
        return default


def _rgb_hex(rgba: Tuple[int, int, int, int]) -> str:
    return f"0x{rgba[0]:02x}{rgba[1]:02x}{rgba[2]:02x}"


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _hash_f(seed: float) -> float:
    x = math.sin(seed * 127.1 + 311.7) * 43758.5453123
    return x - math.floor(x)


def _aligned_center(norm: float, parent_dim: float, child_dim: float) -> float:
    """Exact Flutter Align(Alignment(norm * 2 - 1, ...)) center coordinate."""
    n = _clamp(float(norm), 0.0, 1.0)
    top_left = n * (parent_dim - child_dim)
    return top_left + child_dim * 0.5


def _seconds_from_spec(d: Dict[str, Any], us_key: str, ms_key: str, sec_key: str, default: float = 0.0) -> float:
    if d.get(us_key) is not None:
        try:
            return float(d[us_key]) / 1_000_000.0
        except Exception:
            pass
    if d.get(ms_key) is not None:
        try:
            return float(d[ms_key]) / 1000.0
        except Exception:
            pass
    if d.get(sec_key) is not None:
        try:
            return float(d[sec_key])
        except Exception:
            pass
    return default


def _has_audio_stream(path: str, ffprobe_bin: str = "ffprobe") -> bool:
    if not path or not os.path.exists(path):
        return False
    try:
        out = subprocess.check_output(
            [
                ffprobe_bin, "-v", "error", "-select_streams", "a",
                "-show_entries", "stream=codec_type", "-of", "csv=p=0", path,
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        ).strip()
        return bool(out)
    except Exception:
        return False


def _probe_duration(path: str, ffprobe_bin: str = "ffprobe") -> float:
    if not path or not os.path.exists(path):
        return 0.0
    try:
        out = subprocess.check_output(
            [
                ffprobe_bin, "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1", path,
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        ).strip()
        return max(0.0, float(out))
    except Exception:
        return 0.0


def _atempo_chain(speed: float) -> str:
    """Builds a valid FFmpeg atempo chain for any playback speed (0.25x .. 4.0x)."""
    s = _clamp(float(speed), 0.25, 4.0)
    if abs(s - 1.0) < 0.01:
        return "anull"
    parts = []
    while s > 2.0:
        parts.append("atempo=2.0")
        s /= 2.0
    while s < 0.5:
        parts.append("atempo=0.5")
        s /= 0.5
    parts.append(f"atempo={s:.4f}")
    return ",".join(parts)


def _build_audio_fx_filters(fx: Any, total_dur_sec: float = 0.0, include_volume: bool = True) -> List[str]:
    """Translates Sinhala Studio Mobile's `AudioFxSettings` JSON into FFmpeg audio filters."""
    if not isinstance(fx, dict):
        return []
    chain: List[str] = []
    spd = _clamp(float(fx.get("speed") if fx.get("speed") is not None else 1.0), 0.5, 2.0)
    if abs(spd - 1.0) > 0.01:
        chain.append(_atempo_chain(spd))
    bass = _clamp(float(fx.get("bassBoost") or 0.0), 0.0, 1.0)
    if bass > 0.02:
        chain.append(f"bass=g={bass * 9.0:.2f}:f=110:w=0.6")
    treble = _clamp(float(fx.get("treble") or 0.0), -1.0, 1.0)
    if abs(treble) > 0.02:
        chain.append(f"treble=g={treble * 8.0:.2f}:f=5500:w=0.6")
    clarity = _clamp(float(fx.get("vocalClarity") or 0.0), 0.0, 1.0)
    if clarity > 0.02:
        chain.append(f"equalizer=f=2800:t=q:w=1.2:g={clarity * 6.0:.2f}")
    echo_amt = _clamp(float(fx.get("echo") or 0.0), 0.0, 1.0)
    if echo_amt > 0.04:
        decay = _clamp(0.2 + echo_amt * 0.45, 0.15, 0.7)
        chain.append(f"aecho=0.8:0.88:220:{decay:.2f}")
    if bool(fx.get("normalizeLoudness", False)):
        chain.append("dynaudnorm=f=150:g=15")
    if include_volume:
        vol = _clamp(float(fx.get("volume") if fx.get("volume") is not None else 1.0), 0.0, 2.5)
        if abs(vol - 1.0) > 0.01:
            chain.append(f"volume={vol:.3f}")
    fade_in = float(fx.get("fadeInSeconds") or 0.0)
    fade_out = float(fx.get("fadeOutSeconds") or 0.0)
    if fade_in > 0.04:
        chain.append(f"afade=t=in:st=0:d={fade_in:.3f}")
    if fade_out > 0.04 and total_dur_sec > fade_out + 0.05:
        chain.append(f"afade=t=out:st={max(0.0, total_dur_sec - fade_out):.3f}:d={fade_out:.3f}")
    return chain


_FALLBACK_SINHALA_FONT_CACHE: Optional[str] = None


def _find_fallback_sinhala_font() -> Optional[str]:
    """Finds a genuine Sinhala-capable TrueType/OpenType font on Linux/Windows
    BEFORE ever falling back to DejaVu (which has zero Sinhala glyphs!)."""
    global _FALLBACK_SINHALA_FONT_CACHE
    if _FALLBACK_SINHALA_FONT_CACHE and os.path.isfile(_FALLBACK_SINHALA_FONT_CACHE):
        return _FALLBACK_SINHALA_FONT_CACHE

    priority_candidates = [
        "/usr/share/fonts/truetype/noto/NotoSansSinhala-Bold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansSinhala-Regular.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansSinhalaUI-Bold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansSinhalaUI-Regular.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansSinhala-Bold.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansSinhala-Regular.ttf",
        "/usr/share/fonts/truetype/sinhala/lklug.ttf",
        "/usr/share/fonts/truetype/lklug/lklug.ttf",
        r"C:\Windows\Fonts\NirmalaB.ttf",
        r"C:\Windows\Fonts\Nirmala.ttf",
        r"C:\Windows\Fonts\iskpotab.ttf",
        r"C:\Windows\Fonts\iskpota.ttf",
    ]
    for c in priority_candidates:
        if os.path.isfile(c):
            _FALLBACK_SINHALA_FONT_CACHE = c
            return c

    # Recursive scan of Linux font directories for ANY installed Sinhala font
    sinhala_hits: List[Tuple[int, str]] = []
    for root_dir in ("/usr/share/fonts", "/usr/local/share/fonts"):
        if not os.path.isdir(root_dir):
            continue
        for cur_dir, _, files in os.walk(root_dir):
            for fname in files:
                low = fname.lower()
                if not low.endswith((".ttf", ".otf")):
                    continue
                if "sinhala" not in low and "lklug" not in low:
                    continue
                full_p = os.path.join(cur_dir, fname)
                rank = 50
                if "notosanssinhala" in low and "bold" in low:
                    rank = 100
                elif "notosanssinhala" in low:
                    rank = 90
                elif "notoserifsinhala" in low:
                    rank = 80
                elif "sinhala" in low and "bold" in low:
                    rank = 75
                elif "lklug" in low:
                    rank = 65
                sinhala_hits.append((rank, full_p))
    if sinhala_hits:
        sinhala_hits.sort(key=lambda item: item[0], reverse=True)
        _FALLBACK_SINHALA_FONT_CACHE = sinhala_hits[0][1]
        return _FALLBACK_SINHALA_FONT_CACHE

    # Last-resort Latin fallback if no Sinhala font exists on the machine
    for c in (
        "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
    ):
        if os.path.isfile(c):
            _FALLBACK_SINHALA_FONT_CACHE = c
            return c
    return None


def _compute_element_anim_state(
    anim_type: str,
    t_sec: float,
    start_sec: float,
    speed: float,
    ref_w: float,
    ref_h: float,
    ui_scale: float,
) -> Tuple[float, float, float, float, float, float]:
    """
    Exact Python port of NativeSceneOverlayRenderer.kt's `computeElementAnimTransform`:
    Returns (alpha, scale_x, scale_y, dx_px, dy_px, rot_deg).
    """
    atype = (anim_type or "none").strip()
    if not atype or atype == "none":
        return 1.0, 1.0, 1.0, 0.0, 0.0, 0.0

    spd = _clamp(float(speed or 1.0), 0.25, 3.0)
    t = max(0.0, (t_sec - start_sec) * spd)
    dur = 0.65
    p = _clamp(t / dur, 0.0, 1.0)
    ease_cubic = 1.0 - (1.0 - p) ** 3
    c1 = 1.70158
    c3 = c1 + 1.0
    ease_back = 1.0 + c3 * ((p - 1.0) ** 3) + c1 * ((p - 1.0) ** 2)

    # Bounce-out curve
    x = p
    n1, d1 = 7.5625, 2.75
    if x < 1.0 / d1:
        bounce_out = n1 * x * x
    elif x < 2.0 / d1:
        x -= 1.5 / d1
        bounce_out = n1 * x * x + 0.75
    elif x < 2.5 / d1:
        x -= 2.25 / d1
        bounce_out = n1 * x * x + 0.9375
    else:
        x -= 2.625 / d1
        bounce_out = n1 * x * x + 0.984375

    alpha, sx, sy, dx, dy, rot = 1.0, 1.0, 1.0, 0.0, 0.0, 0.0

    if atype == "fadeIn":
        alpha = ease_cubic
    elif atype == "popIn":
        sc = _clamp(0.18 + 0.82 * ease_back, 0.1, 1.35)
        sx = sy = sc
        alpha = ease_cubic
    elif atype == "zoomIn":
        sc = 0.45 + 0.55 * ease_cubic
        sx = sy = sc
        alpha = ease_cubic
    elif atype == "zoomOut":
        sc = 1.65 - 0.65 * ease_cubic
        sx = sy = sc
        alpha = ease_cubic
    elif atype == "slideUp":
        dy = ref_h * 0.48 * (1.0 - ease_cubic)
        alpha = ease_cubic
    elif atype == "slideDown":
        dy = -ref_h * 0.48 * (1.0 - ease_cubic)
        alpha = ease_cubic
    elif atype == "slideLeft":
        dx = ref_w * 0.55 * (1.0 - ease_cubic)
        alpha = ease_cubic
    elif atype == "slideRight":
        dx = -ref_w * 0.55 * (1.0 - ease_cubic)
        alpha = ease_cubic
    elif atype == "bounceDrop":
        dy = -ref_h * 0.42 * (1.0 - bounce_out)
        sx = sy = 0.8 + 0.2 * bounce_out
        alpha = _clamp(p * 3.0, 0.0, 1.0)
    elif atype == "rotateIn":
        sc = _clamp(0.4 + 0.6 * ease_back, 0.1, 1.25)
        sx = sy = sc
        rot = math.degrees((1.0 - ease_back) * -0.95)
        alpha = ease_cubic
    elif atype == "flip3D":
        sx = _clamp(0.06 + 0.94 * ease_back, 0.06, 1.15)
        alpha = ease_cubic
    elif atype == "floatDrift":
        dy = math.sin(t * 2.4) * 7.5 * ui_scale
        rot = math.degrees(math.sin(t * 1.6) * 0.045)
    elif atype == "pulseBeat":
        sc = 1.0 + 0.11 * ((1.0 - ((t * 1.9) % 1.0)) ** 4.0)
        sx = sy = sc
    elif atype == "slowSpin":
        rot = math.degrees((t * 1.15) % math.tau)
    elif atype == "pendulumSwing":
        rot = math.degrees(math.sin(t * 2.8) * 0.17)
    elif atype == "jellyWobble":
        wv = math.sin(t * 6.0)
        sx = 1.0 + 0.08 * wv
        sy = 1.0 - 0.08 * wv
    elif atype == "shakeJitter":
        if math.sin(t * 3.8) > 0.35:
            dx = math.sin(t * 58.0) * 4.5 * ui_scale
            dy = math.cos(t * 51.0) * 3.0 * ui_scale
            rot = math.degrees(math.sin(t * 43.0) * 0.04)
    elif atype == "glitchFlicker":
        if math.sin(t * 24.0) > 0.72:
            dx = math.sin(t * 97.0) * 6.5 * ui_scale
            alpha = 0.65
    elif atype == "heartbeat":
        cyc = (t * 1.35) % 1.0
        if cyc < 0.14:
            pulse = math.sin((cyc / 0.14) * math.pi)
        elif 0.20 <= cyc < 0.34:
            pulse = 0.75 * math.sin(((cyc - 0.20) / 0.14) * math.pi)
        else:
            pulse = 0.0
        sx = sy = 1.0 + 0.12 * pulse
    elif atype == "kenBurnsZoom":
        sc = 1.0 + 0.16 * (0.5 - 0.5 * math.cos(t * 0.45))
        sx = sy = sc
        dx = math.sin(t * 0.35) * ref_w * 0.035
        dy = math.cos(t * 0.28) * ref_h * 0.025
    elif atype == "orbitDrift":
        dx = math.cos(t * 2.1) * 8.0 * ui_scale
        dy = math.sin(t * 2.1) * 6.0 * ui_scale

    return _clamp(alpha, 0.0, 1.0), sx, sy, dx, dy, rot


def _apply_chroma_key_rgba(
    img: Image.Image,
    key_rgba: Tuple[int, int, int, int],
    intensity: float,
    spill: float,
) -> Image.Image:
    """Fast chroma-key removal with smooth edge alpha & spill suppression."""
    im = img.convert("RGBA")
    if np is None:
        return im
    arr = np.asarray(im, dtype=np.float32).copy()
    r, g, b, a = arr[..., 0], arr[..., 1], arr[..., 2], arr[..., 3]
    kr, kg, kb = float(key_rgba[0]), float(key_rgba[1]), float(key_rgba[2])

    # YCbCr chroma distance (matches Android 3-pass chroma key closely!)
    def to_cbcr(rr, gg, bb):
        cb = -0.168736 * rr - 0.331264 * gg + 0.5 * bb
        cr = 0.5 * rr - 0.418688 * gg - 0.081312 * bb
        return cb, cr

    cb, cr = to_cbcr(r, g, b)
    kcb, kcr = to_cbcr(kr, kg, kb)
    dist = np.sqrt((cb - kcb) ** 2 + (cr - kcr) ** 2) / 181.0

    thresh = _clamp(0.10 + float(intensity) * 0.45, 0.05, 0.72)
    soft = max(0.05, thresh * 0.38)
    mask = np.clip((dist - thresh) / soft, 0.0, 1.0)
    arr[..., 3] = a * mask

    # Spill suppression on semi-transparent edges
    if spill > 0.05 and kg >= kr and kg >= kb:
        sp = _clamp(float(spill), 0.0, 1.0)
        avg_rb = 0.5 * (r + b)
        excess = np.maximum(0.0, g - avg_rb)
        arr[..., 1] = np.clip(g - excess * sp * (1.0 - mask * 0.65), 0.0, 255.0)

    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA")


def _apply_photo_effect_image(img: Image.Image, effect: str, intensity: float, t_sec: float) -> Image.Image:
    """Applies pixel-level PhotoEffectType transforms (blur, mosaic, oldPhoto, negative, rgbSplit, etc.)."""
    fx = (effect or "none").strip()
    k = _clamp(float(intensity or 0.7), 0.0, 1.0)
    if fx in ("", "none") or k <= 0.02:
        return img

    im = img.convert("RGBA")
    r, g, b, a = im.split()
    rgb = Image.merge("RGB", (r, g, b))

    if fx == "softBlur":
        rad = max(1.0, 10.0 * k)
        return im.filter(ImageFilter.GaussianBlur(radius=rad))
    if fx == "motionBlur":
        rad = max(1.0, 7.0 * k)
        return im.filter(ImageFilter.GaussianBlur(radius=rad))
    if fx in ("mosaicSquare", "mosaicDots"):
        w, h = im.size
        blk = max(4, int(round(4 + 22 * k)))
        small = im.resize((max(1, w // blk), max(1, h // blk)), Image.NEAREST)
        return small.resize((w, h), Image.NEAREST)
    if fx == "punkNegative":
        inv_rgb = ImageOps.invert(rgb)
        out_rgb = Image.blend(rgb, inv_rgb, k)
        return Image.merge("RGBA", (*out_rgb.split(), a))
    if fx == "oldPhoto":
        gray = ImageOps.grayscale(rgb)
        sepia = ImageOps.colorize(gray, black="#2A1B0E", white="#F6E5C6")
        out_rgb = Image.blend(rgb, sepia, k * 0.92)
        return Image.merge("RGBA", (*out_rgb.split(), a))
    if fx == "lomoRetro":
        out_rgb = ImageEnhance.Contrast(rgb).enhance(1.0 + 0.35 * k)
        out_rgb = ImageEnhance.Color(out_rgb).enhance(1.0 + 0.30 * k)
        return Image.merge("RGBA", (*out_rgb.split(), a))
    if fx == "stylizeSketch":
        edges = ImageOps.invert(rgb.filter(ImageFilter.CONTOUR))
        out_rgb = Image.blend(rgb, edges, k * 0.85)
        return Image.merge("RGBA", (*out_rgb.split(), a))
    if fx in ("rgbSplit", "punkGlitch", "badTv"):
        shift = max(2, int(round((6 + 14 * k) * (0.7 + 0.5 * abs(math.sin(t_sec * 9.0))))))
        r_ch = ImageChops.offset(r, shift, 0)
        b_ch = ImageChops.offset(b, -shift, 0)
        return Image.merge("RGBA", (r_ch, g, b_ch, a))
    if fx == "glowPurple":
        tint = Image.new("RGB", rgb.size, (168, 85, 247))
        out_rgb = Image.blend(rgb, tint, 0.25 * k)
        return Image.merge("RGBA", (*out_rgb.split(), a))
    if fx == "punkRainbow":
        hue = (t_sec * 0.25) % 1.0
        cr, cg, cb = colorsys.hsv_to_rgb(hue, 0.85, 1.0)
        tint = Image.new("RGB", rgb.size, (int(cr * 255), int(cg * 255), int(cb * 255)))
        out_rgb = Image.blend(rgb, tint, 0.28 * k)
        return Image.merge("RGBA", (*out_rgb.split(), a))
    return im


def _draw_photo_effect_overlay(
    layer: Image.Image,
    rect: Tuple[int, int, int, int],
    effect: str,
    intensity: float,
    t_sec: float,
    ui_scale: float,
) -> None:
    """Draws luminous/particle PhotoEffectType overlays (blingStars, faculaBokeh, faculaHeart, prismLight, neonSpiral, etc.)."""
    fx = (effect or "none").strip()
    k = _clamp(float(intensity or 0.7), 0.0, 1.0)
    if fx in ("", "none") or k <= 0.02:
        return
    x0, y0, x1, y1 = rect
    w = max(1, x1 - x0)
    h = max(1, y1 - y0)
    d = ImageDraw.Draw(layer)

    if fx in ("blingStars", "pearlGlow", "vibeCelebrate"):
        cnt = int(12 + 16 * k)
        for i in range(cnt):
            px = x0 + _hash_f(i * 19.3) * w
            py = y0 + _hash_f(i * 41.7) * h
            tw = 0.4 + 0.6 * (0.5 + 0.5 * math.sin(t_sec * 4.5 + i * 1.7))
            sz = (4.0 + (i % 5) * 2.5) * ui_scale * (0.6 + 0.5 * k)
            al = int(_clamp(235 * k * tw, 30, 245))
            col = (255, 250, 210, al) if fx != "vibeCelebrate" else (
                *[int(c * 255) for c in colorsys.hsv_to_rgb(_hash_f(i * 7.1), 0.9, 1.0)], al
            )
            d.line((px - sz, py, px + sz, py), fill=col, width=max(1, int(1.8 * ui_scale)))
            d.line((px, py - sz, px, py + sz), fill=col, width=max(1, int(1.8 * ui_scale)))
            d.ellipse((px - sz * 0.35, py - sz * 0.35, px + sz * 0.35, py + sz * 0.35), fill=(255, 255, 255, al))
    elif fx in ("faculaBokeh", "faculaHeart"):
        cnt = int(10 + 12 * k)
        for i in range(cnt):
            px = x0 + ((_hash_f(i * 13.1) + math.sin(t_sec * 0.7 + i) * 0.03) % 1.0) * w
            py = y0 + ((_hash_f(i * 29.7) - t_sec * 0.05) % 1.0) * h
            rad = (8.0 + (i % 4) * 5.0) * ui_scale * (0.7 + 0.5 * k)
            al = int(_clamp(115 * k * (0.5 + 0.5 * math.sin(t_sec * 2.5 + i)), 20, 145))
            col = (255, 110, 175, al) if fx == "faculaHeart" else (255, 235, 180, al)
            d.ellipse((px - rad, py - rad, px + rad, py + rad), fill=col)
    elif fx in ("prismLight", "lensLight", "lightLeaks", "sunlight"):
        al = int(_clamp(95 * k, 15, 130))
        shift = int(math.sin(t_sec * 1.1) * w * 0.08)
        d.ellipse((x0 - w * 0.25 + shift, y0 - h * 0.2, x0 + w * 0.55 + shift, y0 + h * 0.55), fill=(255, 180, 90, al))
        if fx == "prismLight":
            d.ellipse((x1 - w * 0.55 - shift, y1 - h * 0.55, x1 + w * 0.25 - shift, y1 + h * 0.2), fill=(90, 210, 255, al))
    elif fx == "neonSpiral":
        cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        rx, ry = w * 0.42, h * 0.36
        pts = []
        for i in range(60):
            ang = i * 0.25 + t_sec * 2.0
            frac = i / 60.0
            pts.append((cx + math.cos(ang) * rx * frac, cy + math.sin(ang) * ry * frac))
        if len(pts) >= 2:
            d.line(pts, fill=(0, 229, 255, int(200 * k)), width=max(2, int(4 * ui_scale)))
    elif fx == "lightningFx":
        if math.sin(t_sec * 9.0) > 0.35:
            pts = [(x0 + w * 0.55, y0)]
            for s in range(1, 7):
                pts.append((
                    x0 + w * (0.4 + 0.3 * _hash_f(s * 17.3 + int(t_sec * 8))),
                    y0 + h * (s / 6.0),
                ))
            d.line(pts, fill=(210, 245, 255, int(235 * k)), width=max(2, int(3.5 * ui_scale)))
    elif fx in ("dustScratch", "badTv"):
        for i in range(int(15 + 15 * k)):
            px = x0 + _hash_f(i * 31.1 + int(t_sec * 12)) * w
            py = y0 + _hash_f(i * 57.3 + int(t_sec * 12)) * h
            d.ellipse((px, py, px + 2 * ui_scale, py + 2 * ui_scale), fill=(255, 255, 255, int(140 * k)))


def _draw_heart_polygon(cx: float, cy: float, r: float) -> List[Tuple[float, float]]:
    pts: List[Tuple[float, float]] = []
    for i in range(28):
        a = (i / 28.0) * math.tau
        hx = 16.0 * (math.sin(a) ** 3)
        hy = -(13.0 * math.cos(a) - 5.0 * math.cos(2 * a) - 2.0 * math.cos(3 * a) - math.cos(4 * a))
        pts.append((cx + hx * (r / 16.0), cy + hy * (r / 16.0)))
    return pts


def _build_mask_image(w: int, h: int, is_circle: bool, border_radius_px: float, mask_shape: str, invert: bool) -> Image.Image:
    ms = (mask_shape or "none").strip().lower()
    mask = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(mask)

    if ms == "circle" or (ms in ("", "none") and is_circle):
        d.ellipse((0, 0, w - 1, h - 1), fill=255)
    elif ms == "heart":
        d.polygon(_draw_heart_polygon(w * 0.5, h * 0.52, min(w, h) * 0.48), fill=255)
    elif ms == "star":
        pts = []
        cx, cy = w * 0.5, h * 0.5
        rx, ry = w * 0.48, h * 0.48
        for i in range(10):
            ang = -math.pi * 0.5 + i * (math.tau / 10.0)
            rr = 1.0 if i % 2 == 0 else 0.42
            pts.append((cx + math.cos(ang) * rx * rr, cy + math.sin(ang) * ry * rr))
        d.polygon(pts, fill=255)
    elif ms == "diamond":
        d.polygon([(w * 0.5, 0), (w - 1, h * 0.5), (w * 0.5, h - 1), (0, h * 0.5)], fill=255)
    elif ms in ("rectangle", "roundedrect", "filmstrip"):
        rad = max(0, int(round(border_radius_px if ms != "rectangle" else 0)))
        d.rounded_rectangle((0, 0, w - 1, h - 1), radius=rad, fill=255)
    else:
        rad = max(0, int(round(border_radius_px)))
        if rad > 1:
            d.rounded_rectangle((0, 0, w - 1, h - 1), radius=min(rad, min(w, h) // 2), fill=255)
        else:
            d.rectangle((0, 0, w - 1, h - 1), fill=255)

    if invert and ms not in ("", "none"):
        mask = ImageOps.invert(mask)
    return mask


def _draw_style_frame(
    layer: Image.Image,
    rect: Tuple[int, int, int, int],
    preset: str,
    accent_rgba: Tuple[int, int, int, int],
    strength: float,
    is_circle: bool,
    border_radius_px: float,
    ui_scale: float,
) -> None:
    st = (preset or "none").strip()
    if st in ("", "none"):
        return
    k = _clamp(float(strength or 0.75), 0.2, 1.0)
    x0, y0, x1, y1 = rect
    rad = int(round(border_radius_px))
    d = ImageDraw.Draw(layer)
    bw = max(2, int(round((2.5 + 3.5 * k) * ui_scale)))

    if st == "stickerRim":
        col = (255, 255, 255, 255)
        if is_circle:
            d.ellipse(rect, outline=col, width=bw)
        else:
            d.rounded_rectangle(rect, radius=rad, outline=col, width=bw)
    elif st == "neonGlow":
        glow_l = Image.new("RGBA", layer.size, (0, 0, 0, 0))
        gd = ImageDraw.Draw(glow_l)
        gc = (accent_rgba[0], accent_rgba[1], accent_rgba[2], int(235 * k))
        if is_circle:
            gd.ellipse(rect, outline=gc, width=bw * 2)
        else:
            gd.rounded_rectangle(rect, radius=rad, outline=gc, width=bw * 2)
        glow_l = glow_l.filter(ImageFilter.GaussianBlur(radius=max(2.0, 6.0 * k * ui_scale)))
        layer.alpha_composite(glow_l)
        d = ImageDraw.Draw(layer)
        core = (255, 255, 255, int(225 * k))
        if is_circle:
            d.ellipse(rect, outline=core, width=max(1, bw // 2))
        else:
            d.rounded_rectangle(rect, radius=rad, outline=core, width=max(1, bw // 2))
    elif st == "doubleLuxury":
        gold = (251, 227, 95, int(235 * k))
        d.rounded_rectangle(rect, radius=rad, outline=gold, width=bw)
        ins = max(4, bw + int(4 * ui_scale))
        if x1 - x0 > ins * 3 and y1 - y0 > ins * 3:
            d.rounded_rectangle((x0 + ins, y0 + ins, x1 - ins, y1 - ins), radius=max(2, rad - ins), outline=(255, 255, 255, int(190 * k)), width=max(1, bw // 2))
    elif st == "gradientBorder":
        d.rounded_rectangle(rect, radius=rad, outline=(255, 45, 220, int(235 * k)), width=bw)
    elif st == "cyberHud":
        c = (accent_rgba[0], accent_rgba[1], accent_rgba[2], int(230 * k))
        arm = max(10, int(min(x1 - x0, y1 - y0) * 0.16))
        for cx, cy, sx, sy in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
            d.line((cx, cy, cx + sx * arm, cy), fill=c, width=bw)
            d.line((cx, cy, cx, cy + sy * arm), fill=c, width=bw)
    elif st == "glassCard":
        d.rounded_rectangle(rect, radius=rad, outline=(255, 255, 255, int(140 * k)), width=max(1, bw // 2))
    elif st == "vintageStamp":
        d.rounded_rectangle(rect, radius=max(2, int(4 * ui_scale)), outline=(245, 232, 200, int(230 * k)), width=bw)
    elif st == "filmStrip":
        bar = max(6, int(12 * ui_scale))
        d.rectangle((x0, y0, x1, y0 + bar), fill=(15, 15, 20, 230))
        d.rectangle((x0, y1 - bar, x1, y1), fill=(15, 15, 20, 230))
        step = max(10, bar * 2)
        for sx in range(x0 + 4, x1 - 4, step):
            d.rectangle((sx, y0 + 2, sx + bar // 2, y0 + bar - 2), fill=(245, 245, 245, 220))
            d.rectangle((sx, y1 - bar + 2, sx + bar // 2, y1 - 2), fill=(245, 245, 245, 220))


class OverlayFrameRenderer:
    """
    Renders full WYSIWYG transparent (or bg-photo-composited) RGBA overlay frames matching
    Sinhala Studio Mobile's `NativeSceneOverlayRenderer.kt`:
      - Unified bottom-to-top `layerOrder` (`effect_layer`, `shape:*`, `media:*`, `text:*`,
        `captions_layer`, `subtitles_layer`)
      - HarfBuzz Sinhala shaping via Pillow `RAQM` + exact uploaded `.ttf/.otf` fonts
      - Captions, secondary subtitles, overlay texts, overlay images, Canva shapes, visual FX,
        plus optional animated background photo slideshow (`bgPhotoAnimation`, `bgPhotoEffect`, `bgPhotoStyle`)
    """

    WORD_HIGHLIGHT_ANIMS = {
        "karaoke", "karaokeBox", "movingUnderline", "slidingBox", "wordJump",
        "wordGlowPulse", "wordProgressFill", "wordShake", "wordWobble",
        "markerSwipe", "circleBracket", "wordSpotlightBlur", "rapidFlash", "emphasisSmart",
    }
    LETTER_REVEAL_ANIMS = {"typewriter", "typeCursor", "scrambleDecode", "matrixResolve"}
    CONTINUOUS_TEXT_ANIMS = {
        "wave", "glitch", "neonFlicker", "pulse", "glow", "spotlightSweep",
        "floatDrift", "rgbShake", "typeCursor", "beatScalePunch", "altUpDown",
        "squashStretch", "rubberBand", "curvedArc", "cascadeWaterfall",
        "hologramWobble", "sparkleWord", "fireIgnite", "electricArc",
        "handUnderline", "doodlePop", "dollyPush", "jellyWobble", "waterRippleText",
        "dominoTopple", "audioBounce", "wordGlowPulse", "wordShake",
        "wordWobble", "wordProgressFill", "wordJump", "markerSwipe",
    }
    CONTINUOUS_ELEM_ANIMS = {
        "floatDrift", "pulseBeat", "slowSpin", "pendulumSwing", "jellyWobble",
        "shakeJitter", "glitchFlicker", "heartbeat", "kenBurnsZoom", "orbitDrift",
    }
    STATIC_VIDEO_EFFECTS = {
        "none", "", "cinemaBars", "dreamGlow", "polaroidStain",
        "mosaicBlurGrid", "gaussianBlurCanvas", "hdrFilmicTone",
        "colorPopSubject", "mirrorTileRepeat",
    }

    def __init__(
        self,
        width: int,
        height: int,
        scene_spec: Dict[str, Any],
        asset_paths: Dict[str, str],
        duration_sec: float,
        bg_photo_paths: Optional[List[str]] = None,
        dim_opacity: float = 0.0,
        render_bg_photos_in_overlay: bool = False,
    ):
        self.width = width
        self.height = height
        self.scene = scene_spec or {}
        self.asset_paths = asset_paths or {}
        self.duration_sec = max(0.2, duration_sec)
        self.dim_opacity = _clamp(float(dim_opacity or 0.0), 0.0, 0.85)
        self.render_bg_photos_in_overlay = render_bg_photos_in_overlay and bool(bg_photo_paths)

        self.stage_w = max(100.0, float(self.scene.get("stageWidth") or 300.0))
        self.stage_h = max(100.0, float(self.scene.get("stageHeight") or 533.3333))
        self.scale_x = self.width / self.stage_w
        self.scale_y = self.height / self.stage_h
        self.scale = min(self.scale_x, self.scale_y)

        self._font_cache: Dict[Tuple[str, int], ImageFont.ImageFont] = {}
        self._img_cache: Dict[str, Image.Image] = {}
        self._bg_photos: List[Image.Image] = []
        self._fallback_font = _find_fallback_sinhala_font()
        self._raqm_available = bool(hasattr(ImageFont, "Layout") and pil_features.check("raqm"))

        if self.render_bg_photos_in_overlay and bg_photo_paths:
            for p in bg_photo_paths:
                if p and os.path.exists(p):
                    try:
                        im = ImageOps.exif_transpose(Image.open(p)).convert("RGBA")
                        self._bg_photos.append(im)
                    except Exception:
                        pass

        self._effect_type = str(self.scene.get("effectType") or "none").strip()
        self._effect_intensity = _clamp(float(self.scene.get("effectIntensity") or 0.65), 0.0, 1.0)
        self._show_effects = (
            bool(self.scene.get("showEffectsLayer", True))
            and self._effect_type not in ("", "none")
            and self._effect_intensity > 0.02
        )

        self._bg_photo_effect = str(self.scene.get("bgPhotoEffect") or "none").strip()
        self._bg_photo_effect_intensity = _clamp(float(self.scene.get("bgPhotoEffectIntensity") or 0.70), 0.0, 1.0)
        self._bg_photo_anim = str(self.scene.get("bgPhotoAnimation") or "none").strip()
        self._bg_photo_style = str(self.scene.get("bgPhotoStyle") or "none").strip()
        self._bg_photo_style_rgba = _argb_to_rgba(self.scene.get("bgPhotoStyleColorArgb"), (255, 255, 255, 255))

        self._shapes_by_id = {
            str(s.get("id")): s
            for s in (self.scene.get("overlayShapes") or [])
            if isinstance(s, dict) and s.get("isVisible", True)
        }
        self._media_by_id = {
            str(m.get("id")): m
            for m in (self.scene.get("overlayMediaItems") or [])
            if isinstance(m, dict)
            and m.get("isVisible", True)
            and str(m.get("mediaType") or "image").lower() != "video"
        }
        self._texts_by_id = {
            str(x.get("id")): x
            for x in (self.scene.get("overlayTexts") or [])
            if isinstance(x, dict) and str(x.get("displayText") or x.get("text") or "").strip()
        }

        self._layer_order = self._reconcile_layer_order()
        self._particles = self._init_particles()
        self._last_sig: Optional[str] = None
        self._last_bytes: Optional[bytes] = None

    def _reconcile_layer_order(self) -> List[str]:
        """Exact match with CanvasLayerConstants.reconcileLayerOrder & NativeSceneOverlayRenderer.kt."""
        natural: List[str] = []
        if self._show_effects:
            natural.append("effect_layer")
        for sid in self._shapes_by_id:
            natural.append(f"shape:{sid}")
        for mid in self._media_by_id:
            natural.append(f"media:{mid}")
        for tid in self._texts_by_id:
            natural.append(f"text:{tid}")
        if self.scene.get("showCaptionsLayer", True) and (self.scene.get("segments") or []):
            natural.append("captions_layer")
        if self.scene.get("showSubtitlesLayer", True) and (self.scene.get("subtitleSegments") or []):
            natural.append("subtitles_layer")

        valid = set(natural)
        raw_order = self.scene.get("layerOrder") or []
        aliases = {
            "effect": "effect_layer",
            "captions": "captions_layer",
            "subtitles": "subtitles_layer",
        }
        result: List[str] = []
        seen = set()
        for tok in raw_order:
            norm = aliases.get(str(tok), str(tok))
            if norm in valid and norm not in seen:
                seen.add(norm)
                result.append(norm)
        for tok in natural:
            if tok not in seen:
                seen.add(tok)
                if tok == "effect_layer":
                    result.insert(0, tok)
                else:
                    result.append(tok)
        return result

    def _init_particles(self) -> List[Dict[str, float]]:
        rng = random.Random(202612)
        count = int(28 + 64 * self._effect_intensity)
        return [
            {
                "x": rng.random(),
                "y": rng.random(),
                "size": rng.uniform(0.45, 1.45),
                "speed": rng.uniform(0.10, 0.55),
                "phase": rng.uniform(0.0, math.tau),
                "hue": rng.random(),
            }
            for _ in range(count)
        ]

    @staticmethod
    def _style_anim_type(style: Dict[str, Any]) -> str:
        return str(style.get("animType") or style.get("animationType") or "none").strip()

    @staticmethod
    def _style_anim_pattern(style: Dict[str, Any]) -> str:
        return str(style.get("animPattern") or style.get("animationPattern") or "bySentence").strip()

    def _resolve_font(self, style: Dict[str, Any], px_size: int, active: bool = False) -> ImageFont.ImageFont:
        key_name = "activeFontAssetKey" if active else "fontAssetKey"
        asset_key = str(style.get(key_name) or style.get("fontAssetKey") or "")
        path = self.asset_paths.get(asset_key, "")
        if not path or not os.path.exists(path):
            path = self._fallback_font or ""
        px = max(12, int(round(px_size)))
        cache_key = (path, px)
        if cache_key in self._font_cache:
            return self._font_cache[cache_key]
        try:
            if path and os.path.exists(path):
                if self._raqm_available:
                    try:
                        f = ImageFont.truetype(path, px, layout_engine=ImageFont.Layout.RAQM)
                        self._font_cache[cache_key] = f
                        return f
                    except Exception:
                        pass
                f = ImageFont.truetype(path, px)
                self._font_cache[cache_key] = f
                return f
        except Exception:
            pass
        return ImageFont.load_default()

    def _load_image_asset(self, asset_key: str) -> Optional[Image.Image]:
        if not asset_key:
            return None
        if asset_key in self._img_cache:
            return self._img_cache[asset_key]
        path = self.asset_paths.get(asset_key, "")
        if not path or not os.path.exists(path):
            return None
        try:
            im = ImageOps.exif_transpose(Image.open(path)).convert("RGBA")
            self._img_cache[asset_key] = im
            return im
        except Exception:
            return None

    def has_any_overlay_content(self) -> bool:
        if self.render_bg_photos_in_overlay:
            return True
        if self._bg_photo_effect not in ("", "none") or self._bg_photo_style not in ("", "none"):
            return True
        return bool(self._layer_order)

    def _find_active_segment(self, t_sec: float, segments: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """Matches EditorTab._getActiveSegment & NativeSceneOverlayRenderer.findActiveSegment 1:1."""
        if not segments:
            return None
        active = None
        for s in segments:
            st = float(s.get("start") or 0.0)
            en = float(s.get("end") or st + 2.0)
            if (st - 0.06) <= t_sec <= (en + 0.06):
                if active is None or st > float(active.get("start") or 0.0):
                    active = s
        if active is not None:
            return active

        # Up to 0.85s latching hold across brief pauses before next segment starts
        sorted_segs = sorted(segments, key=lambda x: float(x.get("start") or 0.0))
        for i, s in enumerate(sorted_segs):
            en = float(s.get("end") or 0.0)
            if en < t_sec <= (en + 0.85):
                nxt = sorted_segs[i + 1] if i + 1 < len(sorted_segs) else None
                if nxt is None or t_sec < float(nxt.get("start") or 0.0):
                    return s
        return None

    def _frame_signature(self, t: float) -> Optional[str]:
        """Returns a cache key ONLY when nothing is animating at time t; None forces fresh render."""
        if self._show_effects and self._effect_type not in self.STATIC_VIDEO_EFFECTS:
            return None
        if self.render_bg_photos_in_overlay and self._bg_photo_anim not in ("", "none"):
            return None
        if self._bg_photo_effect not in ("", "none"):
            return None

        parts: List[str] = []
        if self.render_bg_photos_in_overlay and self._bg_photos:
            idx = min(len(self._bg_photos) - 1, int(t / max(0.1, self.duration_sec / len(self._bg_photos))))
            parts.append(f"bgp:{idx}")

        def check_track(prefix: str, enabled: bool, segs: List[Dict[str, Any]], style: Dict[str, Any]) -> bool:
            if not enabled or not segs:
                return True
            seg = self._find_active_segment(t, segs)
            if not seg:
                return True
            anim = self._style_anim_type(style)
            pat = self._style_anim_pattern(style)
            wave_id = str(style.get("colorWaveId") or "none").strip()
            glow_style = str(style.get("glowStyle") or "none").strip()
            if anim != "none" or pat in ("byWord", "byLetter") or wave_id not in ("", "none") or glow_style in ("pulseWave", "sparkle", "lightning"):
                return False
            parts.append(f"{prefix}:{seg.get('id') or seg.get('start')}")
            return True

        if not check_track("cap", bool(self.scene.get("showCaptionsLayer", True)),
                           self.scene.get("segments") or [],
                           self.scene.get("captionStyle") or {}):
            return None
        if not check_track("sub", bool(self.scene.get("showSubtitlesLayer", True)),
                           self.scene.get("subtitleSegments") or [],
                           self.scene.get("subtitleStyle") or {}):
            return None

        for tx in self._texts_by_id.values():
            vis = bool(tx.get("isVisibleAlways", True)) or (
                float(tx.get("startSeconds") or 0.0) <= t <= float(tx.get("endSeconds") or self.duration_sec)
            )
            if vis:
                if self._style_anim_type(tx) != "none" or str(tx.get("colorWaveId") or "none") not in ("", "none"):
                    return None
                parts.append(f"txt:{tx.get('id')}")

        for sh in self._shapes_by_id.values():
            vis = bool(sh.get("isVisibleAlways", True)) or (
                float(sh.get("startSeconds") or 0.0) <= t <= float(sh.get("endSeconds") or self.duration_sec)
            )
            if vis:
                if str(sh.get("animationType") or sh.get("animation") or "none") not in ("", "none"):
                    return None
                parts.append(f"sh:{sh.get('id')}")

        for m in self._media_by_id.values():
            vis = bool(m.get("isVisibleAlways", True)) or (
                float(m.get("startSeconds") or 0.0) <= t <= float(m.get("endSeconds") or self.duration_sec)
            )
            if vis:
                if str(m.get("animationType") or m.get("animation") or "none") not in ("", "none"):
                    return None
                if str(m.get("photoEffect") or "none") not in ("", "none"):
                    return None
                parts.append(f"img:{m.get('id')}")

        return "|".join(parts)

    def _draw_animated_bg_photo(self, canvas: Image.Image, t: float) -> None:
        if not self._bg_photos:
            return
        per_img = self.duration_sec / max(1, len(self._bg_photos))
        idx = min(len(self._bg_photos) - 1, max(0, int(t / max(0.1, per_img))))
        local_t = max(0.0, t - idx * per_img)
        src = self._bg_photos[idx]

        # Cover-fit photo to canvas dimensions
        scale_fit = max(self.width / max(1.0, src.width), self.height / max(1.0, src.height))
        base_w = max(self.width, int(round(src.width * scale_fit)))
        base_h = max(self.height, int(round(src.height * scale_fit)))

        alpha, sx, sy, dx, dy, rot = _compute_element_anim_state(
            self._bg_photo_anim,
            t_sec=local_t,
            start_sec=0.0,
            speed=1.0,
            ref_w=float(self.width),
            ref_h=float(self.height),
            ui_scale=self.scale,
        )
        # Ensure Ken Burns / drift always covers full frame cleanly
        extra = 1.12 if self._bg_photo_anim in ("kenBurnsZoom", "floatDrift", "orbitDrift", "shakeJitter") else 1.0
        tw = max(16, int(round(base_w * sx * extra)))
        th = max(16, int(round(base_h * sy * extra)))
        im = src.resize((tw, th), Image.BILINEAR)

        if self._bg_photo_effect not in ("", "none"):
            im = _apply_photo_effect_image(im, self._bg_photo_effect, self._bg_photo_effect_intensity, t)
        if abs(rot) > 0.05:
            im = im.rotate(-rot, expand=True, resample=Image.BICUBIC)

        # Center-crop to canvas with offset (dx, dy)
        cx = int(round((im.width - self.width) * 0.5 - dx))
        cy = int(round((im.height - self.height) * 0.5 - dy))
        bg_layer = Image.new("RGBA", (self.width, self.height), (0, 0, 0, 255))
        bg_layer.alpha_composite(im, (-cx, -cy))

        if self.dim_opacity > 0.01:
            dim = Image.new("RGBA", (self.width, self.height), (0, 0, 0, int(255 * self.dim_opacity)))
            bg_layer.alpha_composite(dim)

        if alpha < 0.99:
            r, g, b, a = bg_layer.split()
            a = a.point(lambda v: int(v * alpha))
            bg_layer = Image.merge("RGBA", (r, g, b, a))

        canvas.alpha_composite(bg_layer)

    def render_frame_rgba_bytes(self, t: float) -> bytes:
        sig = self._frame_signature(t)
        if sig is not None and sig == self._last_sig and self._last_bytes is not None:
            return self._last_bytes

        canvas = Image.new("RGBA", (self.width, self.height), (0, 0, 0, 0))

        # 0. Optional animated background photo + background photo FX/frame
        if self.render_bg_photos_in_overlay:
            self._draw_animated_bg_photo(canvas, t)

        if self._bg_photo_effect not in ("", "none") and self._bg_photo_effect_intensity > 0.02:
            _draw_photo_effect_overlay(
                canvas, (0, 0, self.width, self.height),
                self._bg_photo_effect, self._bg_photo_effect_intensity, t, self.scale,
            )
        if self._bg_photo_style not in ("", "none"):
            _draw_style_frame(
                canvas, (0, 0, self.width - 1, self.height - 1),
                self._bg_photo_style, self._bg_photo_style_rgba,
                0.85, False, 10.0 * self.scale, self.scale,
            )

        # 1. Render strictly in user's reconciled bottom-to-top layerOrder!
        for tok in self._layer_order:
            if tok == "effect_layer":
                if self._show_effects:
                    self._draw_visual_effect(canvas, t)
            elif tok == "captions_layer":
                if self.scene.get("showCaptionsLayer", True):
                    self._draw_caption_track(
                        canvas,
                        t,
                        self.scene.get("segments") or [],
                        self.scene.get("captionStyle") or {},
                        float(self.scene.get("captionRelativeX") or 0.5),
                        float(self.scene.get("captionRelativeY") or 0.82),
                    )
            elif tok == "subtitles_layer":
                if self.scene.get("showSubtitlesLayer", True) and self.scene.get("subtitleSegments"):
                    self._draw_caption_track(
                        canvas,
                        t,
                        self.scene.get("subtitleSegments") or [],
                        self.scene.get("subtitleStyle") or {},
                        float(self.scene.get("subtitleRelativeX") or 0.5),
                        float(self.scene.get("subtitleRelativeY") or 0.90),
                    )
            elif tok.startswith("shape:"):
                sh = self._shapes_by_id.get(tok[6:])
                if sh:
                    self._draw_shape(canvas, sh, t)
            elif tok.startswith("media:"):
                m = self._media_by_id.get(tok[6:])
                if m:
                    self._draw_image_overlay(canvas, m, t)
            elif tok.startswith("text:"):
                tx = self._texts_by_id.get(tok[5:])
                if tx:
                    self._draw_overlay_text(canvas, tx, t)

        raw = canvas.tobytes()
        if sig is not None:
            self._last_sig = sig
            self._last_bytes = raw
        else:
            self._last_sig = None
            self._last_bytes = None
        return raw

    def _compute_text_anim_transform(
        self, anim: str, local_t: float, total_dur: float
    ) -> Tuple[float, float, float, float, float]:
        """Returns (scale_mult, dx_px, dy_px, alpha_mult, rot_deg) for CaptionAnimationType."""
        a = (anim or "none").strip()
        if a in ("", "none"):
            return 1.0, 0.0, 0.0, 1.0, 0.0
        intro = min(0.38, max(0.10, total_dur * 0.28))
        p = _clamp(local_t / intro, 0.0, 1.0)
        ease_out = 1.0 - (1.0 - p) ** 3
        c1 = 1.70158
        ease_back = 1.0 + (c1 + 1.0) * ((p - 1.0) ** 3) + c1 * ((p - 1.0) ** 2)

        # Exit animations near end of segment
        rem = max(0.0, total_dur - local_t)
        if a in ("gravityFallOut", "scatterExit") and rem < 0.35:
            ep = 1.0 - (rem / 0.35)
            return 1.0, 0.0, ep * ep * 90.0 * self.scale, max(0.0, 1.0 - ep), ep * 12.0

        al = a.lower()
        if al in ("fade", "blurin", "outlinetofill"):
            return 1.0, 0.0, 0.0, ease_out, 0.0
        if al in ("pop", "elasticsnap", "rapidflash", "doodlepop"):
            s = _clamp(0.55 + 0.45 * ease_back, 0.3, 1.32)
            return s, 0.0, 0.0, _clamp(p * 1.6, 0.0, 1.0), 0.0
        if al in ("zoom", "unfoldpaper"):
            return 0.50 + 0.50 * ease_out, 0.0, 0.0, ease_out, 0.0
        if al == "zoomhugein":
            return 1.85 - 0.85 * ease_out, 0.0, 0.0, ease_out, 0.0
        if al in ("slideup", "risebaseline"):
            return 1.0, 0.0, (1.0 - ease_out) * 42.0 * self.scale, ease_out, 0.0
        if al in ("slideleft", "maskwipe"):
            return 1.0, (1.0 - ease_out) * 58.0 * self.scale, 0.0, ease_out, 0.0
        if al in ("bounce", "kineticdrop", "letterdropstagger"):
            dy = -abs(math.sin(local_t * 5.2)) * 12.0 * self.scale * max(0.15, 1.0 - p * 0.7)
            if p < 1.0:
                dy -= (1.0 - ease_out) * 48.0 * self.scale
            return _clamp(0.85 + 0.15 * ease_back, 0.5, 1.2), 0.0, dy, _clamp(p * 1.8, 0.0, 1.0), 0.0
        if al in ("rotatein", "swingpendulum"):
            return 0.75 + 0.25 * ease_back, 0.0, 0.0, ease_out, (1.0 - ease_back) * -18.0
        if al == "flip3d":
            return _clamp(0.65 + 0.35 * ease_back, 0.3, 1.15), 0.0, 0.0, ease_out, 0.0
        if al in ("wave", "floatdrift", "cascadewaterfall", "altupdown", "waterrippletext"):
            dy = math.sin(local_t * 4.5) * 9.0 * self.scale
            rot = math.sin(local_t * 2.2) * 2.2 if al == "floatdrift" else 0.0
            return 1.0, 0.0, dy, _clamp(p * 2.0, 0.0, 1.0), rot
        if al in ("pulse", "glow", "beatscalepunch", "audiobounce", "squashstretch", "rubberband", "jellywobble"):
            sc = 1.0 + 0.09 * math.sin(local_t * 6.0)
            return sc, 0.0, 0.0, 1.0, 0.0
        if al == "dollypush":
            sc = 1.0 + 0.12 * _clamp(local_t / max(0.5, total_dur), 0.0, 1.0)
            return sc, 0.0, 0.0, 1.0, 0.0
        if al in ("glitch", "rgbshake", "hologramwobble"):
            dx = math.sin(local_t * 42.0) * 6.0 * self.scale if math.sin(local_t * 14.0) > 0.2 else 0.0
            alpha = 0.72 if (al == "hologramwobble" and math.sin(local_t * 22.0) > 0.6) else 1.0
            return 1.0, dx, 0.0, alpha, 0.0
        if al == "neonflicker":
            flick = 0.45 if (math.sin(local_t * 37.0) > 0.82) else 1.0
            return 1.0, 0.0, 0.0, flick, 0.0
        return 1.0, 0.0, 0.0, 1.0, 0.0

    def _apply_color_wave(self, base_rgba: Tuple[int, int, int, int], wave_id: str, speed: float, t: float) -> Tuple[int, int, int, int]:
        w = (wave_id or "none").strip().lower()
        if w in ("", "none"):
            return base_rgba
        spd = max(0.2, float(speed or 1.0))
        phase = (t * spd * 0.45) % 1.0
        if any(k in w for k in ("rainbow", "neon", "prism", "aurora", "candy")):
            r, g, b = colorsys.hsv_to_rgb(phase, 0.92, 1.0)
            return (int(r * 255), int(g * 255), int(b * 255), base_rgba[3])
        if any(k in w for k in ("fire", "sunset", "gold", "lava", "warm")):
            h = 0.02 + 0.12 * (0.5 + 0.5 * math.sin(t * spd * 3.0))
            r, g, b = colorsys.hsv_to_rgb(h, 0.95, 1.0)
            return (int(r * 255), int(g * 255), int(b * 255), base_rgba[3])
        if any(k in w for k in ("cyber", "ocean", "ice", "electric", "mint", "teal")):
            h = 0.48 + 0.20 * (0.5 + 0.5 * math.sin(t * spd * 3.0))
            r, g, b = colorsys.hsv_to_rgb(h, 0.88, 1.0)
            return (int(r * 255), int(g * 255), int(b * 255), base_rgba[3])
        r, g, b = colorsys.hsv_to_rgb(phase, 0.85, 1.0)
        return (int(r * 255), int(g * 255), int(b * 255), base_rgba[3])

    def _wrap_text_lines(self, draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_w: int) -> List[str]:
        out_lines: List[str] = []
        for raw_line in text.split("\n"):
            words = raw_line.split(" ")
            cur = ""
            for w in words:
                cand = w if not cur else f"{cur} {w}"
                bbox = draw.textbbox((0, 0), cand, font=font)
                if (bbox[2] - bbox[0]) <= max_w or not cur:
                    cur = cand
                else:
                    out_lines.append(cur)
                    cur = w
            if cur:
                out_lines.append(cur)
        return out_lines or [text]

    def _draw_styled_text_block(
        self,
        canvas: Image.Image,
        text: str,
        rel_x: float,
        rel_y: float,
        dx: float,
        dy: float,
        font: ImageFont.ImageFont,
        text_rgba: Tuple[int, int, int, int],
        stroke_rgba: Tuple[int, int, int, int],
        stroke_w: float,
        outline_style: str,
        show_bg: bool,
        bg_rgba: Tuple[int, int, int, int],
        bg_opacity: float,
        border_radius: float,
        glow_enabled: bool,
        glow_style: str,
        glow_rgba: Tuple[int, int, int, int],
        glow_radius: float,
        glow_intensity: float,
        t_sec: float,
        alpha_mult: float = 1.0,
        rot_deg: float = 0.0,
        active_word: Optional[str] = None,
        active_word_rgba: Optional[Tuple[int, int, int, int]] = None,
        anim_type: str = "none",
        align: str = "center",
    ) -> None:
        if not text.strip() or alpha_mult <= 0.01:
            return

        tmp_draw = ImageDraw.Draw(canvas)
        max_w = int(self.width * 0.88)
        lines = self._wrap_text_lines(tmp_draw, text, font, max_w)
        sw = max(0, int(round(stroke_w)))

        line_boxes = []
        total_h = 0
        max_line_w = 0
        line_gap = max(6, int(round(8 * self.scale)))
        for ln in lines:
            bb = tmp_draw.textbbox((0, 0), ln, font=font, stroke_width=sw)
            lw = max(1, bb[2] - bb[0])
            lh = max(1, bb[3] - bb[1])
            line_boxes.append((ln, lw, lh, bb[0], bb[1]))
            max_line_w = max(max_line_w, lw)
            total_h += lh
        total_h += line_gap * max(0, len(lines) - 1)

        pad_x = int(round(16 * self.scale))
        pad_y = int(round(10 * self.scale))
        glow_pulse = 1.0
        if glow_enabled and glow_style in ("pulseWave", "sparkle", "lightning"):
            glow_pulse = 0.55 + 0.55 * (0.5 + 0.5 * math.sin(t_sec * 5.0))
        eff_glow = glow_enabled and glow_style != "none" and glow_radius > 0.5
        glow_pad = int(round((glow_radius * self.scale * 2.2) if eff_glow else 0)) + int(round(12 * self.scale))
        box_w = max_line_w + pad_x * 2 + glow_pad * 2
        box_h = total_h + pad_y * 2 + glow_pad * 2

        layer = Image.new("RGBA", (box_w, box_h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(layer)

        if show_bg and bg_opacity > 0.01:
            ba = int(_clamp(255 * bg_opacity * alpha_mult, 0, 255))
            rect = (glow_pad, glow_pad, box_w - glow_pad, box_h - glow_pad)
            rad = int(round(border_radius * self.scale))
            draw.rounded_rectangle(rect, radius=rad, fill=(bg_rgba[0], bg_rgba[1], bg_rgba[2], ba))

        if eff_glow:
            glow_img = Image.new("RGBA", (box_w, box_h), (0, 0, 0, 0))
            gdraw = ImageDraw.Draw(glow_img)
            ga = int(_clamp(245 * glow_intensity * glow_pulse * alpha_mult, 30, 255))
            gc = (glow_rgba[0], glow_rgba[1], glow_rgba[2], ga)
            cur_y = glow_pad + pad_y
            for ln, lw, lh, ox, oy in line_boxes:
                lx = (glow_pad + pad_x - ox) if align == "left" else (
                    (box_w - glow_pad - pad_x - lw - ox) if align == "right" else ((box_w - lw) // 2 - ox)
                )
                gdraw.text((lx, cur_y - oy), ln, font=font, fill=gc, stroke_width=max(2, sw + 2), stroke_fill=gc)
                cur_y += lh + line_gap
            glow_img = glow_img.filter(ImageFilter.GaussianBlur(radius=max(1.2, glow_radius * self.scale * 0.65)))
            layer = Image.alpha_composite(layer, glow_img)
            draw = ImageDraw.Draw(layer)

        ta = int(_clamp(text_rgba[3] * alpha_mult, 0, 255))
        sa = int(_clamp(stroke_rgba[3] * alpha_mult, 0, 255))
        fg = (text_rgba[0], text_rgba[1], text_rgba[2], ta)
        sc = (stroke_rgba[0], stroke_rgba[1], stroke_rgba[2], sa)
        al_type = (anim_type or "none").lower()

        cur_y = glow_pad + pad_y
        for ln, lw, lh, ox, oy in line_boxes:
            lx = (glow_pad + pad_x - ox) if align == "left" else (
                (box_w - glow_pad - pad_x - lw - ox) if align == "right" else ((box_w - lw) // 2 - ox)
            )

            # Optional 3D Extrude / Hard Drop / RGB Glitch echo behind foreground
            if outline_style in ("extrude3D", "hardDrop"):
                steps = 4 if outline_style == "extrude3D" else 1
                off_s = max(2, int(round(3.5 * self.scale)))
                for st_i in range(steps, 0, -1):
                    draw.text((lx + st_i * (off_s // max(1, steps)), cur_y - oy + st_i * off_s), ln, font=font, fill=sc)
            elif al_type in ("glitch", "rgbshake"):
                sh = max(2, int(round(4.0 * self.scale)))
                draw.text((lx - sh, cur_y - oy), ln, font=font, fill=(0, 229, 255, int(ta * 0.65)))
                draw.text((lx + sh, cur_y - oy), ln, font=font, fill=(255, 35, 110, int(ta * 0.65)))

            if active_word and active_word_rgba and active_word.strip():
                words = ln.split(" ")
                wx = lx
                for idx, w in enumerate(words):
                    token = w + (" " if idx < len(words) - 1 else "")
                    wbb = draw.textbbox((0, 0), token, font=font, stroke_width=sw)
                    ww = max(1, wbb[2] - wbb[0])
                    is_act = (w.strip() == active_word.strip())
                    word_dy = 0
                    if is_act:
                        if al_type in ("karaokebox", "slidingbox", "markerswipe"):
                            box_col = (glow_rgba[0], glow_rgba[1], glow_rgba[2], int(215 * alpha_mult))
                            draw.rounded_rectangle(
                                (wx - 4 * self.scale, cur_y - 3 * self.scale, wx + ww + 2 * self.scale, cur_y + lh + 3 * self.scale),
                                radius=int(6 * self.scale),
                                fill=box_col,
                            )
                        elif al_type in ("movingunderline", "handunderline"):
                            ul_y = cur_y + lh + int(2 * self.scale)
                            draw.line((wx, ul_y, wx + ww, ul_y), fill=(active_word_rgba[0], active_word_rgba[1], active_word_rgba[2], ta), width=max(2, int(3.5 * self.scale)))
                        elif al_type == "circlebracket":
                            draw.ellipse(
                                (wx - 5 * self.scale, cur_y - 4 * self.scale, wx + ww + 5 * self.scale, cur_y + lh + 4 * self.scale),
                                outline=(active_word_rgba[0], active_word_rgba[1], active_word_rgba[2], ta),
                                width=max(2, int(2.5 * self.scale)),
                            )
                        elif al_type == "wordjump":
                            word_dy = -int(round(7.0 * self.scale))
                        c_use = (active_word_rgba[0], active_word_rgba[1], active_word_rgba[2], ta)
                    else:
                        dim_f = 0.55 if al_type in ("wordspotlightblur", "wordglowpulse") else 1.0
                        c_use = (fg[0], fg[1], fg[2], int(ta * dim_f))
                    draw.text((wx, cur_y - oy + word_dy), token, font=font, fill=c_use, stroke_width=sw, stroke_fill=sc if sw > 0 else None)
                    wx += ww
            else:
                draw.text((lx, cur_y - oy), ln, font=font, fill=fg, stroke_width=sw, stroke_fill=sc if sw > 0 else None)
            cur_y += lh + line_gap

        if abs(rot_deg) > 0.1:
            layer = layer.rotate(-rot_deg, expand=True, resample=Image.BICUBIC)

        # Flutter Align positioning so captions never clip off canvas edges
        inner_w = max_line_w + pad_x * 2
        inner_h = total_h + pad_y * 2
        cx = _aligned_center(rel_x, float(self.width), float(min(inner_w, self.width))) + dx
        cy = _aligned_center(rel_y, float(self.height), float(min(inner_h, self.height))) + dy
        canvas.alpha_composite(layer, (int(round(cx - layer.width * 0.5)), int(round(cy - layer.height * 0.5))))

    def _draw_caption_track(
        self,
        canvas: Image.Image,
        t: float,
        segments: List[Dict[str, Any]],
        style: Dict[str, Any],
        rel_x: float,
        rel_y: float,
    ) -> None:
        active_seg = self._find_active_segment(t, segments)
        if not active_seg:
            return

        st = float(active_seg.get("start") or 0.0)
        en = float(active_seg.get("end") or st + 2.0)
        dur = max(0.15, en - st)
        local_t = max(0.0, t - st)

        anim = self._style_anim_type(style)
        pattern = self._style_anim_pattern(style)
        text = str(active_seg.get("displayText") or active_seg.get("text") or "")

        # Letter-by-letter reveal (ZWJ-safe Sinhala graphemeSteps)
        graphemes = active_seg.get("graphemeSteps")
        if isinstance(graphemes, list) and graphemes and (
            pattern == "byLetter" or anim in self.LETTER_REVEAL_ANIMS
        ):
            idx = int(_clamp((local_t / max(0.15, dur * 0.82)) * len(graphemes), 0, len(graphemes) - 1))
            text = str(graphemes[idx])
            if anim == "typeCursor" and (int(t * 3.5) & 1) == 0:
                text += "|"

        # Word-by-word reveal / Karaoke active word detection
        active_word = None
        words = active_seg.get("words")
        if isinstance(words, list) and words:
            if anim in self.WORD_HIGHLIGHT_ANIMS:
                for w in words:
                    ws = float(w.get("start") or 0.0)
                    we = float(w.get("end") or ws + 0.3)
                    if ws <= t <= (we + 0.15):
                        active_word = str(w.get("displayWord") or w.get("word") or "")
                        break
            elif pattern == "byWord" and anim != "none":
                revealed = [
                    str(w.get("displayWord") or w.get("word") or "")
                    for w in words
                    if float(w.get("start") or 0.0) <= t
                ]
                if revealed:
                    text = " ".join(revealed)
                else:
                    text = str(words[0].get("displayWord") or words[0].get("word") or "")

        scale_m, dx, dy, alpha_m, rot_d = self._compute_text_anim_transform(anim, local_t, dur)
        base_font_size = float(style.get("fontSize") or 26.0) * self.scale * scale_m
        font = self._resolve_font(style, int(round(base_font_size)))

        text_rgba = _argb_to_rgba(style.get("textColorArgb") if style.get("textColorArgb") is not None else style.get("textColor"), (255, 255, 255, 255))
        text_rgba = self._apply_color_wave(
            text_rgba,
            str(style.get("colorWaveId") or "none"),
            float(style.get("colorWaveSpeed") or 1.0),
            t,
        )
        stroke_rgba = _argb_to_rgba(style.get("strokeColorArgb") if style.get("strokeColorArgb") is not None else style.get("strokeColor"), (0, 0, 0, 255))
        stroke_w = float(style.get("strokeWidth") if style.get("strokeWidth") is not None else 2.5) * self.scale * 0.65
        bg_rgba = _argb_to_rgba(style.get("backgroundColorArgb") if style.get("backgroundColorArgb") is not None else style.get("backgroundColor"), (0, 0, 0, 204))
        show_bg = bool(style.get("showBackgroundBox", True))
        bg_op = float(style.get("backgroundOpacity") if style.get("backgroundOpacity") is not None else 0.8)
        border_rad = float(style.get("borderRadius") if style.get("borderRadius") is not None else 10.0)

        glow_enabled = bool(style.get("glowEnabled", True))
        glow_style = str(style.get("glowStyle") or "softHalo").strip()
        glow_rgba = _argb_to_rgba(style.get("glowColorArgb") if style.get("glowColorArgb") is not None else style.get("glowColor"), (0, 229, 255, 255))
        glow_rad = float(style.get("glowRadius") if style.get("glowRadius") is not None else 12.0)
        glow_int = float(style.get("glowIntensity") if style.get("glowIntensity") is not None else 0.85)
        active_rgba = _argb_to_rgba(style.get("activeWordColor") or style.get("glowColorArgb"), (251, 227, 95, 255))

        self._draw_styled_text_block(
            canvas=canvas,
            text=text,
            rel_x=rel_x,
            rel_y=rel_y,
            dx=dx,
            dy=dy,
            font=font,
            text_rgba=text_rgba,
            stroke_rgba=stroke_rgba,
            stroke_w=stroke_w,
            outline_style=str(style.get("outlineStyle") or "solid"),
            show_bg=show_bg,
            bg_rgba=bg_rgba,
            bg_opacity=bg_op,
            border_radius=border_rad,
            glow_enabled=glow_enabled,
            glow_style=glow_style,
            glow_rgba=glow_rgba,
            glow_radius=glow_rad,
            glow_intensity=glow_int,
            t_sec=t,
            alpha_mult=alpha_m,
            rot_deg=rot_d,
            active_word=active_word,
            active_word_rgba=active_rgba,
            anim_type=anim,
            align=str(style.get("textAlign") or "center").lower(),
        )

    def _draw_overlay_text(self, canvas: Image.Image, tx: Dict[str, Any], t: float) -> None:
        if not bool(tx.get("isVisibleAlways", True)):
            st = float(tx.get("startSeconds") or 0.0)
            en = float(tx.get("endSeconds") or self.duration_sec)
            if not (st <= t <= en):
                return
            local_t = t - st
            dur = max(0.15, en - st)
        else:
            local_t = t
            dur = self.duration_sec

        anim = self._style_anim_type(tx)
        text = str(tx.get("displayText") or tx.get("text") or "")
        graphemes = tx.get("graphemeSteps")
        if isinstance(graphemes, list) and graphemes and (
            self._style_anim_pattern(tx) == "byLetter" or anim in self.LETTER_REVEAL_ANIMS
        ):
            idx = int(_clamp((local_t / max(0.2, min(dur, 2.5))) * len(graphemes), 0, len(graphemes) - 1))
            text = str(graphemes[idx])

        scale_m, dx, dy, alpha_m, rot_d = self._compute_text_anim_transform(anim, local_t, dur)
        font_px = float(tx.get("fontSize") or 26.0) * self.scale * scale_m
        font = self._resolve_font(tx, int(round(font_px)))

        text_rgba = _argb_to_rgba(tx.get("textColorArgb") if tx.get("textColorArgb") is not None else tx.get("textColor"), (255, 255, 255, 255))
        text_rgba = self._apply_color_wave(
            text_rgba,
            str(tx.get("colorWaveId") or "none"),
            float(tx.get("colorWaveSpeed") or 1.0),
            t,
        )
        stroke_rgba = _argb_to_rgba(tx.get("strokeColorArgb") if tx.get("strokeColorArgb") is not None else tx.get("strokeColor"), (0, 0, 0, 255))
        stroke_w = float(tx.get("strokeWidth") if tx.get("strokeWidth") is not None else 2.0) * self.scale * 0.65
        bg_rgba = _argb_to_rgba(tx.get("backgroundColorArgb") if tx.get("backgroundColorArgb") is not None else tx.get("backgroundColor"), (0, 0, 0, 204))

        self._draw_styled_text_block(
            canvas=canvas,
            text=text,
            rel_x=float(tx.get("x") if tx.get("x") is not None else 0.5),
            rel_y=float(tx.get("y") if tx.get("y") is not None else 0.35),
            dx=dx,
            dy=dy,
            font=font,
            text_rgba=text_rgba,
            stroke_rgba=stroke_rgba,
            stroke_w=stroke_w,
            outline_style=str(tx.get("outlineStyle") or "solid"),
            show_bg=bool(tx.get("showBackgroundBox", False)),
            bg_rgba=bg_rgba,
            bg_opacity=float(tx.get("backgroundOpacity") if tx.get("backgroundOpacity") is not None else 0.55),
            border_radius=float(tx.get("borderRadius") if tx.get("borderRadius") is not None else 10.0),
            glow_enabled=bool(tx.get("glowEnabled", False)),
            glow_style=str(tx.get("glowStyle") or "softHalo"),
            glow_rgba=_argb_to_rgba(tx.get("glowColorArgb") if tx.get("glowColorArgb") is not None else tx.get("glowColor"), (0, 229, 255, 255)),
            glow_radius=float(tx.get("glowRadius") if tx.get("glowRadius") is not None else 8.0),
            glow_intensity=float(tx.get("glowIntensity") if tx.get("glowIntensity") is not None else 0.8),
            t_sec=t,
            alpha_mult=alpha_m,
            rot_deg=rot_d,
            anim_type=anim,
            align=str(tx.get("textAlign") or "center").lower(),
        )

    def _draw_shape(self, canvas: Image.Image, sh: Dict[str, Any], t: float) -> None:
        if not bool(sh.get("isVisible", True)):
            return
        if not bool(sh.get("isVisibleAlways", True)):
            st = float(sh.get("startSeconds") or 0.0)
            en = float(sh.get("endSeconds") or self.duration_sec)
            if not (st <= t <= en):
                return
            start_s = st
        else:
            start_s = 0.0

        w_frac = _clamp(float(sh.get("width") if sh.get("width") is not None else (sh.get("widthFactor") or 0.42)), 0.05, 0.98)
        h_frac = _clamp(float(sh.get("height") if sh.get("height") is not None else (sh.get("heightFactor") or 0.20)), 0.025, 0.98)
        base_w = max(16, int(round(self.width * w_frac)))
        base_h = max(8, int(round(self.height * h_frac)))

        anim_type = str(sh.get("animationType") or sh.get("animation") or "none").strip()
        anim_speed = float(sh.get("animationSpeed") or 1.0)
        a_alpha, sx, sy, dx, dy, a_rot = _compute_element_anim_state(
            anim_type, t, start_s, anim_speed, float(base_w), float(base_h), self.scale
        )
        eff_op = _clamp(float(sh.get("opacity") if sh.get("opacity") is not None else 0.88) * a_alpha, 0.0, 1.0)
        if eff_op <= 0.01:
            return

        w = max(8, int(round(base_w * sx)))
        h = max(8, int(round(base_h * sy)))
        fill_rgba = _argb_to_rgba(sh.get("fillColorArgb") if sh.get("fillColorArgb") is not None else sh.get("fillColor"), (99, 102, 241, 224))
        stroke_rgba = _argb_to_rgba(sh.get("strokeColorArgb") if sh.get("strokeColorArgb") is not None else sh.get("strokeColor"), (255, 255, 255, 255))
        stroke_w = max(0, int(round(float(sh.get("strokeWidth") or 0.0) * self.scale)))
        corner_rad = int(round(float(sh.get("cornerRadius") if sh.get("cornerRadius") is not None else 14.0) * self.scale))

        fill_c = (fill_rgba[0], fill_rgba[1], fill_rgba[2], int(fill_rgba[3] * eff_op))
        stroke_c = (stroke_rgba[0], stroke_rgba[1], stroke_rgba[2], int(stroke_rgba[3] * eff_op))

        pad = max(16, int(round((16 + stroke_w * 2) * self.scale)))
        layer = Image.new("RGBA", (w + pad * 2, h + pad * 2), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        box = (pad, pad, pad + w, pad + h)

        stype = str(sh.get("type") or sh.get("shapeType") or "roundedRect").strip().lower()
        elem_id = str(sh.get("elementId") or "").strip().lower()
        cx0, cy0 = pad + w * 0.5, pad + h * 0.5

        if stype == "circle" or "circle" in elem_id or "oval" in elem_id:
            d.ellipse(box, fill=fill_c, outline=stroke_c if stroke_w > 0 else None, width=stroke_w)
        elif stype == "heart" or "heart" in elem_id:
            d.polygon(_draw_heart_polygon(cx0, cy0, min(w, h) * 0.48), fill=fill_c, outline=stroke_c if stroke_w > 0 else None)
        elif stype in ("star", "sparkle", "badge") or "star" in elem_id or "burst" in elem_id:
            n_pts = 8 if stype == "sparkle" else (24 if stype == "badge" else 10)
            inner_r = 0.28 if stype == "sparkle" else (0.78 if stype == "badge" else 0.44)
            pts = []
            for i in range(n_pts):
                ang = -math.pi * 0.5 + i * (math.tau / n_pts)
                rr = 1.0 if i % 2 == 0 else inner_r
                pts.append((cx0 + math.cos(ang) * (w * 0.5) * rr, cy0 + math.sin(ang) * (h * 0.5) * rr))
            d.polygon(pts, fill=fill_c, outline=stroke_c if stroke_w > 0 else None)
        elif stype == "triangle":
            d.polygon([(cx0, pad), (pad + w, pad + h), (pad, pad + h)], fill=fill_c, outline=stroke_c if stroke_w > 0 else None)
        elif stype == "diamond":
            d.polygon([(cx0, pad), (pad + w, cy0), (cx0, pad + h), (pad, cy0)], fill=fill_c, outline=stroke_c if stroke_w > 0 else None)
        elif stype in ("pentagon", "hexagon"):
            sides = 5 if stype == "pentagon" else 6
            pts = [
                (cx0 + math.cos(-math.pi * 0.5 + i * (math.tau / sides)) * w * 0.5,
                 cy0 + math.sin(-math.pi * 0.5 + i * (math.tau / sides)) * h * 0.5)
                for i in range(sides)
            ]
            d.polygon(pts, fill=fill_c, outline=stroke_c if stroke_w > 0 else None)
        elif stype == "arrowright" or "arrow" in elem_id:
            pts = [
                (pad, pad + h * 0.25), (pad + w * 0.62, pad + h * 0.25),
                (pad + w * 0.62, pad), (pad + w, cy0),
                (pad + w * 0.62, pad + h), (pad + w * 0.62, pad + h * 0.75),
                (pad, pad + h * 0.75),
            ]
            d.polygon(pts, fill=fill_c, outline=stroke_c if stroke_w > 0 else None)
        elif stype == "line":
            d.rounded_rectangle((pad, cy0 - max(2, h * 0.2), pad + w, cy0 + max(2, h * 0.2)), radius=max(2, h // 4), fill=fill_c)
        elif stype == "pill":
            d.rounded_rectangle(box, radius=max(2, min(w, h) // 2), fill=fill_c, outline=stroke_c if stroke_w > 0 else None, width=stroke_w)
        elif stype == "rectangle":
            d.rectangle(box, fill=fill_c, outline=stroke_c if stroke_w > 0 else None, width=stroke_w)
        else:
            d.rounded_rectangle(box, radius=min(corner_rad, min(w, h) // 2), fill=fill_c, outline=stroke_c if stroke_w > 0 else None, width=stroke_w)

        # Optional badgeText inside Canva catalog element
        vspec = sh.get("vectorSpec") if isinstance(sh.get("vectorSpec"), dict) else {}
        badge_txt = str(vspec.get("badgeText") or "").strip()
        if badge_txt:
            b_font = self._resolve_font({}, int(max(12, min(w, h) * float(vspec.get("badgeFontScale") or 0.42))))
            bb = d.textbbox((0, 0), badge_txt, font=b_font)
            tw, th = bb[2] - bb[0], bb[3] - bb[1]
            acc_c = _argb_to_rgba(sh.get("accentColorArgb"), (255, 255, 255, 255))
            d.text((cx0 - tw * 0.5 - bb[0], cy0 - th * 0.5 - bb[1]), badge_txt, font=b_font, fill=(acc_c[0], acc_c[1], acc_c[2], int(255 * eff_op)))

        style_preset = str(sh.get("stylePreset") or "none").strip()
        if style_preset not in ("", "none"):
            _draw_style_frame(
                layer, box, style_preset,
                _argb_to_rgba(sh.get("styleColorArgb"), (0, 229, 255, 255)),
                float(sh.get("styleStrength") or 0.75),
                stype == "circle", float(corner_rad), self.scale,
            )

        if bool(sh.get("flipHorizontal", False)):
            layer = ImageOps.mirror(layer)
        if bool(sh.get("flipVertical", False)):
            layer = ImageOps.flip(layer)

        total_rot = float(sh.get("rotationDeg") if sh.get("rotationDeg") is not None else (sh.get("rotation") or 0.0)) + a_rot
        if abs(total_rot) > 0.1:
            layer = layer.rotate(-total_rot, expand=True, resample=Image.BICUBIC)

        cx = _aligned_center(float(sh.get("x") if sh.get("x") is not None else 0.5), float(self.width), float(base_w)) + dx
        cy = _aligned_center(float(sh.get("y") if sh.get("y") is not None else 0.45), float(self.height), float(base_h)) + dy
        canvas.alpha_composite(layer, (int(round(cx - layer.width * 0.5)), int(round(cy - layer.height * 0.5))))

    def _draw_image_overlay(self, canvas: Image.Image, m: Dict[str, Any], t: float) -> None:
        if not bool(m.get("isVisible", True)):
            return
        if not bool(m.get("isVisibleAlways", True)):
            st = float(m.get("startSeconds") or 0.0)
            en = float(m.get("endSeconds") or self.duration_sec)
            if not (st <= t <= en):
                return
            start_s = st
        else:
            start_s = 0.0

        im = self._load_image_asset(str(m.get("assetKey") or ""))
        if im is None:
            return

        # 1. Source Crop (`cropLeft`, `cropTop`, `cropRight`, `cropBottom`)
        cl = _clamp(float(m.get("cropLeft") or 0.0), 0.0, 0.96)
        ct = _clamp(float(m.get("cropTop") or 0.0), 0.0, 0.96)
        cr = _clamp(float(m.get("cropRight") if m.get("cropRight") is not None else 1.0), cl + 0.04, 1.0)
        cb = _clamp(float(m.get("cropBottom") if m.get("cropBottom") is not None else 1.0), ct + 0.04, 1.0)
        if cl > 0.002 or ct > 0.002 or cr < 0.998 or cb < 0.998:
            im = im.crop((
                int(round(im.width * cl)),
                int(round(im.height * ct)),
                max(1, int(round(im.width * cr))),
                max(1, int(round(im.height * cb))),
            ))

        # 2. Exact Mobile Scale (`scale` fraction of outWidth, 0.04..3.0!)
        scale_frac = _clamp(float(m.get("scale") if m.get("scale") is not None else (m.get("widthFactor") or 0.34)), 0.04, 3.0)
        is_circle = bool(m.get("isCircle", False))
        box_w = max(12.0, self.width * scale_frac)
        aspect = im.height / max(1.0, float(im.width))
        box_h = box_w if is_circle else (box_w * aspect)

        anim_type = str(m.get("animationType") or m.get("animation") or "none").strip()
        anim_speed = float(m.get("animationSpeed") or 1.0)
        a_alpha, sx, sy, dx, dy, a_rot = _compute_element_anim_state(
            anim_type, t, start_s, anim_speed, box_w, box_w, self.scale
        )
        eff_op = _clamp(float(m.get("opacity") if m.get("opacity") is not None else 1.0) * a_alpha, 0.0, 1.0)
        if eff_op <= 0.01:
            return

        target_w = max(8, int(round(box_w * sx)))
        target_h = max(8, int(round(box_h * sy)))

        # Cover-fit into circle if isCircle, else direct aspect-exact resize
        if is_circle:
            img = ImageOps.fit(im, (target_w, target_h), method=Image.LANCZOS)
        else:
            img = im.resize((target_w, target_h), Image.LANCZOS)

        # 3. Optional Chroma Key
        if bool(m.get("chromaKeyEnabled", False)):
            ck_rgba = _argb_to_rgba(m.get("chromaKeyColorArgb") if m.get("chromaKeyColorArgb") is not None else m.get("chromaKeyColor"), (0, 208, 64, 255))
            img = _apply_chroma_key_rgba(
                img,
                ck_rgba,
                float(m.get("chromaKeyIntensity") if m.get("chromaKeyIntensity") is not None else 0.42),
                float(m.get("chromaKeySpill") if m.get("chromaKeySpill") is not None else 0.55),
            )

        # 4. Pixel Photo Effect (`photoEffect`)
        photo_fx = str(m.get("photoEffect") or "none").strip()
        photo_fx_k = float(m.get("photoEffectIntensity") if m.get("photoEffectIntensity") is not None else 0.70)
        if photo_fx not in ("", "none"):
            img = _apply_photo_effect_image(img, photo_fx, photo_fx_k, t)

        # 5. Flip H/V
        if bool(m.get("flipHorizontal", False)):
            img = ImageOps.mirror(img)
        if bool(m.get("flipVertical", False)):
            img = ImageOps.flip(img)

        # 6. Rounded Corners / Circle / Geometric Mask
        border_rad_px = float(m.get("borderRadius") if m.get("borderRadius") is not None else 12.0) * self.scale
        mask_shape = str(m.get("maskShape") or "none").strip()
        mask_invert = bool(m.get("maskInvert", False))
        if is_circle or border_rad_px > 1.0 or mask_shape not in ("", "none"):
            mask = _build_mask_image(img.width, img.height, is_circle, border_rad_px, mask_shape, mask_invert)
            r, g, b, a = img.split()
            a = ImageChops.multiply(a, mask)
            img = Image.merge("RGBA", (r, g, b, a))

        # 7. Style Frame & Luminous Photo Effect Overlay (in padded box so glow/polaroid never clips)
        style_preset = str(m.get("stylePreset") or "none").strip()
        style_k = float(m.get("styleStrength") if m.get("styleStrength") is not None else 0.75)
        style_rgba = _argb_to_rgba(m.get("styleColorArgb"), (255, 255, 255, 255))

        pad = max(12, int(round(18 * self.scale)))
        extra_bot = int(round((14 + 12 * style_k) * self.scale)) if style_preset == "polaroid" else 0
        framed = Image.new("RGBA", (img.width + pad * 2, img.height + pad * 2 + extra_bot), (0, 0, 0, 0))
        if style_preset == "polaroid":
            p_pad = max(6, int(round((6 + 4 * style_k) * self.scale)))
            fd = ImageDraw.Draw(framed)
            fd.rounded_rectangle(
                (pad - p_pad, pad - p_pad, pad + img.width + p_pad, pad + img.height + extra_bot + p_pad),
                radius=max(3, int(4 * self.scale)),
                fill=(250, 246, 238, 255),
            )
        framed.alpha_composite(img, (pad, pad))

        img_rect = (pad, pad, pad + img.width, pad + img.height)
        if photo_fx not in ("", "none"):
            _draw_photo_effect_overlay(framed, img_rect, photo_fx, photo_fx_k, t, self.scale)
        if style_preset not in ("", "none") and style_preset != "polaroid":
            _draw_style_frame(framed, img_rect, style_preset, style_rgba, style_k, is_circle, border_rad_px, self.scale)

        if eff_op < 0.99:
            r, g, b, a = framed.split()
            a = a.point(lambda v: int(v * eff_op))
            framed = Image.merge("RGBA", (r, g, b, a))

        # 8. Rotation (`rotationDeg` + animation rotation)
        rot_deg = float(m.get("rotationDeg") if m.get("rotationDeg") is not None else (m.get("rotation") or 0.0)) + a_rot
        if abs(rot_deg) > 0.1:
            framed = framed.rotate(-rot_deg, expand=True, resample=Image.BICUBIC)

        # Exact NativeSceneOverlayRenderer center placement: x * outW + dx, y * outH + dy
        cx = _clamp(float(m.get("x") if m.get("x") is not None else 0.5), 0.0, 1.0) * self.width + dx
        cy = _clamp(float(m.get("y") if m.get("y") is not None else 0.25), 0.0, 1.0) * self.height + dy
        canvas.alpha_composite(framed, (int(round(cx - framed.width * 0.5)), int(round(cy - framed.height * 0.5))))

    def _draw_visual_effect(self, canvas: Image.Image, t: float) -> None:
        fx = self._effect_type
        fxl = fx.lower()
        k = self._effect_intensity
        if fxl in ("", "none") or k <= 0.02:
            return

        w, h = self.width, self.height
        layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)

        # 1. Cinema Letterbox Bars
        if fxl == "cinemabars":
            bar_h = int(round(h * (0.06 + 0.09 * k)))
            d.rectangle((0, 0, w, bar_h), fill=(0, 0, 0, 255))
            d.rectangle((0, h - bar_h, w, h), fill=(0, 0, 0, 255))
            canvas.alpha_composite(layer)
            return

        # 2. Love / Heart / BokehLove Effects
        if fxl in ("loveeffect", "hearteffect", "bokehlove"):
            if fxl == "loveeffect":
                d.rectangle((0, 0, w, h), fill=(255, 77, 141, int(45 * k)))
            palette = [(255, 23, 68), (255, 64, 129), (251, 113, 133), (255, 160, 200)]
            cnt = int(14 + 16 * k)
            for i in range(cnt):
                spd = 0.08 + (i % 5) * 0.025
                yn = 1.08 - ((_hash_f(i * 41.7) + t * spd) % 1.18)
                xn = (_hash_f(i * 13.9) + math.sin(t * 1.8 + i * 1.3) * 0.045) % 1.0
                al = int(_clamp(210 * k, 35, 235))
                col = (*palette[i % len(palette)], al)
                hr = (6.0 + (i % 5) * 3.0) * (0.65 + 0.5 * k) * self.scale
                if fxl == "bokehlove" and i % 2 == 1:
                    d.ellipse((xn * w - hr * 1.4, yn * h - hr * 1.4, xn * w + hr * 1.4, yn * h + hr * 1.4), fill=(col[0], col[1], col[2], int(al * 0.45)))
                else:
                    d.polygon(_draw_heart_polygon(xn * w, yn * h, hr), fill=col)

        # 3. Rain / Sad Effects
        elif any(key in fxl for key in ("rain", "sad", "water")):
            if fxl == "sadeffect":
                d.rectangle((0, 0, w, h), fill=(15, 28, 56, int(72 * k)))
            for p in self._particles:
                py = (p["y"] + t * p["speed"] * 1.65) % 1.0
                px = p["x"]
                x, y = px * w, py * h
                length = (16 + 26 * p["size"]) * self.scale
                al = int(_clamp(175 * k, 35, 210))
                d.line((x, y, x - 3 * self.scale, y + length), fill=(180, 220, 255, al), width=max(1, int(1.6 * self.scale)))

        # 4. Lightning Storm
        elif "lightning" in fxl:
            pulse = math.sin(t * 7.5)
            if pulse > 0.55:
                d.rectangle((0, 0, w, h), fill=(210, 235, 255, int(65 * k * (pulse - 0.55) * 2.2)))
                bx = w * (0.25 + 0.5 * _hash_f(int(t * 5)))
                pts = [(bx, 0)]
                for s in range(1, 9):
                    bx += (_hash_f(s * 19.1 + int(t * 6)) - 0.5) * w * 0.16
                    pts.append((bx, h * (s / 8.0)))
                d.line(pts, fill=(235, 250, 255, int(240 * k)), width=max(2, int(4 * self.scale)))

        # 5. Music Equalizer / Dancing / Beat Flash
        elif fxl in ("musiceffect", "dancingeffect", "beatflash", "vignettepulse"):
            beat = (0.5 + 0.5 * math.sin(t * 7.5)) ** 2
            if fxl in ("beatflash", "dancingeffect"):
                r, g, b = colorsys.hsv_to_rgb((t * 0.35) % 1.0, 0.85, 1.0)
                d.rectangle((0, 0, w, h), fill=(int(r * 255), int(g * 255), int(b * 255), int(55 * k * beat)))
            if fxl in ("musiceffect", "dancingeffect"):
                bars = 18
                bw = w / float(bars)
                for i in range(bars):
                    amp = 0.25 + 0.75 * abs(math.sin(t * 6.5 + i * 0.75))
                    bh = int(h * (0.04 + 0.14 * k) * amp)
                    r, g, b = colorsys.hsv_to_rgb((i / bars + t * 0.2) % 1.0, 0.9, 1.0)
                    d.rounded_rectangle(
                        (int(i * bw + 3), h - bh - int(8 * self.scale), int((i + 1) * bw - 3), h - int(4 * self.scale)),
                        radius=max(2, int(3 * self.scale)),
                        fill=(int(r * 255), int(g * 255), int(b * 255), int(195 * k)),
                    )
            if fxl == "vignettepulse":
                pad = int(round((14 + 22 * beat) * k * self.scale))
                d.rectangle((0, 0, w, h), outline=(0, 0, 0, int(160 * k)), width=max(4, pad * 2))
                layer = layer.filter(ImageFilter.GaussianBlur(radius=max(4.0, 12.0 * self.scale)))

        # 6. Happy / Sunbeams / Light Leak / Dream Glow / Aurora
        elif fxl in ("happyeffect", "dreamglow", "lightleak", "godrays", "prismrays", "aurorawaves", "anamorphicflare", "bloomhalation", "goldenrelight", "filmburn"):
            shift = math.sin(t * 1.4) * w * 0.08
            if fxl == "aurorawaves":
                for i in range(4):
                    col = [(40, 255, 175), (0, 210, 255), (168, 85, 247), (52, 211, 153)][i]
                    yy = h * (0.12 + i * 0.11) + math.sin(t * 1.6 + i) * 28 * self.scale
                    d.ellipse((-w * 0.2, yy - 60 * self.scale, w * 1.2, yy + 60 * self.scale), fill=(*col, int(65 * k)))
                layer = layer.filter(ImageFilter.GaussianBlur(radius=max(4.0, 14.0 * self.scale)))
            else:
                warm = (255, 215, 100, int(85 * k)) if fxl not in ("anamorphicflare",) else (70, 210, 255, int(90 * k))
                d.ellipse((w * 0.35 + shift, -h * 0.18, w * 1.25 + shift, h * 0.45), fill=warm)
                d.ellipse((-w * 0.25 - shift, h * 0.62, w * 0.55 - shift, h * 1.18), fill=(255, 120, 180, int(55 * k)))
                layer = layer.filter(ImageFilter.GaussianBlur(radius=max(4.0, 18.0 * self.scale)))

        # 7. Tech / Cyber Glitch / Hologram / Matrix / VHS / CRT / Camcorder / Film
        elif any(key in fxl for key in ("matrix", "vhs", "crt", "glitch", "tech", "holo", "scanline", "camcorder", "film", "dust", "static", "chromatic", "cyber")):
            if "matrix" in fxl:
                for p in self._particles:
                    py = (p["y"] + t * p["speed"] * 1.45) % 1.0
                    x, y = p["x"] * w, py * h
                    ln = (24 + 42 * p["size"]) * self.scale
                    d.line((x, y, x, y + ln), fill=(35, 255, 110, int(190 * k)), width=max(1, int(2.2 * self.scale)))
            elif "camcorder" in fxl:
                pad = int(18 * self.scale)
                d.rounded_rectangle((pad, pad, w - pad, h - pad), radius=int(6 * self.scale), outline=(255, 255, 255, int(150 * k)), width=max(1, int(2 * self.scale)))
                if (int(t * 2.0) & 1) == 0:
                    d.ellipse((pad + 12 * self.scale, pad + 12 * self.scale, pad + 26 * self.scale, pad + 26 * self.scale), fill=(239, 68, 68, 240))
                rec_font = self._resolve_font({}, int(max(14, 14 * self.scale)))
                d.text((pad + 32 * self.scale, pad + 10 * self.scale), f"REC 00:{int(t) // 60:02d}:{int(t) % 60:02d}", font=rec_font, fill=(255, 255, 255, 230))
            else:
                # Scanlines + glitch bars / film scratches
                step = max(4, int(round(6 * self.scale)))
                sa = int(_clamp(72 * k, 18, 110))
                for yy in range(0, h, step):
                    d.line((0, yy, w, yy), fill=(0, 0, 0, sa), width=max(1, step // 3))
                if any(g in fxl for g in ("glitch", "cyber", "chromatic", "holo", "static", "scanline")):
                    for i in range(int(4 + 6 * k)):
                        if _hash_f(i * 11.3 + int(t * 12)) > 0.45:
                            by = int(_hash_f(i * 23.7 + int(t * 10)) * h)
                            bh = max(2, int((4 + 12 * _hash_f(i * 7.9)) * self.scale))
                            col = (0, 229, 255, int(115 * k)) if i % 2 == 0 else (255, 35, 130, int(115 * k))
                            d.rectangle((0, by, w, by + bh), fill=col)

        # 8. Neon Frame / Drip Glow / Mirror Glow
        elif fxl in ("neonframe", "dripglow", "mirrorglow", "neonduotone"):
            pad = int(round(12 * self.scale))
            r, g, b = colorsys.hsv_to_rgb((t * 0.25) % 1.0, 0.92, 1.0)
            col = (int(r * 255), int(g * 255), int(b * 255), int(225 * k))
            d.rounded_rectangle((pad, pad, w - pad, h - pad), radius=int(22 * self.scale), outline=col, width=max(3, int(6 * self.scale)))
            layer = layer.filter(ImageFilter.GaussianBlur(radius=max(1.5, 3.0 * self.scale)))

        # 9. Snowfall, Sparkle Bokeh, Golden Dust, Sakura Petals, Starfield, Natural, Child, Studying, Running, etc.
        else:
            for p in self._particles:
                if any(u in fxl for u in ("fire", "ember", "bubble", "sparkle", "golden", "study")):
                    py = (p["y"] - t * p["speed"] * 0.42) % 1.0
                    px = (p["x"] + math.sin(t * 2.0 + p["phase"]) * 0.03) % 1.0
                else:
                    py = (p["y"] + t * p["speed"] * 0.36) % 1.0
                    px = (p["x"] + math.sin(t * 1.5 + p["phase"]) * 0.025) % 1.0
                x, y = px * w, py * h
                rad = max(2.0, p["size"] * (12.0 if "bokeh" in fxl else 5.0) * self.scale * (0.6 + 0.6 * k))
                tw = 0.55 + 0.45 * math.sin(t * 4.2 + p["phase"])
                al = int(_clamp(215 * k * tw, 30, 235))
                if any(c in fxl for c in ("sakura", "cherry", "petal")):
                    col = (255, int(165 + 45 * p["hue"]), 205, al)
                elif any(c in fxl for c in ("natural", "environment")):
                    col = (120, int(210 + 40 * p["hue"]), 110, al)
                elif any(c in fxl for c in ("child", "confetti")):
                    r, g, b = colorsys.hsv_to_rgb(p["hue"], 0.92, 1.0)
                    col = (int(r * 255), int(g * 255), int(b * 255), al)
                elif any(c in fxl for c in ("sparkle", "golden", "star")):
                    col = (255, 244, 180, al)
                else:
                    col = (240, 248, 255, int(al * (0.48 if "bokeh" in fxl else 0.92)))
                d.ellipse((x - rad, y - rad, x + rad, y + rad), fill=col)
            if "bokeh" in fxl:
                layer = layer.filter(ImageFilter.GaussianBlur(radius=max(2.0, 4.0 * self.scale)))

        canvas.alpha_composite(layer)


def _create_gradient_image(width: int, height: int, colors_argb: List[int], dim_opacity: float, out_path: str) -> str:
    cols = [_argb_to_rgba(c, (15, 23, 42, 255)) for c in (colors_argb or [])]
    if not cols:
        cols = [(15, 23, 42, 255), (30, 27, 75, 255)]
    if len(cols) == 1:
        cols.append(cols[0])

    img = Image.new("RGB", (width, height), cols[0][:3])
    draw = ImageDraw.Draw(img)
    n_seg = len(cols) - 1
    for y in range(height):
        pos = (y / max(1, height - 1)) * n_seg
        i = min(n_seg - 1, int(pos))
        f = pos - i
        c0, c1 = cols[i], cols[i + 1]
        r = int(c0[0] + (c1[0] - c0[0]) * f)
        g = int(c0[1] + (c1[1] - c0[1]) * f)
        b = int(c0[2] + (c1[2] - c0[2]) * f)
        if dim_opacity > 0.001:
            keep = 1.0 - _clamp(dim_opacity, 0.0, 0.85)
            r, g, b = int(r * keep), int(g * keep), int(b * keep)
        draw.line((0, y, width, y), fill=(r, g, b))
    img.save(out_path, format="PNG")
    return out_path


def _build_color_grade_filters(grade: Dict[str, Any]) -> List[str]:
    if not isinstance(grade, dict):
        return []
    filters: List[str] = []
    brightness = float(grade.get("brightness") or 0.0)
    contrast = float(grade.get("contrast") if grade.get("contrast") is not None else 1.0)
    saturation = float(grade.get("saturation") if grade.get("saturation") is not None else 1.0)
    warmth = float(grade.get("warmth") or 0.0)
    tint = float(grade.get("tint") or 0.0)
    vignette = float(grade.get("vignette") or 0.0)
    fade = float(grade.get("fade") or 0.0)
    hue_shift = float(grade.get("hueShift") or 0.0)
    highlights = float(grade.get("highlights") or 0.0)
    shadows = float(grade.get("shadows") or 0.0)
    clarity = float(grade.get("clarity") or 0.0)
    vibrance = float(grade.get("vibrance") or 0.0)
    sharpen = float(grade.get("sharpen") or 0.0)
    grain = float(grade.get("grain") or 0.0)
    skin_smooth = float(grade.get("skinSmooth") or 0.0)

    eff_b = _clamp(brightness + shadows * 0.14 + highlights * 0.10, -0.65, 0.65)
    eff_c = _clamp(contrast + clarity * 0.30 + highlights * 0.12 - shadows * 0.12, 0.45, 2.3)
    eff_s = _clamp(saturation + vibrance * 0.60 + clarity * 0.15, 0.0, 2.5)

    if abs(eff_b) > 0.01 or abs(eff_c - 1.0) > 0.01 or abs(eff_s - 1.0) > 0.01:
        filters.append(f"eq=brightness={eff_b:.3f}:contrast={eff_c:.3f}:saturation={eff_s:.3f}")

    if abs(hue_shift) > 1.0:
        filters.append(f"hue=h={_clamp(hue_shift, -180.0, 180.0):.1f}")

    if abs(warmth) > 0.02 or abs(tint) > 0.02:
        rs = _clamp(warmth * 0.28, -0.4, 0.4)
        bs = _clamp(-warmth * 0.28, -0.4, 0.4)
        gs = _clamp(-tint * 0.25, -0.4, 0.4)
        filters.append(f"colorbalance=rm={rs:.3f}:gm={gs:.3f}:bm={bs:.3f}")

    if fade > 0.02:
        lift = _clamp(fade * 0.18, 0.0, 0.25)
        filters.append(f"curves=all='0/{lift:.3f} 1/1'")

    if sharpen > 0.03:
        amt = _clamp(sharpen * 1.6, 0.05, 1.8)
        filters.append(f"unsharp=5:5:{amt:.2f}:5:5:0.0")

    if skin_smooth > 0.05:
        sigma = _clamp(skin_smooth * 1.4, 0.1, 1.6)
        filters.append(f"gblur=sigma={sigma:.2f}")

    if grain > 0.03:
        strength = int(round(_clamp(grain * 26.0, 1.0, 28.0)))
        filters.append(f"noise=alls={strength}:allf=t+u")

    color_wheel = str(grade.get("colorWheelPreset") or "none").strip()
    wheel_map = {
        "tealOrange": ((-0.045, 0.015, 0.055), (1.14, 1.02, 0.88)),
        "kodak2383": ((-0.025, 0.010, 0.032), (1.10, 1.03, 0.91)),
        "fujiVelvia": ((-0.020, 0.018, 0.038), (1.08, 1.09, 1.04)),
        "goldenSunset": ((0.032, 0.008, -0.028), (1.16, 1.05, 0.84)),
        "cyberNeon": ((0.038, -0.025, 0.068), (1.08, 0.96, 1.16)),
        "bleachBypass": ((-0.035, -0.028, -0.018), (1.06, 1.06, 1.08)),
        "pastelDream": ((0.042, 0.028, 0.052), (1.06, 1.01, 1.05)),
        "emeraldShadow": ((-0.035, 0.030, 0.018), (1.05, 1.04, 0.92)),
    }
    if color_wheel in wheel_map:
        (lr, lg, lb), (gr, gg, gb) = wheel_map[color_wheel]
        filters.append(
            f"lutrgb=r='clip(val*{gr:.3f}+{lr * 255.0:.1f},0,255)'"
            f":g='clip(val*{gg:.3f}+{lg * 255.0:.1f},0,255)'"
            f":b='clip(val*{gb:.3f}+{lb * 255.0:.1f},0,255)'"
        )

    if vignette > 0.05:
        ang = _clamp(vignette * (math.pi / 3.5), 0.1, math.pi / 2.2)
        filters.append(f"vignette=angle={ang:.3f}")

    return filters


def _bake_static_bg_photo(
    src_path: str,
    width: int,
    height: int,
    dim_opacity: float,
    out_path: str,
) -> str:
    """
    Pre-renders a static background photo ONCE to exact `width x height` PNG
    with LANCZOS cover-crop + dim opacity baked in, eliminating 4,000+ redundant
    per-frame CPU `scale` + `crop` + `eq` passes inside FFmpeg!
    """
    with Image.open(src_path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        sw, sh = im.size
        scale = max(width / float(max(1, sw)), height / float(max(1, sh)))
        nw = max(width, int(round(sw * scale)))
        nh = max(height, int(round(sh * scale)))
        if (nw, nh) != (sw, sh):
            im = im.resize((nw, nh), Image.Resampling.LANCZOS)
        left = max(0, (nw - width) // 2)
        top = max(0, (nh - height) // 2)
        im = im.crop((left, top, left + width, top + height))
        if dim_opacity > 0.01:
            dim = _clamp(dim_opacity, 0.0, 0.85)
            # Matches Flutter `ColoredBox(color: Colors.black.withValues(alpha: dim))`
            black = Image.new("RGB", (width, height), (0, 0, 0))
            im = Image.blend(im, black, dim)
        im.save(out_path, format="PNG", compress_level=1)
    return out_path


def _prepare_optimized_flutter_assets(
    asset_paths: Dict[str, str],
    image_asset_keys: List[str],
    overlay_media_items: List[Any],
    width: int,
    height: int,
    work_dir: str,
) -> Dict[str, str]:
    """
    Downscales oversized 12MP–50MP camera photos ONCE with Pillow LANCZOS before
    handing them to software Skia (`flutter_tester`), preserving full razor-sharp
    1080p detail (with headroom for Ken Burns 1.25x zoom & normalized crops) while
    preventing multi-megapixel per-frame CPU resampling bottlenecks!
    """
    opt_paths = dict(asset_paths)
    max_bg_dim = max(2160, int(round(max(width, height) * 1.35)))
    max_ovl_dim = max(1920, int(round(max(width, height) * 1.15)))

    target_limits: Dict[str, int] = {}
    for k in image_asset_keys or []:
        ks = str(k).strip()
        if ks:
            target_limits[ks] = max(target_limits.get(ks, 0), max_bg_dim)
    for m in overlay_media_items or []:
        if not isinstance(m, dict):
            continue
        if str(m.get("mediaType") or "image").lower() == "video":
            continue
        ks = str(m.get("assetKey") or "").strip()
        if ks:
            target_limits[ks] = max(target_limits.get(ks, 0), max_ovl_dim)

    if not target_limits:
        return opt_paths

    opt_dir = os.path.join(work_dir, "opt_flutter_assets")
    os.makedirs(opt_dir, exist_ok=True)

    for k, max_dim in target_limits.items():
        p = asset_paths.get(k, "")
        if not p or not os.path.isfile(p):
            continue
        try:
            with Image.open(p) as im:
                im = ImageOps.exif_transpose(im)
                sw, sh = im.size
                longest = max(sw, sh)
                if longest <= max_dim:
                    continue
                ratio = max_dim / float(longest)
                nw = max(2, int(round(sw * ratio)))
                nh = max(2, int(round(sh * ratio)))
                has_alpha = im.mode in ("RGBA", "LA", "PA") or (
                    im.mode == "P" and "transparency" in im.info
                )
                im = im.convert("RGBA" if has_alpha else "RGB")
                im = im.resize((nw, nh), Image.Resampling.LANCZOS)
                ext = ".png" if has_alpha else ".jpg"
                out_p = os.path.join(opt_dir, f"{k}{ext}")
                if has_alpha:
                    im.save(out_p, format="PNG", compress_level=1)
                else:
                    im.save(out_p, format="JPEG", quality=94, subsampling=0)
                opt_paths[k] = out_p
        except Exception:
            pass
    return opt_paths


def _build_video_transform_filters(
    width: int,
    height: int,
    fit_mode: str,
    crop_l: float = 0.0,
    crop_t: float = 0.0,
    crop_r: float = 1.0,
    crop_b: float = 1.0,
    rotation_deg: float = 0.0,
    flip_h: bool = False,
    flip_v: bool = False,
    speed: float = 1.0,
    dim_opacity: float = 0.0,
    target_fps: Optional[int] = None,
) -> List[str]:
    vf: List[str] = []
    # Apply speed & drop excess input frames (e.g. 60fps -> 24fps) BEFORE heavy
    # crop/rotate/Lanczos scale/eq filters — saves ~2.5x CPU on 60fps videos!
    spd = _clamp(float(speed or 1.0), 0.25, 4.0)
    if abs(spd - 1.0) > 0.01:
        vf.append(f"setpts=(PTS-STARTPTS)/{spd:.5f}")
    if target_fps is not None and target_fps > 0:
        vf.append(f"fps={int(target_fps)}")

    cl = _clamp(crop_l, 0.0, 0.95)
    ct = _clamp(crop_t, 0.0, 0.95)
    cr = _clamp(crop_r, cl + 0.05, 1.0)
    cb = _clamp(crop_b, ct + 0.05, 1.0)
    if cl > 0.002 or ct > 0.002 or cr < 0.998 or cb < 0.998:
        cw = cr - cl
        ch = cb - ct
        vf.append(f"crop=iw*{cw:.5f}:ih*{ch:.5f}:iw*{cl:.5f}:ih*{ct:.5f}")

    rot_i = int(round(rotation_deg)) % 360
    if rot_i == 90:
        vf.append("transpose=1")
    elif rot_i == 180:
        vf.append("transpose=1,transpose=1")
    elif rot_i == 270:
        vf.append("transpose=2")
    elif abs(rotation_deg) > 0.5:
        rad = math.radians(rotation_deg)
        vf.append(f"rotate={rad:.5f}:fillcolor=black")

    if flip_h:
        vf.append("hflip")
    if flip_v:
        vf.append("vflip")

    fit_l = str(fit_mode).lower().strip()
    if fit_l in ("cover", "fill", "crop"):
        vf.append(f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=bilinear,crop={width}:{height}")
    elif fit_l == "stretch":
        vf.append(f"scale={width}:{height}:flags=bilinear")
    else:
        vf.append(f"scale={width}:{height}:force_original_aspect_ratio=decrease:flags=bilinear,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black")

    if dim_opacity > 0.01:
        dim = _clamp(dim_opacity, 0.0, 0.85)
        vf.append(f"eq=brightness={-dim * 0.45:.3f}:contrast={1.0 - dim * 0.2:.3f}")

    vf.append("setsar=1")
    return vf


_NVDEC_PROBE_CACHE: Dict[str, bool] = {}


def _probe_nvdec_cuda(ffmpeg_bin: str, encoder: str) -> bool:
    if encoder != "h264_nvenc":
        return False
    if os.environ.get("SINHALA_DISABLE_NVDEC", "").strip() == "1":
        return False
    if ffmpeg_bin in _NVDEC_PROBE_CACHE:
        return _NVDEC_PROBE_CACHE[ffmpeg_bin]
    ok = False
    try:
        out = subprocess.check_output(
            [ffmpeg_bin, "-hide_banner", "-hwaccels"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        ok = "cuda" in [ln.strip().lower() for ln in out.splitlines()]
    except Exception:
        ok = False
    _NVDEC_PROBE_CACHE[ffmpeg_bin] = ok
    return ok


def _probe_video_stream_info(path: str, ffprobe_bin: str) -> Tuple[str, str, int, int]:
    """Returns (codec_name, pix_fmt, upright_width, upright_height)."""
    try:
        raw = subprocess.check_output(
            [
                ffprobe_bin,
                "-v", "error",
                "-select_streams", "v:0",
                "-show_entries", "stream=codec_name,pix_fmt,width,height:stream_tags=rotate:stream_side_data=rotation",
                "-of", "json",
                path,
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        )
        data = json.loads(raw)
        st = (data.get("streams") or [{}])[0]
        codec = str(st.get("codec_name") or "").lower()
        pix = str(st.get("pix_fmt") or "").lower()
        w = int(st.get("width") or 0)
        h = int(st.get("height") or 0)
        rot = 0
        tags = st.get("tags") or {}
        if tags.get("rotate") is not None:
            try:
                rot = abs(int(float(str(tags["rotate"])))) % 360
            except Exception:
                rot = 0
        for sd in st.get("side_data_list") or []:
            if isinstance(sd, dict) and sd.get("rotation") is not None:
                try:
                    rot = abs(int(float(str(sd["rotation"])))) % 360
                except Exception:
                    pass
        if rot in (90, 270):
            w, h = h, w
        return codec, pix, w, h
    except Exception:
        return "", "", 0, 0


def _nvdec_input_args(path: str, ffprobe_bin: str, nvdec_ok: bool) -> List[str]:
    if not nvdec_ok:
        return []
    codec, pix, _, _ = _probe_video_stream_info(path, ffprobe_bin)
    if codec in ("h264", "hevc", "vp9", "mpeg4", "vp8") and pix in ("", "yuv420p", "nv12", "yuvj420p"):
        return ["-hwaccel", "cuda"]
    return []


def _prepare_trimmed_loop_source(
    src_path: str,
    trim_s: float,
    trim_e: float,
    work_dir: str,
    tag: str,
    ffmpeg_bin: str,
    ffprobe_bin: str,
    nvdec_ok: bool,
) -> Tuple[str, bool]:
    """
    When a looping video clip/BG segment has custom [trim_s..trim_e], extracts that exact
    sub-span ONCE so `-stream_loop -1` loops strictly inside [trim_s..trim_e] (1:1 mobile parity!).
    Returns (path_to_use, was_pretrimmed).
    """
    probed = _probe_duration(src_path, ffprobe_bin)
    if probed <= 0.1:
        return src_path, False
    needs_trim = trim_s > 0.05 or (trim_e > trim_s + 0.1 and trim_e < probed - 0.15)
    if not needs_trim:
        return src_path, False
    span = max(0.2, (trim_e if trim_e > trim_s + 0.1 else probed) - trim_s)
    out_p = os.path.join(work_dir, f"loop_trim_{tag}.mp4")
    if os.path.isfile(out_p) and os.path.getsize(out_p) > 256:
        return out_p, True
    try:
        dec_hw = _nvdec_input_args(src_path, ffprobe_bin, nvdec_ok)
        v_enc = (
            ["-c:v", "h264_nvenc", "-preset", "p1", "-rc", "vbr", "-cq", "16", "-b:v", "0"]
            if nvdec_ok
            else ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "16"]
        )
        cmd = [
            ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
            *dec_hw,
            "-ss", f"{trim_s:.3f}",
            "-t", f"{span:.3f}",
            "-i", src_path,
            *v_enc,
            "-c:a", "aac", "-b:a", "192k",
            out_p,
        ]
        res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=90)
        if res.returncode == 0 and os.path.isfile(out_p) and os.path.getsize(out_p) > 256:
            return out_p, True
    except Exception:
        pass
    return src_path, False


def _prepare_pip_frame_packs(
    pip_items: List[Dict[str, Any]],
    asset_paths: Dict[str, str],
    width: int,
    height: int,
    fps: int,
    duration_sec: float,
    work_dir: str,
    ffmpeg_bin: str,
    ffprobe_bin: str,
    nvdec_ok: bool,
    turbo_live_raw: Any = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Pre-decodes every visible PIP Overlay Video ONCE using Tesla T4 NVDEC into a fast
    random-access frame pack read directly by Flutter GPU Skia (`AnimatedStyledMediaView`)!
      - Short/looped PIPs (raw RGBA <= 450 MB): `raw_rgba` (0.1ms/frame, 0% CPU decode!)
      - Long PIPs (> 450 MB raw): `fpack_jpeg` (`FPK1` indexed JPEG container, ~30 KB/frame!)
    Delivers 100% mobile parity (exact Z-order, Turbo Live, rounded corners, circle, 8 masks,
    12 blend modes, 3-pass YCbCr Chroma Key + spill suppression, 24 filters + 15 adjust +
    8 color wheels, 33 Photo FX, 12 styles, 22 animations) AND removes CPU PIP bottlenecks!
    """
    packs: Dict[str, Dict[str, Any]] = {}
    if not pip_items:
        return packs

    # Find max Turbo Live scale per media id so zooming a PIP stays crisp!
    max_turbo_scale: Dict[str, float] = {}
    if isinstance(turbo_live_raw, dict):
        s_tracks = turbo_live_raw.get("scalarTracks") or {}
        if isinstance(s_tracks, dict):
            for k, samples in s_tracks.items():
                ks = str(k)
                if ks.startswith("media:") and ks.endswith(".scale") and isinstance(samples, list):
                    mid = ks[len("media:"):-len(".scale")]
                    for sp in samples:
                        if isinstance(sp, dict) and sp.get("v") is not None:
                            try:
                                v = float(sp["v"])
                                if v > max_turbo_scale.get(mid, 0.0):
                                    max_turbo_scale[mid] = v
                            except Exception:
                                pass

    t_start_all = time.time()
    for idx_p, pip in enumerate(pip_items):
        mid = str(pip.get("id") or f"pip_{idx_p}")
        p = asset_paths.get(str(pip.get("assetKey") or ""), "")
        if not p or not os.path.isfile(p):
            continue

        trim_s = max(0.0, _seconds_from_spec(pip, "trimStartUs", "trimStartMs", "trimStartSeconds", 0.0))
        trim_e = _seconds_from_spec(pip, "trimEndUs", "trimEndMs", "trimEndSeconds", 0.0)
        spd = _clamp(float(pip.get("speed") or 1.0), 0.25, 4.0)
        loop_p = bool(pip.get("isLooping") if pip.get("isLooping") is not None else pip.get("loopVideo", True))
        start_s = 0.0 if bool(pip.get("isVisibleAlways", True)) else max(0.0, float(pip.get("startSeconds") or 0.0))
        end_s = duration_sec if bool(pip.get("isVisibleAlways", True)) else min(duration_sec, max(start_s + 0.1, float(pip.get("endSeconds") or duration_sec)))
        if start_s >= duration_sec - 0.05:
            continue
        active_span = max(0.1, end_s - start_s)

        probed_dur = _probe_duration(p, ffprobe_bin)
        if trim_e <= trim_s + 0.05:
            trim_e = max(trim_s + 0.2, probed_dur if probed_dur > trim_s + 0.2 else trim_s + 5.0)
        src_span = max(0.1, (trim_e - trim_s) / spd)
        unique_sec = min(src_span, active_span) if loop_p else min(src_span, active_span)
        unique_frames_est = max(1, int(math.ceil(unique_sec * fps)))

        _, _, src_w, src_h = _probe_video_stream_info(p, ffprobe_bin)
        if src_w <= 0 or src_h <= 0:
            src_w, src_h = 720, 1280

        cl = _clamp(float(pip.get("cropLeft") or 0.0), 0.0, 0.96)
        ct = _clamp(float(pip.get("cropTop") or 0.0), 0.0, 0.96)
        cr = _clamp(float(pip.get("cropRight") if pip.get("cropRight") is not None else 1.0), cl + 0.04, 1.0)
        cb = _clamp(float(pip.get("cropBottom") if pip.get("cropBottom") is not None else 1.0), ct + 0.04, 1.0)
        vis_w = max(2.0, src_w * (cr - cl))
        vis_h = max(2.0, src_h * (cb - ct))
        aspect = vis_w / vis_h

        base_scale = _clamp(float(pip.get("scale") if pip.get("scale") is not None else (pip.get("widthFactor") or 0.35)), 0.04, 3.0)
        eff_scale = _clamp(max(base_scale, max_turbo_scale.get(mid, base_scale)), 0.08, 1.35)
        max_edge = 720 if unique_sec <= 25.0 else 540
        target_w = int(round(eff_scale * width))
        target_h = int(round(target_w / max(0.15, aspect)))
        if max(target_w, target_h) > max_edge:
            k = max_edge / float(max(target_w, target_h))
            target_w = int(round(target_w * k))
            target_h = int(round(target_h * k))
        pip_w = max(32, (target_w // 2) * 2)
        pip_h = max(32, (target_h // 2) * 2)

        vf: List[str] = []
        if abs(spd - 1.0) > 0.01:
            vf.append(f"setpts=PTS/{spd:.5f}")
        vf.append(f"fps={fps}")
        vf.append(f"trim=duration={unique_sec:.3f},setpts=PTS-STARTPTS")
        if cl > 0.002 or ct > 0.002 or cr < 0.998 or cb < 0.998:
            vf.append(f"crop=iw*{cr - cl:.5f}:ih*{cb - ct:.5f}:iw*{cl:.5f}:ih*{ct:.5f}")
        vf.append(f"scale={pip_w}:{pip_h}:flags=bilinear")

        raw_bytes_est = unique_frames_est * pip_w * pip_h * 4
        use_raw_rgba = raw_bytes_est <= 450 * 1024 * 1024
        dec_hw = _nvdec_input_args(p, ffprobe_bin, nvdec_ok)
        base_in = ["-hide_banner", "-loglevel", "error", *dec_hw]
        if trim_s > 0.01:
            base_in.extend(["-ss", f"{trim_s:.3f}"])
        base_in.extend(["-t", f"{(unique_sec * spd) + 0.25:.3f}", "-i", p])

        if use_raw_rgba:
            pack_path = os.path.join(work_dir, f"pip_pack_{idx_p}.rgba")
            cmd = [
                ffmpeg_bin, "-y", *base_in,
                "-an", "-sn",
                "-vf", ",".join(vf),
                "-f", "rawvideo", "-pix_fmt", "rgba",
                pack_path,
            ]
            res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=180)
            if res.returncode != 0 and dec_hw:
                # Fallback cleanly to SW decode if NVDEC rejected exotic codec/profile
                cmd_sw = [c for c in cmd if c not in ("-hwaccel", "cuda")]
                res = subprocess.run(cmd_sw, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=180)
            if res.returncode == 0 and os.path.isfile(pack_path):
                frame_bytes = pip_w * pip_h * 4
                fcount = os.path.getsize(pack_path) // max(1, frame_bytes)
                if fcount > 0:
                    packs[mid] = {
                        "format": "raw_rgba",
                        "path": pack_path,
                        "width": pip_w,
                        "height": pip_h,
                        "frameCount": fcount,
                        "fps": float(fps),
                        "isLooping": loop_p,
                    }
        else:
            pack_path = os.path.join(work_dir, f"pip_pack_{idx_p}.fpack")
            def _run_mjpeg_pack(use_hw: bool) -> int:
                in_args_loc = ["-hide_banner", "-loglevel", "error", *(dec_hw if use_hw else [])]
                if trim_s > 0.01:
                    in_args_loc.extend(["-ss", f"{trim_s:.3f}"])
                in_args_loc.extend(["-t", f"{(unique_sec * spd) + 0.25:.3f}", "-i", p])
                cmd = [
                    ffmpeg_bin, *in_args_loc,
                    "-an", "-sn",
                    "-vf", ",".join(vf),
                    "-f", "image2pipe", "-vcodec", "mjpeg", "-q:v", "4",
                    "pipe:1",
                ]
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                frames_jpg: List[bytes] = []
                buf = bytearray()
                try:
                    assert proc.stdout is not None
                    while True:
                        chunk = proc.stdout.read(262144)
                        if not chunk:
                            break
                        buf.extend(chunk)
                        while True:
                            soi = buf.find(b"\xff\xd8")
                            if soi < 0:
                                buf.clear()
                                break
                            if soi > 0:
                                del buf[:soi]
                            eoi = buf.find(b"\xff\xd9", 2)
                            if eoi < 0:
                                break
                            frames_jpg.append(bytes(buf[: eoi + 2]))
                            del buf[: eoi + 2]
                    proc.wait(timeout=30)
                finally:
                    if proc.poll() is None:
                        proc.kill()
                if not frames_jpg:
                    return 0
                cnt = len(frames_jpg)
                header_bytes = 16 + (cnt + 1) * 8
                cur_off = header_bytes
                offsets = [cur_off]
                for jb in frames_jpg:
                    cur_off += len(jb)
                    offsets.append(cur_off)
                with open(pack_path, "wb") as out_f:
                    out_f.write(struct.pack(">4I", 0x46504B31, cnt, pip_w, pip_h))
                    for off in offsets:
                        out_f.write(struct.pack(">Q", off))
                    for jb in frames_jpg:
                        out_f.write(jb)
                return cnt

            fcount = _run_mjpeg_pack(bool(dec_hw))
            if fcount <= 0 and dec_hw:
                fcount = _run_mjpeg_pack(False)
            if fcount > 0:
                packs[mid] = {
                    "format": "fpack_jpeg",
                    "path": pack_path,
                    "width": pip_w,
                    "height": pip_h,
                    "frameCount": fcount,
                    "fps": float(fps),
                    "isLooping": loop_p,
                }

    if packs:
        el = time.time() - t_start_all
        desc = ", ".join(
            f"{v['width']}x{v['height']}x{v['frameCount']}f ({v['format']})"
            for v in packs.values()
        )
        print(
            f"  🎬 Pre-decoded {len(packs)} Overlay Video(s) for 100% GPU Skia Parity in {el:.1f}s "
            f"[NVDEC={'ON' if nvdec_ok else 'OFF'}]: {desc}",
            flush=True,
        )
    return packs


# ---------------------------------------------------------------------------
# Mobile-Identical GPU Shader FX (1..25), PingPongPostFx (1..8), Pro Color
# Grade (16 params + 8 Color Wheels), & Turbo Live Backdrop Evaluator
# (1:1 Python mirror of Android `OnDeviceVideoBurner.kt` & `NativeTurboLiveEvaluator.kt`)
# ---------------------------------------------------------------------------

_SHADER_FX_CODE_MAP: Dict[str, int] = {
    "liquidRipple": 1,
    "fisheyeBulge": 2,
    "kaleidoscope": 3,
    "swirlVortex": 4,
    "heatHaze": 5,
    "pixelArt8Bit": 6,
    "neonEdgeOutline": 7,
    "crtMonitor": 8,
    "datamoshSmear": 9,
    "neonDuotone": 10,
    "zoomBeatPunch": 11,
    "handheldShake": 12,
    "film8mmWeave": 13,
    "sepiaSilent": 14,
    "whipPanBlur": 15,
    "radialSpinBlur": 16,
    "radialZoomBlur": 17,
    "mirrorTileRepeat": 18,
    "polarVortexArt": 19,
    "hexKaleidoPrism": 20,
    "mosaicBlurGrid": 21,
    "gaussianBlurCanvas": 22,
    "hdrFilmicTone": 23,
    "smartRelightGlow": 24,
    "colorPopSubject": 25,
}

_POST_FX_MODE_MAP: Dict[str, int] = {
    "bloomHalation": 1,
    "dreamGlow": 2,
    "hdrFilmicTone": 2,
    "anamorphicFlare": 3,
    "radialZoomBlur": 5,
    "chromaticPulse": 6,
    "radialSpinBlur": 7,
    "gaussianBlurCanvas": 8,
}

_COLOR_WHEEL_LIFT_GAIN: Dict[str, Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = {
    "tealOrange": ((-0.045, 0.015, 0.055), (1.14, 1.02, 0.88)),
    "kodak2383": ((-0.025, 0.010, 0.032), (1.10, 1.03, 0.91)),
    "fujiVelvia": ((-0.020, 0.018, 0.038), (1.08, 1.09, 1.04)),
    "goldenSunset": ((0.032, 0.008, -0.028), (1.16, 1.05, 0.84)),
    "cyberNeon": ((0.038, -0.025, 0.068), (1.08, 0.96, 1.16)),
    "bleachBypass": ((-0.035, -0.028, -0.018), (1.06, 1.06, 1.08)),
    "pastelDream": ((0.042, 0.028, 0.052), (1.06, 1.01, 1.05)),
    "emeraldShadow": ((-0.035, 0.030, 0.018), (1.05, 1.04, 0.92)),
}


def _resolve_shader_fx_code(effect_type: str, explicit_code: Any = None) -> int:
    try:
        if explicit_code is not None and int(explicit_code) > 0:
            return int(explicit_code)
    except Exception:
        pass
    return _SHADER_FX_CODE_MAP.get((effect_type or "").strip(), 0)


def _resolve_post_fx_mode(effect_type: str) -> int:
    return _POST_FX_MODE_MAP.get((effect_type or "").strip(), 0)


def _has_pro_color_grade(grade: Dict[str, Any]) -> bool:
    if not isinstance(grade, dict) or not grade:
        return False
    wheel = str(grade.get("colorWheelPreset") or "none").strip()
    if wheel and wheel != "none":
        return True
    for k, thresh in (
        ("highlights", 0.01),
        ("shadows", 0.01),
        ("sharpen", 0.01),
        ("grain", 0.01),
        ("hueShift", 0.25),
        ("clarity", 0.01),
        ("vibrance", 0.01),
        ("skinSmooth", 0.01),
    ):
        if abs(float(grade.get(k) or 0.0)) > thresh:
            return True
    return False


def _compute_backdrop_anim_gl(
    anim_type: str,
    t_sec: float,
    out_w: int,
    out_h: int,
    stage_w: float = 300.0,
    stage_h: float = 533.3333,
) -> Tuple[float, float, float, float, float, float, float]:
    """Exact Python mirror of `NativeSceneOverlayRenderer.computeBackdropAnimTransform`."""
    atype = (anim_type or "none").strip()
    if not atype or atype == "none":
        return (1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
    t = max(0.0, float(t_sec))
    p = _clamp(t / 0.65, 0.0, 1.0)
    ease_cubic = 1.0 - (1.0 - p) ** 3
    c1 = 1.70158
    ease_back = 1.0 + (c1 + 1.0) * ((p - 1.0) ** 3) + c1 * ((p - 1.0) ** 2)
    x = p
    n1, d1 = 7.5625, 2.75
    if x < 1.0 / d1:
        bounce_out = n1 * x * x
    elif x < 2.0 / d1:
        x -= 1.5 / d1
        bounce_out = n1 * x * x + 0.75
    elif x < 2.5 / d1:
        x -= 2.25 / d1
        bounce_out = n1 * x * x + 0.9375
    else:
        x -= 2.625 / d1
        bounce_out = n1 * x * x + 0.984375

    ui_sc = min(out_w / max(100.0, float(stage_w)), out_h / max(100.0, float(stage_h)))
    sx, sy, dx_px, dy_px, rot, alpha, skew_x = 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0

    if atype == "fadeIn":
        alpha = ease_cubic
    elif atype == "popIn":
        sc = _clamp(0.18 + 0.82 * ease_back, 0.1, 1.35)
        sx = sy = sc
        alpha = ease_cubic
    elif atype == "zoomIn":
        sc = 0.45 + 0.55 * ease_cubic
        sx = sy = sc
        alpha = ease_cubic
    elif atype == "zoomOut":
        sc = 1.65 - 0.65 * ease_cubic
        sx = sy = sc
        alpha = ease_cubic
    elif atype == "slideUp":
        dy_px = out_h * 0.48 * (1.0 - ease_cubic)
        alpha = ease_cubic
    elif atype == "slideDown":
        dy_px = -out_h * 0.48 * (1.0 - ease_cubic)
        alpha = ease_cubic
    elif atype == "slideLeft":
        dx_px = out_w * 0.55 * (1.0 - ease_cubic)
        alpha = ease_cubic
    elif atype == "slideRight":
        dx_px = -out_w * 0.55 * (1.0 - ease_cubic)
        alpha = ease_cubic
    elif atype == "bounceDrop":
        dy_px = -out_h * 0.42 * (1.0 - bounce_out)
        sx = sy = 0.8 + 0.2 * bounce_out
        alpha = _clamp(p * 3.0, 0.0, 1.0)
    elif atype == "rotateIn":
        sc = _clamp(0.4 + 0.6 * ease_back, 0.1, 1.25)
        sx = sy = sc
        rot = (1.0 - ease_back) * -0.95
        alpha = ease_cubic
    elif atype == "flip3D":
        sx = _clamp(0.06 + 0.94 * ease_back, 0.06, 1.15)
        alpha = ease_cubic
    elif atype == "floatDrift":
        dy_px = math.sin(t * 2.4) * 7.5 * ui_sc
        rot = math.sin(t * 1.6) * 0.045
    elif atype == "pulseBeat":
        sc = 1.0 + 0.11 * ((1.0 - ((t * 1.9) % 1.0)) ** 4.0)
        sx = sy = sc
    elif atype == "slowSpin":
        rot = (t * 1.15) % math.tau
    elif atype == "pendulumSwing":
        rot = math.sin(t * 2.8) * 0.17
    elif atype == "jellyWobble":
        wv = math.sin(t * 6.0)
        sx = 1.0 + 0.08 * wv
        sy = 1.0 - 0.08 * wv
        skew_x = 0.07 * math.cos(t * 6.0)
    elif atype == "shakeJitter":
        if math.sin(t * 3.8) > 0.35:
            dx_px = math.sin(t * 58.0) * 4.5 * ui_sc
            dy_px = math.cos(t * 51.0) * 3.0 * ui_sc
            rot = math.sin(t * 43.0) * 0.04
    elif atype == "glitchFlicker":
        if math.sin(t * 24.0) > 0.72:
            dx_px = math.sin(t * 97.0) * 6.5 * ui_sc
            alpha = 0.65
    elif atype == "heartbeat":
        cyc = (t * 1.35) % 1.0
        if cyc < 0.14:
            pulse = math.sin((cyc / 0.14) * math.pi)
        elif 0.20 <= cyc < 0.34:
            pulse = 0.75 * math.sin(((cyc - 0.20) / 0.14) * math.pi)
        else:
            pulse = 0.0
        sx = sy = 1.0 + 0.12 * pulse
    elif atype == "kenBurnsZoom":
        sc = 1.0 + 0.16 * (0.5 - 0.5 * math.cos(t * 0.45))
        sx = sy = sc
        dx_px = math.sin(t * 0.35) * out_w * 0.035
        dy_px = math.cos(t * 0.28) * out_h * 0.025
    elif atype == "orbitDrift":
        dx_px = math.cos(t * 2.1) * 8.0 * ui_sc
        dy_px = math.sin(t * 2.1) * 6.0 * ui_sc

    ndc_dx = (2.0 * dx_px) / float(max(1, out_w))
    ndc_dy = (-2.0 * dy_px) / float(max(1, out_h))
    return (float(sx), float(sy), float(ndc_dx), float(ndc_dy), float(-rot), float(_clamp(alpha, 0.0, 1.0)), float(skew_x))


class _TurboLiveBgEvaluator:
    """Exact Python mirror of `NativeTurboLiveEvaluator.kt` for GPU shader/grade/dim tracks."""

    def __init__(self, scene_spec: Dict[str, Any]):
        self.scalar_tracks: Dict[str, List[Tuple[int, float, str]]] = {}
        self.cue_tracks: Dict[str, List[Tuple[int, Dict[str, Any]]]] = {}
        root = scene_spec.get("turboLive") if isinstance(scene_spec, dict) else None
        if isinstance(root, dict):
            raw_scalars = root.get("scalarTracks") or {}
            if isinstance(raw_scalars, dict):
                for k, arr in raw_scalars.items():
                    if not isinstance(arr, list):
                        continue
                    pts = []
                    for obj in arr:
                        if not isinstance(obj, dict):
                            continue
                        t = max(0, int(obj.get("t") if "t" in obj else (obj.get("timeMs") or 0)))
                        v = float(obj.get("v") if "v" in obj else (obj.get("value") or 0.0))
                        e = str(obj.get("e") if "e" in obj else (obj.get("easing") or "linear"))
                        pts.append((t, v, e))
                    if pts:
                        pts.sort(key=lambda item: item[0])
                        self.scalar_tracks[str(k)] = pts

            raw_cues = root.get("cueTracks") or {}
            if isinstance(raw_cues, dict):
                for k, arr in raw_cues.items():
                    if not isinstance(arr, list):
                        continue
                    cues = []
                    for obj in arr:
                        if not isinstance(obj, dict):
                            continue
                        t = max(0, int(obj.get("t") if "t" in obj else (obj.get("timeMs") or 0)))
                        p = obj.get("p") if isinstance(obj.get("p"), dict) else (
                            obj.get("patch") if isinstance(obj.get("patch"), dict) else None
                        )
                        if p:
                            cues.append((t, dict(p)))
                    if cues:
                        cues.sort(key=lambda item: item[0])
                        self.cue_tracks[str(k)] = cues

        self.has_any = bool(self.scalar_tracks or self.cue_tracks)
        self.has_dynamic_shader_or_grade = (
            "effect.type" in self.cue_tracks
            or "grade.preset" in self.cue_tracks
            or "bg.photoFx" in self.cue_tracks
            or any(
                k.startswith("grade.") or k in ("effect.intensity", "bg.dimOpacity")
                for k in self.scalar_tracks
            )
        )
        self.has_any_shader_or_postfx_cue = any(
            _resolve_shader_fx_code(str(p.get("effectType") or ""), p.get("shaderFxCode")) > 0
            or _resolve_post_fx_mode(str(p.get("effectType") or "")) > 0
            for _, p in self.cue_tracks.get("effect.type", [])
        )
        self.has_any_blended_media_cue = any(
            k.startswith("media:")
            and k.endswith(".style")
            and any(str(p.get("blendMode") or "normal") not in ("", "normal") for _, p in cues)
            for k, cues in self.cue_tracks.items()
        )

    def sample_scalar(self, key: str, t_sec: float, base_val: float, lo: float = -1e9, hi: float = 1e9) -> float:
        pts = self.scalar_tracks.get(key)
        if not pts:
            return base_val
        t_ms = int(round(t_sec * 1000.0))
        if t_ms < pts[0][0]:
            raw = base_val
        elif t_ms == pts[0][0] or len(pts) == 1:
            raw = pts[0][1]
        elif t_ms >= pts[-1][0]:
            raw = pts[-1][1]
        else:
            times = [p[0] for p in pts]
            idx = bisect.bisect_right(times, t_ms)
            k0 = pts[idx - 1]
            k1 = pts[idx]
            if k0[2] == "hold" or k1[0] <= k0[0]:
                raw = k0[1]
            else:
                frac = _clamp((t_ms - k0[0]) / float(k1[0] - k0[0]), 0.0, 1.0)
                if k0[2] == "easeInOut":
                    frac = frac * frac * (3.0 - 2.0 * frac)
                raw = k0[1] + (k1[1] - k0[1]) * frac
        return _clamp(raw, lo, hi)

    def merged_cue(self, key: str, t_sec: float) -> Tuple[Dict[str, Any], Optional[int]]:
        cues = self.cue_tracks.get(key)
        if not cues:
            return {}, None
        t_ms = int(round(t_sec * 1000.0))
        times = [c[0] for c in cues]
        hi = bisect.bisect_right(times, t_ms)
        if hi <= 0:
            return {}, None
        merged: Dict[str, Any] = {}
        for i in range(hi):
            merged.update(cues[i][1])
        return merged, cues[hi - 1][0]

    def evaluate_grade(self, base: Dict[str, Any], t_sec: float) -> Dict[str, Any]:
        g = {
            "brightness": float(base.get("brightness") or 0.0),
            "contrast": float(base.get("contrast") if base.get("contrast") is not None else 1.0),
            "saturation": float(base.get("saturation") if base.get("saturation") is not None else 1.0),
            "warmth": float(base.get("warmth") or 0.0),
            "fade": float(base.get("fade") or 0.0),
            "vignette": float(base.get("vignette") or 0.0),
            "highlights": float(base.get("highlights") or 0.0),
            "shadows": float(base.get("shadows") or 0.0),
            "sharpen": float(base.get("sharpen") or 0.0),
            "grain": float(base.get("grain") or 0.0),
            "hueShift": float(base.get("hueShift") or 0.0),
            "tint": float(base.get("tint") or 0.0),
            "clarity": float(base.get("clarity") or 0.0),
            "vibrance": float(base.get("vibrance") or 0.0),
            "skinSmooth": float(base.get("skinSmooth") or 0.0),
            "colorWheelPreset": str(base.get("colorWheelPreset") or "none"),
        }
        if not self.has_dynamic_shader_or_grade:
            return g
        m, preset_ms = self.merged_cue("grade.preset", t_sec)
        for k in g:
            if k in m and m[k] is not None:
                g[k] = str(m[k]) if k == "colorWheelPreset" else float(m[k])
        t_ms = int(round(t_sec * 1000.0))
        p_ms = preset_ms if preset_ms is not None else -1

        def pick(sk: str, cur: float, lo: float, hi: float) -> float:
            pts = self.scalar_tracks.get(sk)
            if not pts:
                return cur
            idx = bisect.bisect_right([p[0] for p in pts], t_ms) - 1
            if idx < 0:
                return cur
            if p_ms > pts[idx][0] and idx == len(pts) - 1:
                return cur
            return self.sample_scalar(sk, t_sec, cur, lo, hi)

        g["brightness"] = pick("grade.brightness", g["brightness"], -0.5, 0.5)
        g["contrast"] = pick("grade.contrast", g["contrast"], 0.5, 2.0)
        g["saturation"] = pick("grade.saturation", g["saturation"], 0.0, 2.2)
        g["warmth"] = pick("grade.warmth", g["warmth"], -0.6, 0.6)
        g["fade"] = pick("grade.fade", g["fade"], 0.0, 0.6)
        g["vignette"] = pick("grade.vignette", g["vignette"], 0.0, 1.0)
        g["highlights"] = pick("grade.highlights", g["highlights"], -1.0, 1.0)
        g["shadows"] = pick("grade.shadows", g["shadows"], -1.0, 1.0)
        g["sharpen"] = pick("grade.sharpen", g["sharpen"], 0.0, 1.0)
        g["grain"] = pick("grade.grain", g["grain"], 0.0, 1.0)
        g["hueShift"] = pick("grade.hueShift", g["hueShift"], -1.0, 1.0)
        g["tint"] = pick("grade.tint", g["tint"], -1.0, 1.0)
        g["clarity"] = pick("grade.clarity", g["clarity"], -1.0, 1.0)
        g["vibrance"] = pick("grade.vibrance", g["vibrance"], -1.0, 1.0)
        g["skinSmooth"] = pick("grade.skinSmooth", g["skinSmooth"], 0.0, 1.0)
        return g

    def evaluate_effect(
        self,
        base_fx_type: str,
        base_shader_code: int,
        base_post_mode: int,
        base_intensity: float,
        show_effects: bool,
        t_sec: float,
    ) -> Tuple[int, int, float]:
        if not show_effects:
            return (0, 0, 0.0)
        if "effect.type" not in self.cue_tracks and "effect.intensity" not in self.scalar_tracks:
            return (
                base_shader_code if base_intensity > 0.02 else 0,
                base_post_mode if base_intensity > 0.02 else 0,
                base_intensity,
            )
        m, _ = self.merged_cue("effect.type", t_sec)
        fx_type = str(m.get("effectType") or base_fx_type)
        if "shaderFxCode" in m or "effectType" in m:
            sh_code = _resolve_shader_fx_code(fx_type, m.get("shaderFxCode"))
        else:
            sh_code = base_shader_code
        p_mode = _resolve_post_fx_mode(fx_type) if "effectType" in m else base_post_mode
        cue_int = float(m.get("effectIntensity")) if m.get("effectIntensity") is not None else base_intensity
        intensity = self.sample_scalar("effect.intensity", t_sec, cue_int, 0.0, 1.0)
        if intensity <= 0.02:
            return (0, 0, 0.0)
        return (sh_code, p_mode, intensity)

    def evaluate_dim(self, base_dim: float, t_sec: float) -> float:
        if "bg.dimOpacity" not in self.scalar_tracks:
            return base_dim
        return self.sample_scalar("bg.dimOpacity", t_sec, base_dim, 0.0, 0.85)

    def evaluate_bg_anim(self, base_anim: str, t_sec: float) -> str:
        if "bg.photoFx" not in self.cue_tracks:
            return base_anim
        m, _ = self.merged_cue("bg.photoFx", t_sec)
        return str(m.get("bgPhotoAnimation") or base_anim)


def _write_gpu_fx_frames_bin(
    out_path: str,
    total_frames: int,
    fps: int,
    width: int,
    height: int,
    stage_w: float,
    stage_h: float,
    base_fx_type: str,
    base_shader_code: int,
    base_post_mode: int,
    base_fx_intensity: float,
    show_effects: bool,
    base_color_grade: Dict[str, Any],
    base_dim_opacity: float,
    apply_dim_in_shader: bool,
    base_bg_anim: str,
    apply_bg_anim_in_shader: bool,
    turbo_eval: _TurboLiveBgEvaluator,
) -> str:
    """Packs `total_frames * 34` float32 values (136 B/frame) matching C++ `GpuFxFrameParams`."""
    buf = bytearray(total_frames * 34 * 4)
    for f in range(total_frames):
        t_sec = f / float(max(1, fps))
        sh_code, p_mode, fx_int = turbo_eval.evaluate_effect(
            base_fx_type, base_shader_code, base_post_mode, base_fx_intensity, show_effects, t_sec
        )
        g = turbo_eval.evaluate_grade(base_color_grade, t_sec)
        dim = _clamp(turbo_eval.evaluate_dim(base_dim_opacity, t_sec), 0.0, 0.85) if apply_dim_in_shader else 0.0
        wheel_lift, wheel_gain = _COLOR_WHEEL_LIFT_GAIN.get(
            str(g.get("colorWheelPreset") or "none").strip(),
            ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
        )
        if apply_bg_anim_in_shader:
            anim_name = turbo_eval.evaluate_bg_anim(base_bg_anim, t_sec)
            bg_sx, bg_sy, bg_dx, bg_dy, bg_rot, bg_a, bg_skew = _compute_backdrop_anim_gl(
                anim_name, t_sec, width, height, stage_w, stage_h
            )
        else:
            bg_sx, bg_sy, bg_dx, bg_dy, bg_rot, bg_a, bg_skew = (1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)

        struct.pack_into(
            "<34f",
            buf,
            f * 136,
            float(t_sec),
            float(sh_code),
            float(fx_int if sh_code > 0 else 0.0),
            float(p_mode),
            float(fx_int if p_mode > 0 else 0.0),
            float(dim),
            float(g["brightness"]),
            float(g["contrast"]),
            float(g["saturation"]),
            float(g["warmth"]),
            float(g["fade"]),
            float(g["vignette"]),
            float(g["highlights"]),
            float(g["shadows"]),
            float(g["clarity"]),
            float(g["vibrance"]),
            float(g["sharpen"]),
            float(g["grain"]),
            float(g["hueShift"] * math.pi / 180.0),
            float(g["tint"]),
            float(g["skinSmooth"]),
            float(wheel_lift[0]),
            float(wheel_lift[1]),
            float(wheel_lift[2]),
            float(wheel_gain[0]),
            float(wheel_gain[1]),
            float(wheel_gain[2]),
            float(bg_sx),
            float(bg_sy),
            float(bg_dx),
            float(bg_dy),
            float(bg_rot),
            float(bg_a),
            float(bg_skew),
        )
    with open(out_path, "wb") as f_out:
        f_out.write(buf)
    return out_path


def _bake_raw_rgba_slide(
    src_path: Optional[str],
    gradient_colors: List[Any],
    width: int,
    height: int,
    out_raw_path: str,
) -> str:
    """Writes a cover-cropped `width x height` top-to-bottom raw RGBA slide (no dim baked)."""
    if src_path and os.path.isfile(src_path):
        with Image.open(src_path) as im:
            im = ImageOps.exif_transpose(im).convert("RGBA")
            sw, sh = im.size
            scale = max(width / float(max(1, sw)), height / float(max(1, sh)))
            nw = max(width, int(round(sw * scale)))
            nh = max(height, int(round(sh * scale)))
            if (nw, nh) != (sw, sh):
                im = im.resize((nw, nh), Image.Resampling.LANCZOS)
            left = max(0, (nw - width) // 2)
            top = max(0, (nh - height) // 2)
            im = im.crop((left, top, left + width, top + height))
            raw = im.tobytes("raw", "RGBA")
    else:
        tmp_png = out_raw_path + ".png"
        _create_gradient_image(width, height, gradient_colors, 0.0, tmp_png)
        with Image.open(tmp_png) as im:
            raw = im.convert("RGBA").tobytes("raw", "RGBA")
        try:
            os.remove(tmp_png)
        except OSError:
            pass
    with open(out_raw_path, "wb") as f:
        f.write(raw)
    return out_raw_path


def burn_manifest(
    manifest: Dict[str, Any],
    asset_paths: Dict[str, str],
    output_path: str,
    ffmpeg_bin: str = "ffmpeg",
    ffprobe_bin: str = "ffprobe",
    on_progress: ProgressCb = None,
    is_cancelled: CancelCb = None,
) -> Dict[str, Any]:
    """
    Renders the complete project described by `manifest` into `output_path` (MP4 or GIF).
    Returns a summary dict with `outputPath`, `sizeBytes`, `encoder`, `gpu`, `elapsedSec`.
    """
    t0 = time.time()

    def report(p: float, msg: str) -> None:
        if on_progress:
            try:
                on_progress(_clamp(p, 0.0, 1.0), msg)
            except Exception:
                pass

    def check_cancel() -> None:
        if is_cancelled and is_cancelled():
            raise RuntimeError("Job cancelled by user.")

    fmt = str(manifest.get("format") or "mp4").lower()
    is_gif = fmt == "gif"
    width = int(manifest.get("width") or 1080)
    height = int(manifest.get("height") or 1920)
    width = max(160, (width // 2) * 2)
    height = max(160, (height // 2) * 2)

    fps = int(manifest.get("gifFps") or 10) if is_gif else int(manifest.get("targetFps") or 24)
    fps = max(6, min(60, fps))
    quality_mode = str(manifest.get("qualityMode") or "high").lower()
    fit_mode = str(manifest.get("fitMode") or "contain").lower()
    mode = str(manifest.get("mode") or "video").lower()
    duration_sec = max(0.5, float(manifest.get("durationMs") or 0) / 1000.0)
    dim_opacity = float(manifest.get("dimOpacity") if manifest.get("dimOpacity") is not None else 0.30)

    ffmpeg_bin, ffprobe_bin = resolve_best_ffmpeg(ffmpeg_bin, ffprobe_bin)
    gpu_caps = detect_gpu_capabilities(ffmpeg_bin)
    encoder = str(gpu_caps["encoder"])
    gpu_label = str(gpu_caps["gpuLabel"])
    report(0.06, f"Initializing {gpu_label} ({width}x{height} @ {fps}fps)...")
    check_cancel()

    scene_spec = manifest.get("sceneSpec") or {}
    bg_segments = manifest.get("backgroundVideoSegments") or scene_spec.get("backgroundVideoSegments") or []
    timeline_clips = manifest.get("timelineClips") or []
    color_grade = manifest.get("colorGrade") or {}
    audio_mix_spec = scene_spec.get("audioMixSpec") or {}

    video_path = asset_paths.get(str(manifest.get("videoAssetKey") or ""), "")
    audio_path = asset_paths.get(str(manifest.get("audioAssetKey") or ""), "")
    image_paths = [
        asset_paths[k] for k in (manifest.get("imageAssetKeys") or [])
        if k in asset_paths and os.path.exists(asset_paths[k])
    ]

    # Transparent Asset Audit Log — immediately confirms every font, image & audio track loaded!
    req_img_ovls = [
        m for m in (scene_spec.get("overlayMediaItems") or [])
        if isinstance(m, dict)
        and bool(m.get("isVisible", True))
        and str(m.get("mediaType") or "image").lower() != "video"
    ]
    loaded_img_ovls = sum(
        1 for m in req_img_ovls
        if asset_paths.get(str(m.get("assetKey") or ""))
        and os.path.isfile(asset_paths[str(m.get("assetKey") or "")])
    )
    req_audio_clips = [
        ac for ac in (audio_mix_spec.get("clips") or [])
        if isinstance(ac, dict)
        and bool(ac.get("isVisible", True))
        and not bool((ac.get("fx") or {}).get("isMuted", False))
    ]
    loaded_audio_clips = sum(
        1 for ac in req_audio_clips
        if asset_paths.get(str(ac.get("assetKey") or ""))
        and os.path.isfile(asset_paths[str(ac.get("assetKey") or "")])
    )
    cap_style_map = scene_spec.get("captionStyle") if isinstance(scene_spec.get("captionStyle"), dict) else {}
    cap_font_key = str(cap_style_map.get("fontAssetKey") or cap_style_map.get("activeFontAssetKey") or "").strip()
    cap_font_loaded = bool(cap_font_key and asset_paths.get(cap_font_key) and os.path.isfile(asset_paths[cap_font_key]))
    fb_font = _find_fallback_sinhala_font() or ""
    cap_font_desc = (
        os.path.basename(asset_paths[cap_font_key])
        if cap_font_loaded
        else (f"fallback:{os.path.basename(fb_font)}" if fb_font else "none")
    )
    print(
        f"  📦 Project Assets: {len(asset_paths)}/{len(manifest.get('assets') or {})} ready · "
        f"BG photos={len(image_paths)}/{len(manifest.get('imageAssetKeys') or [])} · "
        f"Overlay images={loaded_img_ovls}/{len(req_img_ovls)} · "
        f"Primary audio={'YES' if (audio_path and os.path.isfile(audio_path)) else 'NO'} · "
        f"Extra audio={loaded_audio_clips}/{len(req_audio_clips)} · "
        f"Caption font={cap_font_desc}",
        flush=True,
    )
    if cap_font_key and not cap_font_loaded:
        print(f"  ⚠️ WARNING: Caption custom font asset `{cap_font_key}` missing from loaded assets!", flush=True)
    if loaded_img_ovls < len(req_img_ovls):
        print(f"  ⚠️ WARNING: {len(req_img_ovls) - loaded_img_ovls} overlay image(s) missing from loaded assets!", flush=True)
    if loaded_audio_clips < len(req_audio_clips):
        print(f"  ⚠️ WARNING: {len(req_audio_clips) - loaded_audio_clips} extra music/audio clip(s) missing from loaded assets!", flush=True)

    if duration_sec <= 0.6:
        for cand in (audio_path, video_path):
            d = _probe_duration(cand, ffprobe_bin)
            if d > duration_sec:
                duration_sec = d
        if duration_sec <= 0.6:
            duration_sec = 10.0

    bg_photo_anim = str(scene_spec.get("bgPhotoAnimation") or "none").strip()
    bg_photo_fx = str(scene_spec.get("bgPhotoEffect") or "none").strip()
    bg_photo_style = str(scene_spec.get("bgPhotoStyle") or "none").strip()

    valid_bg_segs = [
        s for s in bg_segments
        if asset_paths.get(str(s.get("assetKey") or "")) and os.path.exists(asset_paths[str(s.get("assetKey") or "")])
    ]
    valid_tl_clips = [
        c for c in timeline_clips
        if asset_paths.get(str(c.get("assetKey") or "")) and os.path.exists(asset_paths[str(c.get("assetKey") or "")])
    ]
    pip_items = [
        m for m in (scene_spec.get("overlayMediaItems") or [])
        if isinstance(m, dict)
        and bool(m.get("isVisible", True))
        and str(m.get("mediaType") or "image").lower() == "video"
        and asset_paths.get(str(m.get("assetKey") or ""))
        and os.path.exists(asset_paths[str(m.get("assetKey") or "")])
    ]
    has_base_video = (
        bool(valid_bg_segs)
        or bool(valid_tl_clips)
        or bool(video_path and os.path.exists(video_path) and mode in ("video", "audio_video_bg"))
    )

    flutter_native_ready = (
        bool(manifest.get("useFlutterNative", True))
        and is_flutter_native_renderer_available()
    )
    flutter_web_ready = (
        (not flutter_native_ready)
        and bool(manifest.get("useFlutterWeb", True))
        and is_flutter_web_renderer_available()
    )
    use_flutter_engine = flutter_native_ready or flutter_web_ready

    show_effects_layer = bool(scene_spec.get("showEffectsLayer", True))
    base_fx_type = str(scene_spec.get("effectType") or "none").strip()
    base_fx_intensity = _clamp(float(scene_spec.get("effectIntensity") if scene_spec.get("effectIntensity") is not None else 0.65), 0.0, 1.0)
    base_shader_fx_code = _resolve_shader_fx_code(base_fx_type, scene_spec.get("shaderFxCode")) if show_effects_layer else 0
    base_post_fx_mode = _resolve_post_fx_mode(base_fx_type) if show_effects_layer else 0
    if base_fx_intensity <= 0.02:
        base_shader_fx_code = 0
        base_post_fx_mode = 0

    nvdec_ok = _probe_nvdec_cuda(ffmpeg_bin, encoder)
    pip_in_flutter = bool(flutter_native_ready and pip_items)

    turbo_bg_eval = _TurboLiveBgEvaluator(scene_spec)
    has_blended_overlay_media = any(
        isinstance(m, dict)
        and bool(m.get("isVisible", True))
        and (pip_in_flutter or str(m.get("mediaType") or "image").lower() != "video")
        and str(m.get("blendMode") or "normal").strip() not in ("", "normal")
        for m in (scene_spec.get("overlayMediaItems") or [])
    ) or turbo_bg_eval.has_any_blended_media_cue

    # Detect Mobile-Parity GPU Shader + PingPongPostFx requirements (all 25 GLSL shaders,
    # all 8 multi-pass bloom/blur/chromatic Post-FX, and all 16 Pro Color Grade params!)
    needs_gpu_shader_pass = (
        base_shader_fx_code > 0
        or base_post_fx_mode > 0
        or _has_pro_color_grade(color_grade)
        or turbo_bg_eval.has_dynamic_shader_or_grade
    )

    gpu_embedder_bin = ""
    gpu_shader_allow_sw = os.environ.get("SINHALA_ALLOW_SW_GPU_EMBEDDER", "").strip() == "1"
    if (
        sys.platform.startswith("linux")
        and os.environ.get("SINHALA_DISABLE_GPU_EMBEDDER", "").strip() != "1"
    ):
        try:
            gprobe = probe_gpu_embedder()
            if gprobe.get("available") and (gprobe.get("hwGpu") or gpu_shader_allow_sw):
                gpu_embedder_bin = str(gprobe.get("binPath") or "")
        except Exception:
            gpu_embedder_bin = ""

    gpu_shader_bin = (
        gpu_embedder_bin
        if (
            needs_gpu_shader_pass
            and os.environ.get("SINHALA_DISABLE_GPU_SHADER_PIPE", "").strip() != "1"
        )
        else ""
    )

    # Photo effects/styles or CapCut BlendMode overlays on Audio+Photo render inside Flutter Skia
    # so BlendMode & PhotoBackdropFxWrapper composite directly over the real photo.
    needs_flutter_bg_photo = (
        bg_photo_fx not in ("", "none")
        or bg_photo_style not in ("", "none")
        or has_blended_overlay_media
    )

    fallback_use_gpu_shader_pipe = (
        bool(gpu_shader_bin)
        and needs_gpu_shader_pass
        and (has_base_video or (bool(pip_items) and not pip_in_flutter) or (not needs_flutter_bg_photo))
    )

    has_custom_bg_photo_fx = (
        needs_flutter_bg_photo
        or bg_photo_anim not in ("", "none")
        or str(color_grade.get("colorWheelPreset") or "none").strip() not in ("", "none")
        or float(color_grade.get("grain") or 0.0) > 0.02
        or turbo_bg_eval.has_dynamic_shader_or_grade
    )
    fallback_render_bg_photos_in_flutter = (
        use_flutter_engine
        and bool(image_paths)
        and not has_base_video
        and (not pip_items or pip_in_flutter)
        and (not fallback_use_gpu_shader_pipe)
        and has_custom_bg_photo_fx
    )
    render_bg_photos_in_pillow = (
        bool(image_paths)
        and not has_base_video
        and (
            bg_photo_anim not in ("", "none")
            or bg_photo_fx not in ("", "none")
            or bg_photo_style not in ("", "none")
        )
    )

    # Compute target Flutter render resolution upfront so Direct GPU FBO Capture can
    # match the exact encoder dimensions (1080p for High/Ultra, 0 CPU upscale!).
    if "webRenderWidth" in manifest:
        planned_web_w = int(manifest["webRenderWidth"])
    else:
        short_side = min(width, height)
        max_short = 1080 if quality_mode in ("ultra", "high") else 720
        if short_side > max_short:
            planned_web_w = max(160, int(round(width * (max_short / float(short_side)) / 2.0)) * 2)
        else:
            planned_web_w = width
    planned_web_h = max(2, int(round(planned_web_w * (height / float(max(1, width))) / 2.0)) * 2)

    direct_capture_eligible = (
        flutter_native_ready
        and bool(gpu_embedder_bin)
        and (not is_gif)
        and (planned_web_w, planned_web_h) == (width, height)
        and os.environ.get("SINHALA_DISABLE_DIRECT_CAPTURE", "").strip() != "1"
    )
    planned_direct_mode = ""
    planned_direct_uses_bg_slides = False
    planned_direct_render_bg_in_flutter = False
    if direct_capture_eligible:
        # When Overlay Videos (PIP) render directly inside Flutter GPU Skia (`pip_in_flutter`),
        # projects without base clips/BG videos stay on the blazing-fast Direct GPU NV12 pipeline!
        if (not has_base_video) and ((not pip_items) or pip_in_flutter) and (width % 4 == 0) and (height % 2 == 0):
            planned_direct_mode = "nv12"
            if needs_flutter_bg_photo and bool(image_paths):
                planned_direct_uses_bg_slides = False
                planned_direct_render_bg_in_flutter = True
            else:
                planned_direct_uses_bg_slides = True
                planned_direct_render_bg_in_flutter = False
        else:
            planned_direct_mode = "straight_rgba"

    direct_dynamic_bg = bool(
        base_shader_fx_code > 0
        or base_post_fx_mode > 0
        or (bg_photo_anim not in ("", "none") and bool(image_paths))
        or float(color_grade.get("grain") or 0.0) > 0.01
        or turbo_bg_eval.has_dynamic_shader_or_grade
    )

    if planned_direct_mode == "nv12":
        print(
            f"  ⚡ Direct T4 GPU NV12 Pipeline ACTIVE ({width}x{height} · "
            f"{'On-GPU BG+Shaders+Composite+BT.709 NV12' if planned_direct_uses_bg_slides else 'Flutter Photo+BlendMode -> GPU BT.709 NV12'} · "
            f"dynamicBG={'YES' if direct_dynamic_bg else 'NO'})",
            flush=True,
        )
    elif planned_direct_mode == "straight_rgba":
        print(
            f"  ⚡ Direct T4 GPU Straight-RGBA SHM Pipeline ACTIVE ({width}x{height})",
            flush=True,
        )
    if fallback_use_gpu_shader_pipe and planned_direct_mode != "nv12":
        print(
            f"  🎨 Mobile-Parity GPU Shader Pipe ACTIVE: "
            f"effect={base_fx_type} (shaderFx={base_shader_fx_code}, postFx={base_post_fx_mode}) · "
            f"colorWheel={color_grade.get('colorWheelPreset') or 'none'} · "
            f"turboDynamic={'YES' if turbo_bg_eval.has_dynamic_shader_or_grade else 'NO'}",
            flush=True,
        )

    work_dir = tempfile.mkdtemp(prefix="ss_cloud_burn_")
    try:
        pip_frame_packs: Dict[str, Dict[str, Any]] = {}
        if pip_in_flutter:
            report(0.08, f"Preparing {len(pip_items)} Overlay Video(s) on GPU...")
            pip_frame_packs = _prepare_pip_frame_packs(
                pip_items=pip_items,
                asset_paths=asset_paths,
                width=width,
                height=height,
                fps=fps,
                duration_sec=duration_sec,
                work_dir=work_dir,
                ffmpeg_bin=ffmpeg_bin,
                ffprobe_bin=ffprobe_bin,
                nvdec_ok=nvdec_ok,
                turbo_live_raw=scene_spec.get("turboLive"),
            )
            if not pip_frame_packs:
                pip_in_flutter = False
                if planned_direct_mode == "nv12" and pip_items:
                    planned_direct_mode = "straight_rgba"

        def _build_base_graph(
            skip_video_base: bool,
            render_bg_in_overlay: bool,
            skip_color_grade: bool = False,
            skip_video_dim: bool = False,
            skip_audio: bool = False,
            include_video_audio_tracks: bool = False,
            skip_pip_video: bool = False,
            allow_nvdec: bool = True,
        ) -> Tuple[List[str], List[str], List[str], str, List[str]]:
            eff_nvdec = bool(nvdec_ok and allow_nvdec)
            ffmpeg_inputs_loc: List[str] = []
            filter_parts_loc: List[str] = []
            audio_labels_loc: List[str] = []
            input_idx_loc = 0

            def add_in(args: List[str]) -> int:
                nonlocal input_idx_loc
                ffmpeg_inputs_loc.extend(args)
                idx = input_idx_loc
                input_idx_loc += 1
                return idx

            def _append_primary_audio_stream(audio_in_idx: int, out_label: str = "aprim") -> None:
                """
                Applies ALL Sinhala Studio Mobile Audio Studio edits to the primary audio track:
                  - CapCut/Canva split, delete, ripple-delete, trim & move (`mainAudioTimelineEdited` + `mainAudioSegments`)
                  - Non-ripple cut/mute & per-segment volume overrides
                  - Auto-ducking during active voiceover clips (`autoDuckMainAudio`, `duckLevel`)
                  - Full `mainAudioFx` DSP chain (mute, volume, bass, treble, vocal clarity, echo, fades, normalize)
                Uses sample-accurate `atrim` on a single decoded stream so `.opus`/`.mp3` splits never drift!
                """
                main_fx = audio_mix_spec.get("mainAudioFx") if isinstance(audio_mix_spec.get("mainAudioFx"), dict) else {}
                if bool(main_fx.get("isMuted", False)):
                    return
                main_vol = _clamp(float(main_fx.get("volume") if main_fx.get("volume") is not None else 1.0), 0.0, 2.5)
                if main_vol <= 0.001:
                    return

                raw_segs = audio_mix_spec.get("mainAudioSegments") or []
                parsed_segs: List[Dict[str, Any]] = []
                for s in raw_segs:
                    if not isinstance(s, dict):
                        continue
                    src_s = max(0.0, float(s.get("startSeconds") or 0.0))
                    src_e = max(src_s, float(s.get("endSeconds") or 0.0))
                    tl_s = float(s["timelineStartSeconds"]) if s.get("timelineStartSeconds") is not None else src_s
                    parsed_segs.append({
                        "start": src_s,
                        "end": src_e,
                        "tl_start": max(0.0, tl_s),
                        "is_cut": bool(s.get("isCut", False)),
                        "is_deleted": bool(s.get("isDeleted", False)),
                        "vol": _clamp(float(s.get("volume") if s.get("volume") is not None else 1.0), 0.0, 2.5),
                    })

                timeline_edited = bool(audio_mix_spec.get("mainAudioTimelineEdited", False))
                if not timeline_edited and parsed_segs:
                    # Also detect implicit timeline edits (shifted timelineStartSeconds)
                    if any(abs(seg["tl_start"] - seg["start"]) > 0.02 for seg in parsed_segs):
                        timeline_edited = True

                # Collect active voiceover intervals for Auto-Ducking
                duck_intervals: List[Tuple[float, float]] = []
                auto_duck = bool(audio_mix_spec.get("autoDuckMainAudio", True))
                duck_lvl = _clamp(float(audio_mix_spec.get("duckLevel") if audio_mix_spec.get("duckLevel") is not None else 0.30), 0.10, 0.85)
                if auto_duck:
                    for ac in audio_mix_spec.get("clips") or []:
                        if not isinstance(ac, dict) or not bool(ac.get("isVisible", True)):
                            continue
                        if not bool(ac.get("isVoiceover", True)):
                            continue
                        cfx = ac.get("fx") if isinstance(ac.get("fx"), dict) else {}
                        if bool(cfx.get("isMuted", False)):
                            continue
                        ap = asset_paths.get(str(ac.get("assetKey") or ""), "")
                        if not ap or not os.path.exists(ap):
                            continue
                        ts = max(0.0, float(ac.get("timelineStartSeconds") or 0.0))
                        tr_s = max(0.0, float(ac.get("trimStartSeconds") or 0.0))
                        tr_e = float(ac.get("trimEndSeconds") or 0.0)
                        src_d = float(ac.get("sourceDurationSeconds") or 0.0)
                        dur_c = max(0.05, (tr_e - tr_s) if tr_e > tr_s else (src_d - tr_s if src_d > tr_s else 1.0))
                        duck_intervals.append((ts, ts + dur_c))

                if timeline_edited:
                    active_parts = [
                        seg for seg in parsed_segs
                        if (not seg["is_deleted"]) and (not seg["is_cut"]) and seg["vol"] > 0.001 and (seg["end"] - seg["start"]) > 0.01
                    ]
                    active_parts.sort(key=lambda seg: seg["tl_start"])
                    if not active_parts:
                        print("  🔇 Primary audio: all split parts deleted/muted.")
                        return

                    print(f"  ✂️ Applying Audio Studio Split/Delete: {len(active_parts)} active part(s) (edited timeline)")
                    if len(active_parts) == 1:
                        seg = active_parts[0]
                        seg_dur = seg["end"] - seg["start"]
                        tl_ms = int(round(seg["tl_start"] * 1000))
                        chain = [
                            f"atrim=start={seg['start']:.4f}:end={seg['end']:.4f}",
                            "asetpts=PTS-STARTPTS",
                        ]
                        if seg_dur > 0.02:
                            chain.append("afade=t=in:st=0:d=0.006")
                            chain.append(f"afade=t=out:st={max(0.0, seg_dur - 0.006):.4f}:d=0.006")
                        if abs(seg["vol"] - 1.0) > 0.01:
                            chain.append(f"volume={seg['vol']:.3f}")
                        if tl_ms > 0:
                            chain.append(f"adelay={tl_ms}:all=1")
                        chain.extend(_build_audio_fx_filters(main_fx, duration_sec, include_volume=True))
                        for ds, de in duck_intervals:
                            chain.append(f"volume=enable='between(t,{ds:.3f},{de:.3f})':volume={duck_lvl:.3f}")
                        chain.append(
                            f"aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                            f"atrim=duration={duration_sec:.3f},asetpts=PTS-STARTPTS"
                        )
                        filter_parts_loc.append(f"[{audio_in_idx}:a]{','.join(chain)}[{out_label}]")
                        audio_labels_loc.append(f"[{out_label}]")
                    else:
                        split_labels = [f"{out_label}_s{k}" for k in range(len(active_parts))]
                        filter_parts_loc.append(
                            f"[{audio_in_idx}:a]asplit={len(active_parts)}" + "".join(f"[{lb}]" for lb in split_labels)
                        )
                        part_out_labels = []
                        for k, seg in enumerate(active_parts):
                            seg_dur = seg["end"] - seg["start"]
                            tl_ms = int(round(seg["tl_start"] * 1000))
                            pchain = [
                                f"atrim=start={seg['start']:.4f}:end={seg['end']:.4f}",
                                "asetpts=PTS-STARTPTS",
                            ]
                            if seg_dur > 0.02:
                                pchain.append("afade=t=in:st=0:d=0.006")
                                pchain.append(f"afade=t=out:st={max(0.0, seg_dur - 0.006):.4f}:d=0.006")
                            if abs(seg["vol"] - 1.0) > 0.01:
                                pchain.append(f"volume={seg['vol']:.3f}")
                            if tl_ms > 0:
                                pchain.append(f"adelay={tl_ms}:all=1")
                            plbl = f"{out_label}_p{k}"
                            filter_parts_loc.append(f"[{split_labels[k]}]{','.join(pchain)}[{plbl}]")
                            part_out_labels.append(f"[{plbl}]")

                        post_chain = _build_audio_fx_filters(main_fx, duration_sec, include_volume=True)
                        for ds, de in duck_intervals:
                            post_chain.append(f"volume=enable='between(t,{ds:.3f},{de:.3f})':volume={duck_lvl:.3f}")
                        post_chain.append(
                            f"aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                            f"atrim=duration={duration_sec:.3f},asetpts=PTS-STARTPTS"
                        )
                        filter_parts_loc.append(
                            f"{''.join(part_out_labels)}amix=inputs={len(part_out_labels)}:duration=longest:"
                            f"dropout_transition=0:normalize=0,{','.join(post_chain)}[{out_label}]"
                        )
                        audio_labels_loc.append(f"[{out_label}]")
                else:
                    chain = [f"atrim=duration={duration_sec:.3f}", "asetpts=PTS-STARTPTS"]
                    cut_cnt = 0
                    for seg in parsed_segs:
                        if seg["end"] <= seg["start"] + 0.005:
                            continue
                        if seg["is_cut"] or seg["is_deleted"] or seg["vol"] <= 0.001:
                            chain.append(f"volume=enable='between(t,{seg['start']:.4f},{seg['end']:.4f})':volume=0")
                            cut_cnt += 1
                        elif abs(seg["vol"] - 1.0) > 0.01:
                            chain.append(f"volume=enable='between(t,{seg['start']:.4f},{seg['end']:.4f})':volume={seg['vol']:.3f}")
                    if cut_cnt > 0:
                        print(f"  ✂️ Applying Audio Studio Muted Cuts: {cut_cnt} muted section(s)")
                    chain.extend(_build_audio_fx_filters(main_fx, duration_sec, include_volume=True))
                    for ds, de in duck_intervals:
                        chain.append(f"volume=enable='between(t,{ds:.3f},{de:.3f})':volume={duck_lvl:.3f}")
                    chain.append("aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo")
                    filter_parts_loc.append(f"[{audio_in_idx}:a]{','.join(chain)}[{out_label}]")
                    audio_labels_loc.append(f"[{out_label}]")

            # --------------------------------------------------------------
            # 1. Build Full-Duration Base Video Stream -> [vbase]
            #    Uses exact Mobile-Parity Non-Overlapping Segment Schedule (`concat`, ZERO
            #    1080p CPU `overlay` pixel blending!) + Tesla T4 Hardware NVDEC!
            # --------------------------------------------------------------
            cur_v_loc = ""
            grade_filters_loc = _build_color_grade_filters(color_grade)

            if not skip_video_base:
                # Helper to resolve normalized (tl_start, tl_end, trim_s, trim_e, spd, loop) for clips & BG segments
                parsed_clips = []
                for idx_c, clip in enumerate(valid_tl_clips):
                    p = asset_paths[str(clip["assetKey"])]
                    trim_s = max(0.0, _seconds_from_spec(clip, "trimStartUs", "trimStartMs", "trimStartSeconds", 0.0))
                    trim_e = _seconds_from_spec(clip, "trimEndUs", "trimEndMs", "trimEndSeconds", 0.0)
                    tl_start_s = max(0.0, _seconds_from_spec(clip, "timelineStartUs", "timelineStartMs", "timelineStartSeconds", 0.0))
                    spd = _clamp(float(clip.get("speed") or 1.0), 0.25, 4.0)
                    loop_c = bool(clip.get("loop", False))
                    if trim_e <= trim_s + 0.05:
                        probed_c = _probe_duration(p, ffprobe_bin)
                        trim_e = max(trim_s + 0.2, probed_c if probed_c > trim_s + 0.2 else trim_s + 5.0)
                    clip_dur = max(0.1, (trim_e - trim_s) / spd)
                    tl_end_s = min(duration_sec, tl_start_s + clip_dur)
                    if tl_start_s < duration_sec - 0.035 and tl_end_s > tl_start_s + 0.035:
                        parsed_clips.append({
                            "idx": idx_c, "spec": clip, "path": p,
                            "tl_start": tl_start_s, "tl_end": tl_end_s,
                            "trim_s": trim_s, "trim_e": trim_e,
                            "spd": spd, "loop": loop_c, "full_dur": tl_end_s - tl_start_s,
                        })

                parsed_bgs = []
                is_single_bg = len(valid_bg_segs) == 1
                for idx_s, seg in enumerate(valid_bg_segs):
                    p = asset_paths[str(seg["assetKey"])]
                    trim_s = max(0.0, _seconds_from_spec(seg, "trimStartUs", "trimStartMs", "trimStartSeconds", 0.0))
                    trim_e = _seconds_from_spec(seg, "trimEndUs", "trimEndMs", "trimEndSeconds", 0.0)
                    tl_start_s = max(0.0, _seconds_from_spec(seg, "timelineStartUs", "timelineStartMs", "timelineStartSeconds", 0.0))
                    spd = _clamp(float(seg.get("speed") or 1.0), 0.25, 4.0)
                    loop_v = bool(seg.get("loop") if seg.get("loop") is not None else seg.get("loopVideo", True))
                    if trim_e <= trim_s + 0.05:
                        probed_b = _probe_duration(p, ffprobe_bin)
                        trim_e = max(trim_s + 0.2, probed_b if probed_b > trim_s + 0.2 else trim_s + 5.0)
                    seg_dur = duration_sec if (is_single_bg and loop_v) else max(0.1, (trim_e - trim_s) / spd)
                    tl_end_s = duration_sec if (is_single_bg and loop_v) else min(duration_sec, tl_start_s + seg_dur)
                    if tl_start_s < duration_sec - 0.035 and tl_end_s > tl_start_s + 0.035:
                        parsed_bgs.append({
                            "idx": idx_s, "spec": seg, "path": p,
                            "tl_start": tl_start_s, "tl_end": tl_end_s,
                            "trim_s": trim_s, "trim_e": trim_e,
                            "spd": spd, "loop": loop_v, "full_dur": tl_end_s - tl_start_s,
                        })

                # Pre-bake static fallback canvas (gradient or baked slideshow photos) only if needed
                grad_png_cache: List[str] = []
                baked_photo_cache: List[str] = []

                def _get_grad_png() -> str:
                    if not grad_png_cache:
                        gp = os.path.join(work_dir, "gradient_bg.png")
                        _create_gradient_image(width, height, manifest.get("gradientColors") or [], dim_opacity, gp)
                        grad_png_cache.append(gp)
                    return grad_png_cache[0]

                def _get_baked_photos() -> List[str]:
                    if not baked_photo_cache and image_paths:
                        for idx_i, ip in enumerate(image_paths):
                            bp = os.path.join(work_dir, f"bg_baked_{idx_i}.png")
                            try:
                                _bake_static_bg_photo(ip, width, height, dim_opacity, bp)
                                baked_photo_cache.append(bp)
                            except Exception:
                                baked_photo_cache.append(ip)
                    return baked_photo_cache

                def _emit_video_segment(
                    seg_idx: int,
                    seg_start: float,
                    seg_end: float,
                    src_entry: Dict[str, Any],
                    is_bg_seg: bool,
                ) -> str:
                    spec = src_entry["spec"]
                    p = src_entry["path"]
                    spd = src_entry["spd"]
                    loop_flag = src_entry["loop"]
                    trim_s = src_entry["trim_s"]
                    trim_e = src_entry["trim_e"]
                    seg_dur = max(0.05, seg_end - seg_start)
                    rel_offset = max(0.0, seg_start - src_entry["tl_start"])
                    src_span = max(0.1, trim_e - trim_s)

                    use_path = p
                    eff_seek = trim_s + rel_offset * spd
                    if loop_flag:
                        use_path, pretrimmed = _prepare_trimmed_loop_source(
                            p, trim_s, trim_e, work_dir,
                            f"{'bg' if is_bg_seg else 'cl'}_{src_entry['idx']}",
                            ffmpeg_bin, ffprobe_bin, nvdec_ok,
                        )
                        eff_seek = ((rel_offset * spd) % src_span) if pretrimmed else (trim_s + ((rel_offset * spd) % src_span))

                    dec_hw = _nvdec_input_args(use_path, ffprobe_bin, eff_nvdec)
                    in_args_s: List[str] = ["-thread_queue_size", "64", *dec_hw]
                    if loop_flag:
                        in_args_s.extend(["-stream_loop", "-1"])
                    if eff_seek > 0.01:
                        in_args_s.extend(["-ss", f"{eff_seek:.3f}"])
                    if not loop_flag:
                        in_args_s.extend(["-t", f"{seg_dur * spd + 0.25:.3f}"])
                    in_args_s.extend(["-i", use_path])
                    ii = add_in(in_args_s)

                    c_fit = str(spec.get("fitMode") or "") or ("cover" if is_bg_seg else fit_mode)
                    c_dim = float(spec.get("dimOpacity") if spec.get("dimOpacity") is not None else dim_opacity) if is_bg_seg else 0.0
                    v_chain = _build_video_transform_filters(
                        width=width,
                        height=height,
                        fit_mode=c_fit,
                        crop_l=float(spec.get("cropLeft") or 0.0),
                        crop_t=float(spec.get("cropTop") or 0.0),
                        crop_r=float(spec.get("cropRight") if spec.get("cropRight") is not None else 1.0),
                        crop_b=float(spec.get("cropBottom") if spec.get("cropBottom") is not None else 1.0),
                        rotation_deg=float(spec.get("rotationDeg") if spec.get("rotationDeg") is not None else (spec.get("rotationDegrees") or 0.0)),
                        flip_h=bool(spec.get("flipH") if spec.get("flipH") is not None else spec.get("flipHorizontal", False)),
                        flip_v=bool(spec.get("flipV") if spec.get("flipV") is not None else spec.get("flipVertical", False)),
                        speed=spd,
                        dim_opacity=0.0 if skip_video_dim else c_dim,
                        target_fps=fps,
                    )
                    c_grade = _build_color_grade_filters(spec.get("colorGrade") or {})
                    if c_grade:
                        v_chain.extend(c_grade)
                    c_op = _clamp(float(spec.get("opacity") if spec.get("opacity") is not None else 1.0), 0.05, 1.0)
                    if c_op < 0.995:
                        v_chain.append(f"lutrgb=r='val*{c_op:.3f}':g='val*{c_op:.3f}':b='val*{c_op:.3f}'")
                    v_chain.append(f"tpad=stop_mode=clone:stop_duration={seg_dur:.3f}")
                    v_chain.append(f"trim=duration={seg_dur:.3f},setpts=PTS-STARTPTS")
                    vf_in_s = _seconds_from_spec(spec, "videoFadeInUs", "videoFadeInMs", "videoFadeInSeconds", 0.0)
                    vf_out_s = _seconds_from_spec(spec, "videoFadeOutUs", "videoFadeOutMs", "videoFadeOutSeconds", 0.0)
                    if vf_in_s > 0.02 and rel_offset < vf_in_s:
                        rem_in = max(0.05, vf_in_s - rel_offset)
                        v_chain.append(f"fade=t=in:st=0:d={min(seg_dur, rem_in):.3f}")
                    if vf_out_s > 0.02 and abs(seg_end - src_entry["tl_end"]) < 0.05 and seg_dur > 0.05:
                        d_out = min(seg_dur, vf_out_s)
                        v_chain.append(f"fade=t=out:st={max(0.0, seg_dur - d_out):.3f}:d={d_out:.3f}")
                    v_chain.append("format=yuv420p")
                    lbl = f"segv{seg_idx}"
                    filter_parts_loc.append(f"[{ii}:v]{','.join(v_chain)}[{lbl}]")
                    return lbl

                def _emit_canvas_segment(seg_idx: int, seg_start: float, seg_end: float) -> str:
                    seg_dur = max(0.05, seg_end - seg_start)
                    if video_path and os.path.exists(video_path) and mode in ("video", "audio_video_bg"):
                        loop_bg = mode == "audio_video_bg"
                        dec_hw = _nvdec_input_args(video_path, ffprobe_bin, eff_nvdec)
                        in_args_c = ["-thread_queue_size", "64", *dec_hw]
                        if loop_bg:
                            in_args_c.extend(["-stream_loop", "-1"])
                        elif seg_start > 0.01:
                            in_args_c.extend(["-ss", f"{seg_start:.3f}"])
                        if not loop_bg:
                            in_args_c.extend(["-t", f"{seg_dur + 0.25:.3f}"])
                        in_args_c.extend(["-i", video_path])
                        ii = add_in(in_args_c)
                        v_chain = _build_video_transform_filters(
                            width=width,
                            height=height,
                            fit_mode=fit_mode,
                            dim_opacity=0.0 if skip_video_dim else (dim_opacity if loop_bg else 0.0),
                            target_fps=fps,
                        )
                        v_chain.append(f"tpad=stop_mode=clone:stop_duration={seg_dur:.3f}")
                        v_chain.append(f"trim=duration={seg_dur:.3f},setpts=PTS-STARTPTS,format=yuv420p")
                        lbl = f"segv{seg_idx}"
                        filter_parts_loc.append(f"[{ii}:v]{','.join(v_chain)}[{lbl}]")
                        return lbl
                    elif image_paths and not render_bg_in_overlay:
                        photos = _get_baked_photos()
                        per_img = duration_sec / max(1, len(photos))
                        mid_t = (seg_start + seg_end) * 0.5
                        p_idx = min(len(photos) - 1, max(0, int(mid_t / max(0.1, per_img))))
                        ii = add_in(["-loop", "1", "-framerate", str(fps), "-t", f"{seg_dur:.3f}", "-i", photos[p_idx]])
                        lbl = f"segv{seg_idx}"
                        filter_parts_loc.append(f"[{ii}:v]setsar=1,trim=duration={seg_dur:.3f},setpts=PTS-STARTPTS,format=yuv420p[{lbl}]")
                        return lbl
                    else:
                        gp = _get_grad_png()
                        ii = add_in(["-loop", "1", "-framerate", str(fps), "-t", f"{seg_dur:.3f}", "-i", gp])
                        lbl = f"segv{seg_idx}"
                        filter_parts_loc.append(f"[{ii}:v]setsar=1,trim=duration={seg_dur:.3f},setpts=PTS-STARTPTS,format=yuv420p[{lbl}]")
                        return lbl

                # Build exact non-overlapping Mobile-Parity segment schedule across [0 .. duration_sec]!
                cut_pts = {0.0, duration_sec}
                for c in parsed_clips:
                    cut_pts.add(round(c["tl_start"], 3))
                    cut_pts.add(round(c["tl_end"], 3))
                for b in parsed_bgs:
                    cut_pts.add(round(b["tl_start"], 3))
                    cut_pts.add(round(b["tl_end"], 3))
                if (not parsed_bgs) and image_paths and len(image_paths) > 1 and not render_bg_in_overlay:
                    per_img = duration_sec / float(len(image_paths))
                    for k_i in range(1, len(image_paths)):
                        cut_pts.add(round(k_i * per_img, 3))
                cuts = sorted(pt for pt in cut_pts if 0.0 <= pt <= duration_sec)

                sched_labels: List[str] = []
                seg_counter = 0
                for ci in range(len(cuts) - 1):
                    s0, s1 = cuts[ci], cuts[ci + 1]
                    if s1 - s0 < 0.035:
                        continue
                    mid = (s0 + s1) * 0.5
                    win_clip = None
                    for c in reversed(parsed_clips):
                        if c["tl_start"] - 0.002 <= mid < c["tl_end"] + 0.002:
                            win_clip = c
                            break
                    if win_clip is not None:
                        lbl = _emit_video_segment(seg_counter, s0, s1, win_clip, is_bg_seg=False)
                    else:
                        win_bg = None
                        for b in reversed(parsed_bgs):
                            if b["tl_start"] - 0.002 <= mid < b["tl_end"] + 0.002:
                                win_bg = b
                                break
                        if win_bg is not None:
                            lbl = _emit_video_segment(seg_counter, s0, s1, win_bg, is_bg_seg=True)
                        else:
                            lbl = _emit_canvas_segment(seg_counter, s0, s1)
                    sched_labels.append(f"[{lbl}]")
                    seg_counter += 1

                if not sched_labels:
                    lbl = _emit_canvas_segment(0, 0.0, duration_sec)
                    sched_labels.append(f"[{lbl}]")

                if len(sched_labels) == 1:
                    filter_parts_loc.append(
                        f"{sched_labels[0]}tpad=stop_mode=clone:stop_duration={duration_sec:.3f},"
                        f"trim=duration={duration_sec:.3f},setpts=PTS-STARTPTS[vbase]"
                    )
                else:
                    filter_parts_loc.append(
                        f"{''.join(sched_labels)}concat=n={len(sched_labels)}:v=1:a=0,"
                        f"tpad=stop_mode=clone:stop_duration={duration_sec:.3f},"
                        f"trim=duration={duration_sec:.3f},setpts=PTS-STARTPTS[vbase]"
                    )

                # Attach audio streams cleanly for base video, BG segments, and Timeline Clips!
                if not skip_audio:
                    if video_path and os.path.exists(video_path) and mode == "video" and (not audio_path) and _has_audio_stream(video_path, ffprobe_bin):
                        ii_a = add_in(["-thread_queue_size", "64", "-i", video_path])
                        _append_primary_audio_stream(ii_a, "amain")
                    for b in parsed_bgs:
                        seg = b["spec"]
                        p = b["path"]
                        vol = float(seg.get("volume") if seg.get("volume") is not None else 0.0)
                        muted = bool(seg.get("muteAudio") if seg.get("muteAudio") is not None else seg.get("isMuted", vol <= 0.001))
                        if muted or vol <= 0.01 or not _has_audio_stream(p, ffprobe_bin):
                            continue
                        use_p = p
                        if b["loop"]:
                            use_p, _ = _prepare_trimmed_loop_source(p, b["trim_s"], b["trim_e"], work_dir, f"bg_{b['idx']}", ffmpeg_bin, ffprobe_bin, nvdec_ok)
                        in_a = ["-thread_queue_size", "64"] + (["-stream_loop", "-1"] if b["loop"] else [])
                        if not b["loop"] and b["trim_s"] > 0.01:
                            in_a.extend(["-ss", f"{b['trim_s']:.3f}"])
                        if not b["loop"]:
                            in_a.extend(["-t", f"{b['full_dur'] * b['spd'] + 0.2:.3f}"])
                        in_a.extend(["-i", use_p])
                        ii_a = add_in(in_a)
                        a_chain = [
                            f"atrim=duration={b['full_dur'] * b['spd']:.3f}",
                            "asetpts=PTS-STARTPTS",
                            _atempo_chain(b["spd"]),
                            f"volume={vol:.3f}",
                        ]
                        fi_s = _seconds_from_spec(seg, "fadeInUs", "fadeInMs", "fadeInSeconds", 0.0)
                        fo_s = _seconds_from_spec(seg, "fadeOutUs", "fadeOutMs", "fadeOutSeconds", 0.0)
                        if fi_s > 0.05:
                            a_chain.append(f"afade=t=in:st=0:d={fi_s:.2f}")
                        if fo_s > 0.05 and b["full_dur"] > fo_s:
                            a_chain.append(f"afade=t=out:st={max(0.0, b['full_dur'] - fo_s):.2f}:d={fo_s:.2f}")
                        a_chain.append("aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo")
                        tl_ms = int(round(b["tl_start"] * 1000))
                        if tl_ms > 0:
                            a_chain.append(f"adelay={tl_ms}:all=1")
                        a_lbl = f"bga{b['idx']}"
                        filter_parts_loc.append(f"[{ii_a}:a]{','.join(a_chain)}[{a_lbl}]")
                        audio_labels_loc.append(f"[{a_lbl}]")
                    for c in parsed_clips:
                        clip = c["spec"]
                        p = c["path"]
                        vol = float(clip.get("volume") if clip.get("volume") is not None else 1.0)
                        muted = bool(clip.get("muteAudio") if clip.get("muteAudio") is not None else clip.get("isMuted", False))
                        if muted or vol <= 0.01 or not _has_audio_stream(p, ffprobe_bin):
                            continue
                        use_p = p
                        if c["loop"]:
                            use_p, _ = _prepare_trimmed_loop_source(p, c["trim_s"], c["trim_e"], work_dir, f"cl_{c['idx']}", ffmpeg_bin, ffprobe_bin, nvdec_ok)
                        in_a = ["-thread_queue_size", "64"] + (["-stream_loop", "-1"] if c["loop"] else [])
                        if not c["loop"] and c["trim_s"] > 0.01:
                            in_a.extend(["-ss", f"{c['trim_s']:.3f}"])
                        if not c["loop"]:
                            in_a.extend(["-t", f"{c['full_dur'] * c['spd'] + 0.2:.3f}"])
                        in_a.extend(["-i", use_p])
                        ii_a = add_in(in_a)
                        a_chain = [
                            f"atrim=duration={c['full_dur'] * c['spd']:.3f}",
                            "asetpts=PTS-STARTPTS",
                            _atempo_chain(c["spd"]),
                            f"volume={vol:.3f}",
                        ]
                        fi_s = _seconds_from_spec(clip, "fadeInUs", "fadeInMs", "fadeInSeconds", 0.0)
                        fo_s = _seconds_from_spec(clip, "fadeOutUs", "fadeOutMs", "fadeOutSeconds", 0.0)
                        if fi_s > 0.05:
                            a_chain.append(f"afade=t=in:st=0:d={fi_s:.2f}")
                        if fo_s > 0.05 and c["full_dur"] > fo_s:
                            a_chain.append(f"afade=t=out:st={max(0.0, c['full_dur'] - fo_s):.2f}:d={fo_s:.2f}")
                        a_chain.append("aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo")
                        tl_ms = int(round(c["tl_start"] * 1000))
                        if tl_ms > 0:
                            a_chain.append(f"adelay={tl_ms}:all=1")
                        a_lbl = f"tla{c['idx']}"
                        filter_parts_loc.append(f"[{ii_a}:a]{','.join(a_chain)}[{a_lbl}]")
                        audio_labels_loc.append(f"[{a_lbl}]")

                # ----------------------------------------------------------
                # 2. Apply Color Grade to [vbase] -> [vcur]
                # ----------------------------------------------------------
                cur_v_loc = "vbase"
                if grade_filters_loc and (not render_bg_in_overlay) and (not skip_color_grade):
                    filter_parts_loc.append(f"[{cur_v_loc}]{','.join(grade_filters_loc)}[vgraded]")
                    cur_v_loc = "vgraded"

                # ----------------------------------------------------------
                # 3. Composite Multi-Video PIP Overlays
                #    When `skip_pip_video=True` (Flutter GPU Skia renders PIPs with 100% mobile
                #    parity!), ONLY attach PIP audio tracks here — ZERO CPU PIP video overhead!
                # ----------------------------------------------------------
                for idx_p, pip in enumerate(pip_items):
                    p = asset_paths[str(pip["assetKey"])]
                    trim_s = max(0.0, _seconds_from_spec(pip, "trimStartUs", "trimStartMs", "trimStartSeconds", 0.0))
                    trim_e = _seconds_from_spec(pip, "trimEndUs", "trimEndMs", "trimEndSeconds", 0.0)
                    spd = _clamp(float(pip.get("speed") or 1.0), 0.25, 4.0)
                    loop_p = bool(pip.get("isLooping") if pip.get("isLooping") is not None else pip.get("loopVideo", True))
                    start_s = 0.0 if bool(pip.get("isVisibleAlways", True)) else max(0.0, float(pip.get("startSeconds") or 0.0))
                    if start_s >= duration_sec - 0.05:
                        continue
                    end_s = duration_sec if bool(pip.get("isVisibleAlways", True)) else min(duration_sec, max(start_s + 0.1, float(pip.get("endSeconds") or duration_sec)))
                    pip_span = max(0.1, end_s - start_s)

                    vol = float(pip.get("volume") if pip.get("volume") is not None else 0.0)
                    muted = bool(pip.get("isMuted", vol <= 0.001))
                    need_pip_audio = (not skip_audio) and (not muted) and vol > 0.01 and _has_audio_stream(p, ffprobe_bin)

                    if skip_pip_video:
                        if need_pip_audio:
                            use_p = p
                            if loop_p:
                                use_p, _ = _prepare_trimmed_loop_source(p, trim_s, trim_e, work_dir, f"pip_{idx_p}", ffmpeg_bin, ffprobe_bin, nvdec_ok)
                            in_a = ["-thread_queue_size", "64"] + (["-stream_loop", "-1"] if loop_p else [])
                            if not loop_p and trim_s > 0.01:
                                in_a.extend(["-ss", f"{trim_s:.3f}"])
                            if not loop_p and trim_e > trim_s:
                                in_a.extend(["-t", f"{(trim_e - trim_s) + 0.15:.3f}"])
                            in_a.extend(["-i", use_p])
                            ii_pa = add_in(in_a)
                            delay_ms = max(0, int(round(start_s * 1000)))
                            a_chain = [
                                f"atrim=duration={pip_span * spd:.3f}",
                                "asetpts=PTS-STARTPTS",
                                _atempo_chain(spd),
                                f"volume={vol:.3f}",
                            ]
                            p_af_in = _clamp(float(pip.get("audioFadeInSeconds") or 0.0), 0.0, 5.0)
                            p_af_out = _clamp(float(pip.get("audioFadeOutSeconds") or 0.0), 0.0, 5.0)
                            if p_af_in > 0.05:
                                a_chain.append(f"afade=t=in:st=0:d={p_af_in:.2f}")
                            if p_af_out > 0.05 and pip_span > p_af_out:
                                a_chain.append(f"afade=t=out:st={max(0.0, pip_span - p_af_out):.2f}:d={p_af_out:.2f}")
                            a_chain.append("aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo")
                            if delay_ms > 0:
                                a_chain.append(f"adelay={delay_ms}:all=1")
                            albl = f"pipa{idx_p}"
                            filter_parts_loc.append(f"[{ii_pa}:a]{','.join(a_chain)}[{albl}]")
                            audio_labels_loc.append(f"[{albl}]")
                        continue

                    dec_hw = _nvdec_input_args(p, ffprobe_bin, eff_nvdec)
                    in_args = ["-thread_queue_size", "64", *dec_hw]
                    if loop_p:
                        in_args.extend(["-stream_loop", "-1"])
                    if trim_s > 0.01:
                        in_args.extend(["-ss", f"{trim_s:.3f}"])
                    if trim_e > trim_s and not loop_p:
                        in_args.extend(["-t", f"{(trim_e - trim_s) + 0.15:.3f}"])
                    in_args.extend(["-i", p])
                    ii = add_in(in_args)

                    scale_frac = _clamp(float(pip.get("scale") if pip.get("scale") is not None else (pip.get("widthFactor") or 0.35)), 0.04, 3.0)
                    pip_w = max(24, int(round(scale_frac * width / 2.0)) * 2)
                    ck_on = bool(pip.get("chromaKeyEnabled", False))
                    op = _clamp(float(pip.get("opacity") if pip.get("opacity") is not None else 1.0), 0.0, 1.0)
                    rot_deg = float(pip.get("rotationDeg") if pip.get("rotationDeg") is not None else (pip.get("rotation") or 0.0))
                    needs_alpha = ck_on or op < 0.99 or abs(rot_deg) > 0.1

                    p_filters: List[str] = []
                    if abs(spd - 1.0) > 0.01:
                        p_filters.append(f"setpts=PTS/{spd:.5f}")
                    p_filters.append(f"fps={fps}")
                    p_filters.append(f"trim=duration={pip_span:.3f},setpts=PTS-STARTPTS")

                    cl = _clamp(float(pip.get("cropLeft") or 0.0), 0.0, 0.95)
                    ct = _clamp(float(pip.get("cropTop") or 0.0), 0.0, 0.95)
                    cr = _clamp(float(pip.get("cropRight") if pip.get("cropRight") is not None else 1.0), cl + 0.05, 1.0)
                    cb = _clamp(float(pip.get("cropBottom") if pip.get("cropBottom") is not None else 1.0), ct + 0.05, 1.0)
                    if cl > 0.002 or ct > 0.002 or cr < 0.998 or cb < 0.998:
                        p_filters.append(f"crop=iw*{cr - cl:.5f}:ih*{cb - ct:.5f}:iw*{cl:.5f}:ih*{ct:.5f}")
                    if bool(pip.get("flipHorizontal", False)):
                        p_filters.append("hflip")
                    if bool(pip.get("flipVertical", False)):
                        p_filters.append("vflip")
                    p_filters.append(f"scale={pip_w}:-2:flags=bilinear")
                    pip_grade = _build_color_grade_filters(pip.get("colorGrade") or {})
                    if pip_grade:
                        p_filters.extend(pip_grade)

                    if needs_alpha:
                        p_filters.append("format=rgba")
                        if ck_on:
                            ck_col = _rgb_hex(_argb_to_rgba(pip.get("chromaKeyColorArgb") if pip.get("chromaKeyColorArgb") is not None else pip.get("chromaKeyColor"), (0, 208, 64, 255)))
                            ck_tol = _clamp(float(pip.get("chromaKeyIntensity") if pip.get("chromaKeyIntensity") is not None else (pip.get("chromaKeyTolerance") or 0.35)), 0.05, 0.75)
                            p_filters.append(f"colorkey={ck_col}:{ck_tol:.3f}:0.08")
                        if op < 0.99:
                            p_filters.append(f"colorchannelmixer=aa={op:.3f}")
                        if abs(rot_deg) > 0.1:
                            rad = math.radians(rot_deg)
                            p_filters.append(f"rotate={rad:.5f}:c=none:ow=rotw({rad:.5f}):oh=roth({rad:.5f})")
                    else:
                        p_filters.append("format=yuv420p")

                    if start_s > 0.005:
                        p_filters.append(f"setpts=PTS+{start_s:.3f}/TB")
                    plbl = f"pipv{idx_p}"
                    filter_parts_loc.append(f"[{ii}:v]{','.join(p_filters)}[{plbl}]")

                    nx = float(pip.get("x") if pip.get("x") is not None else 0.5)
                    ny = float(pip.get("y") if pip.get("y") is not None else 0.5)
                    next_v = f"vpip{idx_p}"
                    filter_parts_loc.append(
                        f"[{cur_v_loc}][{plbl}]overlay=x={nx:.5f}*W-w/2:y={ny:.5f}*H-h/2"
                        f":enable='between(t,{start_s:.3f},{end_s:.3f})'"
                        f":shortest=0:eof_action=pass:format=yuv420:eval=init[{next_v}]"
                    )
                    cur_v_loc = next_v

                    if need_pip_audio:
                        delay_ms = max(0, int(round(start_s * 1000)))
                        a_chain = [
                            f"atrim=duration={pip_span * spd:.3f}",
                            "asetpts=PTS-STARTPTS",
                            _atempo_chain(spd),
                            f"volume={vol:.3f}",
                        ]
                        p_af_in = _clamp(float(pip.get("audioFadeInSeconds") or 0.0), 0.0, 5.0)
                        p_af_out = _clamp(float(pip.get("audioFadeOutSeconds") or 0.0), 0.0, 5.0)
                        if p_af_in > 0.05:
                            a_chain.append(f"afade=t=in:st=0:d={p_af_in:.2f}")
                        if p_af_out > 0.05 and pip_span > p_af_out:
                            a_chain.append(f"afade=t=out:st={max(0.0, pip_span - p_af_out):.2f}:d={p_af_out:.2f}")
                        a_chain.append("aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo")
                        if delay_ms > 0:
                            a_chain.append(f"adelay={delay_ms}:all=1")
                        albl = f"pipa{idx_p}"
                        filter_parts_loc.append(f"[{ii}:a]{','.join(a_chain)}[{albl}]")
                        audio_labels_loc.append(f"[{albl}]")

            # When base video decoding runs in a separate GPU-shader stage (`skip_video_base=True`
            # with `include_video_audio_tracks=True`), still attach audio streams from video/PIP sources!
            if skip_video_base and include_video_audio_tracks and (not skip_audio):
                if valid_bg_segs:
                    for idx_s, seg in enumerate(valid_bg_segs):
                        p = asset_paths[str(seg["assetKey"])]
                        vol = float(seg.get("volume") if seg.get("volume") is not None else 0.0)
                        muted = bool(seg.get("muteAudio") if seg.get("muteAudio") is not None else seg.get("isMuted", vol <= 0.001))
                        if muted or vol <= 0.01 or not _has_audio_stream(p, ffprobe_bin):
                            continue
                        trim_s = max(0.0, _seconds_from_spec(seg, "trimStartUs", "trimStartMs", "trimStartSeconds", 0.0))
                        trim_e = _seconds_from_spec(seg, "trimEndUs", "trimEndMs", "trimEndSeconds", 0.0)
                        tl_start_s = max(0.0, _seconds_from_spec(seg, "timelineStartUs", "timelineStartMs", "timelineStartSeconds", 0.0))
                        spd = _clamp(float(seg.get("speed") or 1.0), 0.25, 4.0)
                        loop_v = bool(seg.get("loop") if seg.get("loop") is not None else seg.get("loopVideo", True))
                        seg_dur = max(0.2, (trim_e - trim_s) / spd) if trim_e > trim_s else duration_sec / max(1, len(valid_bg_segs))
                        if len(valid_bg_segs) == 1 and loop_v:
                            seg_dur = duration_sec
                        use_p = p
                        if loop_v:
                            use_p, _ = _prepare_trimmed_loop_source(p, trim_s, trim_e, work_dir, f"bg_{idx_s}", ffmpeg_bin, ffprobe_bin, nvdec_ok)
                        in_args = ["-thread_queue_size", "64"] + (["-stream_loop", "-1"] if loop_v else [])
                        if not loop_v and trim_s > 0.01:
                            in_args.extend(["-ss", f"{trim_s:.3f}"])
                        if not loop_v and trim_e > trim_s:
                            in_args.extend(["-t", f"{trim_e - trim_s + 0.15:.3f}"])
                        in_args.extend(["-i", use_p])
                        ii = add_in(in_args)
                        tl_start_ms = int(round(tl_start_s * 1000))
                        a_chain = [f"atrim=duration={seg_dur * spd:.3f}", "asetpts=PTS-STARTPTS", _atempo_chain(spd), f"volume={vol:.3f}"]
                        fi_s = _seconds_from_spec(seg, "fadeInUs", "fadeInMs", "fadeInSeconds", 0.0)
                        fo_s = _seconds_from_spec(seg, "fadeOutUs", "fadeOutMs", "fadeOutSeconds", 0.0)
                        if fi_s > 0.05:
                            a_chain.append(f"afade=t=in:st=0:d={fi_s:.2f}")
                        if fo_s > 0.05 and seg_dur > fo_s:
                            a_chain.append(f"afade=t=out:st={max(0.0, seg_dur - fo_s):.2f}:d={fo_s:.2f}")
                        a_chain.append("aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo")
                        if tl_start_ms > 0:
                            a_chain.append(f"adelay={tl_start_ms}:all=1")
                        a_lbl = f"bga{idx_s}"
                        filter_parts_loc.append(f"[{ii}:a]{','.join(a_chain)}[{a_lbl}]")
                        audio_labels_loc.append(f"[{a_lbl}]")
                if video_path and os.path.exists(video_path) and mode == "video" and (not audio_path) and _has_audio_stream(video_path, ffprobe_bin):
                    ii = add_in(["-thread_queue_size", "64", "-i", video_path])
                    _append_primary_audio_stream(ii, "amain")
                for idx_c, clip in enumerate(valid_tl_clips):
                    p = asset_paths[str(clip["assetKey"])]
                    vol = float(clip.get("volume") if clip.get("volume") is not None else 1.0)
                    muted = bool(clip.get("muteAudio") if clip.get("muteAudio") is not None else clip.get("isMuted", False))
                    if muted or vol <= 0.01 or not _has_audio_stream(p, ffprobe_bin):
                        continue
                    trim_s = max(0.0, _seconds_from_spec(clip, "trimStartUs", "trimStartMs", "trimStartSeconds", 0.0))
                    trim_e = _seconds_from_spec(clip, "trimEndUs", "trimEndMs", "trimEndSeconds", 0.0)
                    tl_start_s = max(0.0, _seconds_from_spec(clip, "timelineStartUs", "timelineStartMs", "timelineStartSeconds", 0.0))
                    if tl_start_s >= duration_sec - 0.05:
                        continue
                    spd = _clamp(float(clip.get("speed") or 1.0), 0.25, 4.0)
                    loop_c = bool(clip.get("loop", False))
                    if trim_e <= trim_s + 0.05:
                        probed_c = _probe_duration(p, ffprobe_bin)
                        trim_e = max(trim_s + 0.2, probed_c if probed_c > trim_s + 0.2 else trim_s + 5.0)
                    clip_dur = min(duration_sec - tl_start_s, max(0.1, (trim_e - trim_s) / spd))
                    use_p = p
                    if loop_c:
                        use_p, _ = _prepare_trimmed_loop_source(p, trim_s, trim_e, work_dir, f"cl_{idx_c}", ffmpeg_bin, ffprobe_bin, nvdec_ok)
                    in_args = ["-thread_queue_size", "64"] + (["-stream_loop", "-1"] if loop_c else [])
                    if not loop_c and trim_s > 0.01:
                        in_args.extend(["-ss", f"{trim_s:.3f}"])
                    if not loop_c and trim_e > trim_s:
                        in_args.extend(["-t", f"{(trim_e - trim_s) + 0.15:.3f}"])
                    in_args.extend(["-i", use_p])
                    ii = add_in(in_args)
                    tl_start_ms = int(round(tl_start_s * 1000))
                    a_chain = [f"atrim=duration={clip_dur * spd:.3f}", "asetpts=PTS-STARTPTS", _atempo_chain(spd), f"volume={vol:.3f}"]
                    af_in_s = _seconds_from_spec(clip, "fadeInUs", "fadeInMs", "fadeInSeconds", 0.0)
                    af_out_s = _seconds_from_spec(clip, "fadeOutUs", "fadeOutMs", "fadeOutSeconds", 0.0)
                    if af_in_s > 0.05:
                        a_chain.append(f"afade=t=in:st=0:d={af_in_s:.2f}")
                    if af_out_s > 0.05 and clip_dur > af_out_s:
                        a_chain.append(f"afade=t=out:st={max(0.0, clip_dur - af_out_s):.2f}:d={af_out_s:.2f}")
                    a_chain.append("aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo")
                    if tl_start_ms > 0:
                        a_chain.append(f"adelay={tl_start_ms}:all=1")
                    a_lbl = f"tla{idx_c}"
                    filter_parts_loc.append(f"[{ii}:a]{','.join(a_chain)}[{a_lbl}]")
                    audio_labels_loc.append(f"[{a_lbl}]")

                for idx_p, pip in enumerate(pip_items):
                    p = asset_paths[str(pip["assetKey"])]
                    vol = float(pip.get("volume") if pip.get("volume") is not None else 0.0)
                    muted = bool(pip.get("isMuted", vol <= 0.001))
                    if muted or vol <= 0.01 or not _has_audio_stream(p, ffprobe_bin):
                        continue
                    trim_s = max(0.0, _seconds_from_spec(pip, "trimStartUs", "trimStartMs", "trimStartSeconds", 0.0))
                    trim_e = _seconds_from_spec(pip, "trimEndUs", "trimEndMs", "trimEndSeconds", 0.0)
                    spd = _clamp(float(pip.get("speed") or 1.0), 0.25, 4.0)
                    loop_p = bool(pip.get("isLooping") if pip.get("isLooping") is not None else pip.get("loopVideo", True))
                    start_s = 0.0 if bool(pip.get("isVisibleAlways", True)) else max(0.0, float(pip.get("startSeconds") or 0.0))
                    if start_s >= duration_sec - 0.05:
                        continue
                    end_s = duration_sec if bool(pip.get("isVisibleAlways", True)) else min(duration_sec, max(start_s + 0.1, float(pip.get("endSeconds") or duration_sec)))
                    pip_span = max(0.1, end_s - start_s)
                    use_p = p
                    if loop_p:
                        use_p, _ = _prepare_trimmed_loop_source(p, trim_s, trim_e, work_dir, f"pip_{idx_p}", ffmpeg_bin, ffprobe_bin, nvdec_ok)
                    in_args = ["-thread_queue_size", "64"] + (["-stream_loop", "-1"] if loop_p else [])
                    if not loop_p and trim_s > 0.01:
                        in_args.extend(["-ss", f"{trim_s:.3f}"])
                    if not loop_p and trim_e > trim_s:
                        in_args.extend(["-t", f"{(trim_e - trim_s) + 0.15:.3f}"])
                    in_args.extend(["-i", use_p])
                    ii = add_in(in_args)
                    delay_ms = max(0, int(round(start_s * 1000)))
                    a_chain = [f"atrim=duration={pip_span * spd:.3f}", "asetpts=PTS-STARTPTS", _atempo_chain(spd), f"volume={vol:.3f}"]
                    p_af_in = _clamp(float(pip.get("audioFadeInSeconds") or 0.0), 0.0, 5.0)
                    p_af_out = _clamp(float(pip.get("audioFadeOutSeconds") or 0.0), 0.0, 5.0)
                    if p_af_in > 0.05:
                        a_chain.append(f"afade=t=in:st=0:d={p_af_in:.2f}")
                    if p_af_out > 0.05 and pip_span > p_af_out:
                        a_chain.append(f"afade=t=out:st={max(0.0, pip_span - p_af_out):.2f}:d={p_af_out:.2f}")
                    a_chain.append("aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo")
                    if delay_ms > 0:
                        a_chain.append(f"adelay={delay_ms}:all=1")
                    albl = f"pipa{idx_p}"
                    filter_parts_loc.append(f"[{ii}:a]{','.join(a_chain)}[{albl}]")
                    audio_labels_loc.append(f"[{albl}]")

            # --------------------------------------------------------------
            # 4. Primary Audio (with full Split/Delete/Trim/FX!) & Audio Studio Extra Tracks
            # --------------------------------------------------------------
            if (not skip_audio) and audio_path and os.path.exists(audio_path):
                ii = add_in(["-thread_queue_size", "64", "-i", audio_path])
                _append_primary_audio_stream(ii, "aprim")

            for idx_ac, aclip in enumerate([] if skip_audio else (audio_mix_spec.get("clips") or [])):
                if not isinstance(aclip, dict) or not bool(aclip.get("isVisible", True)):
                    continue
                fx = aclip.get("fx") if isinstance(aclip.get("fx"), dict) else {}
                if bool(fx.get("isMuted", False)):
                    continue
                ap = asset_paths.get(str(aclip.get("assetKey") or ""), "")
                if not ap or not os.path.exists(ap):
                    continue
                if not _has_audio_stream(ap, ffprobe_bin):
                    print(f"  ⚠️ Skipping extra audio clip #{idx_ac + 1} (no audio stream in {os.path.basename(ap)})")
                    continue
                trim_s = max(0.0, float(aclip.get("trimStartSeconds") or 0.0))
                trim_e = float(aclip.get("trimEndSeconds") or 0.0)
                tl_start_ms = max(0, int(round(float(aclip.get("timelineStartSeconds") or 0.0) * 1000)))
                spd = _clamp(float(fx.get("speed") if fx.get("speed") is not None else 1.0), 0.5, 2.0)
                src_dur = float(aclip.get("sourceDurationSeconds") or 0.0)
                if src_dur <= 0.05:
                    src_dur = _probe_duration(ap, ffprobe_bin)

                ii = add_in(["-i", ap])
                a_chain: List[str] = []
                if trim_e > trim_s + 0.01:
                    a_chain.append(f"atrim=start={trim_s:.4f}:end={trim_e:.4f}")
                    clip_dur = (trim_e - trim_s) / spd
                elif trim_s > 0.01:
                    a_chain.append(f"atrim=start={trim_s:.4f}")
                    clip_dur = max(0.2, src_dur - trim_s) / spd
                else:
                    clip_dur = max(0.2, src_dur) / spd
                a_chain.append("asetpts=PTS-STARTPTS")
                a_chain.extend(_build_audio_fx_filters(fx, clip_dur, include_volume=True))
                a_chain.append("aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo")
                if tl_start_ms > 0:
                    a_chain.append(f"adelay={tl_start_ms}:all=1")
                albl = f"asclip{idx_ac}"
                filter_parts_loc.append(f"[{ii}:a]{','.join(a_chain)}[{albl}]")
                audio_labels_loc.append(f"[{albl}]")
                clip_name = str(aclip.get("name") or os.path.basename(ap))
                print(
                    f"  🎵 Mixing extra audio clip #{idx_ac + 1}: {clip_name} "
                    f"(start={tl_start_ms / 1000.0:.2f}s, dur={clip_dur:.2f}s)",
                    flush=True,
                )

            return ffmpeg_inputs_loc, filter_parts_loc, audio_labels_loc, cur_v_loc, grade_filters_loc

        def _finalize_ffmpeg_cmd(
            ff_inputs: List[str],
            f_parts: List[str],
            a_labels: List[str],
            cur_v_label: str,
            cuda_frames: bool = False,
            direct_nv12: bool = False,
        ) -> List[str]:
            has_audio_out = (not is_gif) and len(a_labels) > 0
            if has_audio_out:
                if len(a_labels) == 1:
                    f_parts.append(f"{a_labels[0]}atrim=duration={duration_sec:.3f},asetpts=PTS-STARTPTS[afinal]")
                else:
                    f_parts.append(
                        f"{''.join(a_labels)}amix=inputs={len(a_labels)}:duration=longest:dropout_transition=2:normalize=0,"
                        f"alimiter=limit=0.95,atrim=duration={duration_sec:.3f},asetpts=PTS-STARTPTS[afinal]"
                    )

            if is_gif:
                f_parts.append(
                    f"[{cur_v_label}]split[s0][s1];[s0]palettegen=max_colors=256:stats_mode=diff[pal];"
                    f"[s1][pal]paletteuse=dither=bayer:bayer_scale=3[vgif]"
                )
                map_v = "[vgif]"
            else:
                map_v = f"[{cur_v_label}]"

            cmd_loc = [ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "warning"]
            if cuda_frames:
                cmd_loc.extend(["-init_hw_device", "cuda=cuda:0", "-filter_hw_device", "cuda"])
            cmd_loc.extend([
                *ff_inputs,
                "-filter_complex_threads", str(min(4, max(2, os.cpu_count() or 2))),
                "-filter_complex", ";".join(f_parts),
                "-map", map_v,
            ])
            if is_gif:
                cmd_loc.extend(["-t", f"{duration_sec:.3f}", output_path])
            else:
                if has_audio_out:
                    cmd_loc.extend(["-map", "[afinal]", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"])
                else:
                    cmd_loc.append("-an")

                gop = str(max(24, fps * 2))
                color_tags = [
                    "-color_range", "tv",
                    "-colorspace", "bt709",
                    "-color_primaries", "bt709",
                    "-color_trc", "bt709",
                ]

                if encoder == "h264_nvenc":
                    # CRITICAL: `-b:v 0` unlocks true constant-quality VBR!
                    # Without `-b:v 0`, FFmpeg clamps h264_nvenc to its 2 Mbps default!
                    if quality_mode == "ultra":
                        cq, maxrate, bufsize = "16", "22M", "32M"
                        preset = "p5" if gpu_caps.get("nvencPresetMode") == "p" else "slow"
                    elif quality_mode == "high":
                        cq, maxrate, bufsize = "20", "12M", "18M"
                        preset = "p4" if gpu_caps.get("nvencPresetMode") == "p" else "hq"
                    else:
                        cq, maxrate, bufsize = "22", "8M", "12M"
                        preset = "p3" if gpu_caps.get("nvencPresetMode") == "p" else "fast"

                    nv_args = [
                        "-c:v", "h264_nvenc",
                        "-preset", preset,
                        "-rc", "vbr",
                        "-cq", cq,
                        "-b:v", "0",
                        "-maxrate", maxrate,
                        "-bufsize", bufsize,
                        "-profile:v", "high",
                        "-g", gop,
                    ]
                    if gpu_caps.get("nvencHasTuneHq") and quality_mode in ("ultra", "high"):
                        nv_args.extend(["-tune", "hq"])
                    if gpu_caps.get("nvencHasSpatialAq"):
                        nv_args.extend(["-spatial-aq", "1"])
                    if gpu_caps.get("nvencHasTemporalAq"):
                        nv_args.extend(["-temporal-aq", "1"])
                    if gpu_caps.get("nvencHasLookahead") and quality_mode in ("ultra", "high"):
                        nv_args.extend(["-rc-lookahead", "20"])
                    if not cuda_frames:
                        nv_args.extend(["-pix_fmt", "nv12" if direct_nv12 else "yuv420p"])
                    cmd_loc.extend([
                        *nv_args,
                        *color_tags,
                        "-r", str(fps), "-t", f"{duration_sec:.3f}",
                        "-movflags", "+faststart", output_path,
                    ])
                elif encoder in ("h264_qsv", "h264_amf"):
                    br = "14M" if quality_mode == "ultra" else ("10M" if quality_mode == "high" else "6M")
                    cmd_loc.extend([
                        "-c:v", encoder, "-b:v", br, "-profile:v", "high", "-g", gop,
                        "-pix_fmt", "yuv420p", *color_tags,
                        "-r", str(fps), "-t", f"{duration_sec:.3f}",
                        "-movflags", "+faststart", output_path,
                    ])
                else:
                    crf = "16" if quality_mode == "ultra" else ("18" if quality_mode == "high" else "21")
                    preset = "fast" if quality_mode == "ultra" else ("faster" if quality_mode == "high" else "veryfast")
                    cmd_loc.extend([
                        "-c:v", "libx264", "-preset", preset, "-crf", crf,
                        "-profile:v", "high", "-g", gop,
                        "-pix_fmt", "yuv420p", *color_tags,
                        "-r", str(fps), "-t", f"{duration_sec:.3f}",
                        "-movflags", "+faststart", output_path,
                    ])
            return cmd_loc

        def _has_scene_overlay_content() -> bool:
            if fallback_render_bg_photos_in_flutter or fallback_use_gpu_shader_pipe or needs_gpu_shader_pass:
                return True
            if turbo_bg_eval.has_any:
                return True
            if scene_spec.get("showEffectsLayer", True) and str(scene_spec.get("effectType") or "none").strip() not in ("", "none"):
                return True
            if scene_spec.get("showCaptionsLayer", True) and (scene_spec.get("segments") or []):
                return True
            if scene_spec.get("showSubtitlesLayer", True) and (scene_spec.get("subtitleSegments") or []):
                return True
            if any(isinstance(s, dict) and s.get("isVisible", True) for s in (scene_spec.get("overlayShapes") or [])):
                return True
            if any(
                isinstance(m, dict) and m.get("isVisible", True) and (pip_in_flutter or str(m.get("mediaType") or "image").lower() != "video")
                for m in (scene_spec.get("overlayMediaItems") or [])
            ):
                return True
            if any(
                isinstance(x, dict) and str(x.get("displayText") or x.get("text") or "").strip()
                for x in (scene_spec.get("overlayTexts") or [])
            ):
                return True
            return False

        # ------------------------------------------------------------------
        # 5A. Primary Path: Native C++ Skia (`sinhala_gpu_embedder` / `flutter_tester`)
        #     or Flutter Web WYSIWYG Engine — 100% pixel-identical mobile parity!
        # ------------------------------------------------------------------
        flutter_succeeded = False
        if use_flutter_engine and _has_scene_overlay_content():
            engine_tag = "flutter_native_skia" if flutter_native_ready else "flutter_web"
            engine_label = "Flutter Native Skia" if flutter_native_ready else "Flutter Web"
            base_web_manifest = dict(manifest)
            base_web_manifest["durationMs"] = int(round(duration_sec * 1000))
            base_web_manifest["webRenderFps"] = fps
            base_web_manifest["webRenderWidth"] = planned_web_w
            if pip_frame_packs:
                base_web_manifest["pipFramePacks"] = pip_frame_packs

            flutter_assets = _prepare_optimized_flutter_assets(
                asset_paths=asset_paths,
                image_asset_keys=list(manifest.get("imageAssetKeys") or []),
                overlay_media_items=list(scene_spec.get("overlayMediaItems") or []),
                width=width,
                height=height,
                work_dir=work_dir,
            )

            total_frames_expected = max(1, int(math.ceil(duration_sec * fps)))
            gpu_assets_cache: Dict[str, Any] = {
                "fx_bin": "",
                "slides_txt": "",
                "slide_count": max(1, len(image_paths)) if image_paths else 1,
                "dec_cmd_base": None,
            }

            def _ensure_gpu_fx_and_slides(need_slides: bool, need_video_dec: bool) -> None:
                stage_w_fx = float(scene_spec.get("stageWidth") or 300.0)
                stage_h_fx = float(scene_spec.get("stageHeight") or (stage_w_fx * height / max(1, width)))
                apply_dim_in_gl = (not valid_bg_segs) and (
                    (not has_base_video) or mode == "audio_video_bg" or turbo_bg_eval.has_dynamic_shader_or_grade
                )
                apply_anim_in_gl = (not has_base_video) and ((not pip_items) or pip_in_flutter) and bool(image_paths)
                if not gpu_assets_cache["fx_bin"]:
                    gpu_assets_cache["fx_bin"] = _write_gpu_fx_frames_bin(
                        out_path=os.path.join(work_dir, "gpu_fx_frames.bin"),
                        total_frames=total_frames_expected,
                        fps=fps,
                        width=width,
                        height=height,
                        stage_w=stage_w_fx,
                        stage_h=stage_h_fx,
                        base_fx_type=base_fx_type,
                        base_shader_code=base_shader_fx_code,
                        base_post_mode=base_post_fx_mode,
                        base_fx_intensity=base_fx_intensity,
                        show_effects=show_effects_layer,
                        base_color_grade=color_grade,
                        base_dim_opacity=dim_opacity,
                        apply_dim_in_shader=apply_dim_in_gl,
                        base_bg_anim=bg_photo_anim,
                        apply_bg_anim_in_shader=apply_anim_in_gl,
                        turbo_eval=turbo_bg_eval,
                    )
                if need_slides and not gpu_assets_cache["slides_txt"]:
                    slide_sources: List[Optional[str]] = list(image_paths) if image_paths else [None]
                    slide_raw_paths: List[str] = []
                    for s_idx, s_src in enumerate(slide_sources):
                        s_raw = os.path.join(work_dir, f"gpu_slide_{s_idx}.rgba")
                        _bake_raw_rgba_slide(
                            src_path=s_src,
                            gradient_colors=list(manifest.get("gradientColors") or []),
                            width=width,
                            height=height,
                            out_raw_path=s_raw,
                        )
                        slide_raw_paths.append(s_raw)
                    slides_txt = os.path.join(work_dir, "gpu_slides.txt")
                    with open(slides_txt, "w", encoding="utf-8") as sf:
                        sf.write("\n".join(slide_raw_paths) + "\n")
                    gpu_assets_cache["slides_txt"] = slides_txt
                    gpu_assets_cache["slide_count"] = max(1, len(slide_raw_paths))
                if need_video_dec and gpu_assets_cache["dec_cmd_base"] is None:
                    dec_in, dec_fp, _, dec_cur_v, _ = _build_base_graph(
                        skip_video_base=False,
                        render_bg_in_overlay=False,
                        skip_color_grade=True,
                        skip_video_dim=apply_dim_in_gl,
                        skip_audio=True,
                        skip_pip_video=bool(pip_frame_packs),
                    )
                    gpu_assets_cache["dec_cmd_base"] = [
                        ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "warning",
                        *dec_in,
                        "-filter_complex", ";".join(dec_fp),
                        "-map", f"[{dec_cur_v}]",
                        "-f", "rawvideo", "-pix_fmt", "rgba",
                        "-r", str(fps), "-t", f"{duration_sec:.3f}",
                    ]

            pass_seq = [0]

            def _run_flutter_pass(
                force_disable_cuda_ovl: bool,
                force_disable_direct: bool = False,
                force_disable_nvdec: bool = False,
            ) -> Dict[str, Any]:
                pass_seq[0] += 1
                this_pass_id = pass_seq[0]

                eff_direct_mode = "" if force_disable_direct else planned_direct_mode
                eff_direct_nv12 = eff_direct_mode == "nv12"
                eff_direct_nv12_bg = eff_direct_nv12 and planned_direct_uses_bg_slides
                eff_render_bg_in_flutter = (
                    planned_direct_render_bg_in_flutter
                    if eff_direct_nv12
                    else fallback_render_bg_photos_in_flutter
                )
                eff_use_gpu_shader_pipe = False if eff_direct_nv12 else fallback_use_gpu_shader_pipe

                web_manifest = dict(base_web_manifest)
                web_manifest["renderBgPhotosInFlutter"] = eff_render_bg_in_flutter

                pass_direct_slides_txt = ""
                pass_direct_fx_bin = ""
                pass_direct_slide_count = 1
                if eff_direct_nv12_bg:
                    _ensure_gpu_fx_and_slides(need_slides=True, need_video_dec=False)
                    pass_direct_slides_txt = gpu_assets_cache["slides_txt"]
                    pass_direct_fx_bin = gpu_assets_cache["fx_bin"]
                    pass_direct_slide_count = gpu_assets_cache["slide_count"]
                elif eff_use_gpu_shader_pipe:
                    is_slide_bg = (not has_base_video) and ((not pip_items) or pip_in_flutter)
                    _ensure_gpu_fx_and_slides(need_slides=is_slide_bg, need_video_dec=(not is_slide_bg))

                if eff_direct_nv12:
                    # Audio-only base graph: video arrives directly as BT.709 NV12 via pipe:0!
                    ff_in, f_parts, a_labels, cur_v_base, _ = _build_base_graph(
                        skip_video_base=True,
                        render_bg_in_overlay=False,
                        include_video_audio_tracks=bool(pip_frame_packs),
                        skip_pip_video=bool(pip_frame_packs),
                        allow_nvdec=(not force_disable_nvdec),
                    )
                    pipe_input_idx = sum(1 for tok in ff_in if tok == "-i")
                elif eff_use_gpu_shader_pipe:
                    # Stage-3 encoder reads GPU-shaded background from FIFO (input 0) + audio inputs + Skia pipe
                    ff_in_audio, f_parts_audio, a_labels, _, _ = _build_base_graph(
                        skip_video_base=True,
                        render_bg_in_overlay=False,
                        include_video_audio_tracks=True,
                        skip_pip_video=bool(pip_frame_packs),
                        allow_nvdec=(not force_disable_nvdec),
                    )
                    ff_in = list(ff_in_audio)
                    f_parts = [
                        re.sub(r"\[(\d+):([av])\]", lambda m: f"[{int(m.group(1)) + 1}:{m.group(2)}]", fp_s)
                        for fp_s in f_parts_audio
                    ]
                    cur_v_base = "0:v"
                    pipe_input_idx = sum(1 for tok in ff_in if tok == "-i") + 1
                else:
                    ff_in, f_parts, a_labels, cur_v_base, _ = _build_base_graph(
                        skip_video_base=eff_render_bg_in_flutter,
                        render_bg_in_overlay=eff_render_bg_in_flutter,
                        include_video_audio_tracks=bool(eff_render_bg_in_flutter and pip_frame_packs),
                        skip_pip_video=bool(pip_frame_packs),
                        allow_nvdec=(not force_disable_nvdec),
                    )
                    pipe_input_idx = sum(1 for tok in ff_in if tok == "-i")

                proc_holder: Dict[str, Any] = {
                    "proc": None,
                    "shader_proc": None,
                    "dec_proc": None,
                    "fifos": [],
                    "err_thread": None,
                    "shader_err_thread": None,
                    "stderr": [],
                    "shader_stderr": [],
                    "broken": False,
                    "used_cuda_overlay": False,
                    "used_direct_mode": eff_direct_mode,
                }
                last_rep_holder = {"t": 0.0, "log_t": 0.0}

                def _cleanup_ff_proc() -> None:
                    for key in ("proc", "shader_proc", "dec_proc"):
                        p_prev = proc_holder.get(key)
                        if p_prev is not None:
                            try:
                                if p_prev.stdin:
                                    p_prev.stdin.close()
                            except Exception:
                                pass
                            try:
                                p_prev.terminate()
                                p_prev.wait(timeout=4)
                            except Exception:
                                try:
                                    p_prev.kill()
                                except Exception:
                                    pass
                        proc_holder[key] = None
                    for fp_rm in proc_holder.get("fifos") or []:
                        try:
                            if os.path.exists(fp_rm):
                                os.unlink(fp_rm)
                        except OSError:
                            pass
                    proc_holder["fifos"] = []
                    proc_holder["err_thread"] = None
                    proc_holder["shader_err_thread"] = None
                    proc_holder["stderr"] = []
                    proc_holder["shader_stderr"] = []
                    proc_holder["broken"] = False

                def _on_flutter_frame(fidx: int, fw: int, fh: int, raw_bytes: bytes) -> None:
                    if proc_holder["proc"] is None:
                        if eff_direct_nv12:
                            ff_in_full = list(ff_in) + [
                                "-thread_queue_size", "16",
                                "-f", "rawvideo",
                                "-pix_fmt", "nv12",
                                "-s", f"{fw}x{fh}",
                                "-r", str(fps),
                                "-color_range", "tv",
                                "-colorspace", "bt709",
                                "-color_primaries", "bt709",
                                "-color_trc", "bt709",
                                "-i", "pipe:0",
                            ]
                            f_parts_full = list(f_parts)
                            f_parts_full.append(f"[{pipe_input_idx}:v]setsar=1[vfinal]")
                            cmd_fw = _finalize_ffmpeg_cmd(
                                ff_in_full,
                                f_parts_full,
                                list(a_labels),
                                "vfinal",
                                cuda_frames=False,
                                direct_nv12=True,
                            )
                        else:
                            if eff_use_gpu_shader_pipe:
                                bg_out_fifo = os.path.join(work_dir, f"gpu_bg_out_{this_pass_id}.rgba")
                                os.mkfifo(bg_out_fifo)
                                proc_holder["fifos"].append(bg_out_fifo)

                                shader_env = dict(os.environ)
                                shader_env.update(ensure_nvidia_egl_ready())
                                sh_dir = os.path.dirname(os.path.abspath(gpu_shader_bin))
                                prev_ld = shader_env.get("LD_LIBRARY_PATH", "")
                                shader_env["LD_LIBRARY_PATH"] = f"{sh_dir}:{prev_ld}" if prev_ld else sh_dir

                                shader_cmd = [
                                    gpu_shader_bin,
                                    "--gpu-shader-pipe",
                                    f"--width={width}",
                                    f"--height={height}",
                                    f"--total-frames={total_frames_expected}",
                                    f"--fx-frames={gpu_assets_cache['fx_bin']}",
                                    f"--out-path={bg_out_fifo}",
                                ]
                                if gpu_shader_allow_sw:
                                    shader_cmd.append("--allow-sw-gpu")

                                if gpu_assets_cache["slides_txt"] and (not has_base_video) and ((not pip_items) or pip_in_flutter):
                                    shader_cmd.append(f"--bg-slides={gpu_assets_cache['slides_txt']}")
                                elif gpu_assets_cache["dec_cmd_base"] is not None:
                                    bg_in_fifo = os.path.join(work_dir, f"gpu_bg_in_{this_pass_id}.rgba")
                                    os.mkfifo(bg_in_fifo)
                                    proc_holder["fifos"].append(bg_in_fifo)
                                    shader_cmd.append(f"--in-path={bg_in_fifo}")
                                    p_dec = subprocess.Popen(
                                        [*gpu_assets_cache["dec_cmd_base"], bg_in_fifo],
                                        stdin=subprocess.DEVNULL,
                                        stdout=subprocess.DEVNULL,
                                        stderr=subprocess.DEVNULL,
                                    )
                                    proc_holder["dec_proc"] = p_dec

                                p_sh = subprocess.Popen(
                                    shader_cmd,
                                    env=shader_env,
                                    stdin=subprocess.DEVNULL,
                                    stdout=subprocess.DEVNULL,
                                    stderr=subprocess.PIPE,
                                )
                                proc_holder["shader_proc"] = p_sh

                                def _drain_sh() -> None:
                                    if not p_sh.stderr:
                                        return
                                    for raw in p_sh.stderr:
                                        line = raw.decode("utf-8", errors="ignore").strip()
                                        if line:
                                            proc_holder["shader_stderr"].append(line)
                                            if len(proc_holder["shader_stderr"]) > 30:
                                                proc_holder["shader_stderr"].pop(0)

                                sht = threading.Thread(target=_drain_sh, daemon=True)
                                sht.start()
                                proc_holder["shader_err_thread"] = sht

                                ff_in_full = [
                                    "-thread_queue_size", "16",
                                    "-f", "rawvideo",
                                    "-pix_fmt", "rgba",
                                    "-s", f"{width}x{height}",
                                    "-r", str(fps),
                                    "-i", bg_out_fifo,
                                    *ff_in,
                                    "-thread_queue_size", "16",
                                    "-f", "rawvideo",
                                    "-pix_fmt", "rgba",
                                    "-s", f"{fw}x{fh}",
                                    "-r", str(fps),
                                    "-i", "pipe:0",
                                ]
                            else:
                                ff_in_full = list(ff_in) + [
                                    "-thread_queue_size", "16",
                                    "-f", "rawvideo",
                                    "-pix_fmt", "rgba",
                                    "-s", f"{fw}x{fh}",
                                    "-r", str(fps),
                                    "-i", "pipe:0",
                                ]
                            f_parts_full = list(f_parts)
                            allow_cuda_ovl = not force_disable_cuda_ovl
                            use_cuda_scale_direct = (
                                allow_cuda_ovl
                                and (not is_gif)
                                and eff_render_bg_in_flutter
                                and encoder == "h264_nvenc"
                                and bool(gpu_caps.get("hasScaleCudaRgba"))
                            )
                            use_cuda_direct_via_overlay = (
                                allow_cuda_ovl
                                and (not is_gif)
                                and eff_render_bg_in_flutter
                                and (not use_cuda_scale_direct)
                                and (fw, fh) == (width, height)
                                and encoder == "h264_nvenc"
                                and bool(gpu_caps.get("hasDirectViaOverlayCuda"))
                            )
                            use_cuda_ovl = (
                                allow_cuda_ovl
                                and (not is_gif)
                                and (not eff_render_bg_in_flutter)
                                and (fw, fh) == (width, height)
                                and encoder == "h264_nvenc"
                                and bool(gpu_caps.get("hasOverlayCuda"))
                            )
                            if eff_render_bg_in_flutter:
                                if use_cuda_scale_direct:
                                    f_parts_full.append(
                                        f"[{pipe_input_idx}:v]format=rgba,hwupload_cuda,"
                                        f"scale_cuda={width}:{height}:format=nv12,setsar=1[vfinal]"
                                    )
                                    proc_holder["used_cuda_overlay"] = True
                                elif use_cuda_direct_via_overlay:
                                    base_cu_fmt = str(gpu_caps.get("overlayCudaBaseFmt") or "yuv420p")
                                    f_parts_full.append(
                                        f"color=c=black:s={width}x{height}:r={fps},format={base_cu_fmt},setsar=1,hwupload_cuda[vblk_cu]"
                                    )
                                    f_parts_full.append(f"[{pipe_input_idx}:v]format=rgba,setsar=1,hwupload_cuda[vovl_cu]")
                                    f_parts_full.append("[vblk_cu][vovl_cu]overlay_cuda=0:0:shortest=1[vfinal]")
                                    proc_holder["used_cuda_overlay"] = True
                                elif (fw, fh) != (width, height):
                                    f_parts_full.append(f"[{pipe_input_idx}:v]scale={width}:{height}:flags=lanczos,setsar=1[vfinal]")
                                else:
                                    f_parts_full.append(f"[{pipe_input_idx}:v]setsar=1[vfinal]")
                            elif use_cuda_ovl:
                                base_cu_fmt = str(gpu_caps.get("overlayCudaBaseFmt") or "nv12")
                                ovl_cu_fmt = str(gpu_caps.get("overlayCudaOvlFmt") or "rgba")
                                f_parts_full.append(f"[{cur_v_base}]setsar=1,format={base_cu_fmt},hwupload_cuda[vbase_cu]")
                                f_parts_full.append(f"[{pipe_input_idx}:v]setsar=1,format={ovl_cu_fmt},hwupload_cuda[vovl_cu]")
                                f_parts_full.append("[vbase_cu][vovl_cu]overlay_cuda=0:0:shortest=1[vfinal]")
                                proc_holder["used_cuda_overlay"] = True
                            else:
                                if (fw, fh) != (width, height):
                                    f_parts_full.append(f"[{pipe_input_idx}:v]scale={width}:{height}:flags=lanczos[vovl]")
                                    f_parts_full.append(f"[{cur_v_base}][vovl]overlay=0:0:shortest=1:format=yuv420:eval=init,setsar=1[vfinal]")
                                else:
                                    f_parts_full.append(f"[{cur_v_base}][{pipe_input_idx}:v]overlay=0:0:shortest=1:format=yuv420:eval=init,setsar=1[vfinal]")

                            cmd_fw = _finalize_ffmpeg_cmd(
                                ff_in_full,
                                f_parts_full,
                                list(a_labels),
                                "vfinal",
                                cuda_frames=(use_cuda_ovl or use_cuda_scale_direct or use_cuda_direct_via_overlay),
                            )

                        p_fw = subprocess.Popen(
                            cmd_fw,
                            stdin=subprocess.PIPE,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.PIPE,
                        )
                        proc_holder["proc"] = p_fw

                        def _drain_fw() -> None:
                            if not p_fw.stderr:
                                return
                            for raw in p_fw.stderr:
                                proc_holder["stderr"].append(raw.decode("utf-8", errors="ignore").strip())
                                if len(proc_holder["stderr"]) > 60:
                                    proc_holder["stderr"].pop(0)

                        et = threading.Thread(target=_drain_fw, daemon=True)
                        et.start()
                        proc_holder["err_thread"] = et

                    p_fw = proc_holder["proc"]
                    if p_fw is None or p_fw.stdin is None or proc_holder["broken"]:
                        return
                    if p_fw.poll() is not None:
                        proc_holder["broken"] = True
                        tail = " | ".join(proc_holder["stderr"][-6:])[-350:]
                        raise RuntimeError(f"FFmpeg exited early at frame {fidx} (code {p_fw.returncode}): {tail}")
                    try:
                        p_fw.stdin.write(raw_bytes)
                    except BrokenPipeError:
                        proc_holder["broken"] = True
                        tail = " | ".join(proc_holder["stderr"][-6:])[-350:]
                        raise RuntimeError(f"FFmpeg closed video pipe early at frame {fidx}: {tail}")

                def _on_flutter_progress(frac: float, msg: str) -> None:
                    now_t = time.time()
                    if now_t - last_rep_holder["t"] >= 1.1 or frac >= 0.999:
                        last_rep_holder["t"] = now_t
                        report(0.12 + frac * 0.80, f"{gpu_label} · {msg}")
                    if now_t - last_rep_holder["log_t"] >= 12.0 or frac >= 0.999:
                        last_rep_holder["log_t"] = now_t
                        print(f"  ▶ {msg}", flush=True)

                try:
                    if flutter_native_ready:
                        try:
                            fw_stats = stream_flutter_native_frames(
                                manifest=web_manifest,
                                asset_paths=flutter_assets,
                                on_frame=_on_flutter_frame,
                                on_progress=_on_flutter_progress,
                                is_cancelled=is_cancelled,
                                fallback_font_path=_find_fallback_sinhala_font() or "",
                                direct_mode=eff_direct_mode,
                                direct_bg_slides_path=pass_direct_slides_txt,
                                direct_fx_frames_path=pass_direct_fx_bin,
                                direct_dynamic_bg=direct_dynamic_bg,
                                direct_slide_count=pass_direct_slide_count,
                            )
                        except Exception as gpu_emb_err:
                            # If Direct Capture failed, bubble out so outer retry disables Direct Capture
                            # cleanly (rebuilding standard FFmpeg graph) BEFORE falling back to CPU Skia!
                            if eff_direct_mode:
                                raise
                            if (
                                (is_cancelled and is_cancelled())
                                or "cancelled" in str(gpu_emb_err).lower()
                                or os.environ.get("SINHALA_DISABLE_GPU_EMBEDDER") == "1"
                            ):
                                raise
                            _cleanup_ff_proc()
                            proc_holder["used_cuda_overlay"] = False
                            print(f"⚠️ GPU EGL embedder note ({gpu_emb_err}); retrying with CPU Skia flutter_tester...")
                            prev_disable = os.environ.get("SINHALA_DISABLE_GPU_EMBEDDER")
                            os.environ["SINHALA_DISABLE_GPU_EMBEDDER"] = "1"
                            try:
                                fw_stats = stream_flutter_native_frames(
                                    manifest=web_manifest,
                                    asset_paths=flutter_assets,
                                    on_frame=_on_flutter_frame,
                                    on_progress=_on_flutter_progress,
                                    is_cancelled=is_cancelled,
                                    fallback_font_path=_find_fallback_sinhala_font() or "",
                                )
                            finally:
                                if prev_disable is None:
                                    os.environ.pop("SINHALA_DISABLE_GPU_EMBEDDER", None)
                                else:
                                    os.environ["SINHALA_DISABLE_GPU_EMBEDDER"] = prev_disable
                    else:
                        fw_stats = stream_flutter_web_frames(
                            manifest=web_manifest,
                            asset_paths=flutter_assets,
                            on_frame=_on_flutter_frame,
                            on_progress=_on_flutter_progress,
                            is_cancelled=is_cancelled,
                        )
                    p_fw = proc_holder["proc"]
                    if p_fw is None:
                        raise RuntimeError(f"{engine_label} renderer exited before emitting frame 0.")
                    try:
                        if p_fw.stdin:
                            p_fw.stdin.flush()
                            p_fw.stdin.close()
                    except Exception:
                        pass
                    ret = p_fw.wait()
                    if proc_holder["err_thread"]:
                        proc_holder["err_thread"].join(timeout=4)
                    p_sh = proc_holder.get("shader_proc")
                    if p_sh is not None:
                        try:
                            p_sh.wait(timeout=8)
                        except Exception:
                            try:
                                p_sh.terminate()
                            except Exception:
                                pass
                    if proc_holder.get("shader_err_thread"):
                        proc_holder["shader_err_thread"].join(timeout=3)
                    p_dec = proc_holder.get("dec_proc")
                    if p_dec is not None:
                        try:
                            p_dec.wait(timeout=5)
                        except Exception:
                            try:
                                p_dec.terminate()
                            except Exception:
                                pass
                    for fp_rm in proc_holder.get("fifos") or []:
                        try:
                            if os.path.exists(fp_rm):
                                os.unlink(fp_rm)
                        except OSError:
                            pass
                    proc_holder["fifos"] = []

                    if ret != 0 or not os.path.exists(output_path) or os.path.getsize(output_path) < 256:
                        tail = " | ".join(proc_holder["stderr"][-8:])[-450:]
                        sh_tail = " | ".join(proc_holder["shader_stderr"][-4:])[-200:]
                        err = RuntimeError(
                            f"FFmpeg cloud burn failed (exit {ret}): {tail}"
                            + (f" [GPUShader: {sh_tail}]" if sh_tail else "")
                        )
                        setattr(err, "used_cuda_overlay", bool(proc_holder["used_cuda_overlay"]))
                        setattr(err, "used_direct_mode", str(proc_holder["used_direct_mode"] or ""))
                        raise err

                    fw_stats["cudaOverlay"] = bool(proc_holder["used_cuda_overlay"])
                    fw_stats["gpuShaderPipe"] = bool(eff_use_gpu_shader_pipe or eff_direct_nv12_bg)
                    return fw_stats
                except Exception as pass_err:
                    was_cuda = bool(proc_holder["used_cuda_overlay"])
                    was_direct = str(proc_holder["used_direct_mode"] or "")
                    _cleanup_ff_proc()
                    if not hasattr(pass_err, "used_cuda_overlay"):
                        setattr(pass_err, "used_cuda_overlay", was_cuda)
                    if not hasattr(pass_err, "used_direct_mode"):
                        setattr(pass_err, "used_direct_mode", was_direct)
                    raise

            report(0.10, f"Starting {engine_label} WYSIWYG Engine on {gpu_label}...")
            try:
                try:
                    fw_stats = _run_flutter_pass(force_disable_cuda_ovl=False, force_disable_direct=False)
                except Exception as first_err:
                    is_cancel_err = bool(
                        (is_cancelled and is_cancelled()) or "cancelled" in str(first_err).lower()
                    )
                    if is_cancel_err:
                        raise
                    if getattr(first_err, "used_direct_mode", ""):
                        print(
                            f"⚠️ Direct GPU FBO pass note ({first_err}); "
                            f"retrying {engine_label} with standard GPU/CPU Skia stream...",
                            flush=True,
                        )
                        try:
                            fw_stats = _run_flutter_pass(
                                force_disable_cuda_ovl=False,
                                force_disable_direct=True,
                                force_disable_nvdec=True,
                            )
                        except Exception as second_err:
                            if (
                                getattr(second_err, "used_cuda_overlay", False)
                                and not ((is_cancelled and is_cancelled()) or "cancelled" in str(second_err).lower())
                            ):
                                print(
                                    f"⚠️ CUDA overlay FFmpeg pass failed ({second_err}); "
                                    f"retrying {engine_label} with standard CPU overlay + {encoder}...",
                                    flush=True,
                                )
                                fw_stats = _run_flutter_pass(
                                    force_disable_cuda_ovl=True,
                                    force_disable_direct=True,
                                    force_disable_nvdec=True,
                                )
                            else:
                                raise
                    elif getattr(first_err, "used_cuda_overlay", False):
                        print(
                            f"⚠️ CUDA overlay FFmpeg pass failed ({first_err}); "
                            f"retrying {engine_label} with standard CPU overlay + {encoder}...",
                            flush=True,
                        )
                        fw_stats = _run_flutter_pass(
                            force_disable_cuda_ovl=True,
                            force_disable_direct=True,
                            force_disable_nvdec=True,
                        )
                    else:
                        raise

                size_bytes = os.path.getsize(output_path)
                elapsed_sec = round(time.time() - t0, 1)
                fw_stats["outputResolution"] = f"{width}x{height}"
                fw_stats["qualityMode"] = quality_mode
                avg_fps = round(fw_stats.get("framesWritten", 0) / max(0.1, elapsed_sec), 1)
                fw_stats["avgFps"] = avg_fps
                dm_val = str(fw_stats.get("directMode") or "")
                aot_suffix = " · Release AOT" if fw_stats.get("aotMode") else ""
                dm_suffix = (
                    " + Direct GPU NV12"
                    if dm_val == "nv12"
                    else (" + Direct GPU Straight-RGBA" if dm_val == "straight_rgba" else "")
                )
                print(
                    f"  ⚡ Cloud Render Stats: {fw_stats.get('frameWidth', width)}x{fw_stats.get('frameHeight', height)} "
                    f"({quality_mode.upper()}) · {fw_stats.get('backend', engine_tag)}"
                    f"{' (' + fw_stats.get('gpuRenderer', '') + ')' if fw_stats.get('gpuRenderer') else ''}{aot_suffix}{dm_suffix} · "
                    f"{encoder}{' + CUDA overlay' if fw_stats.get('cudaOverlay') else ''} · "
                    f"Skia unique={fw_stats.get('framesRendered', 0)}, "
                    f"cached={fw_stats.get('framesRepeated', 0)}, "
                    f"empty={fw_stats.get('framesEmpty', 0)} · "
                    f"{avg_fps} fps · {elapsed_sec}s · {size_bytes / (1024 * 1024):.1f} MB"
                )
                report(0.95, f"{engine_label} render finished in {elapsed_sec}s ({size_bytes / (1024 * 1024):.1f} MB)")
                flutter_succeeded = True
                return {
                    "outputPath": output_path,
                    "sizeBytes": size_bytes,
                    "encoder": encoder,
                    "gpu": gpu_label,
                    "renderer": engine_tag,
                    "renderStats": fw_stats,
                    "elapsedSec": elapsed_sec,
                }
            except Exception as fw_err:
                if (is_cancelled and is_cancelled()) or "cancelled" in str(fw_err).lower():
                    raise
                print(f"⚠️ {engine_label} WYSIWYG renderer fallback ({fw_err}); using Pillow engine...")

        if flutter_succeeded:
            raise RuntimeError("Unexpected fallthrough")

        # ------------------------------------------------------------------
        # 5B. Fallback / Direct Path: Pillow OverlayFrameRenderer + FFmpeg
        # ------------------------------------------------------------------
        ffmpeg_inputs, filter_parts, audio_labels, cur_v, grade_filters = _build_base_graph(
            skip_video_base=False,
            render_bg_in_overlay=render_bg_photos_in_pillow,
        )
        overlay_renderer = OverlayFrameRenderer(
            width=width,
            height=height,
            scene_spec=scene_spec,
            asset_paths=asset_paths,
            duration_sec=duration_sec,
            bg_photo_paths=image_paths,
            dim_opacity=dim_opacity,
            render_bg_photos_in_overlay=render_bg_photos_in_pillow,
        )
        use_overlay_pipe = overlay_renderer.has_any_overlay_content()
        if use_overlay_pipe:
            pipe_idx = sum(1 for tok in ffmpeg_inputs if tok == "-i")
            ffmpeg_inputs.extend([
                "-f", "rawvideo",
                "-pix_fmt", "rgba",
                "-s", f"{width}x{height}",
                "-r", str(fps),
                "-i", "pipe:0",
            ])
            if render_bg_photos_in_pillow and grade_filters:
                filter_parts.append(f"[{cur_v}][{pipe_idx}:v]overlay=0:0:shortest=1,{','.join(grade_filters)}[vfinal]")
            else:
                filter_parts.append(f"[{cur_v}][{pipe_idx}:v]overlay=0:0:shortest=1[vfinal]")
            cur_v = "vfinal"
        else:
            filter_parts.append(f"[{cur_v}]null[vfinal]")
            cur_v = "vfinal"

        target_out = output_path
        cmd = _finalize_ffmpeg_cmd(ffmpeg_inputs, filter_parts, audio_labels, cur_v)

        report(0.10, f"Burning on {gpu_label}...")
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE if use_overlay_pipe else subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

        stderr_chunks: List[str] = []

        def _drain_err() -> None:
            if not proc.stderr:
                return
            for raw in proc.stderr:
                stderr_chunks.append(raw.decode("utf-8", errors="ignore").strip())
                if len(stderr_chunks) > 60:
                    stderr_chunks.pop(0)

        err_thread = threading.Thread(target=_drain_err, daemon=True)
        err_thread.start()

        total_frames = max(1, int(math.ceil(duration_sec * fps)))
        try:
            if use_overlay_pipe and proc.stdin is not None:
                last_rep = time.time()
                for fidx in range(total_frames):
                    if fidx % 10 == 0:
                        check_cancel()
                        if proc.poll() is not None:
                            break
                    t_sec = fidx / float(fps)
                    frame_bytes = overlay_renderer.render_frame_rgba_bytes(t_sec)
                    try:
                        proc.stdin.write(frame_bytes)
                    except BrokenPipeError:
                        break
                    now_t = time.time()
                    if now_t - last_rep >= 1.2 or fidx == total_frames - 1:
                        last_rep = now_t
                        frac = (fidx + 1) / float(total_frames)
                        report(
                            0.12 + frac * 0.80,
                            f"Burning on {gpu_label}: {int(frac * 100)}% ({fidx + 1}/{total_frames} frames)",
                        )
                try:
                    proc.stdin.flush()
                    proc.stdin.close()
                except Exception:
                    pass
            else:
                while proc.poll() is None:
                    check_cancel()
                    elapsed = time.time() - t0
                    est = _clamp(elapsed / max(3.0, duration_sec * 0.6), 0.0, 0.88)
                    report(0.12 + est * 0.80, f"Encoding on {gpu_label}...")
                    time.sleep(1.0)
        except Exception:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
            raise

        ret = proc.wait()
        err_thread.join(timeout=4)

        if ret != 0 or not os.path.exists(target_out) or os.path.getsize(target_out) < 256:
            tail = " | ".join(stderr_chunks[-8:])[-450:]
            raise RuntimeError(f"FFmpeg cloud burn failed (exit {ret}): {tail}")

        size_bytes = os.path.getsize(target_out)
        elapsed_sec = round(time.time() - t0, 1)
        report(0.95, f"Render finished in {elapsed_sec}s ({size_bytes / (1024 * 1024):.1f} MB)")
        return {
            "outputPath": target_out,
            "sizeBytes": size_bytes,
            "encoder": encoder,
            "gpu": gpu_label,
            "renderer": "pillow",
            "elapsedSec": elapsed_sec,
        }
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
