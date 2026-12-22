#!/usr/bin/env python3
"""
Sinhala Studio - Cloud GPU Video & GIF Burner Engine
====================================================
Renders a Sinhala Studio `manifest.json` + deduplicated media/font assets into a
high-quality H.264 MP4 (NVIDIA NVENC / Intel QSV / AMD AMF / libx264) or Animated GIF.

Features supported:
  - Base video, multi-clip video timeline, edited/split background video segments
    (trim, speed, crop/aspect, rotate, flip, loop, fade, dim), photo slideshows, and gradients
  - Multi-video Picture-in-Picture (PIP) overlays (trim, speed, crop, scale, rotation,
    opacity, colorkey chroma key, start/end timing)
  - Color grading (brightness, contrast, saturation, warmth, tint, vignette, fade)
  - Audio Studio multi-track mixing (base audio, BG video volume/mute, PIP audio,
    extra Audio Studio clips with trim/delay/speed/fade/EQ)
  - HarfBuzz-shaped Sinhala captions & secondary subtitles (uploaded custom .ttf/.otf fonts,
    multi-stroke outlines, neon glow, background pill box, karaoke word highlight,
    grapheme/letter reveal, pop/bounce/fade/slide/wave animations, color wave)
  - Image overlays, Canva shapes, overlay texts, and animated visual FX
  - Single-pass FFmpeg pipe compositing with static-frame caching for high GPU speed
"""

import colorsys
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFilter, ImageFont, features as pil_features

ProgressCb = Optional[Callable[[float, str], None]]
CancelCb = Optional[Callable[[], bool]]


def detect_gpu_and_encoder(ffmpeg_bin: str = "ffmpeg") -> Tuple[str, str]:
    """Returns (encoder_name, human_gpu_label), preferring NVIDIA NVENC on Colab T4."""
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

    if gpu_name and "h264_nvenc" in encoders_txt:
        # Quick functional probe to make sure NVENC driver is usable in this container
        try:
            probe = subprocess.run(
                [
                    ffmpeg_bin, "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", "color=c=black:s=64x64:d=0.1",
                    "-c:v", "h264_nvenc", "-f", "null", "-",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=8,
            )
            if probe.returncode == 0:
                return "h264_nvenc", f"{gpu_name} (NVENC GPU)"
        except Exception:
            pass

    if "h264_qsv" in encoders_txt and os.name == "nt":
        return "h264_qsv", "Intel QuickSync GPU"
    if "h264_amf" in encoders_txt and os.name == "nt":
        return "h264_amf", "AMD AMF GPU"

    label = f"{gpu_name} (CPU x264)" if gpu_name else "Cloud CPU (x264)"
    return "libx264", label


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


def _find_fallback_sinhala_font() -> Optional[str]:
    candidates = [
        "/usr/share/fonts/truetype/noto/NotoSansSinhala-Bold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansSinhala-Regular.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansSinhala-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        r"C:\Windows\Fonts\NirmalaB.ttf",
        r"C:\Windows\Fonts\iskpotab.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return None


class OverlayFrameRenderer:
    """
    Renders transparent RGBA overlay frames matching Sinhala Studio's `sceneSpec`:
    - Unified bottom-to-top `layerOrder`
    - HarfBuzz Sinhala shaping via Pillow `RAQM` + uploaded exact `.ttf/.otf` fonts
    - Captions, secondary subtitles, overlay texts, image overlays, Canva shapes, visual FX
    """

    def __init__(
        self,
        width: int,
        height: int,
        scene_spec: Dict[str, Any],
        asset_paths: Dict[str, str],
        duration_sec: float,
    ):
        self.width = width
        self.height = height
        self.scene = scene_spec or {}
        self.asset_paths = asset_paths or {}
        self.duration_sec = max(0.2, duration_sec)

        self.stage_w = float(self.scene.get("stageWidth") or 360.0)
        self.stage_h = float(self.scene.get("stageHeight") or 640.0)
        self.scale_x = self.width / max(1.0, self.stage_w)
        self.scale_y = self.height / max(1.0, self.stage_h)
        self.scale = min(self.scale_x, self.scale_y)

        self._font_cache: Dict[Tuple[str, int], ImageFont.FreeTypeFont] = {}
        self._img_cache: Dict[str, Image.Image] = {}
        self._fallback_font = _find_fallback_sinhala_font()
        self._raqm_available = bool(hasattr(ImageFont, "Layout") and pil_features.check("raqm"))

        # Pre-seed deterministic particles for visual FX
        self._effect_type = str(self.scene.get("effectType") or "none").lower()
        self._effect_intensity = _clamp(float(self.scene.get("effectIntensity") or 0.5), 0.0, 1.0)
        self._show_effects = bool(self.scene.get("showEffectsLayer", True)) and self._effect_type != "none"
        self._particles = self._init_particles()

        self._last_sig: Optional[str] = None
        self._last_bytes: Optional[bytes] = None

    def _init_particles(self) -> List[Dict[str, float]]:
        rng = random.Random(202612)
        count = int(28 + 62 * self._effect_intensity)
        items = []
        for _ in range(count):
            items.append({
                "x": rng.random(),
                "y": rng.random(),
                "size": rng.uniform(0.4, 1.4),
                "speed": rng.uniform(0.12, 0.55),
                "phase": rng.uniform(0.0, math.tau),
                "hue": rng.random(),
            })
        return items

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
            im = Image.open(path).convert("RGBA")
            self._img_cache[asset_key] = im
            return im
        except Exception:
            return None

    def has_any_overlay_content(self) -> bool:
        if self._show_effects:
            return True
        if self.scene.get("showCaptionsLayer", True) and self.scene.get("segments"):
            return True
        if self.scene.get("showSubtitlesLayer", True) and self.scene.get("subtitleSegments"):
            return True
        if self.scene.get("overlayTexts"):
            return True
        if self.scene.get("overlayShapes"):
            return True
        for m in self.scene.get("overlayMediaItems") or []:
            if str(m.get("mediaType") or "image").lower() != "video":
                return True
        return False

    def _frame_signature(self, t: float) -> Optional[str]:
        """Returns a cache key if the frame is static at time t, or None if animated."""
        if self._show_effects:
            return None

        parts: List[str] = []

        def check_track(prefix: str, enabled: bool, segs: List[Dict[str, Any]], style: Dict[str, Any]) -> bool:
            if not enabled or not segs:
                return True
            anim = str(style.get("animationType") or "none").lower()
            wave_id = str(style.get("colorWaveId") or "none").lower()
            glow_style = str(style.get("glowStyle") or "steady").lower()
            for s in segs:
                st = float(s.get("start") or 0.0)
                en = float(s.get("end") or 0.0)
                if st <= t <= en:
                    if anim != "none" or wave_id not in ("", "none") or glow_style in ("pulse", "strobe", "rainbow"):
                        return False
                    parts.append(f"{prefix}:{s.get('id') or st}")
                    break
            return True

        if not check_track("cap", bool(self.scene.get("showCaptionsLayer", True)),
                           self.scene.get("segments") or [],
                           self.scene.get("captionStyle") or {}):
            return None
        if not check_track("sub", bool(self.scene.get("showSubtitlesLayer", True)),
                           self.scene.get("subtitleSegments") or [],
                           self.scene.get("subtitleStyle") or {}):
            return None

        for tx in self.scene.get("overlayTexts") or []:
            vis = bool(tx.get("isVisibleAlways", True)) or (
                float(tx.get("startSeconds") or 0.0) <= t <= float(tx.get("endSeconds") or self.duration_sec)
            )
            if vis:
                if str(tx.get("animType") or "none").lower() != "none" or str(tx.get("colorWaveId") or "none").lower() not in ("", "none"):
                    return None
                parts.append(f"txt:{tx.get('id')}")

        for sh in self.scene.get("overlayShapes") or []:
            vis = bool(sh.get("isVisibleAlways", True)) or (
                float(sh.get("startSeconds") or 0.0) <= t <= float(sh.get("endSeconds") or self.duration_sec)
            )
            if vis:
                if str(sh.get("animation") or "none").lower() not in ("", "none"):
                    return None
                parts.append(f"sh:{sh.get('id')}")

        for m in self.scene.get("overlayMediaItems") or []:
            if str(m.get("mediaType") or "image").lower() == "video":
                continue
            vis = bool(m.get("isVisibleAlways", True)) or (
                float(m.get("startSeconds") or 0.0) <= t <= float(m.get("endSeconds") or self.duration_sec)
            )
            if vis:
                if str(m.get("animation") or "none").lower() not in ("", "none"):
                    return None
                parts.append(f"img:{m.get('id')}")

        return "|".join(parts)

    def render_frame_rgba_bytes(self, t: float) -> bytes:
        sig = self._frame_signature(t)
        if sig is not None and sig == self._last_sig and self._last_bytes is not None:
            return self._last_bytes

        canvas = Image.new("RGBA", (self.width, self.height), (0, 0, 0, 0))

        shapes_by_id = {str(s.get("id")): s for s in (self.scene.get("overlayShapes") or [])}
        media_by_id = {
            str(m.get("id")): m
            for m in (self.scene.get("overlayMediaItems") or [])
            if str(m.get("mediaType") or "image").lower() != "video"
        }
        texts_by_id = {str(x.get("id")): x for x in (self.scene.get("overlayTexts") or [])}

        layer_order = list(self.scene.get("layerOrder") or [])
        if not layer_order:
            layer_order = (
                [f"shape:{k}" for k in shapes_by_id]
                + [f"media:{k}" for k in media_by_id]
                + ["effect"]
                + [f"text:{k}" for k in texts_by_id]
                + ["subtitles", "captions"]
            )

        for token in layer_order:
            tok = str(token)
            if tok == "effect":
                if self._show_effects:
                    self._draw_visual_effect(canvas, t)
            elif tok == "captions":
                if self.scene.get("showCaptionsLayer", True):
                    self._draw_caption_track(
                        canvas,
                        t,
                        self.scene.get("segments") or [],
                        self.scene.get("captionStyle") or {},
                        float(self.scene.get("captionRelativeX") or 0.5),
                        float(self.scene.get("captionRelativeY") or 0.82),
                    )
            elif tok == "subtitles":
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
                sh = shapes_by_id.get(tok[6:])
                if sh:
                    self._draw_shape(canvas, sh, t)
            elif tok.startswith("media:"):
                m = media_by_id.get(tok[6:])
                if m:
                    self._draw_image_overlay(canvas, m, t)
            elif tok.startswith("text:"):
                tx = texts_by_id.get(tok[5:])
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

    def _compute_anim_transform(
        self, anim: str, local_t: float, total_dur: float
    ) -> Tuple[float, float, float, float]:
        """Returns (scale_mult, dx_px, dy_px, alpha_mult)."""
        a = (anim or "none").lower()
        if a in ("", "none"):
            return 1.0, 0.0, 0.0, 1.0
        intro = min(0.32, max(0.08, total_dur * 0.25))
        p = _clamp(local_t / intro, 0.0, 1.0)
        ease_out = 1.0 - (1.0 - p) ** 3

        if "fade" in a:
            return 1.0, 0.0, 0.0, ease_out
        if "pop" in a or "zoom" in a:
            # Smooth overshoot pop
            s = 0.65 + 0.35 * ease_out + (0.10 * math.sin(p * math.pi) if p < 1.0 else 0.0)
            return s, 0.0, 0.0, _clamp(p * 1.4, 0.0, 1.0)
        if "bounce" in a:
            dy = -abs(math.sin(local_t * 5.0)) * 12.0 * self.scale * (1.0 - 0.5 * p)
            return 0.85 + 0.15 * ease_out, 0.0, dy, _clamp(p * 1.4, 0.0, 1.0)
        if "slide" in a or "rise" in a:
            dy = (1.0 - ease_out) * 34.0 * self.scale
            return 1.0, 0.0, dy, ease_out
        if "wave" in a or "float" in a:
            dy = math.sin(local_t * 4.2) * 8.0 * self.scale
            return 1.0, 0.0, dy, 1.0
        if "shake" in a or "glitch" in a:
            dx = math.sin(local_t * 36.0) * 5.0 * self.scale
            return 1.0, dx, 0.0, 1.0
        return 1.0, 0.0, 0.0, 1.0

    def _apply_color_wave(self, base_rgba: Tuple[int, int, int, int], wave_id: str, speed: float, t: float) -> Tuple[int, int, int, int]:
        w = (wave_id or "none").lower()
        if w in ("", "none"):
            return base_rgba
        spd = max(0.2, float(speed or 1.0))
        phase = (t * spd * 0.45) % 1.0
        if "rainbow" in w or "neon" in w or "prism" in w:
            r, g, b = colorsys.hsv_to_rgb(phase, 0.92, 1.0)
            return (int(r * 255), int(g * 255), int(b * 255), base_rgba[3])
        if "fire" in w or "sunset" in w or "gold" in w:
            h = 0.03 + 0.11 * (0.5 + 0.5 * math.sin(t * spd * 3.0))
            r, g, b = colorsys.hsv_to_rgb(h, 0.95, 1.0)
            return (int(r * 255), int(g * 255), int(b * 255), base_rgba[3])
        if "cyber" in w or "ocean" in w or "ice" in w:
            h = 0.50 + 0.18 * (0.5 + 0.5 * math.sin(t * spd * 3.0))
            r, g, b = colorsys.hsv_to_rgb(h, 0.85, 1.0)
            return (int(r * 255), int(g * 255), int(b * 255), base_rgba[3])
        return base_rgba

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
        cx: float,
        cy: float,
        font: ImageFont.ImageFont,
        text_rgba: Tuple[int, int, int, int],
        stroke_rgba: Tuple[int, int, int, int],
        stroke_w: float,
        show_bg: bool,
        bg_rgba: Tuple[int, int, int, int],
        bg_opacity: float,
        border_radius: float,
        glow_enabled: bool,
        glow_rgba: Tuple[int, int, int, int],
        glow_radius: float,
        glow_intensity: float,
        alpha_mult: float = 1.0,
        active_word: Optional[str] = None,
        active_word_rgba: Optional[Tuple[int, int, int, int]] = None,
        align: str = "center",
    ) -> None:
        if not text.strip() or alpha_mult <= 0.01:
            return

        tmp_draw = ImageDraw.Draw(canvas)
        max_w = int(self.width * 0.88)
        lines = self._wrap_text_lines(tmp_draw, text, font, max_w)

        line_boxes = []
        total_h = 0
        max_line_w = 0
        line_gap = max(6, int(round(8 * self.scale)))
        for ln in lines:
            bb = tmp_draw.textbbox((0, 0), ln, font=font, stroke_width=int(round(stroke_w)))
            lw = max(1, bb[2] - bb[0])
            lh = max(1, bb[3] - bb[1])
            line_boxes.append((ln, lw, lh, bb[0], bb[1]))
            max_line_w = max(max_line_w, lw)
            total_h += lh
        total_h += line_gap * max(0, len(lines) - 1)

        pad_x = int(round(16 * self.scale))
        pad_y = int(round(10 * self.scale))
        glow_pad = int(round((glow_radius * self.scale * 2.2) if glow_enabled else 0)) + 8
        box_w = max_line_w + pad_x * 2 + glow_pad * 2
        box_h = total_h + pad_y * 2 + glow_pad * 2

        layer = Image.new("RGBA", (box_w, box_h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(layer)

        if show_bg and bg_opacity > 0.01:
            ba = int(_clamp(bg_rgba[3] * bg_opacity * alpha_mult, 0, 255))
            rect = (
                glow_pad,
                glow_pad,
                box_w - glow_pad,
                box_h - glow_pad,
            )
            rad = int(round(border_radius * self.scale))
            draw.rounded_rectangle(rect, radius=rad, fill=(bg_rgba[0], bg_rgba[1], bg_rgba[2], ba))

        # Optional glow layer behind text
        if glow_enabled and glow_radius > 0.5:
            glow_img = Image.new("RGBA", (box_w, box_h), (0, 0, 0, 0))
            gdraw = ImageDraw.Draw(glow_img)
            ga = int(_clamp(255 * glow_intensity * alpha_mult, 30, 255))
            gc = (glow_rgba[0], glow_rgba[1], glow_rgba[2], ga)
            cur_y = glow_pad + pad_y
            for ln, lw, lh, ox, oy in line_boxes:
                if align == "left":
                    lx = glow_pad + pad_x - ox
                elif align == "right":
                    lx = box_w - glow_pad - pad_x - lw - ox
                else:
                    lx = (box_w - lw) // 2 - ox
                gdraw.text((lx, cur_y - oy), ln, font=font, fill=gc, stroke_width=max(2, int(round(stroke_w + 2))), stroke_fill=gc)
                cur_y += lh + line_gap
            glow_img = glow_img.filter(ImageFilter.GaussianBlur(radius=max(1.0, glow_radius * self.scale * 0.65)))
            layer = Image.alpha_composite(layer, glow_img)
            draw = ImageDraw.Draw(layer)

        # Draw crisp foreground text + stroke (+ optional karaoke highlight word)
        ta = int(_clamp(text_rgba[3] * alpha_mult, 0, 255))
        sa = int(_clamp(stroke_rgba[3] * alpha_mult, 0, 255))
        fg = (text_rgba[0], text_rgba[1], text_rgba[2], ta)
        sc = (stroke_rgba[0], stroke_rgba[1], stroke_rgba[2], sa)
        sw = max(0, int(round(stroke_w)))

        cur_y = glow_pad + pad_y
        for ln, lw, lh, ox, oy in line_boxes:
            if align == "left":
                lx = glow_pad + pad_x - ox
            elif align == "right":
                lx = box_w - glow_pad - pad_x - lw - ox
            else:
                lx = (box_w - lw) // 2 - ox

            if active_word and active_word_rgba and active_word in ln:
                # Render word-by-word to highlight active karaoke word cleanly
                words = ln.split(" ")
                wx = lx
                for idx, w in enumerate(words):
                    token = w + (" " if idx < len(words) - 1 else "")
                    is_act = (w.strip() == active_word.strip())
                    c_use = (
                        active_word_rgba[0],
                        active_word_rgba[1],
                        active_word_rgba[2],
                        int(_clamp(active_word_rgba[3] * alpha_mult, 0, 255)),
                    ) if is_act else fg
                    draw.text((wx, cur_y - oy), token, font=font, fill=c_use, stroke_width=sw, stroke_fill=sc if sw > 0 else None)
                    wbb = draw.textbbox((0, 0), token, font=font)
                    wx += max(1, wbb[2] - wbb[0])
            else:
                draw.text((lx, cur_y - oy), ln, font=font, fill=fg, stroke_width=sw, stroke_fill=sc if sw > 0 else None)
            cur_y += lh + line_gap

        paste_x = int(round(cx - box_w / 2.0))
        paste_y = int(round(cy - box_h / 2.0))
        canvas.alpha_composite(layer, (paste_x, paste_y))

    def _draw_caption_track(
        self,
        canvas: Image.Image,
        t: float,
        segments: List[Dict[str, Any]],
        style: Dict[str, Any],
        rel_x: float,
        rel_y: float,
    ) -> None:
        active_seg = None
        for s in segments:
            st = float(s.get("start") or 0.0)
            en = float(s.get("end") or 0.0)
            if st <= t <= en:
                active_seg = s
                break
        if not active_seg:
            return

        st = float(active_seg.get("start") or 0.0)
        en = float(active_seg.get("end") or st + 1.0)
        dur = max(0.1, en - st)
        local_t = max(0.0, t - st)

        anim = str(style.get("animationType") or "none").lower()
        pattern = str(style.get("animationPattern") or "wholePhrase").lower()
        text = str(active_seg.get("displayText") or active_seg.get("text") or "")

        # Letter-by-letter reveal (typewriter / graphemeSteps)
        graphemes = active_seg.get("graphemeSteps")
        if isinstance(graphemes, list) and graphemes and (
            pattern == "byletter" or "typewriter" in anim or "letter" in anim or "cipher" in anim
        ):
            idx = int(_clamp((local_t / max(0.15, dur * 0.85)) * len(graphemes), 0, len(graphemes) - 1))
            text = str(graphemes[idx])

        # Word-by-word / Karaoke active word detection
        active_word = None
        words = active_seg.get("words")
        if isinstance(words, list) and words:
            if pattern == "byword" and "karaoke" not in anim:
                revealed = [str(w.get("displayWord") or w.get("word") or "") for w in words if float(w.get("start") or 0.0) <= t]
                if revealed:
                    text = " ".join(revealed)
            if "karaoke" in anim or "highlight" in anim or "word" in anim:
                for w in words:
                    if float(w.get("start") or 0.0) <= t <= float(w.get("end") or 0.0):
                        active_word = str(w.get("displayWord") or w.get("word") or "")
                        break

        scale_m, dx, dy, alpha_m = self._compute_anim_transform(anim, local_t, dur)
        base_font_size = float(style.get("fontSize") or 24.0) * self.scale * scale_m
        font = self._resolve_font(style, int(round(base_font_size)))

        text_rgba = _argb_to_rgba(style.get("textColor") or style.get("textColorArgb"), (255, 255, 255, 255))
        text_rgba = self._apply_color_wave(
            text_rgba,
            str(style.get("colorWaveId") or "none"),
            float(style.get("colorWaveSpeed") or 1.0),
            t,
        )
        stroke_rgba = _argb_to_rgba(style.get("strokeColor") or style.get("strokeColorArgb"), (0, 0, 0, 255))
        stroke_w = float(style.get("strokeWidth") or 2.0) * self.scale * 0.65
        bg_rgba = _argb_to_rgba(style.get("backgroundColor") or style.get("backgroundColorArgb"), (0, 0, 0, 255))
        show_bg = bool(style.get("showBackgroundBox", False))
        bg_op = float(style.get("backgroundOpacity") or 0.55)
        border_rad = float(style.get("borderRadius") or 12.0)

        glow_enabled = bool(style.get("glowEnabled", False))
        glow_rgba = _argb_to_rgba(style.get("glowColor") or style.get("glowColorArgb"), (0, 229, 255, 255))
        glow_rad = float(style.get("glowRadius") or 10.0)
        glow_int = float(style.get("glowIntensity") or 0.8)
        active_rgba = _argb_to_rgba(style.get("activeWordColor") or style.get("highlightColor"), (251, 227, 95, 255))

        cx = rel_x * self.width + dx
        cy = rel_y * self.height + dy
        self._draw_styled_text_block(
            canvas=canvas,
            text=text,
            cx=cx,
            cy=cy,
            font=font,
            text_rgba=text_rgba,
            stroke_rgba=stroke_rgba,
            stroke_w=stroke_w,
            show_bg=show_bg,
            bg_rgba=bg_rgba,
            bg_opacity=bg_op,
            border_radius=border_rad,
            glow_enabled=glow_enabled,
            glow_rgba=glow_rgba,
            glow_radius=glow_rad,
            glow_intensity=glow_int,
            alpha_mult=alpha_m,
            active_word=active_word,
            active_word_rgba=active_rgba,
            align=str(style.get("textAlign") or "center").lower(),
        )

    def _draw_overlay_text(self, canvas: Image.Image, tx: Dict[str, Any], t: float) -> None:
        if not bool(tx.get("isVisibleAlways", True)):
            st = float(tx.get("startSeconds") or 0.0)
            en = float(tx.get("endSeconds") or self.duration_sec)
            if not (st <= t <= en):
                return
            local_t = t - st
            dur = max(0.1, en - st)
        else:
            local_t = t
            dur = self.duration_sec

        anim = str(tx.get("animType") or "none").lower()
        text = str(tx.get("displayText") or tx.get("text") or "")
        graphemes = tx.get("graphemeSteps")
        if isinstance(graphemes, list) and graphemes and ("typewriter" in anim or "letter" in anim):
            idx = int(_clamp((local_t / max(0.2, min(dur, 2.5))) * len(graphemes), 0, len(graphemes) - 1))
            text = str(graphemes[idx])

        scale_m, dx, dy, alpha_m = self._compute_anim_transform(anim, local_t, dur)
        font_px = float(tx.get("fontSize") or 26.0) * self.scale * scale_m
        font = self._resolve_font(tx, int(round(font_px)))

        text_rgba = _argb_to_rgba(tx.get("textColorArgb") or tx.get("textColor"), (255, 255, 255, 255))
        text_rgba = self._apply_color_wave(
            text_rgba,
            str(tx.get("colorWaveId") or "none"),
            float(tx.get("colorWaveSpeed") or 1.0),
            t,
        )
        stroke_rgba = _argb_to_rgba(tx.get("strokeColorArgb") or tx.get("strokeColor"), (0, 0, 0, 255))
        stroke_w = float(tx.get("strokeWidth") or 2.0) * self.scale * 0.65
        bg_rgba = _argb_to_rgba(tx.get("backgroundColorArgb") or tx.get("backgroundColor"), (0, 0, 0, 255))

        self._draw_styled_text_block(
            canvas=canvas,
            text=text,
            cx=float(tx.get("x") or 0.5) * self.width + dx,
            cy=float(tx.get("y") or 0.5) * self.height + dy,
            font=font,
            text_rgba=text_rgba,
            stroke_rgba=stroke_rgba,
            stroke_w=stroke_w,
            show_bg=bool(tx.get("showBackgroundBox", False)),
            bg_rgba=bg_rgba,
            bg_opacity=float(tx.get("backgroundOpacity") or 0.55),
            border_radius=float(tx.get("borderRadius") or 10.0),
            glow_enabled=bool(tx.get("glowEnabled", False)),
            glow_rgba=_argb_to_rgba(tx.get("glowColorArgb") or tx.get("glowColor"), (0, 229, 255, 255)),
            glow_radius=float(tx.get("glowRadius") or 8.0),
            glow_intensity=float(tx.get("glowIntensity") or 0.8),
            alpha_mult=alpha_m,
            align=str(tx.get("textAlign") or "center").lower(),
        )

    def _draw_shape(self, canvas: Image.Image, sh: Dict[str, Any], t: float) -> None:
        if not bool(sh.get("isVisibleAlways", True)):
            st = float(sh.get("startSeconds") or 0.0)
            en = float(sh.get("endSeconds") or self.duration_sec)
            if not (st <= t <= en):
                return
            local_t, dur = t - st, max(0.1, en - st)
        else:
            local_t, dur = t, self.duration_sec

        scale_m, dx, dy, alpha_m = self._compute_anim_transform(str(sh.get("animation") or "none"), local_t, dur)
        w = max(8, int(round(float(sh.get("widthFactor") or 0.35) * self.width * scale_m)))
        h = max(8, int(round(float(sh.get("heightFactor") or 0.16) * self.height * scale_m)))
        opacity = _clamp(float(sh.get("opacity") or 1.0) * alpha_m, 0.0, 1.0)
        if opacity <= 0.01:
            return

        fill_rgba = _argb_to_rgba(sh.get("fillColor") or sh.get("color") or sh.get("accentColor"), (99, 102, 241, 220))
        stroke_rgba = _argb_to_rgba(sh.get("strokeColor") or sh.get("borderColor"), (255, 255, 255, 255))
        stroke_w = max(0, int(round(float(sh.get("strokeWidth") or 2.0) * self.scale)))
        fill_c = (fill_rgba[0], fill_rgba[1], fill_rgba[2], int(fill_rgba[3] * opacity))
        stroke_c = (stroke_rgba[0], stroke_rgba[1], stroke_rgba[2], int(stroke_rgba[3] * opacity))

        elem_id = str(sh.get("elementId") or sh.get("shapeType") or "rect").lower()
        layer = Image.new("RGBA", (w + 16, h + 16), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        box = (8, 8, w + 8, h + 8)

        if "circle" in elem_id or "oval" in elem_id or "ring" in elem_id:
            d.ellipse(box, fill=None if "ring" in elem_id else fill_c, outline=stroke_c if (stroke_w > 0 or "ring" in elem_id) else None, width=max(stroke_w, 4 if "ring" in elem_id else 0))
        elif "star" in elem_id or "burst" in elem_id:
            pts = []
            cx0, cy0 = (w + 16) / 2.0, (h + 16) / 2.0
            rx, ry = w / 2.0, h / 2.0
            n_pts = 10
            for i in range(n_pts):
                ang = -math.pi / 2.0 + i * (math.tau / n_pts)
                rr = 1.0 if i % 2 == 0 else 0.45
                pts.append((cx0 + math.cos(ang) * rx * rr, cy0 + math.sin(ang) * ry * rr))
            d.polygon(pts, fill=fill_c, outline=stroke_c if stroke_w > 0 else None)
        elif "triangle" in elem_id or "arrow" in elem_id:
            pts = [(8 + w / 2.0, 8), (8 + w, 8 + h), (8, 8 + h)]
            d.polygon(pts, fill=fill_c, outline=stroke_c if stroke_w > 0 else None)
        elif "frame" in elem_id or "border" in elem_id:
            d.rounded_rectangle(box, radius=max(8, int(min(w, h) * 0.12)), fill=None, outline=fill_c, width=max(4, stroke_w * 2))
        else:
            rad = int(min(w, h) * (0.48 if "pill" in elem_id or "badge" in elem_id else 0.16))
            d.rounded_rectangle(box, radius=rad, fill=fill_c, outline=stroke_c if stroke_w > 0 else None, width=stroke_w)

        rot = float(sh.get("rotation") or 0.0)
        if abs(rot) > 0.01:
            layer = layer.rotate(-math.degrees(rot) if abs(rot) <= 6.3 else -rot, expand=True, resample=Image.BICUBIC)

        cx = float(sh.get("x") or 0.5) * self.width + dx
        cy = float(sh.get("y") or 0.5) * self.height + dy
        canvas.alpha_composite(layer, (int(round(cx - layer.width / 2.0)), int(round(cy - layer.height / 2.0))))

    def _draw_image_overlay(self, canvas: Image.Image, m: Dict[str, Any], t: float) -> None:
        if not bool(m.get("isVisibleAlways", True)):
            st = float(m.get("startSeconds") or 0.0)
            en = float(m.get("endSeconds") or self.duration_sec)
            if not (st <= t <= en):
                return
            local_t, dur = t - st, max(0.1, en - st)
        else:
            local_t, dur = t, self.duration_sec

        im = self._load_image_asset(str(m.get("assetKey") or ""))
        if im is None:
            return

        scale_m, dx, dy, alpha_m = self._compute_anim_transform(str(m.get("animation") or "none"), local_t, dur)
        opacity = _clamp(float(m.get("opacity") or 1.0) * alpha_m, 0.0, 1.0)
        if opacity <= 0.01:
            return

        wf = float(m.get("widthFactor") or 0.35)
        target_w = max(12, int(round(wf * self.width * scale_m)))
        aspect = im.height / max(1.0, float(im.width))
        target_h = max(12, int(round(target_w * aspect)))
        img = im.resize((target_w, target_h), Image.LANCZOS)

        if opacity < 0.99:
            r, g, b, a = img.split()
            a = a.point(lambda v: int(v * opacity))
            img = Image.merge("RGBA", (r, g, b, a))

        rot = float(m.get("rotation") or 0.0)
        if abs(rot) > 0.005:
            deg = math.degrees(rot) if abs(rot) <= 6.3 else rot
            img = img.rotate(-deg, expand=True, resample=Image.BICUBIC)

        cx = float(m.get("x") or 0.5) * self.width + dx
        cy = float(m.get("y") or 0.5) * self.height + dy
        canvas.alpha_composite(img, (int(round(cx - img.width / 2.0)), int(round(cy - img.height / 2.0))))

    def _draw_visual_effect(self, canvas: Image.Image, t: float) -> None:
        fx = self._effect_type
        inten = self._effect_intensity
        if fx in ("", "none") or inten <= 0.01:
            return

        layer = Image.new("RGBA", (self.width, self.height), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)

        if any(k in fx for k in ("snow", "bokeh", "sparkle", "star", "fire", "ember", "confetti", "bubble", "petal", "heart")):
            for p in self._particles:
                if "fire" in fx or "ember" in fx or "bubble" in fx:
                    py = (p["y"] - t * p["speed"] * 0.45) % 1.0
                    px = (p["x"] + math.sin(t * 2.0 + p["phase"]) * 0.03) % 1.0
                else:
                    py = (p["y"] + t * p["speed"] * 0.38) % 1.0
                    px = (p["x"] + math.sin(t * 1.5 + p["phase"]) * 0.025) % 1.0

                x = px * self.width
                y = py * self.height
                rad = max(2.0, p["size"] * (14.0 if "bokeh" in fx else 5.5) * self.scale * (0.6 + 0.6 * inten))
                twinkle = 0.55 + 0.45 * math.sin(t * 4.5 + p["phase"])
                alpha = int(_clamp(210 * inten * twinkle, 25, 235))

                if "fire" in fx or "ember" in fx:
                    col = (255, int(110 + 120 * p["hue"]), 25, alpha)
                elif "confetti" in fx:
                    r, g, b = colorsys.hsv_to_rgb(p["hue"], 0.9, 1.0)
                    col = (int(r * 255), int(g * 255), int(b * 255), alpha)
                elif "petal" in fx or "heart" in fx:
                    col = (255, int(130 + 60 * p["hue"]), 175, alpha)
                elif "sparkle" in fx or "star" in fx:
                    col = (255, 245, 190, alpha)
                else:
                    col = (240, 248, 255, int(alpha * (0.45 if "bokeh" in fx else 0.9)))

                d.ellipse((x - rad, y - rad, x + rad, y + rad), fill=col)

            if "bokeh" in fx:
                layer = layer.filter(ImageFilter.GaussianBlur(radius=max(2.0, 4.0 * self.scale)))

        elif "rain" in fx or "matrix" in fx:
            col = (40, 255, 110, int(180 * inten)) if "matrix" in fx else (200, 225, 255, int(150 * inten))
            for p in self._particles:
                py = (p["y"] + t * p["speed"] * 1.4) % 1.0
                px = p["x"]
                x = px * self.width
                y = py * self.height
                length = (24 + 36 * p["size"]) * self.scale
                d.line((x, y, x - (4 * self.scale if "rain" in fx else 0), y + length), fill=col, width=max(1, int(2 * self.scale)))

        elif "vhs" in fx or "scanline" in fx or "retro" in fx or "crt" in fx:
            step = max(4, int(round(6 * self.scale)))
            a = int(_clamp(75 * inten, 15, 110))
            for yy in range(0, self.height, step):
                d.line((0, yy, self.width, yy), fill=(0, 0, 0, a), width=max(1, step // 3))

        elif "neon" in fx or "frame" in fx or "border" in fx:
            pad = int(round(12 * self.scale))
            r, g, b = colorsys.hsv_to_rgb((t * 0.25) % 1.0, 0.9, 1.0)
            col = (int(r * 255), int(g * 255), int(b * 255), int(210 * inten))
            d.rounded_rectangle((pad, pad, self.width - pad, self.height - pad), radius=int(24 * self.scale), outline=col, width=max(3, int(6 * self.scale)))
            layer = layer.filter(ImageFilter.GaussianBlur(radius=max(1.0, 2.0 * self.scale)))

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
    contrast = float(grade.get("contrast") or 1.0)
    saturation = float(grade.get("saturation") or 1.0)
    warmth = float(grade.get("warmth") or 0.0)
    tint = float(grade.get("tint") or 0.0)
    vignette = float(grade.get("vignette") or 0.0)
    fade = float(grade.get("fade") or 0.0)

    if abs(brightness) > 0.01 or abs(contrast - 1.0) > 0.01 or abs(saturation - 1.0) > 0.01:
        b = _clamp(brightness, -0.6, 0.6)
        c = _clamp(contrast, 0.4, 2.2)
        s = _clamp(saturation, 0.0, 2.5)
        filters.append(f"eq=brightness={b:.3f}:contrast={c:.3f}:saturation={s:.3f}")

    if abs(warmth) > 0.02 or abs(tint) > 0.02:
        rs = _clamp(warmth * 0.28, -0.4, 0.4)
        bs = _clamp(-warmth * 0.28, -0.4, 0.4)
        gs = _clamp(tint * 0.25, -0.4, 0.4)
        filters.append(f"colorbalance=rm={rs:.3f}:gm={gs:.3f}:bm={bs:.3f}")

    if fade > 0.02:
        lift = _clamp(fade * 0.18, 0.0, 0.25)
        filters.append(f"curves=all='0/{lift:.3f} 1/1'")

    if vignette > 0.05:
        ang = _clamp(vignette * (math.pi / 3.5), 0.1, math.pi / 2.2)
        filters.append(f"vignette=angle={ang:.3f}")

    return filters


def _build_video_transform_filters(
    width: int,
    height: int,
    fit_mode: str,
    crop_l: float = 0.0,
    crop_t: float = 0.0,
    crop_r: float = 1.0,
    crop_b: float = 1.0,
    rotation_deg: int = 0,
    flip_h: bool = False,
    flip_v: bool = False,
    speed: float = 1.0,
    dim_opacity: float = 0.0,
) -> List[str]:
    vf: List[str] = []
    cl = _clamp(crop_l, 0.0, 0.95)
    ct = _clamp(crop_t, 0.0, 0.95)
    cr = _clamp(crop_r, cl + 0.05, 1.0)
    cb = _clamp(crop_b, ct + 0.05, 1.0)
    if cl > 0.002 or ct > 0.002 or cr < 0.998 or cb < 0.998:
        cw = cr - cl
        ch = cb - ct
        vf.append(f"crop=iw*{cw:.5f}:ih*{ch:.5f}:iw*{cl:.5f}:ih*{ct:.5f}")

    rot = int(rotation_deg) % 360
    if rot == 90:
        vf.append("transpose=1")
    elif rot == 180:
        vf.append("transpose=1,transpose=1")
    elif rot == 270:
        vf.append("transpose=2")

    if flip_h:
        vf.append("hflip")
    if flip_v:
        vf.append("vflip")

    spd = _clamp(float(speed or 1.0), 0.25, 4.0)
    if abs(spd - 1.0) > 0.01:
        vf.append(f"setpts=PTS/{spd:.5f}")

    if str(fit_mode).lower() in ("cover", "fill", "crop"):
        vf.append(f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height}")
    else:
        vf.append(f"scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black")

    if dim_opacity > 0.01:
        dim = _clamp(dim_opacity, 0.0, 0.85)
        vf.append(f"eq=brightness={-dim * 0.45:.3f}:contrast={1.0 - dim * 0.2:.3f}")

    vf.append("setsar=1")
    return vf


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
    dim_opacity = float(manifest.get("dimOpacity") or 0.30)

    encoder, gpu_label = detect_gpu_and_encoder(ffmpeg_bin)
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

    # Refine duration if manifest duration was 0
    if duration_sec <= 0.6:
        for cand in (audio_path, video_path):
            d = _probe_duration(cand, ffprobe_bin)
            if d > duration_sec:
                duration_sec = d
        if duration_sec <= 0.6:
            duration_sec = 10.0

    work_dir = tempfile.mkdtemp(prefix="ss_cloud_burn_")
    try:
        ffmpeg_inputs: List[str] = []
        filter_parts: List[str] = []
        audio_labels: List[str] = []
        input_idx = 0

        def add_input(args: List[str]) -> int:
            nonlocal input_idx
            ffmpeg_inputs.extend(args)
            idx = input_idx
            input_idx += 1
            return idx

        # ------------------------------------------------------------------
        # 1. Build Base Video Stream -> [vbase]
        # ------------------------------------------------------------------
        valid_bg_segs = [
            s for s in bg_segments
            if asset_paths.get(str(s.get("assetKey") or "")) and os.path.exists(asset_paths[str(s.get("assetKey") or "")])
        ]
        valid_tl_clips = [
            c for c in timeline_clips
            if asset_paths.get(str(c.get("assetKey") or "")) and os.path.exists(asset_paths[str(c.get("assetKey") or "")])
        ]

        if valid_bg_segs:
            seg_v_labels = []
            for idx_s, seg in enumerate(valid_bg_segs):
                p = asset_paths[str(seg["assetKey"])]
                trim_s = max(0.0, float(seg.get("trimStartMs") or 0) / 1000.0)
                trim_e = float(seg.get("trimEndMs") or 0) / 1000.0
                spd = _clamp(float(seg.get("speed") or 1.0), 0.25, 4.0)
                loop_v = bool(seg.get("loopVideo", True))
                seg_dur_ms = float(seg.get("durationMs") or 0)
                seg_dur = seg_dur_ms / 1000.0 if seg_dur_ms > 100 else (
                    max(0.2, (trim_e - trim_s) / spd) if trim_e > trim_s else duration_sec / max(1, len(valid_bg_segs))
                )

                in_args: List[str] = []
                if loop_v:
                    in_args.extend(["-stream_loop", "-1"])
                if trim_s > 0.01:
                    in_args.extend(["-ss", f"{trim_s:.3f}"])
                if trim_e > trim_s and not loop_v:
                    in_args.extend(["-t", f"{trim_e - trim_s:.3f}"])
                in_args.extend(["-i", p])
                ii = add_input(in_args)

                v_chain = _build_video_transform_filters(
                    width=width,
                    height=height,
                    fit_mode=fit_mode,
                    crop_l=float(seg.get("cropLeft") or 0.0),
                    crop_t=float(seg.get("cropTop") or 0.0),
                    crop_r=float(seg.get("cropRight") if seg.get("cropRight") is not None else 1.0),
                    crop_b=float(seg.get("cropBottom") if seg.get("cropBottom") is not None else 1.0),
                    rotation_deg=int(seg.get("rotationDegrees") or 0),
                    flip_h=bool(seg.get("flipHorizontal", False)),
                    flip_v=bool(seg.get("flipVertical", False)),
                    speed=spd,
                    dim_opacity=float(seg.get("dimOpacity") if seg.get("dimOpacity") is not None else dim_opacity),
                )
                v_chain.append(f"fps={fps},trim=duration={seg_dur:.3f},setpts=PTS-STARTPTS")
                lbl = f"bgv{idx_s}"
                filter_parts.append(f"[{ii}:v]{','.join(v_chain)}[{lbl}]")
                seg_v_labels.append(f"[{lbl}]")

                # Background video audio (respect volume & mute!)
                vol = float(seg.get("volume") if seg.get("volume") is not None else 0.0)
                muted = bool(seg.get("isMuted", vol <= 0.001))
                if not muted and vol > 0.01 and _has_audio_stream(p, ffprobe_bin):
                    tl_start_ms = max(0, int(seg.get("timelineStartMs") or 0))
                    a_chain = [
                        f"atrim=duration={seg_dur * spd:.3f}",
                        "asetpts=PTS-STARTPTS",
                        _atempo_chain(spd),
                        f"volume={vol:.3f}",
                    ]
                    if tl_start_ms > 0:
                        a_chain.append(f"adelay={tl_start_ms}|{tl_start_ms}")
                    a_lbl = f"bga{idx_s}"
                    filter_parts.append(f"[{ii}:a]{','.join(a_chain)}[{a_lbl}]")
                    audio_labels.append(f"[{a_lbl}]")

            if len(seg_v_labels) == 1:
                filter_parts.append(f"{seg_v_labels[0]}trim=duration={duration_sec:.3f},setpts=PTS-STARTPTS[vbase]")
            else:
                filter_parts.append(
                    f"{''.join(seg_v_labels)}concat=n={len(seg_v_labels)}:v=1:a=0,trim=duration={duration_sec:.3f},setpts=PTS-STARTPTS[vbase]"
                )

        elif valid_tl_clips:
            clip_v_labels = []
            for idx_c, clip in enumerate(valid_tl_clips):
                p = asset_paths[str(clip["assetKey"])]
                trim_s = max(0.0, float(clip.get("trimStartMs") or 0) / 1000.0)
                trim_e = float(clip.get("trimEndMs") or 0) / 1000.0
                spd = _clamp(float(clip.get("speed") or 1.0), 0.25, 4.0)
                in_args = []
                if trim_s > 0.01:
                    in_args.extend(["-ss", f"{trim_s:.3f}"])
                if trim_e > trim_s:
                    in_args.extend(["-t", f"{trim_e - trim_s:.3f}"])
                in_args.extend(["-i", p])
                ii = add_input(in_args)

                v_chain = _build_video_transform_filters(
                    width=width,
                    height=height,
                    fit_mode=fit_mode,
                    crop_l=float(clip.get("cropLeft") or 0.0),
                    crop_t=float(clip.get("cropTop") or 0.0),
                    crop_r=float(clip.get("cropRight") if clip.get("cropRight") is not None else 1.0),
                    crop_b=float(clip.get("cropBottom") if clip.get("cropBottom") is not None else 1.0),
                    rotation_deg=int(clip.get("rotationDegrees") or 0),
                    flip_h=bool(clip.get("flipHorizontal", False)),
                    flip_v=bool(clip.get("flipVertical", False)),
                    speed=spd,
                )
                v_chain.append(f"fps={fps},setpts=PTS-STARTPTS")
                lbl = f"tlv{idx_c}"
                filter_parts.append(f"[{ii}:v]{','.join(v_chain)}[{lbl}]")
                clip_v_labels.append(f"[{lbl}]")

                vol = float(clip.get("volume") if clip.get("volume") is not None else 1.0)
                muted = bool(clip.get("isMuted", False))
                if not muted and vol > 0.01 and _has_audio_stream(p, ffprobe_bin):
                    tl_start_ms = max(0, int(clip.get("timelineStartMs") or 0))
                    a_chain = ["asetpts=PTS-STARTPTS", _atempo_chain(spd), f"volume={vol:.3f}"]
                    if tl_start_ms > 0:
                        a_chain.append(f"adelay={tl_start_ms}|{tl_start_ms}")
                    a_lbl = f"tla{idx_c}"
                    filter_parts.append(f"[{ii}:a]{','.join(a_chain)}[{a_lbl}]")
                    audio_labels.append(f"[{a_lbl}]")

            if len(clip_v_labels) == 1:
                filter_parts.append(f"{clip_v_labels[0]}trim=duration={duration_sec:.3f},setpts=PTS-STARTPTS[vbase]")
            else:
                filter_parts.append(
                    f"{''.join(clip_v_labels)}concat=n={len(clip_v_labels)}:v=1:a=0,trim=duration={duration_sec:.3f},setpts=PTS-STARTPTS[vbase]"
                )

        elif video_path and os.path.exists(video_path) and mode in ("video", "audio_video_bg"):
            loop_bg = mode == "audio_video_bg"
            in_args = (["-stream_loop", "-1"] if loop_bg else []) + ["-i", video_path]
            ii = add_input(in_args)
            v_chain = _build_video_transform_filters(
                width=width,
                height=height,
                fit_mode=fit_mode,
                dim_opacity=dim_opacity if loop_bg else 0.0,
            )
            v_chain.append(f"fps={fps},trim=duration={duration_sec:.3f},setpts=PTS-STARTPTS")
            filter_parts.append(f"[{ii}:v]{','.join(v_chain)}[vbase]")
            if not loop_bg and not audio_path and _has_audio_stream(video_path, ffprobe_bin):
                filter_parts.append(f"[{ii}:a]atrim=duration={duration_sec:.3f},asetpts=PTS-STARTPTS[amain]")
                audio_labels.append("[amain]")

        elif image_paths:
            per_img = duration_sec / max(1, len(image_paths))
            img_labels = []
            for idx_i, ip in enumerate(image_paths):
                ii = add_input(["-loop", "1", "-t", f"{per_img:.3f}", "-i", ip])
                v_chain = _build_video_transform_filters(
                    width=width,
                    height=height,
                    fit_mode="cover",
                    dim_opacity=dim_opacity,
                )
                v_chain.append(f"fps={fps},setpts=PTS-STARTPTS")
                lbl = f"bgimg{idx_i}"
                filter_parts.append(f"[{ii}:v]{','.join(v_chain)}[{lbl}]")
                img_labels.append(f"[{lbl}]")
            if len(img_labels) == 1:
                filter_parts.append(f"{img_labels[0]}trim=duration={duration_sec:.3f},setpts=PTS-STARTPTS[vbase]")
            else:
                filter_parts.append(
                    f"{''.join(img_labels)}concat=n={len(img_labels)}:v=1:a=0,trim=duration={duration_sec:.3f},setpts=PTS-STARTPTS[vbase]"
                )
        else:
            grad_png = os.path.join(work_dir, "gradient_bg.png")
            _create_gradient_image(width, height, manifest.get("gradientColors") or [], dim_opacity, grad_png)
            ii = add_input(["-loop", "1", "-t", f"{duration_sec:.3f}", "-i", grad_png])
            filter_parts.append(f"[{ii}:v]fps={fps},setsar=1,setpts=PTS-STARTPTS[vbase]")

        # ------------------------------------------------------------------
        # 2. Apply Color Grade to [vbase] -> [vcur]
        # ------------------------------------------------------------------
        cur_v = "vbase"
        grade_filters = _build_color_grade_filters(color_grade)
        if grade_filters:
            filter_parts.append(f"[{cur_v}]{','.join(grade_filters)}[vgraded]")
            cur_v = "vgraded"

        # ------------------------------------------------------------------
        # 3. Composite Multi-Video PIP Overlays
        # ------------------------------------------------------------------
        pip_items = [
            m for m in (scene_spec.get("overlayMediaItems") or [])
            if str(m.get("mediaType") or "image").lower() == "video"
            and asset_paths.get(str(m.get("assetKey") or ""))
            and os.path.exists(asset_paths[str(m.get("assetKey") or "")])
        ]
        for idx_p, pip in enumerate(pip_items):
            p = asset_paths[str(pip["assetKey"])]
            trim_s = max(0.0, float(pip.get("trimStartMs") or 0) / 1000.0)
            trim_e = float(pip.get("trimEndMs") or 0) / 1000.0
            spd = _clamp(float(pip.get("speed") or 1.0), 0.25, 4.0)
            loop_p = bool(pip.get("loopVideo", True))
            start_s = 0.0 if bool(pip.get("isVisibleAlways", True)) else max(0.0, float(pip.get("startSeconds") or 0.0))
            end_s = duration_sec if bool(pip.get("isVisibleAlways", True)) else max(start_s + 0.1, float(pip.get("endSeconds") or duration_sec))

            in_args = []
            if loop_p:
                in_args.extend(["-stream_loop", "-1"])
            if trim_s > 0.01:
                in_args.extend(["-ss", f"{trim_s:.3f}"])
            if trim_e > trim_s and not loop_p:
                in_args.extend(["-t", f"{trim_e - trim_s:.3f}"])
            in_args.extend(["-i", p])
            ii = add_input(in_args)

            pip_w = max(24, int(round(float(pip.get("widthFactor") or 0.35) * width / 2.0)) * 2)
            p_filters: List[str] = ["format=rgba"]
            cl = _clamp(float(pip.get("cropLeft") or 0.0), 0.0, 0.95)
            ct = _clamp(float(pip.get("cropTop") or 0.0), 0.0, 0.95)
            cr = _clamp(float(pip.get("cropRight") if pip.get("cropRight") is not None else 1.0), cl + 0.05, 1.0)
            cb = _clamp(float(pip.get("cropBottom") if pip.get("cropBottom") is not None else 1.0), ct + 0.05, 1.0)
            if cl > 0.002 or ct > 0.002 or cr < 0.998 or cb < 0.998:
                p_filters.append(f"crop=iw*{cr - cl:.5f}:ih*{cb - ct:.5f}:iw*{cl:.5f}:ih*{ct:.5f}")
            if abs(spd - 1.0) > 0.01:
                p_filters.append(f"setpts=PTS/{spd:.5f}")
            p_filters.append(f"scale={pip_w}:-2")

            if bool(pip.get("chromaKeyEnabled", False)):
                ck_col = _rgb_hex(_argb_to_rgba(pip.get("chromaKeyColor"), (0, 255, 0, 255)))
                ck_tol = _clamp(float(pip.get("chromaKeyTolerance") or 0.25), 0.05, 0.75)
                p_filters.append(f"colorkey={ck_col}:{ck_tol:.3f}:0.08")

            op = _clamp(float(pip.get("opacity") or 1.0), 0.0, 1.0)
            if op < 0.99:
                p_filters.append(f"colorchannelmixer=aa={op:.3f}")

            rot = float(pip.get("rotation") or 0.0)
            if abs(rot) > 0.005:
                rad = rot if abs(rot) <= 6.3 else math.radians(rot)
                p_filters.append(f"rotate={rad:.5f}:c=none:ow=rotw({rad:.5f}):oh=roth({rad:.5f})")

            p_filters.append(f"fps={fps},setpts=PTS+{start_s:.3f}/TB")
            plbl = f"pipv{idx_p}"
            filter_parts.append(f"[{ii}:v]{','.join(p_filters)}[{plbl}]")

            nx = float(pip.get("x") or 0.5)
            ny = float(pip.get("y") or 0.5)
            next_v = f"vpip{idx_p}"
            filter_parts.append(
                f"[{cur_v}][{plbl}]overlay=x={nx:.5f}*W-w/2:y={ny:.5f}*H-h/2"
                f":enable='between(t,{start_s:.3f},{end_s:.3f})':shortest=0:eof_action=pass[{next_v}]"
            )
            cur_v = next_v

            # Optional PIP video audio
            vol = float(pip.get("volume") if pip.get("volume") is not None else 0.0)
            muted = bool(pip.get("isMuted", vol <= 0.001))
            if not muted and vol > 0.01 and _has_audio_stream(p, ffprobe_bin):
                delay_ms = max(0, int(round(start_s * 1000)))
                a_chain = [
                    f"atrim=duration={max(0.1, (end_s - start_s) * spd):.3f}",
                    "asetpts=PTS-STARTPTS",
                    _atempo_chain(spd),
                    f"volume={vol:.3f}",
                ]
                if delay_ms > 0:
                    a_chain.append(f"adelay={delay_ms}|{delay_ms}")
                albl = f"pipa{idx_p}"
                filter_parts.append(f"[{ii}:a]{','.join(a_chain)}[{albl}]")
                audio_labels.append(f"[{albl}]")

        # ------------------------------------------------------------------
        # 4. Primary Audio & Audio Studio Extra Tracks
        # ------------------------------------------------------------------
        if audio_path and os.path.exists(audio_path):
            ii = add_input(["-i", audio_path])
            filter_parts.append(f"[{ii}:a]atrim=duration={duration_sec:.3f},asetpts=PTS-STARTPTS[aprim]")
            audio_labels.append("[aprim]")

        for idx_ac, aclip in enumerate(audio_mix_spec.get("clips") or []):
            if not isinstance(aclip, dict):
                continue
            if not bool(aclip.get("isVisible", True)):
                continue
            fx = aclip.get("fx") if isinstance(aclip.get("fx"), dict) else {}
            if bool(fx.get("isMuted", False)):
                continue
            ap = asset_paths.get(str(aclip.get("assetKey") or ""), "")
            if not ap or not os.path.exists(ap):
                continue
            trim_s = max(0.0, float(aclip.get("trimStartSeconds") or 0.0))
            trim_e = float(aclip.get("trimEndSeconds") or 0.0)
            tl_start_ms = max(0, int(round(float(aclip.get("timelineStartSeconds") or 0.0) * 1000)))
            vol = _clamp(float(fx.get("volume") if fx.get("volume") is not None else 1.0), 0.0, 2.5)
            spd = _clamp(float(fx.get("speed") if fx.get("speed") is not None else 1.0), 0.5, 2.0)

            in_args = []
            if trim_s > 0.01:
                in_args.extend(["-ss", f"{trim_s:.3f}"])
            if trim_e > trim_s:
                in_args.extend(["-t", f"{trim_e - trim_s:.3f}"])
            in_args.extend(["-i", ap])
            ii = add_input(in_args)

            a_chain = ["asetpts=PTS-STARTPTS", _atempo_chain(spd), f"volume={vol:.3f}"]
            fade_in = float(fx.get("fadeInSeconds") or 0.0)
            fade_out = float(fx.get("fadeOutSeconds") or 0.0)
            if fade_in > 0.05:
                a_chain.append(f"afade=t=in:st=0:d={fade_in:.2f}")
            if fade_out > 0.05 and trim_e > trim_s:
                out_st = max(0.0, ((trim_e - trim_s) / spd) - fade_out)
                a_chain.append(f"afade=t=out:st={out_st:.2f}:d={fade_out:.2f}")
            if tl_start_ms > 0:
                a_chain.append(f"adelay={tl_start_ms}|{tl_start_ms}")
            albl = f"asclip{idx_ac}"
            filter_parts.append(f"[{ii}:a]{','.join(a_chain)}[{albl}]")
            audio_labels.append(f"[{albl}]")

        # ------------------------------------------------------------------
        # 5. Optional Piped RGBA Overlay Stream (Sinhala Captions, Shapes, Images, FX)
        # ------------------------------------------------------------------
        overlay_renderer = OverlayFrameRenderer(
            width=width,
            height=height,
            scene_spec=scene_spec,
            asset_paths=asset_paths,
            duration_sec=duration_sec,
        )
        use_overlay_pipe = overlay_renderer.has_any_overlay_content()
        pipe_idx = -1
        if use_overlay_pipe:
            pipe_idx = add_input([
                "-f", "rawvideo",
                "-pix_fmt", "rgba",
                "-s", f"{width}x{height}",
                "-r", str(fps),
                "-i", "pipe:0",
            ])
            filter_parts.append(f"[{cur_v}][{pipe_idx}:v]overlay=0:0:shortest=1[vfinal]")
            cur_v = "vfinal"
        else:
            filter_parts.append(f"[{cur_v}]null[vfinal]")
            cur_v = "vfinal"

        # Audio mix output label
        has_audio_out = (not is_gif) and len(audio_labels) > 0
        if has_audio_out:
            if len(audio_labels) == 1:
                filter_parts.append(f"{audio_labels[0]}atrim=duration={duration_sec:.3f},asetpts=PTS-STARTPTS[afinal]")
            else:
                filter_parts.append(
                    f"{''.join(audio_labels)}amix=inputs={len(audio_labels)}:duration=longest:dropout_transition=2:normalize=0,"
                    f"alimiter=limit=0.95,atrim=duration={duration_sec:.3f},asetpts=PTS-STARTPTS[afinal]"
                )

        # ------------------------------------------------------------------
        # 6. Build FFmpeg Output Arguments (NVENC GPU / libx264 / GIF)
        # ------------------------------------------------------------------
        target_out = output_path
        if is_gif:
            # Render clean intermediate MP4 first if needed, or direct palettegen/paletteuse
            filter_parts.append(
                f"[{cur_v}]split[s0][s1];[s0]palettegen=max_colors=256:stats_mode=diff[pal];"
                f"[s1][pal]paletteuse=dither=bayer:bayer_scale=3[vgif]"
            )
            map_v = "[vgif]"
        else:
            map_v = f"[{cur_v}]"

        filter_graph = ";".join(filter_parts)

        cmd = [
            ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "warning",
            *ffmpeg_inputs,
            "-filter_complex", filter_graph,
            "-map", map_v,
        ]

        if is_gif:
            cmd.extend(["-t", f"{duration_sec:.3f}", target_out])
        else:
            if has_audio_out:
                cmd.extend(["-map", "[afinal]", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"])
            else:
                cmd.append("-an")

            if encoder == "h264_nvenc":
                cq = "19" if quality_mode == "ultra" else ("22" if quality_mode == "high" else "25")
                cmd.extend([
                    "-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", cq,
                    "-pix_fmt", "yuv420p", "-r", str(fps), "-t", f"{duration_sec:.3f}",
                    "-movflags", "+faststart", target_out,
                ])
            elif encoder in ("h264_qsv", "h264_amf"):
                cmd.extend([
                    "-c:v", encoder, "-b:v", "8M" if quality_mode == "ultra" else "5M",
                    "-pix_fmt", "yuv420p", "-r", str(fps), "-t", f"{duration_sec:.3f}",
                    "-movflags", "+faststart", target_out,
                ])
            else:
                crf = "18" if quality_mode == "ultra" else ("21" if quality_mode == "high" else "24")
                preset = "fast" if quality_mode == "ultra" else "veryfast"
                cmd.extend([
                    "-c:v", "libx264", "-preset", preset, "-crf", crf,
                    "-pix_fmt", "yuv420p", "-r", str(fps), "-t", f"{duration_sec:.3f}",
                    "-movflags", "+faststart", target_out,
                ])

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
                # Poll FFmpeg while running without overlay pipe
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
            "elapsedSec": elapsed_sec,
        }
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
