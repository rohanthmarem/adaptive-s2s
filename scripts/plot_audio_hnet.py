from __future__ import annotations

import html
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from adaptive_s2s.audio_hnet import TICK_SECONDS

PALETTE = (
    "rgba(99, 102, 241, 0.24)",
    "rgba(34, 197, 94, 0.22)",
    "rgba(245, 158, 11, 0.22)",
    "rgba(236, 72, 153, 0.22)",
    "rgba(6, 182, 212, 0.22)",
)


def _polyline(values: Sequence[float], x_scale: float, y_top: float, height: float, vmax: float) -> str:
    if not values:
        return ""
    denom = max(vmax, 1e-6)
    pts = []
    for i, val in enumerate(values):
        x = (i + 0.5) * x_scale
        y = y_top + height * (1.0 - min(max(float(val) / denom, 0.0), 1.0))
        pts.append(f"{x:.1f},{y:.1f}")
    return " ".join(pts)


def render_boundary_comparison_html(
    *,
    title: str,
    transcript: str,
    energy: Sequence[float],
    uniform_spans: Sequence[tuple[int, int]],
    hnet_spans: Sequence[tuple[int, int]],
    hnet_probs: Sequence[float],
) -> str:
    num_ticks = max(len(energy), len(hnet_probs), 1)
    width = 860.0
    x_scale = width / num_ticks
    dur_s = num_ticks * TICK_SECONDS

    def track_svg(spans: Sequence[tuple[int, int]], probs: Sequence[float] | None, label: str) -> str:
        rects = []
        lines = []
        for idx, (s, e) in enumerate(spans):
            x = s * x_scale
            w = max(1.0, (e - s) * x_scale)
            fill = PALETTE[idx % len(PALETTE)]
            rects.append(f'<rect x="{x:.1f}" y="22" width="{w:.1f}" height="86" fill="{fill}" />')
            lines.append(
                f'<line x1="{x:.1f}" y1="22" x2="{x:.1f}" y2="108" stroke="rgba(255,255,255,0.45)" stroke-width="1" />'
            )
        energy_max = float(np.max(energy)) if len(energy) else 1.0
        e_pts = _polyline(energy, x_scale, 28.0, 74.0, energy_max)
        p_svg = ""
        if probs is not None:
            p_pts = _polyline(probs, x_scale, 28.0, 74.0, 1.0)
            p_svg = (
                f'<line x1="0" y1="{28.0 + 37.0:.1f}" x2="{width:.1f}" y2="{28.0 + 37.0:.1f}" '
                'stroke="rgba(245,158,11,0.55)" stroke-dasharray="4 4" stroke-width="1" />'
                f'<polyline fill="none" stroke="#f59e0b" stroke-width="2" points="{p_pts}" />'
            )
        rate = len(spans) / max(dur_s, 1e-6)
        return (
            f'<div class="track">'
            f'<div class="track-head"><strong>{html.escape(label)}</strong>'
            f"<span>{len(spans)} chunks · {rate:.2f} chunks/s · {dur_s:.2f}s</span></div>"
            f'<svg viewBox="0 0 {width:.0f} 120" preserveAspectRatio="none">'
            f'<rect x="0" y="22" width="{width:.0f}" height="86" fill="#0d1017" rx="6" />'
            + "".join(rects)
            + "".join(lines)
            + f'<polyline fill="none" stroke="#38bdf8" stroke-width="1.8" points="{e_pts}" />'
            + p_svg
            + "</svg></div>"
        )

    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8' />"
        f"<title>{html.escape(title)}</title>"
        "<style>"
        "body{margin:0;padding:24px;background:#0f1115;color:#eef1f7;font-family:-apple-system,BlinkMacSystemFont,sans-serif}"
        ".box{max-width:920px;margin:0 auto}"
        "h1{font-size:20px;margin:0 0 6px}"
        ".sub{color:#98a2b3;font-size:14px;margin:0 0 18px}"
        ".track{background:#171a21;border:1px solid #272c38;border-radius:12px;padding:14px 16px;margin-bottom:14px}"
        ".track-head{display:flex;justify-content:space-between;font-size:13px;margin-bottom:8px;color:#cbd5e1}"
        "svg{width:100%;height:120px;display:block}"
        ".legend{font-size:12px;color:#98a2b3;display:flex;gap:16px}"
        "</style></head><body><div class='box'>"
        f"<h1>{html.escape(title)}</h1>"
        f"<p class='sub'>Transcript: &ldquo;{html.escape(transcript)}&rdquo;</p>"
        + track_svg(uniform_spans, None, "Uniform 320 ms Chunker (Baseline)")
        + track_svg(hnet_spans, hnet_probs, "Causal Audio H-Net Dynamic Chunker")
        + "<div class='legend'><span>Blue line: RMS energy</span>"
        "<span>Amber line: H-Net boundary probability p_t (dashed = 0.5)</span>"
        "<span>Colored bands: emitted audio chunks</span></div>"
        "</div></body></html>"
    )


def save_boundary_comparison_html(
    out_path: Path,
    *,
    title: str,
    transcript: str,
    energy: Sequence[float],
    uniform_spans: Sequence[tuple[int, int]],
    hnet_spans: Sequence[tuple[int, int]],
    hnet_probs: Sequence[float],
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        render_boundary_comparison_html(
            title=title,
            transcript=transcript,
            energy=energy,
            uniform_spans=uniform_spans,
            hnet_spans=hnet_spans,
            hnet_probs=hnet_probs,
        )
    )
    return out_path
