"""
Charts drawn as SVG (scalable vector graphics) with plain Python strings.

Each function returns SVG text. The same SVG is saved to outputs/charts/
for the report and embedded in the dashboard page.
"""
import math
import os
from html import escape

import config

FONT = "Segoe UI, Helvetica, Arial, sans-serif"
INK = "#1f2937"
MUTED = "#6b7280"
GRID = "#e5e7eb"
COLOURS = ["#2563eb", "#f59e0b", "#10b981", "#ef4444", "#8b5cf6", "#0ea5e9", "#84cc16", "#ec4899"]


def _nice_ticks(vmax, n=5):
    if vmax <= 0:
        return [0, 1]
    raw = vmax / n
    mag = 10 ** math.floor(math.log10(raw))
    step = min((m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw), default=10 * mag)
    ticks, t = [], 0.0
    while t < vmax + step * 0.999:
        ticks.append(t)
        t += step
    return ticks


def short_number(v):
    a = abs(v)
    if a >= 1e9:
        return f"{v / 1e9:.1f}B"
    if a >= 1e6:
        return f"{v / 1e6:.1f}M"
    if a >= 1e3:
        return f"{v / 1e3:.0f}K"
    if a == int(a):
        return f"{int(v)}"
    return f"{v:.2f}"


def _svg(width, height, body, title):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'width="100%" role="img" aria-label="{escape(title)}" '
            f'style="font-family:{FONT};max-width:{width}px">'
            f'<rect width="{width}" height="{height}" fill="#ffffff"/>'
            f'<text x="16" y="26" font-size="15" font-weight="600" fill="{INK}">{escape(title)}</text>'
            f'{body}</svg>')


def line_chart(labels, values, title, y_label="", fmt=short_number, width=760, height=340,
               label_every=1, colour=COLOURS[0], show_points=True):
    left, right, top, bottom = 64, 20, 48, 56
    pw, ph = width - left - right, height - top - bottom
    ticks = _nice_ticks(max(values) if values else 1)
    vmax = ticks[-1]
    n = len(values)
    x = lambda i: left + (pw * i / (n - 1) if n > 1 else pw / 2)
    y = lambda v: top + ph - ph * v / vmax
    body = []
    for t in ticks:
        body.append(f'<line x1="{left}" x2="{left + pw}" y1="{y(t):.1f}" y2="{y(t):.1f}" stroke="{GRID}"/>')
        body.append(f'<text x="{left - 8}" y="{y(t) + 4:.1f}" font-size="11" fill="{MUTED}" '
                    f'text-anchor="end">{fmt(t)}</text>')
    pts = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(values))
    body.append(f'<polyline points="{pts}" fill="none" stroke="{colour}" stroke-width="2.5"/>')
    for i, v in enumerate(values):
        if show_points:
            body.append(f'<circle cx="{x(i):.1f}" cy="{y(v):.1f}" r="3.5" fill="{colour}">'
                        f'<title>{escape(str(labels[i]))}: {fmt(v)}</title></circle>')
        if i % label_every == 0 or i == n - 1:
            body.append(f'<text x="{x(i):.1f}" y="{top + ph + 18}" font-size="11" fill="{MUTED}" '
                        f'text-anchor="middle">{escape(str(labels[i]))}</text>')
    if y_label:
        body.append(f'<text x="16" y="{top + ph / 2}" font-size="11" fill="{MUTED}" '
                    f'transform="rotate(-90 16 {top + ph / 2})" text-anchor="middle">{escape(y_label)}</text>')
    return _svg(width, height, "".join(body), title)


def bar_chart_h(labels, values, title, fmt=short_number, width=760, bar_h=24, colour=COLOURS[0],
                label_width=300):
    top, right, gap = 44, 70, 8
    height = top + len(values) * (bar_h + gap) + 16
    pw = width - label_width - right
    vmax = max(values) if values else 1
    body = []
    for i, (lab, v) in enumerate(zip(labels, values)):
        yy = top + i * (bar_h + gap)
        w = pw * v / vmax if vmax else 0
        text = lab if len(lab) <= 42 else lab[:40] + "…"
        body.append(f'<text x="{label_width - 8}" y="{yy + bar_h * 0.68:.1f}" font-size="12" fill="{INK}" '
                    f'text-anchor="end">{escape(text)}</text>')
        body.append(f'<rect x="{label_width}" y="{yy}" width="{w:.1f}" height="{bar_h}" rx="3" fill="{colour}">'
                    f'<title>{escape(lab)}: {fmt(v)}</title></rect>')
        body.append(f'<text x="{label_width + w + 6:.1f}" y="{yy + bar_h * 0.68:.1f}" font-size="12" '
                    f'fill="{MUTED}">{fmt(v)}</text>')
    return _svg(width, height, "".join(body), title)


def grouped_columns(categories, series, title, fmt=short_number, width=760, height=360):
    """series: list of (name, values) drawn side by side for each category."""
    left, right, top, bottom = 64, 20, 64, 60
    pw, ph = width - left - right, height - top - bottom
    vmax = max(max(vals) for _, vals in series) if series else 1
    ticks = _nice_ticks(vmax)
    vmax = ticks[-1]
    y = lambda v: top + ph - ph * v / vmax
    group_w = pw / len(categories)
    bar_w = group_w * 0.7 / len(series)
    body = []
    for t in ticks:
        body.append(f'<line x1="{left}" x2="{left + pw}" y1="{y(t):.1f}" y2="{y(t):.1f}" stroke="{GRID}"/>')
        body.append(f'<text x="{left - 8}" y="{y(t) + 4:.1f}" font-size="11" fill="{MUTED}" '
                    f'text-anchor="end">{fmt(t)}</text>')
    for ci, cat in enumerate(categories):
        gx = left + ci * group_w + group_w * 0.15
        for si, (name, vals) in enumerate(series):
            v = vals[ci]
            bx = gx + si * bar_w
            body.append(f'<rect x="{bx:.1f}" y="{y(v):.1f}" width="{bar_w - 2:.1f}" '
                        f'height="{top + ph - y(v):.1f}" rx="2" fill="{COLOURS[si % len(COLOURS)]}">'
                        f'<title>{escape(cat)} – {escape(name)}: {fmt(v)}</title></rect>')
            body.append(f'<text x="{bx + bar_w / 2 - 1:.1f}" y="{y(v) - 4:.1f}" font-size="10" '
                        f'fill="{MUTED}" text-anchor="middle">{fmt(v)}</text>')
        body.append(f'<text x="{left + ci * group_w + group_w / 2:.1f}" y="{top + ph + 18}" font-size="12" '
                    f'fill="{INK}" text-anchor="middle">{escape(cat)}</text>')
    lx = left
    for si, (name, _) in enumerate(series):
        body.append(f'<rect x="{lx}" y="38" width="12" height="12" rx="2" fill="{COLOURS[si % len(COLOURS)]}"/>')
        body.append(f'<text x="{lx + 18}" y="48" font-size="12" fill="{INK}">{escape(name)}</text>')
        lx += 30 + 7 * len(name)
    return _svg(width, height, "".join(body), title)


def save(svg, name):
    path = os.path.join(config.CHART_DIR, name)
    with open(path, "w", encoding="utf-8") as f:
        f.write(svg)
    return path
