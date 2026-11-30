"""High-resolution Pillow-based scientific plotting for OpenLoop.

Uses 2x supersampling with Lanczos downsampling and Windows TrueType fonts
(`arial.ttf` / `arialbd.ttf`, falling back to Pillow's default font) so figures
render deterministically even in environments where matplotlib's C extensions
(e.g., `ft2font`) are blocked by system policy.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load Arial TrueType font at `size` px, with safe fallback."""
    candidates = (
        ["C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/segoeuib.ttf"]
        if bold
        else ["C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/segoeui.ttf"]
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default(size=size)


def _nice_ticks(vmin: float, vmax: float, count: int = 5) -> np.ndarray:
    """Return clean linearly spaced ticks inside `[vmin, vmax]`."""
    return np.linspace(vmin, vmax, count)


def _format_num(val: float, log_mode: bool = False) -> str:
    """Format axis tick labels concisely."""
    if log_mode:
        exp = np.log10(val)
        if abs(exp - round(exp)) < 0.08:
            return f"1e{int(round(exp))}"
        return f"{val:.1e}"
    if abs(val) >= 100 or (abs(val) > 0 and abs(val) < 0.01):
        return f"{val:.0f}" if abs(val) >= 10 else f"{val:.2e}"
    if abs(val - round(val)) < 1e-6:
        return f"{int(round(val))}"
    if abs(vmax_step := abs(val)) < 1.0:
        return f"{val:.2f}".rstrip("0").rstrip(".")
    _ = vmax_step
    return f"{val:.1f}".rstrip("0").rstrip(".")


class AxisBox:
    """Coordinate-mapped plotting panel on a supersampled Pillow canvas."""

    def __init__(
        self,
        draw: ImageDraw.ImageDraw,
        rect: tuple[int, int, int, int],
        xlim: tuple[float, float],
        ylim: tuple[float, float],
        xlog: bool = False,
        ylog: bool = False,
        scale: int = 2,
    ) -> None:
        self.draw = draw
        self.x0, self.y0, self.x1, self.y1 = rect
        self.xlim = xlim
        self.ylim = ylim
        self.xlog = xlog
        self.ylog = ylog
        self.scale = scale
        self.font_tick = _load_font(12 * scale)
        self.font_label = _load_font(14 * scale, bold=True)
        self.font_title = _load_font(15 * scale, bold=True)
        self.font_small = _load_font(11 * scale)

    def map_x(self, x: float) -> float:
        xv = np.log10(x) if self.xlog else x
        lo = np.log10(self.xlim[0]) if self.xlog else self.xlim[0]
        hi = np.log10(self.xlim[1]) if self.xlog else self.xlim[1]
        frac = (xv - lo) / (hi - lo)
        return self.x0 + frac * (self.x1 - self.x0)

    def map_y(self, y: float) -> float:
        yv = np.log10(y) if self.ylog else y
        lo = np.log10(self.ylim[0]) if self.ylog else self.ylim[0]
        hi = np.log10(self.ylim[1]) if self.ylog else self.ylim[1]
        frac = (yv - lo) / (hi - lo)
        return self.y1 - frac * (self.y1 - self.y0)

    def _in_bounds(self, x: float, y: float) -> bool:
        if not (np.isfinite(x) and np.isfinite(y)):
            return False
        if self.xlog and x <= 0.0:
            return False
        if self.ylog and y <= 0.0:
            return False
        return (self.xlim[0] <= x <= self.xlim[1]) and (self.ylim[0] <= y <= self.ylim[1])

    def draw_frame(
        self,
        title: str,
        xlabel: str,
        ylabel: str,
        xticks: np.ndarray | None = None,
        yticks: np.ndarray | None = None,
    ) -> None:
        s = self.scale
        # Panel background
        self.draw.rectangle([self.x0, self.y0, self.x1, self.y1], fill="#FFFFFF", outline="#222222", width=2 * s)

        if xticks is None:
            if self.xlog:
                lo_e = int(np.floor(np.log10(self.xlim[0])))
                hi_e = int(np.ceil(np.log10(self.xlim[1])))
                xticks = 10.0 ** np.arange(lo_e, hi_e + 1)
                xticks = xticks[(xticks >= self.xlim[0] * 0.999) & (xticks <= self.xlim[1] * 1.001)]
            else:
                xticks = _nice_ticks(self.xlim[0], self.xlim[1], 5)

        if yticks is None:
            if self.ylog:
                lo_e = int(np.floor(np.log10(self.ylim[0])))
                hi_e = int(np.ceil(np.log10(self.ylim[1])))
                yticks = 10.0 ** np.arange(lo_e, hi_e + 1)
                yticks = yticks[(yticks >= self.ylim[0] * 0.999) & (yticks <= self.ylim[1] * 1.001)]
            else:
                yticks = _nice_ticks(self.ylim[0], self.ylim[1], 5)

        for xt in xticks:
            px = self.map_x(float(xt))
            if self.x0 <= px <= self.x1:
                self.draw.line([(px, self.y0), (px, self.y1)], fill="#E6E9EE", width=max(1, s))
                self.draw.line([(px, self.y1), (px, self.y1 + 5 * s)], fill="#222222", width=max(1, s))
                txt = _format_num(float(xt), log_mode=self.xlog)
                bbox = self.draw.textbbox((0, 0), txt, font=self.font_tick)
                tw = bbox[2] - bbox[0]
                self.draw.text((px - tw / 2, self.y1 + 8 * s), txt, fill="#222222", font=self.font_tick)

        for yt in yticks:
            py = self.map_y(float(yt))
            if self.y0 <= py <= self.y1:
                self.draw.line([(self.x0, py), (self.x1, py)], fill="#E6E9EE", width=max(1, s))
                self.draw.line([(self.x0 - 5 * s, py), (self.x0, py)], fill="#222222", width=max(1, s))
                txt = _format_num(float(yt), log_mode=self.ylog)
                bbox = self.draw.textbbox((0, 0), txt, font=self.font_tick)
                tw = bbox[2] - bbox[0]
                th = bbox[3] - bbox[1]
                self.draw.text((self.x0 - tw - 10 * s, py - th * 0.65), txt, fill="#222222", font=self.font_tick)

        # Redraw crisp border over gridlines
        self.draw.rectangle([self.x0, self.y0, self.x1, self.y1], outline="#222222", width=2 * s)

        # Title
        tb = self.draw.textbbox((0, 0), title, font=self.font_title)
        self.draw.text(
            ((self.x0 + self.x1) / 2 - (tb[2] - tb[0]) / 2, self.y0 - 28 * s),
            title,
            fill="#111111",
            font=self.font_title,
        )
        # X label
        xb = self.draw.textbbox((0, 0), xlabel, font=self.font_label)
        self.draw.text(
            ((self.x0 + self.x1) / 2 - (xb[2] - xb[0]) / 2, self.y1 + 30 * s),
            xlabel,
            fill="#111111",
            font=self.font_label,
        )
        # Y label (drawn cleanly top-left inside/above axis or rotated via temp image)
        self._draw_rotated_ylabel(ylabel)

    def _draw_rotated_ylabel(self, ylabel: str) -> None:
        s = self.scale
        yb = self.draw.textbbox((0, 0), ylabel, font=self.font_label)
        tw = yb[2] - yb[0] + 10 * s
        th = yb[3] - yb[1] + 10 * s
        tmp = Image.new("RGBA", (tw, th), (255, 255, 255, 0))
        tdraw = ImageDraw.Draw(tmp)
        tdraw.text((5 * s, 2 * s), ylabel, fill="#111111", font=self.font_label)
        rot = tmp.rotate(90, expand=True)
        px = max(4 * s, int(self.x0 - 58 * s))
        py = int((self.y0 + self.y1) / 2 - rot.height / 2)
        self.draw._image.paste(rot, (px, py), rot)

    def plot_line(
        self,
        x: np.ndarray,
        y: np.ndarray,
        color: str,
        width: float = 2.5,
        dashed: bool = False,
    ) -> None:
        s = self.scale
        w_px = max(1, int(round(width * s)))
        segments: list[list[tuple[float, float]]] = []
        current: list[tuple[float, float]] = []

        for xv, yv in zip(x, y):
            if self._in_bounds(float(xv), float(yv)):
                current.append((self.map_x(float(xv)), self.map_y(float(yv))))
            else:
                if len(current) >= 2:
                    segments.append(current)
                current = []
        if len(current) >= 2:
            segments.append(current)

        for seg in segments:
            if not dashed:
                self.draw.line(seg, fill=color, width=w_px, joint="curve")
            else:
                # Draw dashed polyline by arc-length stepping
                dash_len = 8 * s
                gap_len = 5 * s
                for i in range(len(seg) - 1):
                    p0, p1 = seg[i], seg[i + 1]
                    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
                    dist = float(np.hypot(dx, dy))
                    if dist < 1e-6:
                        continue
                    ux, uy = dx / dist, dy / dist
                    pos = 0.0
                    draw_on = True
                    while pos < dist:
                        step = min(dash_len if draw_on else gap_len, dist - pos)
                        if draw_on:
                            a = (p0[0] + ux * pos, p0[1] + uy * pos)
                            b = (p0[0] + ux * (pos + step), p0[1] + uy * (pos + step))
                            self.draw.line([a, b], fill=color, width=w_px)
                        pos += step
                        draw_on = not draw_on

    def plot_markers(
        self,
        x: np.ndarray,
        y: np.ndarray,
        color: str,
        shape: str = "circle",
        radius: float = 4.5,
        filled: bool = True,
    ) -> None:
        s = self.scale
        r = radius * s
        for xv, yv in zip(x, y):
            if not self._in_bounds(float(xv), float(yv)):
                continue
            px, py = self.map_x(float(xv)), self.map_y(float(yv))
            fill_c = color if filled else "#FFFFFF"
            if shape == "circle":
                self.draw.ellipse([px - r, py - r, px + r, py + r], fill=fill_c, outline=color, width=2 * s)
            elif shape == "square":
                self.draw.rectangle([px - r, py - r, px + r, py + r], fill=fill_c, outline=color, width=2 * s)
            elif shape == "diamond":
                pts = [(px, py - r * 1.2), (px + r * 1.2, py), (px, py + r * 1.2), (px - r * 1.2, py)]
                self.draw.polygon(pts, fill=fill_c, outline=color)
            elif shape == "cross":
                self.draw.line([(px - r, py - r), (px + r, py + r)], fill=color, width=int(2.5 * s))
                self.draw.line([(px - r, py + r), (px + r, py - r)], fill=color, width=int(2.5 * s))

    def draw_arrow(
        self,
        x: float,
        y: float,
        dx_px: float,
        dy_px: float,
        color: str = "#B0B8C4",
    ) -> None:
        s = self.scale
        if not self._in_bounds(x, y):
            return
        px, py = self.map_x(x), self.map_y(y)
        ex, ey = px + dx_px * s, py - dy_px * s  # canvas y is inverted
        if not (self.x0 <= ex <= self.x1 and self.y0 <= ey <= self.y1):
            return
        self.draw.line([(px, py), (ex, ey)], fill=color, width=max(1, int(1.2 * s)))
        angle = np.arctan2(ey - py, ex - px)
        ah = 4.5 * s
        for sign in (-1, 1):
            ang = angle + np.pi + sign * 0.5
            self.draw.line(
                [(ex, ey), (ex + ah * np.cos(ang), ey + ah * np.sin(ang))],
                fill=color,
                width=max(1, int(1.2 * s)),
            )

    def draw_legend(
        self,
        entries: list[tuple[str, str, bool, str | None]],
        corner: str = "upper_left",
    ) -> None:
        """entries: list of (label, color, dashed, marker_shape)."""
        s = self.scale
        line_h = 20 * s
        pad = 8 * s
        max_w = 0
        for label, *_ in entries:
            bb = self.draw.textbbox((0, 0), label, font=self.font_small)
            max_w = max(max_w, bb[2] - bb[0])
        box_w = max_w + 46 * s
        box_h = len(entries) * line_h + 2 * pad

        if corner == "upper_left":
            bx0, by0 = self.x0 + 12 * s, self.y0 + 12 * s
        elif corner == "upper_right":
            bx0, by0 = self.x1 - box_w - 12 * s, self.y0 + 12 * s
        elif corner == "lower_right":
            bx0, by0 = self.x1 - box_w - 12 * s, self.y1 - box_h - 12 * s
        else:
            bx0, by0 = self.x0 + 12 * s, self.y1 - box_h - 12 * s

        self.draw.rectangle(
            [bx0, by0, bx0 + box_w, by0 + box_h],
            fill="#FFFFFF",
            outline="#CCCCCC",
            width=max(1, s),
        )
        for idx, (label, color, dashed, marker) in enumerate(entries):
            cy = by0 + pad + idx * line_h + line_h * 0.45
            lx0, lx1 = bx0 + 8 * s, bx0 + 30 * s
            if dashed:
                self.draw.line([(lx0, cy), (lx0 + 8 * s, cy)], fill=color, width=int(2.2 * s))
                self.draw.line([(lx0 + 13 * s, cy), (lx1, cy)], fill=color, width=int(2.2 * s))
            else:
                self.draw.line([(lx0, cy), (lx1, cy)], fill=color, width=int(2.5 * s))
            if marker == "circle":
                mx = (lx0 + lx1) / 2
                mr = 3.5 * s
                self.draw.ellipse([mx - mr, cy - mr, mx + mr, cy + mr], fill=color, outline=color)
            elif marker == "open_circle":
                mx = (lx0 + lx1) / 2
                mr = 3.5 * s
                self.draw.ellipse([mx - mr, cy - mr, mx + mr, cy + mr], fill="#FFFFFF", outline=color, width=int(1.8 * s))
            elif marker == "square":
                mx = (lx0 + lx1) / 2
                mr = 3.5 * s
                self.draw.rectangle([mx - mr, cy - mr, mx + mr, cy + mr], fill=color, outline=color)
            elif marker == "cross":
                mx = (lx0 + lx1) / 2
                mr = 3.5 * s
                self.draw.line([(mx - mr, cy - mr), (mx + mr, cy + mr)], fill=color, width=2 * s)
                self.draw.line([(mx - mr, cy + mr), (mx + mr, cy - mr)], fill=color, width=2 * s)
            self.draw.text((bx0 + 36 * s, by0 + pad + idx * line_h + 2 * s), label, fill="#222222", font=self.font_small)

    def draw_annotation(self, text: str, x_frac: float, y_frac: float, color: str = "#333333") -> None:
        px = self.x0 + x_frac * (self.x1 - self.x0)
        py = self.y0 + y_frac * (self.y1 - self.y0)
        self.draw.text((px, py), text, fill=color, font=self.font_small)


def plot_fi_and_timestep_convergence(data: dict[str, Any], out_path: Path) -> None:
    """Render `results/fi_and_timestep_convergence.png` (2x2 multi-panel summary)."""
    s = 2
    w_out, h_out = 1600, 1120
    img = Image.new("RGB", (w_out * s, h_out * s), "#F9FAFB")
    draw = ImageDraw.Draw(img)

    title_font = _load_font(19 * s, bold=True)
    sub_font = _load_font(12 * s)
    main_title = "Excitability (f-I) and Numerical Timestep Convergence: HH (4D) vs. Morris-Lecar (2D)"
    tb = draw.textbbox((0, 0), main_title, font=title_font)
    draw.text(((w_out * s - (tb[2] - tb[0])) / 2, 14 * s), main_title, fill="#111827", font=title_font)
    sub_text = (
        f"Seed={data['seed']} | SciPy={data['versions']['scipy']} | NumPy={data['versions']['numpy']} | "
        "Reference: solve_ivp(BDF, rtol=1e-10, atol=1e-12)"
    )
    sb = draw.textbbox((0, 0), sub_text, font=sub_font)
    draw.text(((w_out * s - (sb[2] - sb[0])) / 2, 42 * s), sub_text, fill="#4B5563", font=sub_font)

    # Panel geometry
    rects = [
        (100 * s, 110 * s, 750 * s, 520 * s),
        (900 * s, 110 * s, 1540 * s, 520 * s),
        (100 * s, 635 * s, 750 * s, 1045 * s),
        (900 * s, 635 * s, 1540 * s, 1045 * s),
    ]

    # --- Panel A: ML Type I vs Type II f-I curves ---
    ml1 = data["fi_ml1_rk4"]
    ml1_ref = data["fi_ml1_bdf"]
    ml2 = data["fi_ml2_rk4"]
    ml2_ref = data["fi_ml2_bdf"]
    max_ml_rate = max(
        float(np.nanmax(ml1["rates_hz"])),
        float(np.nanmax(ml2["rates_hz"])),
        10.0,
    )
    ax_a = AxisBox(
        draw,
        rects[0],
        xlim=(float(ml1["currents"][0]), float(ml1["currents"][-1])),
        ylim=(0.0, np.ceil(max_ml_rate / 10.0) * 10.0 + 5.0),
        scale=s,
    )
    ax_a.draw_frame(
        "A. Morris-Lecar f-I Curves (Type I vs. Type II)",
        "Injected Current I_ext (uA/cm^2)",
        "Firing Rate (Hz)",
    )
    ax_a.plot_line(ml1["currents"], ml1["rates_hz"], color="#1D4ED8", width=2.8)
    ax_a.plot_markers(ml1_ref["currents"][::2], ml1_ref["rates_hz"][::2], color="#1D4ED8", shape="circle", radius=4.0, filled=False)
    ax_a.plot_line(ml2["currents"], ml2["rates_hz"], color="#DC2626", width=2.8)
    ax_a.plot_markers(ml2_ref["currents"][::2], ml2_ref["rates_hz"][::2], color="#DC2626", shape="square", radius=4.0, filled=False)
    ax_a.draw_legend(
        [
            ("Type I (SNIC, RK4 dt=0.1)", "#1D4ED8", False, None),
            ("Type I (BDF ref)", "#1D4ED8", False, "open_circle"),
            ("Type II (Hopf, RK4 dt=0.1)", "#DC2626", False, None),
            ("Type II (BDF ref)", "#DC2626", False, "square"),
        ],
        corner="upper_left",
    )
    ax_a.draw_annotation("Depol. block (>115 uA/cm^2)", 0.63, 0.22, color="#1E3A8A")

    # --- Panel B: HH f-I curves across solvers ---
    hh_bdf = data["fi_hh_bdf"]
    hh_rk4 = data["fi_hh_rk4"]
    hh_eul = data["fi_hh_euler"]
    max_hh_rate = max(float(np.nanmax(hh_bdf["rates_hz"])), 100.0)
    ax_b = AxisBox(
        draw,
        rects[1],
        xlim=(float(hh_bdf["currents"][0]), float(hh_bdf["currents"][-1])),
        ylim=(0.0, np.ceil(max_hh_rate / 20.0) * 20.0 + 10.0),
        scale=s,
    )
    ax_b.draw_frame(
        "B. Hodgkin-Huxley f-I Curve Across Solvers",
        "Injected Current I_ext (uA/cm^2)",
        "Firing Rate (Hz)",
    )
    ax_b.plot_line(hh_bdf["currents"], hh_bdf["rates_hz"], color="#111827", width=3.0)
    ax_b.plot_line(hh_rk4["currents"], hh_rk4["rates_hz"], color="#059669", width=2.2, dashed=True)
    ax_b.plot_markers(hh_eul["currents"], hh_eul["rates_hz"], color="#D97706", shape="circle", radius=3.5, filled=True)
    ax_b.draw_legend(
        [
            ("HH BDF reference", "#111827", False, None),
            ("HH RK4 (dt=0.025 ms)", "#059669", True, None),
            ("HH Euler (dt=0.025 ms)", "#D97706", False, "circle"),
        ],
        corner="lower_right",
    )

    # --- Panel C: Relative L2 Waveform Error vs dt ---
    conv_hh = data["conv_hh"]
    conv_ml = data["conv_ml1"]
    dts = conv_hh["dt_values"]
    all_errs = []
    for rec in conv_hh["records"]["euler"] + conv_hh["records"]["rk4"] + conv_ml["records"]["euler"] + conv_ml["records"]["rk4"]:
        if rec["success"] and np.isfinite(rec["rel_l2_error"]) and rec["rel_l2_error"] > 0:
            all_errs.append(rec["rel_l2_error"])
    y_lo = 10.0 ** np.floor(np.log10(min(all_errs)) - 0.3)
    y_hi = 10.0 ** np.ceil(np.log10(max(all_errs)) + 0.5)

    ax_c = AxisBox(
        draw,
        rects[2],
        xlim=(float(np.min(dts)) * 0.7, float(np.max(dts)) * 1.4),
        ylim=(y_lo, y_hi),
        xlog=True,
        ylog=True,
        scale=s,
    )
    ax_c.draw_frame(
        "C. Relative L2 Voltage Error vs. Timestep dt",
        "Timestep dt (ms)",
        "Relative L2 Voltage Error",
    )

    def _plot_conv_series(records: list[dict[str, Any]], color: str, shape: str, dashed: bool = False) -> list[float]:
        xs, ys, blow_xs = [], [], []
        for r in records:
            if r["success"] and np.isfinite(r["rel_l2_error"]) and r["rel_l2_error"] > 0:
                xs.append(r["dt"])
                ys.append(r["rel_l2_error"])
            elif not r["success"]:
                blow_xs.append(r["dt"])
        if xs:
            ax_c.plot_line(np.array(xs), np.array(ys), color=color, width=2.4, dashed=dashed)
            ax_c.plot_markers(np.array(xs), np.array(ys), color=color, shape=shape, radius=4.2)
        if blow_xs:
            ax_c.plot_markers(
                np.array(blow_xs),
                np.full(len(blow_xs), y_hi * 0.45),
                color="#DC2626",
                shape="cross",
                radius=6.0,
            )
        return blow_xs

    hh_e_blow = _plot_conv_series(conv_hh["records"]["euler"], "#D97706", "circle")
    _plot_conv_series(conv_hh["records"]["rk4"], "#059669", "square")
    _plot_conv_series(conv_ml["records"]["euler"], "#7C3AED", "diamond", dashed=True)
    _plot_conv_series(conv_ml["records"]["rk4"], "#1D4ED8", "circle", dashed=True)

    if hh_e_blow:
        ax_c.draw_annotation(
            f"Red X: HH Euler blow-up (dt={', '.join(str(x) for x in hh_e_blow)} ms)",
            0.04,
            0.05,
            color="#B91C1C",
        )
    ax_c.draw_legend(
        [
            ("HH Euler", "#D97706", False, "circle"),
            ("HH RK4", "#059669", False, "square"),
            ("ML Type I Euler", "#7C3AED", True, "diamond"),
            ("ML Type I RK4", "#1D4ED8", True, "circle"),
        ],
        corner="lower_right",
    )

    # --- Panel D: Spike-Time MAE (ms) vs dt ---
    mae_vals = []
    for rec in conv_hh["records"]["euler"] + conv_hh["records"]["rk4"] + conv_ml["records"]["euler"] + conv_ml["records"]["rk4"]:
        if rec["success"] and np.isfinite(rec["spike_time_mae_ms"]) and rec["spike_time_mae_ms"] > 0:
            mae_vals.append(rec["spike_time_mae_ms"])
    mae_lo = 10.0 ** np.floor(np.log10(min(mae_vals)) - 0.3) if mae_vals else 1e-6
    mae_hi = 10.0 ** np.ceil(np.log10(max(mae_vals)) + 0.5) if mae_vals else 10.0

    ax_d = AxisBox(
        draw,
        rects[3],
        xlim=(float(np.min(dts)) * 0.7, float(np.max(dts)) * 1.4),
        ylim=(mae_lo, mae_hi),
        xlog=True,
        ylog=True,
        scale=s,
    )
    ax_d.draw_frame(
        "D. Spike-Time MAE vs. Timestep dt & Solver Cost",
        "Timestep dt (ms)",
        "Spike-Time MAE (ms)",
    )
    for records, color, shape, dashed in [
        (conv_hh["records"]["euler"], "#D97706", "circle", False),
        (conv_hh["records"]["rk4"], "#059669", "square", False),
        (conv_ml["records"]["euler"], "#7C3AED", "diamond", True),
        (conv_ml["records"]["rk4"], "#1D4ED8", "circle", True),
    ]:
        xs, ys = [], []
        for r in records:
            if r["success"] and np.isfinite(r["spike_time_mae_ms"]) and r["spike_time_mae_ms"] > 0:
                xs.append(r["dt"])
                ys.append(r["spike_time_mae_ms"])
        if xs:
            ax_d.plot_line(np.array(xs), np.array(ys), color=color, width=2.4, dashed=dashed)
            ax_d.plot_markers(np.array(xs), np.array(ys), color=color, shape=shape, radius=4.2)

    cost = data["cost_summary"]
    ax_d.draw_annotation(
        f"Wall-clock (HH 200ms): BDF={cost['hh_bdf_ms']:.1f} ms | Radau={cost['hh_radau_ms']:.1f} ms | RK4(0.025)={cost['hh_rk4_ms']:.1f} ms",
        0.03,
        0.04,
        color="#1F2937",
    )
    ax_d.draw_legend(
        [
            ("HH Euler", "#D97706", False, "circle"),
            ("HH RK4", "#059669", False, "square"),
            ("ML Type I Euler", "#7C3AED", True, "diamond"),
            ("ML Type I RK4", "#1D4ED8", True, "circle"),
        ],
        corner="lower_right",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    final_img = img.resize((w_out, h_out), Image.Resampling.LANCZOS)
    final_img.save(out_path)


def plot_ml_phase_plane(data: dict[str, Any], out_path: Path) -> None:
    """Render `results/ml_phase_plane.png` with Type I and Type II ML phase portraits."""
    s = 2
    w_out, h_out = 1600, 760
    img = Image.new("RGB", (w_out * s, h_out * s), "#F9FAFB")
    draw = ImageDraw.Draw(img)

    title_font = _load_font(19 * s, bold=True)
    sub_font = _load_font(12 * s)
    main_title = "Morris-Lecar (V, w) Phase Plane: Nullclines, Equilibria & Open-Loop Perturbation Trajectories"
    tb = draw.textbbox((0, 0), main_title, font=title_font)
    draw.text(((w_out * s - (tb[2] - tb[0])) / 2, 14 * s), main_title, fill="#111827", font=title_font)
    sub_text = "Solid: baseline constant drive | Dashed cyan: open-loop sinusoidal perturbation | Filled/open dots: stable/unstable fixed points"
    sb = draw.textbbox((0, 0), sub_text, font=sub_font)
    draw.text(((w_out * s - (sb[2] - sb[0])) / 2, 42 * s), sub_text, fill="#4B5563", font=sub_font)

    panels = [
        (data["type_i"], (100 * s, 110 * s, 760 * s, 660 * s), "A. Type I (SNIC)"),
        (data["type_ii"], (880 * s, 110 * s, 1540 * s, 660 * s), "B. Type II (Hopf)"),
    ]

    for panel_data, rect, prefix in panels:
        i_ext = panel_data["i_ext"]
        ax = AxisBox(draw, rect, xlim=(-80.0, 55.0), ylim=(-0.05, 0.75), scale=s)
        ax.draw_frame(
            f"{prefix} at I_ext = {i_ext:.1f} uA/cm^2",
            "Membrane Potential V (mV)",
            "Recovery Variable w (dimensionless)",
        )

        # Vector field arrows
        for vx, wy, dx_n, dy_n in panel_data["quiver"]:
            ax.draw_arrow(vx, wy, dx_n * 16.0, dy_n * 16.0, color="#CBD5E1")

        # Nullclines
        v_grid = panel_data["v_grid"]
        ax.plot_line(v_grid, panel_data["w_v_null"], color="#DC2626", width=2.4)
        ax.plot_line(v_grid, panel_data["w_w_null"], color="#059669", width=2.4)

        # Baseline limit cycle trajectory and open-loop sinusoidal perturbation trajectory
        ax.plot_line(panel_data["traj_base_v"], panel_data["traj_base_w"], color="#1D4ED8", width=2.6)
        ax.plot_line(panel_data["traj_sin_v"], panel_data["traj_sin_w"], color="#0891B2", width=1.8, dashed=True)

        # Fixed points
        for fp in panel_data["fixed_points"]:
            ax.plot_markers(
                np.array([fp["V"]]),
                np.array([fp["w"]]),
                color="#111827",
                shape="diamond" if fp["classification"] == "saddle" else "circle",
                radius=5.5,
                filled=bool(fp["stable"]),
            )

        ax.draw_legend(
            [
                ("V-nullcline (dV/dt = 0)", "#DC2626", False, None),
                ("w-nullcline (dw/dt = 0)", "#059669", False, None),
                ("Constant-drive orbit", "#1D4ED8", False, None),
                ("Sinusoidal-drive orbit", "#0891B2", True, None),
                ("Unstable/stable eq.", "#111827", False, "open_circle"),
            ],
            corner="upper_left",
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    final_img = img.resize((w_out, h_out), Image.Resampling.LANCZOS)
    final_img.save(out_path)
