"""Six slide figures: each effect in the time domain (left) and frequency domain (right).

    python tools/plot_slide_figures.py

Filter shape (impulse response h[n] / |H(f)|): volume, reverb, delay, wah-wah.
Signal (220 Hz sine in -> out, waveform / spectrum): saturation, distortion.
Speed (resampling): one panel, read pointer with linear interpolation.
All numbers come from airdj/config.py and airdj/audio/effects.py.
Writes figures/slides/<effect>.png (side by side) and
figures/slides/vertical/<effect>.png (stacked). The formulas live in figures/slides/formulas.md,
so the figures carry only panel titles and data labels.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.signal import lfilter, freqz  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from airdj import config as C  # noqa: E402
from airdj.audio.effects import (make_reverb_ir, bandpass_coeffs,  # noqa: E402
                                 saturate, hard_clip)

FS = C.FS
SLIDES = ROOT / "figures" / "slides"
# layout -> (output folder, two-panel figsize, one-panel figsize)
LAYOUTS = {
    "horizontal": (SLIDES, (13, 4.6), (6.5, 4.6)),               # time left, frequency right
    "vertical": (SLIDES / "vertical", (7.2, 7.2), (7.2, 3.9)),   # time top, frequency bottom
}
LAYOUT = "horizontal"

# palette: categorical slots 1-3 + neutral gray for the input / reference
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY, INK, INK2, GRID = "#9a9a9a", "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 13, "axes.titlesize": 15, "axes.labelsize": 13,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 10,
    "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "legend.frameon": False, "lines.linewidth": 2,
})


def new_fig():
    """Time domain first (left / top), frequency domain second (right / bottom)."""
    _, size, _ = LAYOUTS[LAYOUT]
    rows, cols = (1, 2) if LAYOUT == "horizontal" else (2, 1)
    fig, (top, bot) = plt.subplots(rows, cols, figsize=size)
    return fig, top, bot


def save(fig, name):
    out = LAYOUTS[LAYOUT][0]
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(w_pad=3.0, h_pad=2.2)
    fig.savefig(out / f"{name}.png", dpi=300)
    plt.close(fig)
    print("wrote", out / f"{name}.png")


def log_freq_axis(ax, lo=20, hi=20000):
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ticks = [t for t in (20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000) if lo <= t <= hi]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t // 1000}k" if t >= 1000 else str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("frequency (Hz)")


def db_label(G):
    return f"{G:+d} dB".replace("+0", "0")


# ------------------------------------------------------------------ Volume
def volume():
    fig, top, bot = new_fig()
    cases = [(6, ORANGE), (0, BLUE), (-24, AQUA)]          # tallest first, so shorter stems stay visible
    for G, col in cases:
        g = 10 ** (G / 20)
        top.vlines(0, 0, g, color=col, lw=3)
        top.plot(0, g, "o", color=col, ms=10)
        top.text(0.6, g + (0.12 if G < -12 else 0), f"{db_label(G)}  (g = {g:.2f})",
                 va="center", fontsize=12, color=INK)
    n = np.arange(-5, 16)
    n = n[n != 0]
    top.plot(n, np.zeros_like(n), "o", color=GRAY, ms=4)
    top.axhline(0, color="#bbbbbb", lw=1)
    top.set_xlim(-5, 15)
    top.set_xticks(range(-5, 16, 5))
    top.set_ylim(-0.15, 2.4)
    top.set_xlabel("n (samples)")
    top.set_ylabel("h[n]")
    top.set_title("Impulse response")

    f = np.array([20, 20000])
    for G, col in cases:
        bot.plot(f, [G, G], color=col, lw=2.5)
        bot.text(25, G + 1.2, db_label(G), fontsize=12, color=INK)
    log_freq_axis(bot)
    bot.set_ylim(-30, 12)
    bot.set_yticks([-24, -12, 0, 6])
    bot.set_ylabel("|H(f)| (dB)")
    bot.set_title("Frequency response")
    save(fig, "1_volume")


# ------------------------------------------------------------------ Reverb
def smooth_octave(f, mag, frac=6):
    """Fractional-octave smoothing of a power spectrum (for a readable trend line)."""
    out = np.empty_like(mag)
    p = mag ** 2
    for i, fi in enumerate(f):
        lo, hi = fi * 2 ** (-0.5 / frac), fi * 2 ** (0.5 / frac)
        sel = (f >= lo) & (f <= hi)
        out[i] = np.sqrt(p[sel].mean()) if np.any(sel) else mag[i]
    return out


def reverb():
    h = make_reverb_ir()
    t_ms = np.arange(len(h)) / FS * 1000
    fig, top, bot = new_fig()
    top.plot(t_ms, h, color=BLUE, lw=0.6)
    top.set_xlim(0, C.REVERB_IR_S * 1000)
    top.set_ylim(-0.08, 0.08)
    top.set_xlabel("time (ms)")
    top.set_ylabel("h(t)")
    top.set_title("Impulse response")

    nfft = 1 << 17
    H = np.abs(np.fft.rfft(h, nfft))
    f = np.fft.rfftfreq(nfft, 1 / FS)
    keep = (f >= 20) & (f <= 20000)
    f, H = f[keep], H[keep]
    sel = np.unique(np.geomspace(1, len(f), 6000).astype(int) - 1)  # thin for plotting
    bot.plot(f[sel], 20 * np.log10(H[sel]), color=BLUE, lw=0.4, alpha=0.35)
    Hs = smooth_octave(f[sel], H[sel])
    bot.plot(f[sel], 20 * np.log10(Hs), color=BLUE, lw=2.2)
    log_freq_axis(bot)
    bot.set_ylim(-40, 25)
    bot.set_ylabel("|H(f)| (dB)")
    bot.set_title("Frequency response")
    save(fig, "2_reverb")


# ------------------------------------------------------------------ Delay
def delay():
    D, a, m = C.DELAY_SAMPLES, C.DELAY_FEEDBACK, 0.5
    fig, top, bot = new_fig()
    K = 6
    t = np.arange(K + 1) * D / FS
    amp = np.r_[1 - m, m * a ** np.arange(K)]
    top.vlines(t, 0, amp, color=BLUE, lw=3)
    top.plot(t, amp, "o", color=BLUE, ms=9)
    for i in range(4):
        top.text(t[i] + 0.03, amp[i] + 0.02, f"{amp[i]:.3f}", fontsize=11, color=INK)
    top.axhline(0, color="#bbbbbb", lw=1)
    top.set_xticks(t)
    top.set_xticklabels([f"{x * 1000:.0f}" for x in t])
    top.set_xlim(-0.06, t[-1] + 0.1)
    top.set_ylim(0, 0.62)
    top.set_xlabel("time (ms)")
    top.set_ylabel("h[n]")
    top.set_title("Impulse response")

    f = np.linspace(0, 20, 4000)
    z = np.exp(-2j * np.pi * f / FS * D)
    H = (1 - m) + m * z / (1 - a * z)
    bot.plot(f, 20 * np.log10(np.abs(H)), color=BLUE, lw=2.2)
    bot.set_xlim(0, 20)
    bot.set_xticks(np.arange(0, 21, 4))
    bot.set_ylim(-22, 6)
    bot.set_xlabel("frequency (Hz)")
    bot.set_ylabel("|H(f)| (dB)")
    bot.set_title("Frequency response (0–20 Hz)")
    save(fig, "3_delay")


# ------------------------------------------------------------------ Wah-wah
def wah():
    fcs = [(350, AQUA), (935, BLUE), (2500, ORANGE)]
    fig, top, bot = new_fig()
    n = np.arange(int(0.005 * FS))
    imp = np.zeros(len(n))
    imp[0] = 1
    for fc, col in fcs:
        b, a = bandpass_coeffs(fc, C.WAH_Q)
        h = C.WAH_DRY * imp + C.WAH_WET * lfilter(b, a, imp)
        top.plot(n / FS * 1000, h, color=col, lw=1.8, label=f"fc = {fc} Hz")
    top.set_xlim(0, 5)
    top.set_ylim(-0.25, 0.6)
    top.set_xlabel("time (ms)")
    top.set_ylabel("h[n]")
    top.set_title("Impulse response")
    top.legend(loc="upper right")

    f = np.geomspace(20, 20000, 3000)
    for fc, col in fcs:
        b, a = bandpass_coeffs(fc, C.WAH_Q)
        _, Hbp = freqz(b, a, worN=f, fs=FS)
        H = C.WAH_DRY + C.WAH_WET * Hbp
        bot.plot(f, 20 * np.log10(np.abs(H)), color=col, lw=2.2)
        bot.text(fc, 6.4, f"{fc}", ha="center", fontsize=11, color=INK)
    log_freq_axis(bot)
    bot.set_ylim(-12, 9)
    bot.set_yticks([-10, -5, 0, 5])
    bot.set_ylabel("|H(f)| (dB)")
    bot.set_title("Frequency response")
    save(fig, "4_wah")


# ------------------------------------------------------------------ Saturation / Distortion
def shaper(fn, g, fname, col):
    f0, A = 220, C.LEVEL_REF
    N = FS                                     # 1 s: 220 whole cycles, exact FFT bins, no window
    t = np.arange(N) / FS
    x = A * np.sin(2 * np.pi * f0 * t)
    y = fn(x, g)

    fig, top, bot = new_fig()
    show = t < 2 / f0 + 1e-9
    top.plot(t[show] * 1000, x[show], "--", color=GRAY, lw=2, label="input x")
    top.plot(t[show] * 1000, y[show], color=col, lw=2.4, label=f"output y (g = {g:g})")
    top.axhline(0, color="#bbbbbb", lw=1)
    top.set_xlim(0, 2000 / f0)
    top.set_ylim(-0.75, 1.0)
    top.set_yticks([-0.5, 0, 0.5])
    top.set_xlabel("time (ms)")
    top.set_ylabel("amplitude")
    top.set_title("Waveform")
    top.legend(loc="upper center", ncol=2, fontsize=11, handlelength=1.8)

    S = np.abs(np.fft.rfft(y)) * 2 / N / A     # 0 dB = input fundamental
    Y = 20 * np.log10(S + 1e-12)
    fr = np.fft.rfftfreq(N, 1 / FS)
    fmax, floor = 5000, -90
    k = (fr <= fmax) & (Y > floor)
    bot.vlines(fr[k], floor, Y[k], color=col, lw=2)
    bot.plot(fr[k], Y[k], "o", color=col, ms=5)
    bot.text(f0, Y[f0] + 3, "f₀", ha="center", fontsize=11, color=INK)
    for h in (3, 5, 7):
        bot.text(h * f0, Y[h * f0] + 3, f"{h}f₀", ha="center", fontsize=11, color=INK)
    bot.set_xlim(0, fmax)
    bot.set_ylim(floor, 12)
    bot.set_xlabel("frequency (Hz)")
    bot.set_ylabel("magnitude (dB)")
    bot.set_title("Spectrum of y")
    save(fig, fname)


def saturation():
    shaper(saturate, 4.0, "5_saturation", BLUE)


def distortion():
    shaper(hard_clip, 8.0, "6_distortion", ORANGE)


# ------------------------------------------------------------------ Speed (resampling)
def speed():
    s = 1.5
    fig, top = plt.subplots(figsize=LAYOUTS[LAYOUT][2])     # one panel: same size as half a figure
    n = np.arange(0, 22)
    x = np.sin(2 * np.pi * n / 16)
    k = np.arange(0, 14)
    # the reader's interpolation (1-mu) x[i] + mu x[i+1] (anti-alias low-pass left out)
    y = np.interp(s * k, n, x)
    top.plot(n, x, color=GRAY, lw=1.2, zorder=1)
    top.vlines(n, 0, x, color=GRAY, lw=1.5, zorder=1)
    top.plot(n, x, "o", color=GRAY, ms=6, zorder=2, label="input x[n]")
    top.plot(s * k, y, "o", color=ORANGE, ms=10, mec="white", mew=1.5, zorder=3,
             label=f"output y[k], read at n = {s:g}k")
    top.axhline(0, color="#bbbbbb", lw=1)
    top.set_xlim(-0.5, 20.5)
    top.set_xticks(range(0, 21, 4))
    top.set_ylim(-1.2, 1.6)
    top.set_yticks([-1, 0, 1])
    top.set_xlabel("n (input samples)")
    top.set_ylabel("amplitude")
    top.set_title(f"Resampling: linear-interpolation read (s = {s:g})")
    top.legend(loc="upper center", ncol=2, fontsize=11, handlelength=1.2)

    save(fig, "7_speed")


if __name__ == "__main__":
    for LAYOUT in LAYOUTS:
        volume()
        reverb()
        delay()
        wah()
        saturation()
        distortion()
        speed()
