"""Slide figures for the realtime pitch shift (phase vocoder + resampling), step by step.

    python tools/plot_pitch_figures.py

Example throughout: a 440 Hz sine shifted up 4 semitones, so the synthesis hop is
round(512 * 2^(4/12)) = 645 samples. Same N, hop, window, phase update and 24-tap sinc
as airdj/audio/realtime_pitch.py. Writes figures/slides/vertical/8_pitch_<step>.png
in the style of tools/plot_slide_figures.py:
  1_hops        analysis frames every 512 samples, synthesis frames every 645
  2_fft         one Hann-windowed frame and its magnitude spectrum
  3_phase       unwrapping bin 20 over 512 samples, then the advance needed over 645
  4_overlap_add phase-aligned frames, overlap-added
  5_resample    645 stretched samples resampled to 512 (pitch x 1.26)
  6_no_align    the same overlap-add without the phase update (frames cancel)
  summary       the three steps in one figure: cut, stretch (phase aligned), resample
  align_compare final output of the app's StreamingPitch, with vs without phase alignment
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_slide_figures as S  # noqa: E402  (style, palette, save)
from plot_slide_figures import plt, BLUE, ORANGE, AQUA, GRAY, INK, INK2  # noqa: E402

S.LAYOUT = "vertical"
FS, N, H = S.FS, S.C.PV_NFFT, S.C.PV_HOP
ST, F0 = 4, 440.0
STEP = round(H * 2 ** (ST / 12))            # 645
RATIO = STEP / H
PURPLE = "#8e5cd9"
FRAME_COLORS = [BLUE, ORANGE, AQUA, PURPLE]
WIN = np.hanning(N + 1)[:-1]                # periodic Hann, as in StreamingPitch
BIN = int(round(F0 * N / FS))               # 20


def tone(n_samples, f=F0):
    return np.sin(2 * np.pi * f * np.arange(n_samples) / FS)


def stretch(x, align=True):
    """Phase vocoder time-stretch by STEP / H (the realtime path before resampling)."""
    k = np.arange(N // 2 + 1)
    expected = 2 * np.pi * H * k / N
    count = (len(x) - N) // H + 1
    out = np.zeros((count - 1) * STEP + N)
    weight = np.zeros_like(out)
    frames, previous, phase = [], None, None
    for i in range(count):
        spectrum = np.fft.rfft(x[i * H:i * H + N] * WIN)
        angles = np.angle(spectrum)
        if previous is None or not align:
            phase = angles.copy()                          # no phase update
        else:
            dev = angles - previous - expected
            dev -= 2 * np.pi * np.rint(dev / (2 * np.pi))
            phase = (phase + (expected + dev) * STEP / H) % (2 * np.pi)
        previous = angles
        y = np.fft.irfft(np.abs(spectrum) * np.exp(1j * phase)) * WIN
        out[i * STEP:i * STEP + N] += y
        weight[i * STEP:i * STEP + N] += WIN ** 2
        frames.append(y)
    return out / np.maximum(weight, 1e-5), frames


def resample(data, start):
    """STEP samples from data[start:] -> H samples, windowed sinc (24 taps) as in the app."""
    taps = np.arange(-11, 13)
    pos = start + np.arange(H) / H * STEP
    idx = np.floor(pos).astype(int)[:, None] + taps
    d = pos[:, None] - idx
    kernel = np.sinc(min(1.0, H / STEP) * d) * (0.5 + 0.5 * np.cos(np.pi * d / 12))
    return np.sum(kernel * data[idx], axis=1) / kernel.sum(axis=1)


def hop_arrow(ax, x0, x1, y, text):
    ax.annotate("", (x1, y), (x0, y), arrowprops=dict(arrowstyle="<->", color=INK, lw=1.4))
    ax.text((x0 + x1) / 2, y + 0.05, text, ha="center", va="bottom", fontsize=12, color=INK)


# ------------------------------------------------------------------ 1. hops
def hops():
    fig, (top, bot) = plt.subplots(2, 1, figsize=(7.2, 7.2))
    n = np.arange(N)
    xmax = 3 * STEP + N + 100
    for ax, hop, title in ((top, H, f"Analysis: input frames every {H} samples"),
                           (bot, STEP, f"Synthesis: output frames every {STEP} samples (+{ST} st)")):
        for i, col in enumerate(FRAME_COLORS):
            ax.fill_between(i * hop + n, 0, WIN, color=col, alpha=0.18, lw=0)
            ax.plot(i * hop + n, WIN, color=col, lw=2)
            ax.text(i * hop + N / 2, 0.45 - 0.11 * i, f"frame {i}", ha="center",
                    fontsize=11, color=col, fontweight="bold")
        hop_arrow(ax, N / 2, N / 2 + hop, 1.06, f"hop = {hop}")
        span = 3 * hop + N
        ax.annotate("", (span, -0.16), (0, -0.16),
                    arrowprops=dict(arrowstyle="|-|", color=INK2, lw=1.2, mutation_scale=4))
        ax.text(span + 40, -0.16, f"{span} samples", ha="left", va="center", fontsize=11, color=INK2)
        ax.set_xlim(-60, xmax + 500)
        ax.set_ylim(-0.28, 1.3)
        ax.set_yticks([0, 0.5, 1])
        ax.set_ylabel("Hann window")
        ax.set_title(title)
    bot.set_xlabel("n (samples)")
    S.save(fig, "8_pitch_1_hops")


# ------------------------------------------------------------------ 2. FFT of one frame
def fft_frame():
    fig, (top, bot) = plt.subplots(2, 1, figsize=(7.2, 7.2))
    n = np.arange(N)
    frame = tone(N) * WIN
    top.plot(n, frame, color=BLUE, lw=1.2, label="x[n] · w[n]")
    top.plot(n, WIN, "--", color=GRAY, lw=1.6, label="Hann w[n]")
    top.plot(n, -WIN, "--", color=GRAY, lw=1.6)
    top.set_xlim(0, N)
    top.set_xticks([0, 512, 1024, 1536, 2048])
    top.set_ylim(-1.25, 1.6)
    top.set_yticks([-1, 0, 1])
    top.set_xlabel("n (samples)")
    top.set_ylabel("amplitude")
    top.set_title(f"One analysis frame: {N} samples of {F0:.0f} Hz × Hann")
    top.legend(loc="upper center", ncol=2, fontsize=11, handlelength=1.8)

    X = np.abs(np.fft.rfft(frame))
    X /= X.max()
    k = np.arange(12, 30)
    bot.vlines(k, 0, X[k], color=BLUE, lw=3)
    bot.plot(k, X[k], "o", color=BLUE, ms=7)
    kf = F0 * N / FS
    bot.axvline(kf, color=ORANGE, ls="--", lw=1.8)
    bot.text(kf + 0.25, 1.03, f"{F0:.0f} Hz (k = {kf:.2f})", color=ORANGE, fontsize=12)
    bot.text(BIN - 0.25, X[BIN] + 0.03, f"bin {BIN}\n{BIN * FS / N:.1f} Hz", ha="right",
             va="bottom", fontsize=11, color=INK)
    bot.set_xlim(11.5, 29.5)
    bot.set_xticks(range(12, 30, 2))
    bot.set_ylim(0, 1.25)
    bot.set_yticks([0, 0.5, 1])
    bot.set_xlabel(f"bin k  (spacing fs / N = {FS / N:.1f} Hz)")
    bot.set_ylabel("|X[k]| (normalised)")
    bot.set_title("Magnitude spectrum")
    S.save(fig, "8_pitch_2_fft")


# ------------------------------------------------------------------ 3. phase unwrapping / update
def phase():
    # measured from two real frames one hop apart, bin 20
    x = tone(N + H)
    a0 = np.angle(np.fft.rfft(x[:N] * WIN))[BIN]
    a1 = np.angle(np.fft.rfft(x[H:H + N] * WIN))[BIN]
    expected = BIN * H / N                                     # cycles, = 5
    wrapped = ((a1 - a0) / (2 * np.pi)) % 1                     # what the angles show
    dev = wrapped - expected
    dev -= np.rint(dev)
    true_adv = expected + dev                                   # 5.108
    f_est = true_adv / H * FS
    syn_adv = true_adv * RATIO                                  # 6.435
    print(f"bin {BIN}: wrapped {wrapped:.3f}, true {true_adv:.3f} cycles -> {f_est:.1f} Hz; "
          f"x{RATIO:.4f} -> {syn_adv:.3f}")

    fig, (top, bot) = plt.subplots(2, 1, figsize=(7.2, 7.6))
    n = np.linspace(0, 760, 1520)
    for ax in (top, bot):
        ax.set_xlim(0, 760)
        ax.set_ylim(-0.3, 7.6)
        ax.set_yticks(range(0, 8))
        ax.set_ylabel("phase (cycles)")

    # top: analysis
    top.plot(n, (F0 * n / FS) % 1, color=ORANGE, lw=1.2, alpha=0.5)
    top.plot(n, BIN / N * n, "--", color=GRAY, lw=2, label=f"bin {BIN} centre ({BIN * FS / N:.1f} Hz)")
    top.plot(n, F0 * n / FS, color=BLUE, lw=2.4, label=f"true {f_est:.0f} Hz")
    top.axvline(H, color="#bbbbbb", lw=1.2)
    top.plot(H, wrapped, "o", color=ORANGE, ms=9, zorder=3)
    top.plot(H, expected, "o", color=GRAY, ms=8, zorder=3)
    top.plot(H, true_adv, "o", color=BLUE, ms=9, zorder=3)
    top.text(H + 14, 1.45, f"measured (wrapped)\n{wrapped:.3f}", color=ORANGE, fontsize=11)
    top.text(H + 14, 3.35, f"expected {expected:.0f}", color=INK2, fontsize=11)
    top.text(H + 14, 4.05, f"{expected:.0f} + {dev:.3f} = {true_adv:.3f}", color=BLUE,
             fontsize=11, fontweight="bold")
    top.set_title(f"Analysis: bin {BIN} over one hop ({H} samples)")
    top.legend(loc="upper left", fontsize=11, handlelength=1.8)

    # bottom: synthesis
    bot.plot(n, F0 * n / FS, color=BLUE, lw=2.4, label=f"aligned: advance × {STEP}/{H}")
    bot.plot([0, STEP], [0, true_adv], "--", color=ORANGE, lw=2, label="no alignment: keep input phase")
    bot.axvline(STEP, color="#bbbbbb", lw=1.2)
    bot.plot(STEP, syn_adv, "o", color=BLUE, ms=9, zorder=3)
    bot.plot(STEP, true_adv, "o", color=ORANGE, ms=9, zorder=3)
    bot.text(STEP - 14, syn_adv + 0.45, f"{syn_adv:.3f}", color=BLUE, fontsize=11, fontweight="bold",
             ha="right")
    bot.text(STEP + 14, true_adv - 0.75, f"{true_adv:.3f}", color=ORANGE, fontsize=11)
    bot.annotate("", (STEP + 8, syn_adv), (STEP + 8, true_adv),
                 arrowprops=dict(arrowstyle="<->", color=INK, lw=1.3))
    bot.text(STEP + 16, (syn_adv + true_adv) / 2, f"{syn_adv - true_adv:.3f}\noff", fontsize=11,
             va="center", color=INK)
    bot.set_xlabel("n (samples)")
    bot.set_title(f"Synthesis: same {F0:.0f} Hz over {STEP} samples")
    bot.legend(loc="upper left", fontsize=11, handlelength=1.8)
    S.save(fig, "8_pitch_3_phase")


# ------------------------------------------------------------------ 4 / 6. overlap-add
def overlap_add(align, name, title):
    out, frames = stretch(tone(60 * H), align)
    j = 12                                                     # steady state
    base = j * STEP
    lo, hi = 3 * STEP, 4 * STEP                                # the hop output after frame j+3

    fig, (top, bot) = plt.subplots(2, 1, figsize=(7.2, 7.6), gridspec_kw={"height_ratios": [1.35, 1]})
    for ax in (top, bot):
        ax.axvspan(lo, hi, color="#f2f2f2", zorder=0)
        ax.set_xlim(-40, 3 * STEP + N + 40)
    gap = 2.3
    for i, col in enumerate(FRAME_COLORS):
        y0 = (3 - i) * gap
        n = i * STEP + np.arange(N)
        top.plot(n, frames[j + i] + y0, color=col, lw=0.9)
        top.text(i * STEP + 15, y0 + 0.25, f"frame {i}", color=col, fontsize=11, fontweight="bold")
    top.text((lo + hi) / 2, 3 * gap + 1.25, f"output\n{STEP} samples", ha="center", va="bottom",
             fontsize=11, color=INK)
    top.set_ylim(-1.3, 3 * gap + 2.6)
    top.set_yticks([])
    top.grid(axis="y", visible=False)
    top.set_ylabel("iFFT × window")
    top.set_title(title)

    seg = out[base:base + 3 * STEP + N]
    bot.plot(np.arange(len(seg)), seg, color=BLUE if align else ORANGE, lw=0.9)
    bot.set_ylim(-1.35, 1.35)
    bot.set_yticks([-1, 0, 1])
    bot.set_xlabel("n (output samples)")
    bot.set_ylabel("amplitude")
    bot.set_title("Sum / Σ window²")
    env = np.abs(out[20 * STEP:40 * STEP])
    print(f"{name}: rms {np.sqrt(np.mean(out[20 * STEP:40 * STEP] ** 2)):.3f}, peak {env.max():.3f}")
    S.save(fig, name)


# ------------------------------------------------------------------ 5. resample
def resample_fig():
    out, _ = stretch(tone(60 * H), True)
    start = 20 * STEP
    chunk = out[start:start + STEP]
    res = resample(out, start)
    fig, (top, bot) = plt.subplots(2, 1, figsize=(7.2, 6.4))
    for ax, y, length, f, col, title in (
            (top, chunk, STEP, F0, BLUE, f"Stretched hop: {STEP} samples"),
            (bot, res, H, F0 * RATIO, ORANGE, f"Resampled to {H} samples (windowed sinc)")):
        ax.plot(np.arange(length), y, color=col, lw=1.8)
        ax.axvline(length, color="#bbbbbb", lw=1.2)
        cycles = F0 * STEP / FS
        ax.text(0.99, 0.95, f"{cycles:.2f} cycles in {length} samples → {f:.0f} Hz",
                transform=ax.transAxes, ha="right", va="top", fontsize=12, color=INK,
                bbox=dict(fc="white", ec="none", pad=2))
        ax.set_xlim(0, STEP + 20)
        ax.set_xticks([0, 128, 256, 384, 512, 645])
        ax.set_ylim(-1.3, 1.6)
        ax.set_yticks([-1, 0, 1])
        ax.set_ylabel("amplitude")
        ax.set_title(title)
    bot.set_xlabel("n (samples)")
    # check the shifted frequency on a long stretch of output
    long = np.concatenate([resample(out, s) for s in range(20 * STEP, 50 * STEP, STEP)])
    spec = np.abs(np.fft.rfft(long * np.hanning(len(long)), 1 << 18))
    print(f"resampled peak: {np.argmax(spec) * FS / (1 << 18):.1f} Hz (expected {F0 * RATIO:.1f})")
    S.save(fig, "8_pitch_5_resample")


# ------------------------------------------------------------------ summary: the three steps
def summary():
    hops_shown = 4
    out, _ = stretch(tone(60 * H), True)
    start = 20 * STEP
    x_in = tone(hops_shown * H)
    stretched = out[start:start + hops_shown * STEP]
    shifted = np.concatenate([resample(out, start + i * STEP) for i in range(hops_shown)])

    fig, axes = plt.subplots(3, 1, figsize=(7.2, 9.4), sharex=True)
    rows = (
        (x_in, H, f"1. Cut into {H}-sample segments", None,
         f"{F0:.0f} Hz · {hops_shown * H} samples"),
        (stretched, STEP, f"2. Stretch each to {STEP} samples", "↓ align phase",
         f"{F0:.0f} Hz (same pitch) · {hops_shown * STEP} samples"),
        (shifted, H, f"3. Resample each {STEP} → {H}", "↓ resample",
         f"{F0 * RATIO:.0f} Hz (× {RATIO:.2f}) · {hops_shown * H} samples"),
    )
    for ax, (y, seg, title, badge, info) in zip(axes, rows):
        for i, col in enumerate(FRAME_COLORS[:hops_shown]):
            n = np.arange(i * seg, (i + 1) * seg + (1 if i < hops_shown - 1 else 0))
            ax.plot(n, y[n[0]:n[-1] + 1], color=col, lw=1.4)
            ax.axvline(i * seg, color="#bbbbbb", lw=1, ls="--")
            ax.text(i * seg + seg / 2, 1.22, f"{seg}", ha="center", va="bottom",
                    fontsize=10.5, color=col, fontweight="bold")
        ax.axvline(hops_shown * seg, color="#bbbbbb", lw=1, ls="--")
        ax.text(0.995, 0.03, info, transform=ax.transAxes, ha="right", va="bottom", fontsize=11,
                color=INK, bbox=dict(fc="white", ec="none", pad=2))
        ax.set_ylim(-1.35, 1.75)
        ax.set_yticks([-1, 0, 1])
        ax.set_ylabel("amplitude")
        ax.set_title(title)
        if badge:
            ax.text(1.0, 1.035, badge, transform=ax.transAxes, ha="right", va="bottom",
                    fontsize=13, fontweight="bold", color=ORANGE)
    axes[-1].set_xlim(-30, hops_shown * STEP + 30)
    axes[-1].set_xticks([0, 512, 1024, 1536, 2048, 2580])
    axes[-1].set_xlabel("n (samples)")
    S.save(fig, "8_pitch_summary")


# ------------------------------------------------------------------ app output: aligned vs not
def align_compare():
    from airdj.audio.realtime_pitch import StreamingPitch

    class NoAlign(StreamingPitch):
        def _frame(self, samples, target):
            self.previous = None              # synthesis phase = this frame's analysis phase
            return super()._frame(samples, target)

    x = tone(2 * FS)                          # 2 s; start at 0 st (re-locked), glide to +4 like a gesture
    shown = int(0.06 * FS)                    # 60 ms
    t = np.arange(shown) / FS * 1000
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 6.4), sharex=True)
    for ax, cls, col, title in ((axes[0], StreamingPitch, BLUE, "Phase aligned (the app)"),
                                (axes[1], NoAlign, ORANGE, "Not aligned")):
        pv = cls()
        pv.prime(x[:N + H], 0)
        y = pv.process(x[N + H:], ST)[FS:FS + shown]
        rms_db = round(20 * np.log10(np.sqrt(np.mean(y ** 2)) / np.sqrt(0.5)), 1) + 0.0
        ax.plot(t, y, color=col, lw=1.1)
        ax.text(0.995, 0.97, f"{F0 * RATIO:.0f} Hz · rms {rms_db:+.1f} dB vs input",
                transform=ax.transAxes, ha="right", va="top", fontsize=11, color=INK,
                bbox=dict(fc="white", ec="none", pad=2))
        ax.set_ylim(-1.3, 1.6)
        ax.set_yticks([-1, 0, 1])
        ax.set_ylabel("amplitude")
        ax.set_title(title)
        print(f"{title}: rms {rms_db:+.1f} dB, peak {np.abs(y).max():.2f}")
    axes[1].set_xlim(0, shown / FS * 1000)
    axes[1].set_xlabel("time (ms)")
    S.save(fig, "8_pitch_align_compare")


if __name__ == "__main__":
    hops()
    fft_frame()
    phase()
    overlap_add(True, "8_pitch_4_overlap_add", "Phase-aligned frames, 645 apart")
    resample_fig()
    overlap_add(False, "8_pitch_6_no_align", "Without phase alignment, 645 apart")
    summary()
    align_compare()
