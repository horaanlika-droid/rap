"""DSP toolkit: EQ, multiband dynamics, exciter, widening, limiter, LUFS metering."""
import numpy as np
import scipy.signal as sg
import subprocess, re, os
import tools as T

FF = T.FFMPEG


# ---------------------------------------------------------------- EQ (STFT domain)
def eq_curve(freqs, points):
    """points: list of (Hz, dB). Interpolated in log-frequency, smooth."""
    pts = np.array(points, float)
    lf = np.log10(np.maximum(pts[:, 0], 1.0))
    target = np.interp(np.log10(np.maximum(freqs, 1.0)), lf, pts[:, 1])
    return target


def stft_apply(x, gain_db_fn, n_fft=4096, hop=1024):
    """Apply a frequency-dependent gain curve via STFT overlap-add (COLA-normalised)."""
    mono = x.ndim == 1
    if mono:
        x = x[:, None]
    n = x.shape[0]
    pad = n_fft
    win = np.hanning(n_fft)
    freqs = np.fft.rfftfreq(n_fft, 1 / T.SR)
    g = 10 ** (gain_db_fn(freqs) / 20.0)
    out = np.zeros((n + 2 * pad, x.shape[1]))
    xp = np.pad(x, ((pad, pad), (0, 0)))
    wsum = np.zeros(n + 2 * pad)
    for i in range(0, len(xp) - n_fft, hop):
        seg = xp[i:i + n_fft] * win[:, None]
        X = np.fft.rfft(seg, axis=0) * g[:, None]
        y = np.fft.irfft(X, n=n_fft, axis=0) * win[:, None]
        out[i:i + n_fft] += y
        wsum[i:i + n_fft] += win ** 2
    wsum[wsum < 1e-8] = 1.0
    out /= wsum[:, None]
    out = out[pad:pad + n]
    return out[:, 0] if mono else out


def bandpass(x, lo, hi, order=4):
    sos = sg.butter(order, [lo, hi], btype='band', fs=T.SR, output='sos')
    return sg.sosfiltfilt(sos, x, axis=0)


def lowpass(x, fc, order=4):
    sos = sg.butter(order, fc, btype='low', fs=T.SR, output='sos')
    return sg.sosfiltfilt(sos, x, axis=0)


def highpass(x, fc, order=4):
    sos = sg.butter(order, fc, btype='high', fs=T.SR, output='sos')
    return sg.sosfiltfilt(sos, x, axis=0)


def linkwitz_split(x, fc, order=4):
    """LR-style crossover split into (low, high) that sums flat."""
    lp = lowpass(x, fc, order)
    hp = x - lp
    return lp, hp


# ---------------------------------------------------------------- dynamics
def env_follower(x, attack=0.005, release=0.12, sr=T.SR):
    """Peak/RMS envelope follower, sample-accurate, vectorised via scipy lfilter."""
    a_a = np.exp(-1.0 / (attack * sr))
    a_r = np.exp(-1.0 / (release * sr))
    rect = np.abs(x)
    out = np.empty_like(rect)
    prev = 0.0
    # two-stage: fast attack, slow release (loop in numpy is slow -> use numba-free block trick)
    for i in range(len(rect)):
        v = rect[i]
        c = a_a if v > prev else a_r
        prev = c * prev + (1 - c) * v
        out[i] = prev
    return out


def compressor(x, thresh_db=-20.0, ratio=2.0, attack=0.01, release=0.15,
               knee_db=6.0, makeup=None, sr=T.SR, block=512):
    """Feed-forward compressor on envelope derived from block peaks (fast, stable)."""
    n = len(x)
    # block envelope via max of |x| resampled, then smooth
    nb = int(np.ceil(n / block))
    pads = nb * block - n
    xp = np.pad(np.abs(x), (0, pads))
    peaks = xp.reshape(nb, block).max(1)
    env = sg.lfilter([1 - np.exp(-1 / (attack * sr / block))],
                     [1, -np.exp(-1 / (attack * sr / block))], peaks, axis=0)
    ar = np.exp(-1 / (release * sr / block))
    env2 = np.empty_like(env)
    prev = 0.0
    for i in range(len(env)):
        c = ar if env[i] < prev else 0.0
        prev = c * prev + (1 - c) * env[i] if c else env[i]
        env2[i] = prev
    env_full = np.repeat(env2, block)[:n]
    lvl = 20 * np.log10(np.maximum(env_full, 1e-9))
    over = lvl - thresh_db
    # soft knee
    gain_db = np.where(over <= -knee_db / 2, 0.0,
              np.where(over >= knee_db / 2,
                       -over * (1 - 1 / ratio),
                       -((over + knee_db / 2) ** 2) / (2 * knee_db) * (1 - 1 / ratio)))
    if makeup is None:
        makeup = 0.0
    return x * 10 ** ((gain_db + makeup) / 20.0)


def _auto_makeup(x_in, x_out, max_db=9.0):
    ri = np.sqrt((x_in ** 2).mean()) + 1e-12
    ro = np.sqrt((x_out ** 2).mean()) + 1e-12
    return min(max_db, 20 * np.log10(ri / ro))


def bus_compress(x, thresh_db=-18.0, ratio=1.8, attack=0.02, release=0.18, max_makeup=6.0):
    """Glue/bus compression with automatic makeup so loudness is preserved."""
    if x.ndim == 1:
        x = x[:, None]
        mono = True
    else:
        mono = False
    out = np.stack([compressor(x[:, c], thresh_db=thresh_db, ratio=ratio,
                               attack=attack, release=release, makeup=0.0)
                    for c in range(x.shape[1])], 1)
    mk = _auto_makeup(x, out, max_makeup)
    out *= 10 ** (mk / 20)
    return out[:, 0] if mono else out


def multiband_compress(x, xover=(180, 2600), params=None):
    if params is None:
        params = [dict(thresh_db=-24, ratio=2.2, attack=0.02, release=0.18),
                  dict(thresh_db=-22, ratio=1.8, attack=0.008, release=0.10),
                  dict(thresh_db=-26, ratio=1.6, attack=0.003, release=0.07)]
    if x.ndim == 1:
        x = x[:, None]
    lo, rest = linkwitz_split(x, xover[0])
    mid, hi = linkwitz_split(rest, xover[1])
    outs = []
    for band, p in zip((lo, mid, hi), params):
        comp = np.stack([compressor(band[:, c], **p) for c in range(x.shape[1])], 1)
        comp *= 10 ** (_auto_makeup(band, comp, 7.0) / 20)      # keep band loudness
        outs.append(comp)
    return sum(outs)


def saturate(x, drive=2.0, mix=0.35):
    y = np.tanh(x * drive) / np.tanh(drive)
    return (1 - mix) * x + mix * y


def exciter(x, lo=1200, hi=4000, drive=4.0, amount=0.12):
    """Generate harmonics of the presence band -> perceived brightness without hiss."""
    b = bandpass(x, lo, hi)
    h = np.tanh(b * drive)
    h = highpass(h, hi)          # keep only the new top harmonics
    return x + amount * h


def widen(x, amount=1.25, keep_mono_below=180):
    if x.ndim == 1:
        return x
    mid = x.mean(1)
    side = (x[:, 0] - x[:, 1]) / 2
    side_lo, side_hi = linkwitz_split(side, keep_mono_below)
    side_new = side_lo + side_hi * amount
    return np.stack([mid + side_new, mid - side_new], 1)


def limiter(x, ceiling_db=-1.0, lookahead=0.005, release=0.08, sr=T.SR):
    """Lookahead brickwall peak limiter (vectorised, ~0.5 dB max overshoot)."""
    from scipy.ndimage import minimum_filter1d
    if x.ndim == 1:
        x = x[:, None]
        mono = True
    else:
        mono = False
    ceil = 10 ** (ceiling_db / 20)
    peak = np.abs(x).max(1)
    la = max(1, int(lookahead * sr))
    need = ceil / np.maximum(peak, 1e-9)
    g = np.minimum(1.0, need)
    g = minimum_filter1d(g, size=2 * la + 1, mode='nearest')   # attack reaches ahead of peak
    a = np.exp(-1 / (release * sr))
    g_rel = sg.lfilter([1 - a], [1, -a], g)
    g = np.minimum(g, g_rel)
    y = x * g[:, None]
    # final safety: soft-clip the last fraction of a dB
    y = np.where(np.abs(y) > ceil, np.sign(y) * (ceil + (1 - ceil) * np.tanh((np.abs(y) - ceil) / (1 - ceil))), y)
    return (y[:, 0] if mono else y)


# ---------------------------------------------------------------- metering
def measure_lufs(path):
    out = subprocess.run([FF, "-hide_banner", "-nostats", "-i", path,
                          "-af", "ebur128=peak=true", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    i = re.findall(r"I:\s+(-?[\d.]+) LUFS", out)
    lra = re.findall(r"LRA:\s+(-?[\d.]+) LU", out)
    tp = re.findall(r"Peak:\s+(-?[\d.]+) dBFS", out)
    return dict(integrated=float(i[-1]) if i else None,
                lra=float(lra[-1]) if lra else None,
                true_peak=float(tp[-1]) if tp else None)


def limit_true_peak(x, ceiling_db=-1.0, os=4, sr=T.SR, iters=3):
    """Limit inter-sample (true) peaks: detect and reduce in a 4x oversampled domain."""
    from scipy.ndimage import minimum_filter1d
    if x.ndim == 1:
        x = x[:, None]
        mono = True
    else:
        mono = False
    limit = ceiling_db
    for _ in range(iters):
        ys = sg.resample_poly(x, os, 1, axis=0)
        ceil = 10 ** (limit / 20)
        peak = np.abs(ys).max(1)
        g = np.minimum(1.0, ceil / np.maximum(peak, 1e-9))
        la = os * max(1, int(0.004 * sr))
        g = minimum_filter1d(g, size=2 * la + 1, mode='nearest')
        a = np.exp(-1 / (0.07 * sr * os))
        g = np.minimum(g, sg.lfilter([1 - a], [1, -a], g))
        x = sg.resample_poly(ys * g[:, None], 1, os, axis=0)
        tp = 20 * np.log10(max(np.abs(sg.resample_poly(x, os, 1, axis=0)).max(), 1e-9))
        if tp <= ceiling_db + 0.05:
            break
        limit -= (tp - ceiling_db) + 0.1        # tighten and retry
    return x[:, 0] if mono else x
