"""Restoration + mastering chain for the extracted audio."""
import numpy as np
import scipy.signal as sg
import dsp
import tools as T


def spectral_air(x, band=(2500, 14000), boost_db=9.0, n_fft=2048, hop=512, floor_pct=12):
    """Raise the top end only where real signal sits above the noise floor.

    The source is a muffled, likely re-encoded mix: a static high shelf would mostly
    amplify codec hiss. This is a content-adaptive shelf (Wiener-ish mask on the
    residual above a per-bin noise estimate).
    """
    if x.ndim == 1:
        x = x[:, None]
    n, nch = x.shape
    win = np.hanning(n_fft)
    freqs = np.fft.rfftfreq(n_fft, 1 / T.SR)
    # bell centred in the presence/sibilance zone; tapers off where codec hiss lives
    lf = np.log2(np.maximum(freqs, 1))
    shape = np.exp(-0.5 * ((lf - np.log2(5200.0)) / 1.20) ** 2)
    shape *= np.clip((lf - np.log2(1800.0)) / 0.8, 0, 1)      # nothing below ~1.8 kHz
    target = 10 ** (boost_db * shape / 20.0)

    pad = n_fft
    xp = np.pad(x, ((pad, pad), (0, 0)))
    starts = list(range(0, len(xp) - n_fft, hop))
    W = np.hanning(n_fft)[:, None]
    S = np.stack([np.fft.rfft(xp[i:i + n_fft] * W, axis=0) for i in starts])   # (frames, bins, ch)
    mag = np.abs(S).mean(2).T                                                   # (bins, frames)
    noise = np.percentile(mag, floor_pct, axis=1, keepdims=True)
    mask = np.clip((mag / np.maximum(noise * 2.2, 1e-9)) ** 2, 0, 1)
    mask = sg.fftconvolve(mask, np.ones((1, 7)) / 7, mode='same')
    gain = 1 + (target[:, None] - 1) * mask                                     # (bins, frames)

    out = np.zeros((len(xp), nch))
    wsum = np.zeros(len(xp))
    for j, i in enumerate(starts):
        y = np.fft.irfft(S[j] * gain[:, j:j + 1], n=n_fft, axis=0) * W
        out[i:i + n_fft] += y
        wsum[i:i + n_fft] += win ** 2
    wsum[wsum < 1e-8] = 1.0
    out = (out / wsum[:, None])[pad:pad + n]
    return out[:, 0] if nch == 1 else out


def restore(x):
    """Fix the tonal balance: rumble out, mud out, clarity + air in."""
    mono = x.ndim == 1
    if mono:
        x = x[:, None]

    x = dsp.highpass(x, 28, 2)                       # rumble / DC
    x = dsp.stft_apply(x, lambda f: dsp.eq_curve(f, [
        (20, -6.0), (30, 0.0), (60, 0.0), (120, -0.5),
        (200, -3.0), (320, -2.5), (500, -0.5), (800, 0.0),
        (1400, 2.5), (2400, 3.0), (4000, 2.5), (9000, 1.0),
        (16000, 0.5), (20000, 0.0)]))
    x = spectral_air(x, boost_db=7.5)                # air, only above the noise floor
    x = dsp.exciter(x, lo=1200, hi=4200, drive=4.0, amount=0.07)
    return x[:, 0] if mono else x


def master(x, target_lufs=-9.5, ceiling=-1.0):
    """Glue compression, tonal sweetening, widen, limit, normalise."""
    if x.ndim == 1:
        x = x[:, None]
    x = dsp.multiband_compress(x)
    x = dsp.saturate(x, drive=1.6, mix=0.22)
    x = dsp.bus_compress(x, thresh_db=-20, ratio=1.9, attack=0.025, release=0.2, max_makeup=5.0)
    x = dsp.widen(x, amount=1.25)
    # loudness: iterate gain -> limit
    g = 10 ** ((-9.0 - (-22.0)) / 20)              # rough starting gain
    for _ in range(4):
        y = dsp.limiter(x * g, ceiling_db=ceiling)
        tmp = '/tmp/_m.wav'
        T.write_audio(tmp, y, bit_depth=32)
        l = dsp.measure_lufs(tmp)['integrated']
        if l is None:
            break
        g *= 10 ** ((target_lufs - l) / 20)
        if abs(target_lufs - l) < 0.15:
            break
    y = dsp.limiter(x * g, ceiling_db=ceiling)
    return np.clip(y, -1, 1), g


def short_term_db(x, win_s=0.4, hop_s=0.1, sr=T.SR):
    """Short-term RMS envelope (dB) on a regular frame grid."""
    n = len(x)
    w, h = int(win_s * sr), int(hop_s * sr)
    if n < w:
        return np.array([20 * np.log10(np.sqrt((x ** 2).mean()) + 1e-12)]), np.array([0.0])
    starts = np.arange(0, n - w + 1, h)
    vals = np.array([20 * np.log10(np.sqrt((x[i:i + w] ** 2).mean()) + 1e-12) for i in starts])
    centers = (starts + w / 2) / sr
    return vals, centers


def restore_macro_dynamics(pre, post, max_cut=-9.0, max_boost=3.0, smooth=5, sr=T.SR):
    """Re-impose the source's long-term level arc, which heavy limiting flattens.

    Uses the pre-master signal as the reference: the slow gain curve is whatever brings
    the limited signal's envelope back to the original shape (bounded, then smoothed).
    """
    ev_p, c = short_term_db(pre)
    ev_q, _ = short_term_db(post)
    m = min(len(ev_p), len(ev_q))
    corr = ev_p[:m] - ev_q[:m]
    corr -= np.median(corr)                  # remove the static master gain first
    corr = np.clip(corr, max_cut, max_boost)
    if smooth > 1:
        corr = np.convolve(np.pad(corr, (smooth // 2, smooth // 2), mode='edge'),
                           np.ones(smooth) / smooth, mode='valid')[:m]
    curve = np.interp(np.arange(len(post)) / sr, c[:m], corr)
    g = 10 ** (curve / 20)
    if post.ndim > 1:
        g = g[:, None]
    return post * g, curve
