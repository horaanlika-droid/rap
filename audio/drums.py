"""Synthesised drum kit, 808, risers/impacts, reverb — all generated from scratch."""
import numpy as np
import scipy.signal as sg
import tools as T

SR = T.SR
rng = np.random.default_rng(7)


def _t(dur):
    return np.arange(int(dur * SR)) / SR


def _norm(x, peak=1.0):
    m = np.abs(x).max()
    return x * (peak / m) if m > 0 else x


def _fade(x, ms=3):
    n = max(1, int(ms * SR / 1000))
    x[:n] *= np.linspace(0, 1, n) ** 0.5
    x[-n:] *= np.linspace(1, 0, n) ** 0.5
    return x


def kick(dur=0.45, f_low=46.0, f_start=150.0, decay=0.17, click=0.5):
    t = _t(dur)
    f = f_low + f_start * np.exp(-t / 0.018)
    ph = 2 * np.pi * np.cumsum(f) / SR
    body = np.sin(ph) * np.exp(-t / decay)
    body = np.tanh(body * 1.8) * 0.95
    n = int(0.006 * SR)
    cl = np.zeros_like(t)
    cl[:n] = rng.normal(0, 1, n) * np.hanning(n)
    cl = sg.sosfilt(sg.butter(2, 1800, 'high', fs=SR, output='sos'), cl)
    y = body + click * _norm(cl)
    return _fade(_norm(y))


def snare(dur=0.28, tone=185.0, snap=0.55):
    t = _t(dur)
    body = (np.sin(2 * np.pi * tone * t) * 0.7 +
            np.sin(2 * np.pi * tone * 1.8 * t) * 0.3) * np.exp(-t / 0.055)
    nz = rng.normal(0, 1, len(t))
    nz = sg.sosfilt(sg.butter(2, [900, 7500], 'band', fs=SR, output='sos'), nz)
    nz = nz * np.exp(-t / 0.085)
    n = int(0.004 * SR)
    attack = np.zeros_like(t)
    attack[:n] = rng.normal(0, 1, n) * np.hanning(n)
    y = 0.55 * _norm(body) + snap * _norm(nz) + 0.3 * _norm(attack)
    return _fade(_norm(y))


def clap(dur=0.35, bursts=4):
    t = _t(dur)
    y = np.zeros_like(t)
    for b in range(bursts):
        off = int(b * 0.0075 * SR)
        seg = t[: len(t) - off]
        nz = rng.normal(0, 1, len(seg))
        nz = sg.sosfilt(sg.butter(2, [800, 3800], 'band', fs=SR, output='sos'), nz)
        env = np.exp(-seg / (0.018 if b < bursts - 1 else 0.13))
        y[off:] += nz * env
    return _norm(_fade(y))


def hat(dur=0.09, decay=0.028, metal=0.35):
    t = _t(dur)
    nz = rng.normal(0, 1, len(t))
    nz = sg.sosfilt(sg.butter(4, 7200, 'high', fs=SR, output='sos'), nz)
    ring = sum(np.sin(2 * np.pi * f * t + p) for f, p in
               [(5210, 0.1), (6790, 1.3), (8340, 2.7), (9870, 0.6)])
    ring = sg.sosfilt(sg.butter(2, 6000, 'high', fs=SR, output='sos'), ring)
    y = _norm(nz) * np.exp(-t / decay) + metal * 0.4 * _norm(ring) * np.exp(-t / decay * 1.4)
    return _norm(_fade(y))


def shaker(dur=0.11):
    t = _t(dur)
    nz = rng.normal(0, 1, len(t))
    nz = sg.sosfilt(sg.butter(2, [3500, 11000], 'band', fs=SR, output='sos'), nz)
    env = np.minimum(1, np.arange(len(t)) / (0.012 * SR)) * np.exp(-t / 0.045)
    return _norm(nz * env)


def rim(dur=0.12):
    t = _t(dur)
    y = (np.sin(2 * np.pi * 420 * t) * 0.6 + np.sin(2 * np.pi * 790 * t) * 0.4) * np.exp(-t / 0.022)
    nz = rng.normal(0, 1, len(t)) * exp_env(t, 0.006)
    nz = sg.sosfilt(sg.butter(2, 2000, 'high', fs=SR, output='sos'), nz)
    return _norm(_fade(y + 0.4 * _norm(nz)))


def exp_env(t, d):
    return np.exp(-t / d)


def bass808(f0, dur=0.7, glide=1.45, glide_t=0.045, decay=0.42, drive=2.2):
    t = _t(dur)
    f = f0 * (1 + (glide - 1) * np.exp(-t / glide_t))
    ph = 2 * np.pi * np.cumsum(f) / SR
    amp = np.minimum(1, np.arange(len(t)) / (0.004 * SR)) * np.exp(-t / decay)
    y = np.tanh(np.sin(ph) * drive) * amp
    y = sg.sosfilt(sg.butter(2, 24, 'high', fs=SR, output='sos'), y)
    return _norm(y, 0.95)


def riser(dur, f_from=300, f_to=9000, tone=True):
    t = _t(dur)
    nz = rng.normal(0, 1, len(t))
    # sweeping bandpass via time-varying one-pole approximation (block-wise)
    out = np.zeros_like(nz)
    nblk = 48
    idx = np.array_split(np.arange(len(t)), nblk)
    for k, ii in enumerate(idx):
        frac = k / (nblk - 1)
        fc = f_from * (f_to / f_from) ** frac
        lo, hi = max(60, fc * 0.55), min(SR / 2 - 100, fc * 1.8)
        seg = sg.sosfilt(sg.butter(2, [lo, hi], 'band', fs=SR, output='sos'), nz[max(0, ii[0] - 512): ii[-1] + 1])
        out[ii] = seg[-(len(ii)):]
    env = np.linspace(0, 1, len(t)) ** 2.2
    y = _norm(out) * env * 0.6
    if tone:
        fsw = np.linspace(f_from / 3, f_to / 3, len(t))
        ph = 2 * np.pi * np.cumsum(fsw) / SR
        y += 0.35 * np.sin(ph) * env
    return _fade(y, 40)


def impact(dur=1.6, f_from=68, f_to=28, decay=0.5):
    t = _t(dur)
    f = f_to + (f_from - f_to) * np.exp(-t / 0.12)
    ph = 2 * np.pi * np.cumsum(f) / SR
    body = np.sin(ph) * np.exp(-t / decay)
    nz = rng.normal(0, 1, len(t))
    nz = sg.sosfilt(sg.butter(2, [200, 6000], 'band', fs=SR, output='sos'), nz) * np.exp(-t / 0.22)
    y = np.tanh(0.9 * _norm(body) + 0.35 * _norm(nz))
    return _norm(_fade(y, 20))


def reverse_cymbal(dur):
    t = _t(dur)
    nz = rng.normal(0, 1, len(t))
    nz = sg.sosfilt(sg.butter(2, 4000, 'high', fs=SR, output='sos'), nz)
    env = (t / dur) ** 3
    return _norm(nz * env)


# ------------------------------------------------------------------ reverb
_IR_CACHE = {}


def make_ir(rt60=1.9, dur=None, seed=3):
    key = (rt60, seed)
    if key in _IR_CACHE:
        return _IR_CACHE[key]
    r = np.random.default_rng(seed)
    dur = dur or min(rt60 * 1.15, 3.5)
    t = _t(dur)
    ir = np.stack([r.normal(0, 1, len(t)) for _ in range(2)], 1)
    env = 10 ** (-3 * t / rt60)
    ir *= env[:, None]
    # damping: high frequencies decay faster
    lo = sg.sosfilt(sg.butter(2, 1200, 'low', fs=SR, output='sos'), ir, axis=0)
    hi = ir - lo
    hi *= (10 ** (-6 * t / rt60))[:, None]
    ir = lo + 0.55 * hi
    n = int(0.012 * SR)                      # early gap
    ir[:n] *= np.linspace(0, 1, n)[:, None]
    ir = ir / np.sqrt((ir ** 2).sum(0, keepdims=True))
    _IR_CACHE[key] = ir
    return ir


def reverb(x, rt60=1.9, wet=0.3, predelay=0.02, seed=3):
    if x.ndim == 1:
        x = np.stack([x, x], 1)
    ir = make_ir(rt60, seed=seed)
    pd = int(predelay * SR)
    src = np.vstack([np.zeros((pd, 2)), x])
    w = np.stack([sg.fftconvolve(src[:, c], ir[:, c])[:len(src)] for c in range(2)], 1)
    return (1 - wet) * src + wet * w * (np.abs(src).max() / max(np.abs(w).max(), 1e-9)) * 0.7


# ------------------------------------------------------------------ pad / keys
NOTE_FREQ = {}
for _i, _n in enumerate(['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']):
    for _o in range(0, 9):
        NOTE_FREQ[f'{_n}{_o}'] = 440.0 * 2 ** ((_i + 12 * (_o + 1) - 69) / 12)


def pad(notes, dur, attack=0.6, release=1.4, lp=1500.0, amp=0.3, seed=0, vib=0.15):
    """Warm additive pad, stereo-detuned, slowly filtered."""
    r = np.random.default_rng(seed)
    t = _t(dur + release)
    L = np.zeros_like(t)
    R = np.zeros_like(t)
    for n in notes:
        f0 = NOTE_FREQ[n]
        for d, side in [(1 - 0.0015, 0), (1 + 0.0015, 1), (1.0, 2)]:
            f = f0 * d
            lfo = 1 + 0.0015 * vib * np.sin(2 * np.pi * (0.13 + 0.07 * r.random()) * t + r.random() * 6)
            ph = 2 * np.pi * np.cumsum(f * lfo) / SR + r.random() * 6
            v = (np.sin(ph) + 0.22 * np.sin(2 * ph) + 0.08 * np.sin(3 * ph))
            v *= 1.0 / len(notes) / 3
            if side == 0:
                L += v
            elif side == 1:
                R += v
            else:
                L += v * 0.7
                R += v * 0.7
    env = np.ones_like(t)
    a = int(attack * SR)
    env[:a] = np.linspace(0, 1, a) ** 0.7
    rl = int(release * SR)
    env[-rl:] = np.linspace(1, 0, rl) ** 1.5
    y = np.stack([L, R], 1) * env[:, None]
    y = sg.sosfilt(sg.butter(2, lp, 'low', fs=SR, output='sos'), y, axis=0)
    m = np.abs(y).max()
    return y / m * amp if m > 0 else y
