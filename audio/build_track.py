"""Step 4: master the arranged full track and export deliverables."""
import numpy as np
import scipy.signal as sg
import tools as T
import dsp
import master as M

SR = T.SR
BAR = 4 * 60 / 134.0
GRID0 = 0.015

mix = T.read_audio('work/mix_premaster.wav')
print(f'premaster: {len(mix)/SR:.2f}s  peak {T.db(mix).max():.2f} dBFS')


def bar_rms(x, n_bars=68, smooth=2):
    """Per-bar RMS (dB) envelope of a track on the 134 BPM grid."""
    out = np.zeros(n_bars)
    for b in range(n_bars):
        i = int((GRID0 + b * BAR) * SR)
        j = min(len(x), int((GRID0 + (b + 1) * BAR) * SR))
        seg = x[i:j]
        out[b] = 20 * np.log10(np.sqrt((seg ** 2).mean()) + 1e-12) if len(seg) else -120
    if smooth > 1:
        k = np.ones(smooth) / smooth
        out = np.convolve(np.pad(out, (smooth // 2, smooth // 2), mode='edge'), k, mode='valid')
    return out


def envelope_from_bars(vals, n):
    """Piecewise-constant per-bar curve -> sample envelope with short crossfades."""
    env = np.zeros(n)
    for b in range(len(vals)):
        i = int((GRID0 + b * BAR) * SR)
        j = min(n, int((GRID0 + (b + 1) * BAR) * SR))
        if j > i:
            env[i:j] = vals[b]
    xf = int(0.25 * SR)
    k = np.ones(xf) / xf
    return np.convolve(np.pad(env, (xf // 2, xf // 2), mode='edge'), k, mode='valid')[:n]


# ---------------------------------------------------------------- master chain
y = dsp.highpass(mix, 26, 2)
y = M.spectral_air(y, band=(3000, 13000), boost_db=2.0)
y = dsp.stft_apply(y, lambda f: dsp.eq_curve(f, [
    (20, -4), (35, 0), (90, 0), (160, -1.0), (350, -0.8),
    (1000, 0), (2500, 0.8), (6000, 0.6), (14000, 0), (20000, -1)]))

pre_env = bar_rms(y)

Z, g = M.master(y, target_lufs=-10.2, ceiling=-1.2)
Z = dsp.limit_true_peak(Z, ceiling_db=-1.2)
print(f'chain gain {20*np.log10(g):+.1f} dB -> {dsp.measure_lufs("/tmp/_x.wav") if False else ""}')

# ---------------------------------------------------------------- macro-dynamics
# The limiter squashes the intro/break/outro arcs (GR is biggest where the track is
# densest). Re-impose the arrangement's envelope with a slow gain curve.
post_env = bar_rms(Z)
corr_db = np.clip((pre_env - post_env) - np.median(pre_env - post_env), -6.0, 3.0)
corr_db = np.convolve(np.pad(corr_db, (1, 1), mode='edge'), np.ones(3) / 3, mode='valid')
Z = Z * (10 ** (envelope_from_bars(corr_db, len(Z)) / 20))[:, None]
Z2, curve = M.restore_macro_dynamics(y, Z, max_cut=-7.0, max_boost=2.5, smooth=3)
Z2 = dsp.limit_true_peak(Z2, ceiling_db=-1.2)
print(f'bar-arc correction {corr_db.min():+.1f}..{corr_db.max():+.1f} dB, '
      f'fine arc {curve.min():+.1f}..{curve.max():+.1f} dB')

# final loudness trim
for _ in range(3):
    T.write_audio('/tmp/_mt.wav', Z2, bit_depth=32)
    lufs = dsp.measure_lufs('/tmp/_mt.wav')['integrated']
    if abs(lufs + 9.6) < 0.15:
        break
    g2 = 10 ** ((-9.6 - lufs) / 20)
    Z2 = dsp.limit_true_peak(Z2 * g2, ceiling_db=-1.2)

print('macro-dynamics correction (dB per section):')
for a, b, n in [(0, 8, 'intro'), (8, 24, 'verse1'), (24, 32, 'hook1'), (32, 36, 'break'),
                (36, 52, 'verse2'), (52, 60, 'hook2'), (60, 68, 'outro')]:
    print(f'  {n:7s} {corr_db[a:b].mean():+5.1f}')

OUT = '03_full_track'
T.write_audio(f'{OUT}.wav', Z2, bit_depth=24)
T.write_audio(f'{OUT}_16b.wav', Z2, bit_depth=16)
print(OUT, dsp.measure_lufs(f'{OUT}.wav'))
