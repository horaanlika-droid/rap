"""Step 2: restore + master the extracted 60 s track (same length, fixed sonics)."""
import numpy as np
import tools as T
import master as M
import dsp

SRC = '01_original_extract.wav'
OUT = '02_restored_master.wav'

x = T.read_audio(SRC)
print(f'source: {len(x)/T.SR:.2f}s  peak {T.db(x).max():.1f} dBFS  '
      f'rms {20*np.log10(np.sqrt((x**2).mean())):.1f} dBFS')

# the tail of the file is digital silence; trim to the last audible sample (+ small pad)
env = np.abs(x).max(1)
last = np.nonzero(env > 1e-4)[0][-1]
x = x[:min(len(x), last + int(0.05 * T.SR))]
print(f'trimmed silent tail -> {len(x)/T.SR:.2f}s')

r = M.restore(x)
y, g = M.master(r, target_lufs=-9.8, ceiling=-1.2)
y = dsp.limit_true_peak(y, ceiling_db=-1.2)
y, curve = M.restore_macro_dynamics(r, y)
y = dsp.limit_true_peak(y, ceiling_db=-1.2)
print(f'master gain applied: {20*np.log10(g):+.1f} dB; '
      f'macro-dynamics range {curve.min():+.1f}..{curve.max():+.1f} dB')
# re-trim loudness after the dynamic correction
for _ in range(3):
    T.write_audio('/tmp/_m2.wav', y, bit_depth=32)
    l = dsp.measure_lufs('/tmp/_m2.wav')['integrated']
    if abs(l + 9.8) < 0.2:
        break
    y = dsp.limit_true_peak(y * 10 ** ((-9.8 - l) / 20), ceiling_db=-1.2)

T.write_audio(OUT, y, bit_depth=24)
print('written', OUT, dsp.measure_lufs(OUT))

# also 16-bit + mp3 references
T.write_audio('02_restored_master_16b.wav', y, bit_depth=16)
