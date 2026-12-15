import numpy as np, librosa, tools as T, scipy.signal as sg

x = T.read_audio('01_original_extract.wav'); m = x.mean(1)
sr = T.SR
BPM = 134.0
step = 60.0 / BPM / 4          # 16th = 0.11194 s
OFFSET = 0.0150
bar = step * 16

# --- band envelopes at fine resolution ---
hop = 64
fps = sr / hop
X = T.stft_mag(m, 2048, hop)
freqs = np.fft.rfftfreq(2048, 1 / sr)
tfr = np.arange(len(X)) * hop / sr

def env(lo, hi):
    return np.log1p(X[:, (freqs >= lo) & (freqs < hi)].sum(1) * 50)

kick = env(35, 110)
snare = env(180, 900)
hat = env(6000, 14000)

def flux(e):
    d = np.maximum(0, np.diff(e, prepend=e[0]))
    return d / (d.max() + 1e-9)

fk, fs, fh = flux(kick), flux(snare), flux(hat)

# --- sample each 16th step: peak flux within the step window ---
n_bars = int((len(m) / sr - OFFSET) / bar)
grid = []
for b in range(n_bars):
    row = []
    for s in range(16):
        t0 = OFFSET + b * bar + s * step
        sel = (tfr >= t0) & (tfr < t0 + step)
        row.append((fk[sel].max(), fs[sel].max(), fh[sel].max()))
    grid.append(np.array(row))
grid = np.array(grid)  # (bars, 16, 3)

np.save('grid.npy', grid)
print("bars:", n_bars)

# --- average pattern over the main body (skip the break bars) ---
body = grid[:14]
for i, (name, thr) in enumerate([('KICK', 0.45), ('SNARE', 0.45), ('HAT', 0.35)]):
    print(f"\n{name} presence by 16th (x = mean strength over 14 bars):")
    avg = body[:, :, i].mean(0)
    print('  step:  ' + ''.join(f'{s%4+1}' if s % 4 == 0 else '.' for s in range(16)))
    print('  avg :  ' + ''.join('X' if v > thr else ('x' if v > thr * 0.6 else '-') for v in avg))
    print('  per-step: ' + ' '.join(f'{v:.2f}' for v in avg))

# consistency: how stable is the pattern per bar for kick
print("\nKICK per bar (16 steps), 1=hit:")
for b in range(n_bars):
    print(f'  bar {b:2d}: ' + ''.join('K' if v > 0.45 else '.' for v in grid[b, :, 0]) +
          '   S:' + ''.join('S' if v > 0.45 else '.' for v in grid[b, :, 1]) +
          '   H:' + ''.join('h' if v > 0.30 else '.' for v in grid[b, :, 2]))
