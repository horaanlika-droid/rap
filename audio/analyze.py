import numpy as np, tools as T

x = T.read_audio('01_original_extract.wav'); m = x.mean(1)
sr = T.SR

# ---- onset envelope (spectral flux) ----
n_fft, hop = 1024, 256
X = T.stft_mag(m, n_fft, hop)
S = np.log1p(X * 100)
flux = np.maximum(0, np.diff(S, axis=0)).sum(1)
flux = flux - flux.mean()
fps = sr / hop

# ---- tempo via autocorrelation of flux ----
ac = np.correlate(flux, flux, 'full')[len(flux)-1:]
ac /= ac[0]
lags = np.arange(len(ac)) / fps
cand = (lags > 0.3) & (lags < 1.2)          # 50..200 BPM
peak = lags[cand][np.argmax(ac[cand])]
print(f"tempo estimate: {60/peak:.1f} BPM (lag {peak:.3f}s)")
# top candidates
idx = np.argsort(ac[cand])[::-1][:8]
for i in idx:
    print(f"   {60/lags[cand][i]:6.1f} BPM  corr={ac[cand][i]:.3f}")

# ---- kick pattern: low band onsets ----
freqs = np.fft.rfftfreq(n_fft, 1/sr)
low = X[:, (freqs > 30) & (freqs < 120)].sum(1)
lowf = np.maximum(0, np.diff(low)); lowf = lowf / lowf.max()
bt = (60/peak)
print("\nkick-band onset peaks (first 12 s):")
onsets = []
for i in range(1, len(lowf)-1):
    if lowf[i] > 0.35 and lowf[i] >= lowf[i-1] and lowf[i] >= lowf[i+1]:
        t = i*hop/sr
        if not onsets or t - onsets[-1] > 0.12:
            onsets.append(t)
print(np.round([o for o in onsets if o < 12], 3))
print("mean inter-onset:", np.mean(np.diff(onsets)) if len(onsets) > 1 else None)

# ---- chroma / key ----
# simple log-freq chroma from STFT
f0 = 55.0
chroma = np.zeros(12)
Xm = X.mean(0)
for k, f in enumerate(freqs):
    if 55 < f < 2000:
        midi = 69 + 12*np.log2(f/440)
        chroma[int(round(midi)) % 12] += Xm[k]
chroma /= chroma.sum()
names = ['C','C#','D','D#','E','F','F#','G','G#','A','A#','B']
order = np.argsort(chroma)[::-1]
print("\nchroma (top 6):", [(names[i], round(chroma[i], 3)) for i in order[:6]])

# ---- structure: RMS + spectral centroid per second ----
cent = (X * freqs).sum(1) / (X.sum(1) + 1e-9)
rms = np.sqrt(np.convolve(m**2, np.ones(2048)/2048, 'same'))[::sr]
print("\nper-second: rms dB / centroid Hz")
for s in range(0, 60, 2):
    seg = slice(s*sr, (s+2)*sr)
    r = 20*np.log10(np.sqrt((m[seg]**2).mean())+1e-12)
    c = cent[int(s*fps):int((s+2)*fps)].mean()
    print(f"  {s:2d}-{s+2:2d}s  rms={r:6.1f}  centroid={c:6.0f}")
