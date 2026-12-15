"""Step 3: turn the 60 s clip into a full arranged track (intro/verse/hook/break/outro)."""
import numpy as np
import scipy.signal as sg
import tools as T
import dsp
import drums as D
import master as M
import os

SR = T.SR
BPM = 134.0
BEAT = 60.0 / BPM
BAR = BEAT * 4
STEP = BAR / 16
GRID0 = 0.015                     # measured bar-grid offset of the source

WORK = 'work'
os.makedirs(WORK, exist_ok=True)

# ---------------------------------------------------------------- material
if os.path.exists(f'{WORK}/restored.wav'):
    MAT = T.read_audio(f'{WORK}/restored.wav')
else:
    raw = T.read_audio('01_original_extract.wav')
    env = np.abs(raw).max(1)
    last = np.nonzero(env > 1e-4)[0][-1]
    raw = raw[:min(len(raw), last + int(0.05 * SR))]
    MAT = M.restore(raw)
    T.write_audio(f'{WORK}/restored.wav', MAT, bit_depth=24)
MAT = MAT / np.abs(MAT).max() * 0.8

# ---------------------------------------------------------------- helpers
def tv_filter(x, hp_curve=None, lp_curve=None, n_fft=2048, hop=512):
    """Time-varying spectral high/low pass. Curves are functions of (t_seconds)."""
    if x.ndim == 1:
        x = x[:, None]
    n, nch = x.shape
    win = np.hanning(n_fft)
    W = win[:, None]
    freqs = np.fft.rfftfreq(n_fft, 1 / SR)
    pad = n_fft
    xp = np.pad(x, ((pad, pad), (0, 0)))
    starts = list(range(0, len(xp) - n_fft, hop))
    out = np.zeros((len(xp), nch))
    wsum = np.zeros(len(xp))
    for i in starts:
        t = (i - pad) / SR
        g = np.ones_like(freqs)
        if lp_curve is not None:
            fc = np.clip(lp_curve(t), 60, SR / 2 - 200)
            g *= 1.0 / (1.0 + (freqs / fc) ** 4)
        if hp_curve is not None:
            fc = np.clip(hp_curve(t), 20, SR / 2 - 200)
            g *= 1.0 / (1.0 + (fc / np.maximum(freqs, 1e-6)) ** 4)
        y = np.fft.irfft(np.fft.rfft(xp[i:i + n_fft] * W, axis=0) * g[:, None], n=n_fft, axis=0) * W
        out[i:i + n_fft] += y
        wsum[i:i + n_fft] += win ** 2
    wsum[wsum < 1e-8] = 1.0
    return (out / wsum[:, None])[pad:pad + n, :]


def get_section(src_bar, n_bars):
    """Cut n_bars of the source starting at src_bar (grid-aligned)."""
    t0 = GRID0 + src_bar * BAR
    i0 = int(round(t0 * SR))
    i1 = i0 + int(round(n_bars * BAR * SR))
    seg = np.zeros((i1 - i0, 2))
    a, b = max(i0, 0), min(i1, len(MAT))
    if b > a:
        seg[a - i0:b - i0] = MAT[a:b]
    # 12 ms edge fades to keep seams click-free
    f = int(0.012 * SR)
    seg[:f] *= np.linspace(0, 1, f)[:, None]
    seg[-f:] *= np.linspace(1, 0, f)[:, None]
    return seg


# ---------------------------------------------------------------- timeline
# The clip is one continuous 32-bar performance, so the form plays it through once
# (intro -> verse -> hook), breaks down over the tail, then reprises it from the top
# and closes on a filtered outro. That keeps every vocal phrase fresh where it matters
# and makes the only repeat read as an intentional reprise.
SECTIONS = [
    # dst_bar, src_bar, n_bars, kind
    (0,   0,  8, 'intro'),      # src 0-7  filtered, drums build
    (8,   8, 16, 'verse'),      # src 8-23 continuous from the intro
    (24, 24,  8, 'hook'),       # src 24-31
    (32, 28,  4, 'break'),      # src 28-31 breakdown (filtered tail)
    (36,  0, 16, 'verse'),      # src 0-15 reprise from the top
    (52, 16,  8, 'hook'),       # src 16-23
    (60, 24,  8, 'outro'),      # src 24-31 closing, filtered + fade
]
TOTAL_BARS = 68
N = int(np.ceil(TOTAL_BARS * BAR * SR)) + SR
song = np.zeros((N, 2))
bar_t = lambda b: GRID0 + b * BAR

# section processing (all relative to section start, t in seconds)
def process(seg, kind, n_bars):
    dur = len(seg) / SR
    if kind == 'intro':
        y = tv_filter(seg, hp_curve=lambda t: 110 - 60 * (t / dur),
                      lp_curve=lambda t: 480 * (7.0 ** (t / dur)))          # 480 Hz -> 3.4 kHz
        y = dsp.stft_apply(y, lambda f: dsp.eq_curve(f, [(20, -6), (60, -2), (120, -1), (400, 0), (4000, 0), (12000, 1)]))
    elif kind == 'break':
        y = tv_filter(seg, hp_curve=lambda t: 200 + 200 * (t / dur),
                      lp_curve=lambda t: 1600 * (0.45 ** (t / dur)))
    elif kind == 'outro':
        y = tv_filter(seg, hp_curve=lambda t: 40 + 260 * (t / dur) ** 2,
                      lp_curve=lambda t: 7000 * (0.05 ** (t / dur)))
    elif kind == 'hook':
        y = tv_filter(seg, hp_curve=lambda t: 46)                            # make room for the 808
        y = dsp.stft_apply(y, lambda f: dsp.eq_curve(f, [(20, -4), (46, 0), (1000, 0), (3000, 1.5), (8000, 1.0), (16000, 0)]))
    else:  # verse
        y = tv_filter(seg, hp_curve=lambda t: 32)
    return y


for dst, src, nb, kind in SECTIONS:
    seg = process(get_section(src, nb), kind, nb)
    i = int(round(bar_t(dst) * SR))
    song[i:i + len(seg)] += seg[:max(0, min(len(seg), N - i))]

# ---------------------------------------------------------------- drum bus
drums = np.zeros((N, 2))
fx = np.zeros((N, 2))

# how loud the added layer sits per section kind (the source already has a full beat,
# so this is a reinforcement/arrangement layer, not a replacement kit)
KIND_GAIN = {'intro': 0.45, 'verse': 0.85, 'hook': 0.22, 'break': 0.80, 'outro': 0.60}

BUS = drums

def place(sig, t, gain=1.0, pan=0.0):
    i = int(round(t * SR))
    if i >= N:
        return
    j = min(N, i + len(sig))
    if j <= i:
        return
    seg = sig[:j - i] * gain
    BUS[i:j, 0] += seg * np.sqrt(0.5 * (1 - pan))
    BUS[i:j, 1] += seg * np.sqrt(0.5 * (1 + pan))


K_KICK, K_SN, K_CLAP, K_HAT, K_OPEN = D.kick(), D.snare(), D.clap(), D.hat(), D.hat(dur=0.35, decay=0.16)
K_SH, K_RIM = D.shaker(), D.rim()
K_808 = {n: D.bass808(f) for n, f in [('F1', 43.65), ('Bb1', 58.27), ('C2', 65.41), ('G1', 49.0)]}
K_RISER, K_REVCYM, K_IMPACT = None, None, D.impact()

MIX = dict(kick=0.42, snare=0.20, clap=0.27, hat=0.125, open=0.11, shaker=0.055,
           rim=0.075, b808=0.15, riser=0.15, impact=0.30, revcym=0.09)

EIGHTHS = [1, 3, 5, 7, 9, 11, 13, 15]
SIXTEENTHS = list(range(16))

for dst, src, nb, kind in SECTIONS:
    BUS = drums
    sec_gain = 1.0
    base = bar_t(dst)
    for b in range(nb):
        bt = base + b * BAR
        bar_sec = b
        if kind == 'verse':
            for s in EIGHTHS:
                place(K_HAT, bt + s * STEP, MIX['hat'] * (1.15 if s in (3, 11) else 0.85) * (0.8 + 0.4 * (s % 4 == 1)), 0.12)
            for s in (3, 11):
                place(K_CLAP, bt + s * STEP, MIX['clap'] * 0.8, -0.08)
            if b % 2 == 1:
                place(K_SN, bt + 15 * STEP, MIX['snare'] * 0.45, 0.05)
                place(K_RIM, bt + 6 * STEP, MIX['rim'] * 0.6, -0.2)
        elif kind == 'hook':
            for s in EIGHTHS:
                place(K_HAT, bt + s * STEP, MIX['hat'] * (1.3 if s in (3, 11) else 1.0), 0.12)
            for s in (6, 14):
                place(K_HAT, bt + s * STEP, MIX['hat'] * 0.6, -0.15)
            if b % 2 == 0:
                place(K_OPEN, bt + 15 * STEP, MIX['open'], 0.2)
            for s in (3, 11):
                place(K_CLAP, bt + s * STEP, MIX['clap'], -0.08)
                place(K_SN, bt + s * STEP, MIX['snare'] * 0.7, 0.05)
            for s in SIXTEENTHS[::2]:
                place(K_SH, bt + s * STEP, MIX['shaker'] * (0.7 if s % 4 else 1.0), 0.3)
            for s in (0, 10):
                place(K_KICK, bt + s * STEP, MIX['kick'])
            note = 'F1' if (dst // 2) % 2 == 0 else 'Bb1'
            nm = 'F1' if (b // 2) % 2 == 0 else ('Bb1' if (b // 2) % 4 == 1 else 'C2')
            place(K_808[nm], bt + 0 * STEP, MIX['b808'])
            place(K_808[nm], bt + 10 * STEP, MIX['b808'] * 0.75)
        elif kind == 'intro':
            if b >= 2:
                for s in EIGHTHS:
                    place(K_HAT, bt + s * STEP, MIX['hat'] * 0.8 * (1.0 if b > 3 else 0.7), 0.12)
            if b >= 4:
                for s in (0, 10):
                    place(K_KICK, bt + s * STEP, MIX['kick'] * 0.8)
                place(K_808['F1' if b % 2 == 0 else 'Bb1'], bt, MIX['b808'] * 0.7)
            if b >= 5:
                for s in (3, 11):
                    place(K_CLAP, bt + s * STEP, MIX['clap'] * 0.7, -0.08)
        elif kind == 'break':
            if b == 0:
                place(K_CLAP, bt + 3 * STEP, MIX['clap'] * 0.5, -0.1)
            if b >= 1:
                place(K_RIM, bt + 8 * STEP, MIX['rim'] * 0.7, 0.2)
            if b == 3:
                for s in (0, 3, 6, 8, 10, 12, 13, 14, 15):
                    place(K_SN, bt + s * STEP, MIX['snare'] * 0.5 * (1 + 0.15 * (s > 12)), 0.0)

# apply the per-section weights to the rumble/percussion layer
for dst, src, nb, kind in SECTIONS:
    i = int(round(bar_t(dst) * SR)); j = min(N, int(round(bar_t(dst + nb) * SR)) + int(1.2 * SR))
    drums[i:j] *= KIND_GAIN[kind]

# risers / impacts / reverses on the section seams
BUS = fx
def riser(dur):
    return D.riser(dur)

place(D.riser(6 * BAR), bar_t(2), MIX['riser'])
place(D.riser(2 * BAR), bar_t(30), MIX['riser'] * 0.8)
place(D.riser(4 * BAR), bar_t(32), MIX['riser'] * 0.7)
place(D.riser(2 * BAR), bar_t(58), MIX['riser'])
place(D.riser(2 * BAR), bar_t(50), MIX['riser'] * 0.6)
place(D.impact(), bar_t(8), MIX['impact'])
place(D.impact(), bar_t(24), MIX['impact'])
place(D.impact(), bar_t(36), MIX['impact'])
place(D.impact(), bar_t(52), MIX['impact'])
place(D.impact(1.2), bar_t(60), MIX['impact'] * 0.8)
for b, g in [(7, 0.6), (23, 0.6), (31, 0.5), (51, 0.6)]:
    place(D.reverse_cymbal(BAR * 0.9), bar_t(b), MIX['revcym'] * g)

# ---------------------------------------------------------------- reverb sends
def send_section(dst, nb, wet, rt=2.0):
    i = int(round(bar_t(dst) * SR))
    j = min(N, i + int(round(nb * BAR * SR)) + int(rt * SR))
    seg = song[i:j]
    if len(seg) == 0:
        return np.zeros((N, 2))
    r = D.reverb(seg, rt60=rt, wet=1.0, predelay=0.03)
    r = r[:len(seg)] * wet
    out = np.zeros((N, 2))
    out[i:i + len(r)] += r
    return out

verb = np.zeros((N, 2))
verb += send_section(0, 8, 0.32)
verb += send_section(32, 4, 0.38)
verb += send_section(60, 8, 0.55, rt=2.6)
verb += send_section(58, 2, 0.25)
# ---------------------------------------------------------------- pad layer
pads = np.zeros((N, 2))

def place_pad(notes, t_start, dur, lp, amp, attack=0.5, release=1.2, seed=0):
    y = D.pad(notes, dur, attack=attack, release=release, lp=lp, amp=amp, seed=seed)
    i = int(round(t_start * SR))
    j = min(N, i + len(y))
    if j > i:
        pads[i:j] += y[:j - i]

F_CH = ['F2', 'C3', 'F3', 'A3']
Bb_CH = ['A#2', 'F3', 'A#3', 'D4']
CHORDS = {'F': F_CH, 'Bb': Bb_CH}

# intro: two-bar chords, filter opening as the section builds
for b, ch in [(0, 'F'), (2, 'Bb'), (4, 'F'), (6, 'Bb')]:
    place_pad(CHORDS[ch], bar_t(b), 2 * BAR, lp=650 + 220 * b, amp=0.055, seed=b)
# break: one long dark Bb -> F
place_pad(Bb_CH, bar_t(32), 2 * BAR, lp=520, amp=0.05, attack=0.9, release=1.6, seed=41)
place_pad(F_CH, bar_t(34), 2 * BAR, lp=600, amp=0.05, attack=0.9, release=1.8, seed=42)
# outro: sustain the tonic while everything closes down
place_pad(F_CH, bar_t(60), 4 * BAR, lp=900, amp=0.06, attack=0.4, release=2.0, seed=43)
place_pad(F_CH, bar_t(64), 3.2 * BAR, lp=420, amp=0.05, attack=0.8, release=2.4, seed=44)

pads_verb = D.reverb(pads, rt60=2.6, wet=1.0, predelay=0.04) * 0.25
pads = pads + pads_verb[:len(pads)]

# short room on the drum bus so it sits with the rest
dverb = D.reverb(drums, rt60=1.1, wet=1.0, predelay=0.01) * 0.12
drums = drums + dverb[:len(drums)]

# ---------------------------------------------------------------- mix
mix = song + drums + fx + pads + verb

# section level automation (dB) — subtle push into hooks
lv = np.ones(N)
def ramp(i0, i1, g0, g1):
    a, b = max(0, int(i0)), min(N, int(i1))
    if b - a < 2:
        return
    lv[a:b] = np.linspace(g0, g1, b - a)
for dst, src, nb, kind in SECTIONS:
    i0 = int(bar_t(dst) * SR)
    i1 = min(N, int(bar_t(dst + nb) * SR))
    g = {'intro': 0.86, 'verse': 1.0, 'hook': 1.06, 'break': 0.9, 'outro': 1.0}[kind]
    lv[i0:i1] = g
    ramp(i0 - int(0.05 * SR), i0 + int(0.05 * SR), lv[max(0, i0 - 1)], g)

mix *= lv[:, None]

# outro fade + final tail trim
out_end = int(bar_t(68) * SR)
fade = int(2.4 * BAR * SR)
i0 = out_end - fade
mix[i0:out_end] *= np.linspace(1, 0, fade)[:, None] ** 1.5
mix[out_end:] = 0
mix = mix[:out_end]
song, drums, fx, verb = (v[:out_end] for v in (song, drums, fx, verb))

print(f'arranged: {len(mix)/SR:.2f}s ({TOTAL_BARS} bars @ {BPM} BPM)')

# stem exports for inspection (absolute levels, global safety gain only)
guard = 0.98 / max(np.abs(mix).max(), 1e-9)
T.write_audio(f'{WORK}/mix_premaster.wav', mix * guard, bit_depth=24)
for name, bus in [('music', song), ('drums', drums), ('fx', fx), ('verb', verb), ('pads', pads)]:
    T.write_audio(f'{WORK}/stem_{name}.wav', bus * guard, bit_depth=24)
print(f'mix guard gain {20*np.log10(guard):+.1f} dB; stems written to {WORK}')

def rms_db(v):
    return 20 * np.log10(np.sqrt((v ** 2).mean()) + 1e-12)
print(f'{"section":8s} {"mix":>7s} {"music":>7s} {"drums":>7s} {"fx":>7s} {"pads":>7s} {"verb":>7s}')
for a, b, name in [(0, 8, 'intro'), (8, 24, 'verse1'), (24, 32, 'hook1'), (32, 36, 'break'),
                   (36, 52, 'verse2'), (52, 60, 'hook2'), (60, 68, 'outro')]:
    i, j = int(bar_t(a) * SR), int(bar_t(b) * SR)
    print(f'{name:8s} ' + ' '.join(f'{rms_db(v[i:j]):7.1f}' for v in (mix, song, drums, fx, pads, verb)))
