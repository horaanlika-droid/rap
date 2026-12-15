"""Small helpers: ffmpeg path, audio read/write, feature analysis."""
import subprocess
import numpy as np

FFMPEG = "/usr/local/lib/python3.11/dist-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v9.0.2"
SR = 44100


def read_audio(path, sr=SR, mono=False, start=None, dur=None):
    cmd = [FFMPEG, "-v", "error", "-i", path]
    if start is not None:
        cmd += ["-ss", str(start)]
    if dur is not None:
        cmd += ["-t", str(dur)]
    ac = 1 if mono else 2
    cmd += ["-f", "f32le", "-acodec", "pcm_f32le", "-ac", str(ac), "-ar", str(sr), "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    x = np.frombuffer(raw, dtype=np.float32).astype(np.float64)
    if mono:
        return x
    return x.reshape(-1, 2)


def write_audio(path, x, sr=SR, bit_depth=24):
    if x.ndim == 1:
        x = x[:, None]
    n = x.shape[1]
    codec = {16: "pcm_s16le", 24: "pcm_s24le", 32: "pcm_f32le"}[bit_depth]
    data = np.clip(x, -1.0, 1.0).astype(np.float32).tobytes()
    cmd = [FFMPEG, "-y", "-v", "error", "-f", "f32le", "-ar", str(sr),
           "-ac", str(n), "-i", "-", "-c:a", codec, path]
    subprocess.run(cmd, input=data, capture_output=True, check=True)


def db(x):
    return 20 * np.log10(np.maximum(np.abs(x), 1e-12))


def stft_mag(x, n_fft=2048, hop=512):
    win = np.hanning(n_fft)
    n_frames = max(1, 1 + (len(x) - n_fft) // hop)
    out = np.empty((n_frames, n_fft // 2 + 1))
    for i in range(n_frames):
        seg = x[i * hop: i * hop + n_fft]
        if len(seg) < n_fft:
            seg = np.pad(seg, (0, n_fft - len(seg)))
        out[i] = np.abs(np.fft.rfft(seg * win))
    return out


def band_energy_db(x, sr=SR):
    X = stft_mag(x)
    freqs = np.fft.rfftfreq(2048, 1 / sr)
    bands = [(20, 60), (60, 120), (120, 250), (250, 500), (500, 1000),
             (1000, 2000), (2000, 4000), (4000, 8000), (8000, 16000)]
    res = []
    for lo, hi in bands:
        m = (freqs >= lo) & (freqs < hi)
        e = np.mean(X[:, m] ** 2)
        res.append((f"{lo}-{hi}", 10 * np.log10(max(e, 1e-20))))
    return res
