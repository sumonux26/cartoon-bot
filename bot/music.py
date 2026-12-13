"""Procedural, copyright-free light background music (plucked arpeggios + soft bass)."""
import numpy as np

def pluck(freq, dur, sr, bright=0.5, seed=0):
    n = int(dur * sr); N = max(2, int(sr / freq))
    rng = np.random.default_rng(seed)
    buf = rng.uniform(-1, 1, N).astype(np.float64); buf -= buf.mean()
    out = np.empty(n)
    # Karplus-Strong, vectorised per period
    i = 0; damp = 0.996
    while i < n:
        k = min(N, n - i)
        out[i:i + k] = buf[:k]
        nb = damp * (bright * buf + (1 - bright) * np.roll(buf, -1)) * 0.5 + damp * 0.5 * np.roll(buf, -1)
        buf = nb
        i += k
    e = np.minimum(1, np.arange(n) / (0.004 * sr))
    return (out * e).astype(np.float32)

def make_music(total, sr=48000, bpm=96, seed=1):
    rng = np.random.default_rng(seed)
    beat = 60 / bpm
    keys = [0, 2, 5, 7, 9]
    roots = [[48, 55, 60, 64], [43, 50, 59, 62], [45, 52, 57, 60], [41, 48, 57, 60]]  # C G Am F (midi)
    n = int(total * sr) + sr
    out = np.zeros(n, np.float32)
    cache = {}
    def note(m, d, br):
        k = (m, round(d, 2), br)
        if k not in cache:
            cache[k] = pluck(440 * 2 ** ((m - 69) / 12), d, sr, br, seed=m)
        return cache[k]
    bar = 4 * beat
    t = 0.0; b = 0
    patt = [0, 2, 1, 3, 2, 1, 3, 2]
    while t < total:
        ch = roots[b % 4]
        # bass
        bn = note(ch[0] - 12, bar * 0.95, 0.2) * 0.55
        i = int(t * sr); out[i:i + len(bn)] += bn[:max(0, n - i)][:len(bn)]
        # arpeggio eighths
        for j in range(8):
            m = ch[1 + patt[j] % 3] + (12 if patt[j] == 3 else 0)
            if rng.random() < 0.12: continue
            x = note(m, beat * 1.6, 0.25) * (0.26 if j % 2 == 0 else 0.18)
            i = int((t + j * beat / 2) * sr)
            if i < n: out[i:i + len(x)] += x[:n - i]
        t += bar; b += 1
    # gentle lowpass & stereo-ish smoothing
    for _ in range(2):
        k = 14; out = np.convolve(out, np.ones(k) / k, 'same')  # soft low-pass: no sharp pluck
    fade = int(1.5 * sr); out[:fade] *= np.linspace(0, 1, fade); out[int(total * sr) - fade:int(total * sr)] *= np.linspace(1, 0, fade)
    out -= np.convolve(out, np.ones(2400) / 2400, 'same')  # remove DC / rumble
    out /= (np.abs(out).max() + 1e-6)
    return out
