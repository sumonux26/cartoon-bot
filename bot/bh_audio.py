"""Sound for the story videos: narrator track + original synthesized sound effects, ambience and score (48 kHz stereo).
Everything is generated here from scratch (no samples, nothing copyrighted)."""
import numpy as np, subprocess, wave
from scipy.signal import lfilter, butter, fftconvolve
SR = 48000
rng = np.random.default_rng(7)

def tt(d): return np.arange(int(d * SR)) / SR
def env(d, a=0.005, tau=0.1): t = tt(d); return np.minimum(1, t / a) * np.exp(-t / tau)
def lp(x, f, o=2): b, a = butter(o, f / (SR / 2)); return lfilter(b, a, x)
def hp(x, f, o=2): b, a = butter(o, f / (SR / 2), 'high'); return lfilter(b, a, x)
def bp(x, f0, f1): b, a = butter(2, [f0 / (SR / 2), f1 / (SR / 2)], 'band'); return lfilter(b, a, x)
def noise(d): return rng.standard_normal(int(d * SR))
def sweep(f0, f1, d):
    t = tt(d); f = f0 * (f1 / f0) ** (t / d); return np.sin(2 * np.pi * np.cumsum(f) / SR)
def fade(x, a=0.01, r=0.05):
    n = len(x); e = np.ones(n); na, nr = min(n, int(a * SR)), min(n, int(r * SR))
    if na: e[:na] = np.linspace(0, 1, na)
    if nr: e[-nr:] *= np.linspace(1, 0, nr)
    return x * e
_IR = lp(noise(1.1) * np.exp(-tt(1.1) / 0.28), 5000) * 0.05
def rev(x, wet=0.5, tail=1.0):
    y = np.concatenate([x, np.zeros(int(tail * SR))]); return y + wet * fftconvolve(y, _IR)[:len(y)]
def norm(x, pk=0.9): return x / (np.max(np.abs(x)) + 1e-9) * pk
def mavg(x, k):
    """moving average over k samples, same length (fast for long tracks)"""
    c = np.cumsum(np.concatenate([np.zeros(k // 2 + 1), x.astype(np.float64), np.zeros(k - k // 2)])); return ((c[k:k + len(x)] - c[:len(x)]) / k).astype(np.float32)

# ------------------------------------------------------------------ sound effects
def s_tick(): return norm(hp(noise(0.03), 2500) * env(0.03, 0.0005, 0.006) + 0.5 * np.sin(2 * np.pi * 2800 * tt(0.03)) * env(0.03, 0.001, 0.008)) * 0.5
def s_thud(): return norm(rev(sweep(110, 42, 0.3) * env(0.3, 0.003, 0.09) + 0.3 * lp(noise(0.3), 500) * env(0.3, 0.001, 0.02), 0.25, 0.4))
def s_impact(): return norm(rev(sweep(140, 30, 0.9) * env(0.9, 0.003, 0.28) + 0.6 * lp(noise(0.9), 900) * env(0.9, 0.001, 0.07) + 0.15 * hp(noise(0.9), 3000) * env(0.9, 0.001, 0.03), 0.5, 1.2))
def s_boom(): return norm(rev(sweep(70, 26, 1.8) * env(1.8, 0.01, 0.6) + 0.3 * lp(noise(1.8), 300) * env(1.8, 0.002, 0.15), 0.6, 1.4))
def s_knock():
    k = norm(rev(sweep(150, 55, 0.35) * env(0.35, 0.002, 0.07) + 0.5 * lp(noise(0.35), 700) * env(0.35, 0.001, 0.03), 0.45, 1.1))
    x = np.zeros(int(2.6 * SR) + len(k))
    for i, t0 in enumerate((0.0, 0.75, 1.5)): p = int(t0 * SR); x[p:p + len(k)] += k * (1.0, 0.9, 1.05)[i]
    return x
def s_scrape(d=2.4):
    t = tt(d); x = bp(noise(d), 160, 1300) * (0.55 + 0.45 * np.sin(2 * np.pi * 17 * t)) + 0.5 * lp(noise(d), 160); return fade(norm(x) * 0.8, 0.15, 0.4)
def s_door(d=1.7):
    t = tt(d); f = 190 + 240 * (t / d) ** 2 + 30 * np.sin(2 * np.pi * 5 * t); x = np.sign(np.sin(2 * np.pi * np.cumsum(f) / SR)) * (0.5 + 0.5 * np.sin(2 * np.pi * 31 * t))
    return fade(norm(rev(bp(x, 300, 2600), 0.5, 0.8), 0.55), 0.2, 0.5)
def s_steps(d=2.6, rate=2.0):
    x = np.zeros(int(d * SR)); k = 0.05; i = 0
    while k < d - 0.3:
        s = lp(noise(0.12), 700 + 200 * (i % 2)) * env(0.12, 0.003, 0.03) + 0.6 * sweep(120, 60, 0.12) * env(0.12, 0.002, 0.03)
        p = int(k * SR); x[p:p + len(s)] += s; k += 1.0 / rate; i += 1
    return fade(norm(rev(x, 0.35, 0.6), 0.7), 0.05, 0.4)
def s_heart(d=6.0, bpm=66):
    x = np.zeros(int(d * SR)); k = 0.0
    while k < d - 0.5:
        for o, gg in ((0, 1.0), (0.22, 0.7)):
            s = lp(sweep(70, 38, 0.22) * env(0.22, 0.004, 0.07), 140); p = int((k + o) * SR); x[p:p + len(s)] += s * gg
        k += 60.0 / (bpm + 2.5 * k)
    return fade(x, 0.4, 0.8)
def s_whisper(d=2.6):
    t = tt(d); x = bp(noise(d), 1500, 5200) * (0.25 + 0.75 * np.abs(np.sin(2 * np.pi * 2.6 * t)) ** 3) * (0.6 + 0.4 * np.sin(2 * np.pi * 9.3 * t))
    return fade(norm(rev(x, 0.8, 1.2), 0.35), 0.3, 0.8)
def s_clock(d=4.0):
    x = np.zeros(int(d * SR)); k = s_tick()
    for i in range(int(d)): p = int(i * SR); x[p:p + len(k)] += k * (1.0 if i % 2 == 0 else 0.7)
    return x
def s_wind(d=6.0): t = tt(d); return fade(bp(noise(d), 200, 900) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.23 * t + 1)), 1.0, 1.5) * 0.6
def s_thunder(): d = 2.6; return norm(rev(lp(noise(d), 220) * env(d, 0.02, 0.7) + 0.4 * lp(noise(d), 90) * env(d, 0.3, 0.9), 0.5, 1.0))
def s_bell(f=392):
    d = 3.0; t = tt(d); x = sum(np.sin(2 * np.pi * f * m * t) * np.exp(-t * (0.9 + 0.5 * i)) / (i + 1) for i, m in enumerate((1.0, 2.0, 2.4, 3.0, 4.5)))
    return norm(rev(x * np.minimum(1, t / 0.004), 0.6, 1.2), 0.5)
def s_static(d=3.0):
    t = tt(d); x = bp(noise(d), 900, 5000) * (0.6 + 0.4 * np.sin(2 * np.pi * 0.7 * t) ** 2) + 0.25 * np.sin(2 * np.pi * (1400 + 500 * np.sin(2 * np.pi * 0.31 * t)) * t)
    return fade(x, 0.2, 0.5) * 0.3
def s_paper(): d = 0.4; t = tt(d); return norm(fade(hp(noise(d), 2500) * (0.3 + 0.7 * np.abs(np.sin(2 * np.pi * 9 * t))) * env(d, 0.01, 0.15), 0.005, 0.05), 0.5)
def s_water(d=3.0):
    x = np.zeros(int(d * SR)); k = 0.1
    while k < d - 0.3:
        f = rng.uniform(700, 1500); b = sweep(f, f * 1.9, 0.06) * env(0.06, 0.004, 0.02); p = int(k * SR); x[p:p + len(b)] += b * 0.5; k += rng.uniform(0.35, 0.9)
    return norm(rev(x, 0.7, 1.0), 0.4)
def s_riser(d=1.8):
    t = tt(d); return (sweep(90, 900, d) * 0.5 + bp(noise(d), 800, 6000) * 0.5) * (t / d) ** 2 * 0.7
def s_sting(d=1.6):
    t = tt(d); x = sum(np.sin(2 * np.pi * f * t + i) for i, f in enumerate((233, 247, 466, 494, 698))) * env(d, 0.01, 0.55); return norm(rev(x, 0.7, 1.2), 0.5)
def s_whoosh(d=0.6):
    t = tt(d); x = bp(noise(d), 300, 3500) * np.sin(np.pi * t / d) ** 2; return norm(x, 0.6)
def s_growl(d=4.0):
    t = tt(d); f = 62 + 6 * np.sin(2 * np.pi * 0.6 * t); x = np.sign(np.sin(2 * np.pi * np.cumsum(f) / SR)) * (0.5 + 0.5 * np.sin(2 * np.pi * 23 * t)); x = bp(x, 90, 700) + 0.3 * bp(noise(d), 300, 1200)
    return fade(norm(rev(x, 0.5, 1.0), 0.5), 0.6, 1.2)
def s_drone(d=6.0):
    t = tt(d); x = np.sin(2 * np.pi * 49 * t) + 0.6 * np.sin(2 * np.pi * 73.5 * t + np.sin(t * 2)) + 0.3 * lp(noise(d), 200); return fade(x, 1.0, 1.4) * 0.5
def s_rain(d=6.0):
    t = tt(d); x = hp(noise(d), 1800) * 0.5 + bp(noise(d), 400, 2500) * 0.6 + lp(noise(d), 180) * 0.5; return fade(x * (0.85 + 0.15 * np.sin(2 * np.pi * 0.13 * t)), 0.5, 0.7) * 0.22
def s_night(d=6.0):
    t = tt(d); cr = np.sin(2 * np.pi * 4300 * t) * (np.sin(2 * np.pi * 38 * t) > 0) * (np.sin(2 * np.pi * 1.7 * t) > 0.3); return fade(cr * 0.05 + lp(noise(d), 300) * 0.25, 0.6, 1.5)

# name -> (generator, gain, offset inside the scene as a share of its length)
SFX = {'knock': (s_knock, 2.0, 0.25), 'scrape': (s_scrape, 1.2, 0.3), 'thud': (s_thud, 1.3, 0.5), 'impact': (s_impact, 1.4, 0.0), 'door': (s_door, 1.1, 0.2),
       'steps': (s_steps, 1.0, 0.1), 'heartbeat': (None, 1.0, 0.0), 'whisper': (s_whisper, 1.0, 0.35), 'clock': (None, 0.5, 0.0), 'wind': (None, 0.5, 0.0),
       'thunder': (s_thunder, 1.3, 0.15), 'bell': (s_bell, 0.9, 0.2), 'static': (None, 0.7, 0.0), 'paper': (s_paper, 0.9, 0.3), 'water': (None, 0.8, 0.0),
       'growl': (None, 0.6, 0.2), 'riser': (None, 0.8, 0.0)}

# ------------------------------------------------------------------ score
def midi(n): return 440 * 2 ** ((n - 69) / 12)
def pluck(f, d=1.2, bright=1.0):
    t = tt(d); x = sum(np.sin(2 * np.pi * f * k * t) * np.exp(-t * (2.2 + k * 1.6 * bright)) / k for k in range(1, 7)); return x * np.minimum(1, t / 0.004)
def pad(f, d):
    t = tt(d); x = sum(np.sin(2 * np.pi * f * dt * t + ph) + 0.5 * np.sin(2 * np.pi * f * 2 * dt * t + ph) + 0.2 * np.sin(2 * np.pi * f * 3 * dt * t) for dt, ph in ((0.996, 0), (1.0, 1), (1.004, 2)))
    a = min(1.2, d / 3); return x * np.minimum(1, t / a) * np.minimum(1, (d - t) / a) / 3
def kick(): return sweep(120, 40, 0.28) * env(0.28, 0.002, 0.09)
def put(buf, x, t, g=1.0, pan=0.0):
    p = int(max(0, t) * SR)
    if p >= len(buf): return
    n = min(len(x), len(buf) - p); buf[p:p + n, 0] += x[:n] * g * (1 - max(0, pan)); buf[p:p + n, 1] += x[:n] * g * (1 + min(0, pan))
def score(d, seed=0, marks=()):
    """slow minor drone, heartbeat pulse, sparse high notes (original). marks = times where a new chapter starts:
    each chapter gets its own chords, key and density, so a long video does not loop the same 16 seconds."""
    b = np.zeros((int(d * SR), 2), np.float32); bar = 4.0; r = np.random.default_rng(seed)
    progs = [[(38, [62, 65, 69]), (34, [62, 65, 70]), (31, [62, 67, 70]), (33, [61, 64, 69])],
             [(40, [64, 67, 71]), (36, [64, 67, 72]), (33, [64, 69, 72]), (35, [63, 66, 71])],
             [(36, [60, 63, 67]), (32, [60, 63, 68]), (29, [60, 65, 68]), (31, [59, 62, 67])],
             [(38, [62, 65, 69]), (38, [62, 65, 70]), (36, [60, 64, 69]), (33, [60, 64, 69])],
             [(35, [62, 66, 71]), (31, [62, 67, 71]), (28, [59, 64, 67]), (30, [61, 66, 70])]]
    starts = [0.0] + sorted(m for m in marks if 6.0 < m < d - 6.0)
    for si, s0 in enumerate(starts):
        s1 = starts[si + 1] if si + 1 < len(starts) else d
        prog = progs[(seed + si * 2) % len(progs)] if si else progs[seed % 3]; style = (0, 1, 2, 0, 3, 1, 2)[si % 7]; tr = (0, -2, 0, 1, -1, 0, -3)[si % 7] if si else 0
        nb = int((s1 - s0) / bar) + 1                       # style 0 = full, 1 = pads only + notes, 2 = pulse, no notes, 3 = low and bare
        for i in range(nb):
            root, ch = prog[i % 4]; root += tr; ch = [n + tr for n in ch]; t0 = s0 + i * bar; ln = min(bar + 1.5, max(1.0, s1 - t0 + 1.5))
            if t0 >= s1 - 0.5: break
            put(b, pad(midi(root), ln), t0, 0.5); put(b, pad(midi(root + 12), ln), t0, 0.16 if style != 3 else 0.06)
            if style != 3:
                for j, n in enumerate(ch): put(b, pad(midi(n), ln), t0, 0.07, pan=(j - 1) * 0.5)
            if style in (0, 2) and i > 0:
                for k in (0, 0.42): put(b, lp(kick(), 160), t0 + k, 0.5); put(b, lp(kick(), 160), t0 + 2 + k, 0.4)
            if (style == 0 and i % 2 == 1) or (style == 1 and i % 3 == 2) or (style == 3 and i % 4 == 3):
                notes = [ch[2] + 12, ch[1] + 12, ch[0] + 12]; r.shuffle(notes)
                for j, n in enumerate(notes[:3 if style != 3 else 1]): put(b, rev(pluck(midi(n), 2.0, 0.6), 0.7, 1.0), t0 + 1 + j * 1.0, 0.10, pan=0.4 - j * 0.4)
    return b

# ------------------------------------------------------------------ mix
def read_wav(p):
    w = wave.open(p); sr = w.getframerate(); ch = w.getnchannels(); x = np.frombuffer(w.readframes(w.getnframes()), '<i2').astype(np.float32) / 32768
    if ch > 1: x = x.reshape(-1, ch).mean(1)
    if sr != SR: x = np.interp(np.arange(int(len(x) * SR / sr)) * sr / SR, np.arange(len(x)), x).astype(np.float32)
    return x
def wav_dur(p):
    w = wave.open(p); return w.getnframes() / w.getframerate()

def mix(timeline, total, out, seed=0):
    """timeline: [{'start','dur','voice'(wav path or None),'lead','sfx':[..],'mood','weather'}]; writes an .m4a at -14 LUFS"""
    N = int(total * SR); V = np.zeros(N, np.float32); F = np.zeros((N, 2), np.float32)
    def at(x, t, g=1.0, pan=0.0): put(F, np.asarray(x, np.float32), t, g * 0.42, pan)
    prev_w = None
    for k, it in enumerate(timeline):
        t0, d = it['start'], it['dur']
        if it.get('voice'):
            v = hp(read_wav(it['voice']), 60).astype(np.float32); v = v / (np.max(np.abs(v)) + 1e-9) * 0.89; v = rev(v, 0.10, 0.8).astype(np.float32)
            p = int((t0 + it.get('lead', 0.0)) * SR); n = min(len(v), N - p)
            if n > 0: V[p:p + n] += v[:n]
        mood, w = it.get('mood', 'calm'), it.get('weather', 'none')
        pan = (-0.3, 0.2, 0.0, 0.3)[k % 4]
        if w == 'rain': at(s_rain(d + 0.6), t0 - 0.2, 0.9)
        elif w == 'fog': at(s_wind(d + 0.6), t0 - 0.2, 0.45)
        elif w == 'dust': at(s_night(d + 0.4), t0, 0.35)
        if mood == 'shock': at(s_impact(), t0, 1.5); at(s_sting(), t0, 1.0)
        elif mood == 'tense': at(s_drone(d + 0.5), t0, 0.8); at(s_heart(d, 62 + 4 * (k % 3)), t0 + 0.3, 0.9)
        elif mood == 'reveal': at(s_riser(min(1.8, d * 0.4)), t0, 0.6); at(s_boom(), t0 + min(1.8, d * 0.4), 1.0)
        elif mood == 'sad': at(s_drone(d + 0.5), t0, 0.5)
        if k and mood != 'shock': at(s_whoosh(0.5), t0 - 0.2, 0.35)
        if it.get('chapter'): at(s_boom(), t0 + 0.1, 0.9); at(s_bell(196), t0 + 0.25, 0.5, 0.2)        # a new chapter
        for name in it.get('sfx') or []:
            if name not in SFX: continue
            gen, g, off = SFX[name]
            if name == 'heartbeat': at(s_heart(d, 70), t0 + 0.2, g)
            elif name == 'clock': at(s_clock(d), t0 + 0.3, g, 0.4)
            elif name == 'wind': at(s_wind(d + 0.5), t0, g)
            elif name == 'static': at(s_static(d), t0, g, 0.2)
            elif name == 'water': at(s_water(d), t0, g, -0.3)
            elif name == 'growl': at(s_growl(min(d, 5.0)), t0 + off * d, g, -0.4)
            elif name == 'riser': at(s_riser(min(2.0, d * 0.5)), t0 + d - min(2.0, d * 0.5), g)
            else: at(gen(), t0 + off * d, g, pan)
    M = score(total, seed, [it['start'] for it in timeline if it.get('chapter')]); e = np.ones(N, np.float32); k1 = min(N, SR); e[:k1] = np.linspace(0, 1, k1); k2 = min(N, int(2.6 * SR)); e[-k2:] = np.linspace(1, 0, k2)
    M = M[:N] * e[:, None]; M /= (np.max(np.abs(M)) + 1e-9)
    rms = np.sqrt(np.maximum(mavg(V ** 2, int(0.05 * SR)), 0)); act = (rms > 0.02).astype(np.float32)
    act = np.clip(mavg(act, int(0.5 * SR)) * 2.2, 0, 1)
    M *= (0.30 - 0.19 * act)[:, None]; F *= (1.0 - 0.38 * act)[:, None]
    F[-int(1.2 * SR):] *= np.linspace(1, 0, int(1.2 * SR))[:, None]
    m = np.tanh((F * 0.55 + M + V[:, None]) * 1.1) / 1.1
    p = subprocess.Popen(['ffmpeg', '-y', '-v', 'error', '-f', 'f32le', '-ar', str(SR), '-ac', '2', '-i', '-', '-af', 'loudnorm=I=-14:TP=-1.5:LRA=11,alimiter=limit=0.71:attack=3:release=60:level=0',
                          '-ar', '48000', '-c:a', 'aac', '-b:a', '192k', out], stdin=subprocess.PIPE)
    p.stdin.write(m.astype(np.float32).tobytes()); p.stdin.close()
    if p.wait() != 0: raise RuntimeError('audio encode failed')
