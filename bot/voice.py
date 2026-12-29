"""Split a batched TTS take into lines, give each character its cartoon colour, clean up silences."""
import numpy as np, subprocess, os

SR = 48000
FX = {
    'bhola': 'asetrate=48000*1.122,aresample=48000,atempo=0.8913,equalizer=f=1400:t=q:w=1.2:g=4,highpass=f=120',
    'mini': 'asetrate=48000*1.03,aresample=48000,atempo=0.9709',
    'tommy': 'asetrate=48000*0.917,aresample=48000,atempo=1.0905,equalizer=f=180:t=q:w=1:g=4,asoftclip=type=tanh:param=1.2',
}

def pcm_to_float(pcm, rate):
    x = np.frombuffer(pcm, '<i2').astype(np.float32) / 32768
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-f', 'f32le', '-ar', str(rate), '-ac', '1', '-i', 'pipe:0', '-ar', str(SR), '-f', 'f32le', 'pipe:1'],
                         input=x.tobytes(), capture_output=True, check=True).stdout
    return np.frombuffer(raw, '<f4').copy()

def segments(x, thr=0.03, merge=0.25):
    f = 480
    e = np.array([np.sqrt(np.mean(x[i:i + f] ** 2)) for i in range(0, len(x) - f, f)])
    on = e > e.max() * thr
    segs = []; i = 0
    while i < len(on):
        j = i
        while j < len(on) and on[j] == on[i]: j += 1
        if on[i]: segs.append([i * f / SR, j * f / SR])
        i = j
    m = [segs[0]] if segs else []
    for a, b in segs[1:]:
        if a - m[-1][1] < merge: m[-1][1] = b
        else: m.append([a, b])
    return m

def _dp(segs, lens, bonus):
    """group the speech segments into len(lens) units, each about as long as its text (lens = letters), preferring long pauses
    at the unit ends (bonus[n] = how much a pause after unit n counts) -> [(start, end)] or None"""
    N, S = len(lens), len(segs)
    if S < N: return None
    ch = np.array([max(4, v) for v in lens], float); c = sum(b - a for a, b in segs) / ch.sum()
    gap = [segs[k + 1][0] - segs[k][1] for k in range(S - 1)]
    INF = 1e18; dp = np.full((N + 1, S + 1), INF); bk = np.zeros((N + 1, S + 1), int); dp[0][0] = 0
    for n in range(1, N + 1):
        ex = c * ch[n - 1]
        for s in range(n, S - (N - n) + 1):
            for p in range(n - 1, s):
                if dp[n - 1][p] >= INF: continue
                d = segs[s - 1][1] - segs[p][0]; cost = 4 * np.log((d + 0.3) / (ex + 0.3)) ** 2
                if s < S: cost -= min(gap[s - 1], 1.6) * bonus[n - 1]
                v = dp[n - 1][p] + cost
                if v < dp[n][s]: dp[n][s] = v; bk[n][s] = p
    if dp[N][S] >= INF: return None
    out = []; s = S
    for n in range(N, 0, -1):
        p = bk[n][s]; out.append((segs[p][0], segs[s - 1][1])); s = p
    return out[::-1]

def _checks(out, texts, c, min_gap=0.45):
    for (a, b), t in zip(out, texts):                    # each line about as long as its text, and a real pause between lines
        ex = c * max(4, len(t.replace(' ', '')))
        if not (0.35 < (b - a + 0.2) / (ex + 0.2) < 2.8): return False
    return all(out[k + 1][0] - out[k][1] >= min_gap for k in range(len(out) - 1))

def align(x, texts):
    segs = segments(x); out = _dp(segs, [len(t.replace(' ', '')) for t in texts], [1.5] * len(texts))
    if not out: return None
    c = sum(b - a for a, b in segs) / sum(max(4, len(t.replace(' ', ''))) for t in texts)
    return out if _checks(out, texts, c) else None

def _sentences(texts):
    """[(scene index, letters)] for every sentence of every scene"""
    import re
    u = []
    for k, t in enumerate(texts):
        parts = [s for s in re.split(r'(?<=[\u0964?!])\s+', t.strip()) if len(s.replace(' ', '')) >= 3] or [t]
        u += [(k, len(s.replace(' ', ''))) for s in parts]
    return u

def split_points(x, texts):
    """where one long take is cut into len(texts) parts, always at a pause -> ([(start, end)], 'good' | 'loose' | 'rough').
    The take is matched sentence by sentence (every sentence about as long as its text, pauses between them), which finds the
    scene ends much more surely than pause length alone. good = passes the checks; loose = best guess; rough = cut by length."""
    N = len(texts); u = _sentences(texts); loose = None
    tot = sum(max(4, len(t.replace(' ', ''))) for t in texts)
    for merge in (0.16, 0.25, 0.10):
        segs = segments(x, merge=merge)
        if not segs: continue
        c = sum(b - a for a, b in segs) / tot
        sp = _dp(segs, [n for k, n in u], [1.5 if (i + 1 == len(u) or u[i + 1][0] != k) else 0.7 for i, (k, n) in enumerate(u)]) if len(u) > N else None
        if sp: out = [(min(a for (a, b), (k, n) in zip(sp, u) if k == i), max(b for (a, b), (k, n) in zip(sp, u) if k == i)) for i in range(N)]
        else: out = _dp(segs, [len(t.replace(' ', '')) for t in texts], [1.5] * N)
        if out and _checks(out, texts, c, 0.3): return out, 'good'
        if out and loose is None: loose = out
    if loose: return loose, 'loose'
    segs = segments(x, merge=0.10); a0, b0 = (segs[0][0], segs[-1][1]) if segs else (0.0, len(x) / SR)
    ch = np.cumsum([max(4, len(t.replace(' ', ''))) for t in texts]); f = 480
    e = np.array([np.sqrt(np.mean(x[i:i + f] ** 2)) for i in range(0, max(1, len(x) - f), f)]); cuts = [a0]
    for k in ch[:-1]:
        tm = a0 + (b0 - a0) * k / ch[-1]; i0, i1 = max(0, int((tm - 0.7) * SR / f)), min(len(e), int((tm + 0.7) * SR / f) + 1)
        cuts.append((i0 + int(np.argmin(e[i0:i1]))) * f / SR if i1 > i0 else tm)
    cuts.append(b0); cuts = [max(cuts[i], cuts[i - 1] + 0.2) if i else cuts[0] for i in range(len(cuts))]
    return [(cuts[i], cuts[i + 1]) for i in range(len(texts))], 'rough'

def tidy(y):
    f = 480
    e = np.array([np.sqrt(np.mean(y[i:i + f] ** 2)) for i in range(0, max(1, len(y) - f), f)])
    if len(e) == 0 or e.max() == 0: return y
    oo = np.where(e > e.max() * 0.04)[0]
    y = y[max(0, oo[0] * f - int(0.04 * SR)):(oo[-1] + 1) * f + int(0.14 * SR)]
    e = np.array([np.sqrt(np.mean(y[i:i + f] ** 2)) for i in range(0, max(1, len(y) - f), f)]); on = e > e.max() * 0.04
    out = []; i = 0
    while i < len(on):
        j = i
        while j < len(on) and on[j] == on[i]: j += 1
        seg = y[i * f:j * f]
        if not on[i] and 0 < i and j < len(on) and (j - i) * f > 0.6 * SR:
            k = int(0.45 * SR); seg = np.concatenate([seg[:k // 2], seg[-k // 2:]])
        out.append(seg); i = j
    out.append(y[len(on) * f:])
    y = np.concatenate(out)
    n = int(0.01 * SR); y[:n] *= np.linspace(0, 1, n); y[-n:] *= np.linspace(1, 0, n)
    return y

def colour_and_save(who, y, path):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-f', 'f32le', '-ar', str(SR), '-ac', '1', '-i', 'pipe:0', '-af', FX[who], '-ar', str(SR), '-f', 'f32le', 'pipe:1'],
                         input=y.astype('<f4').tobytes(), capture_output=True, check=True).stdout
    z = tidy(np.frombuffer(raw, '<f4').copy())
    pk = np.abs(z).max() + 1e-6; z = z / pk * 0.9
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'f32le', '-ar', str(SR), '-ac', '1', '-i', 'pipe:0', '-c:a', 'pcm_s16le', path],
                   input=z.astype('<f4').tobytes(), check=True)

def split_take(who, pcm, rate, lines, out_dir):
    """returns True if the batch could be split into its lines and saved"""
    x = pcm_to_float(pcm, rate)
    if len(lines) == 1:
        colour_and_save(who, x, os.path.join(out_dir, lines[0]['id'] + '.wav')); return True
    al = align(x, [l['text'] for l in lines])
    if al is None: return False
    for (a, b), l in zip(al, lines):
        seg = x[max(0, int((a - 0.05) * SR)):int((b + 0.12) * SR)]
        colour_and_save(who, seg, os.path.join(out_dir, l['id'] + '.wav'))
    return True

def save_parts(who, x, cuts, lines, out_dir):
    """write the parts of a long take (see split_points) as one clip per line"""
    for (a, b), l in zip(cuts, lines):
        colour_and_save(who, x[max(0, int((a - 0.05) * SR)):int((b + 0.12) * SR)], os.path.join(out_dir, l['id'] + '.wav'))
