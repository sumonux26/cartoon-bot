"""Renderer for the story videos (ভয়ের মানচিত্র): painted scene plates + camera moves + weather/light + Bangla captions.
wide = 1920x1080 episode, short = 1080x1920 Short/Reel. One encoded file per scene, joined at the end."""
import os, sys, math, json, random, subprocess, multiprocessing as mp
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter, features
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import bh_audio as A

ROOT = os.path.abspath(os.path.join(HERE, '..'))
FD = os.path.join(ROOT, 'assets', 'fonts')
HS, GAL, MINA = 'HindSiliguri-Bold.ttf', 'Galada-Regular.ttf', 'Mina-Bold.ttf'
W, H, FPS = 1920, 1080, 30
PW, PH = 2112, 1188
YEL, RED, WHT, PALE = (255, 214, 64), (238, 62, 52), (255, 255, 255), (232, 226, 210)
CHANNEL = 'ভয়ের মানচিত্র'
VOICE_PITCH = 0.88          # narrator pitch (1.0 = as recorded; lower = deeper), speed stays the same
MARKS = []                  # (seconds, chapter name) of the last rendered episode, for the video description
VOICE_TEMPO = 1.0           # narrator speed (1.0 = as recorded; lower = slower), pitch stays the same
MOODS = ('calm', 'tense', 'shock', 'reveal', 'sad'); MOTIONS = ('in', 'out', 'left', 'right', 'up', 'down')
WEATHER = ('none', 'rain', 'fog', 'dust'); FOCUS = {'left': 0.32, 'center': 0.5, 'right': 0.68}

def clamp(x, a=0.0, b=1.0): return max(a, min(b, x))
def lerp(a, b, k): return a + (b - a) * k
def ramp(t, a, b): return clamp((t - a) / (b - a)) if b != a else float(t >= b)
def ease(k): k = clamp(k); return k * k * (3 - 2 * k)
def eout(k): k = clamp(k); return 1 - (1 - k) ** 3
def pulse(t, t0, up=0.05, down=0.5): return 0.0 if t < t0 else (ramp(t, t0, t0 + up) if t < t0 + up else math.exp(-(t - t0 - up) / down))
def nz(t, s=0.0): return (math.sin(t * 1.7 + s) + math.sin(t * 3.1 + s * 2.3) * 0.6 + math.sin(t * 7.3 + s * 5.1) * 0.3) / 1.9
def flick(t, s=0.0): return clamp(0.5 + 0.5 * (math.sin(t * 23 + s) * 0.5 + math.sin(t * 37.7 + s * 3) * 0.3 + math.sin(t * 61.3 + s * 7) * 0.2))

# ------------------------------------------------------------------ plates and camera
def plate(path):
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    if im is None: raise RuntimeError('cannot read image ' + path)
    h, w = im.shape[:2]
    if w / h > 16 / 9: nw = int(h * 16 / 9); x0 = (w - nw) // 2; im = im[:, x0:x0 + nw]
    else: nh = int(w * 9 / 16); y0 = (h - nh) // 2; im = im[y0:y0 + nh]
    up = PW / im.shape[1]
    im = cv2.resize(im, (PW, PH), interpolation=cv2.INTER_LANCZOS4 if up > 1 else cv2.INTER_AREA)
    bl = cv2.GaussianBlur(im, (0, 0), 1.6 if up < 1.6 else 2.4)
    im = cv2.addWeighted(im, 1.35, bl, -0.35, 0)
    m = float(cv2.cvtColor(cv2.resize(im, (64, 36)), cv2.COLOR_BGR2GRAY).mean())      # very dark pictures get lifted so they stay readable on a phone
    return cv2.convertScaleAbs(im, alpha=min(1.7, 52.0 / max(m, 1.0))) if m < 46 else im

def cam(img, cx, cy, z, sx=0.0, sy=0.0, rot=0.0):
    """cx, cy = centre in 0..1 of the plate; z = 1 shows the whole plate"""
    sc = W / PW * z; hw, hh = W / 2 / sc, H / 2 / sc
    px = clamp(cx * PW, hw + 2, PW - hw - 2) if hw * 2 < PW - 4 else PW / 2
    py = clamp(cy * PH, hh + 2, PH - hh - 2) if hh * 2 < PH - 4 else PH / 2
    M = cv2.getRotationMatrix2D((px, py), rot, sc); M[0, 2] += W / 2 - px + sx; M[1, 2] += H / 2 - py + sy
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_AREA if sc < 0.999 else cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)

def dim(img, k): return cv2.convertScaleAbs(img, alpha=float(k)) if abs(k - 1) > 0.004 else img

# ------------------------------------------------------------------ atmosphere (screen space)
_fog, _rain, _gr, _vig = {}, [], [], [None]
def fog(fr, t, k=0.2, col=(120, 105, 90), speed=22, seed=1, band=None):
    key = (seed, col)
    if key not in _fog:
        r = np.random.default_rng(seed); n = r.random((68, 120)).astype(np.float32); n = np.tile(n, (1, 3)); n = cv2.GaussianBlur(n, (0, 0), 5)[:, 120:240]
        n = (n - n.min()) / (n.max() - n.min()); n = np.clip((n - 0.35) * 1.6, 0, 1); n = np.clip(cv2.resize(n, (W, H), interpolation=cv2.INTER_CUBIC), 0, 1)
        tx = (n[..., None] * np.float32(col)).astype(np.uint8); _fog[key] = np.concatenate([tx, tx], 1)
    x = int(t * speed) % W; sl = _fog[key][:, x:x + W]
    if band: y0, y1 = band; fr[y0:y1] = cv2.addWeighted(fr[y0:y1], 1.0, sl[y0:y1], float(k), 0); return fr
    return cv2.addWeighted(fr, 1.0, sl, float(k), 0)
def rain(fr, t, k=0.3):
    if not _rain:
        for n, ln, th, v in ((520, 46, 1, 150), (300, 70, 2, 110)):
            r = np.random.default_rng(n); im = np.zeros((H, W), np.uint8)
            for _ in range(n):
                x, y = int(r.integers(0, W)), int(r.integers(0, H)); l = int(ln * (0.6 + 0.8 * r.random()))
                cv2.line(im, (x, y), (x - int(l * 0.16), y + l), int(v * (0.5 + 0.5 * r.random())), th, cv2.LINE_AA)
                if y + l > H: cv2.line(im, (x, y - H), (x - int(l * 0.16), y + l - H), int(v * 0.7), th, cv2.LINE_AA)
            im = cv2.GaussianBlur(im, (0, 0), 0.8); im = np.concatenate([im, im], 0); _rain.append(cv2.merge([im, im, im]))
    for i, sp in enumerate((1500, 1050)):
        off = int(t * sp) % H; fr = cv2.addWeighted(fr, 1.0, _rain[i][H - off:2 * H - off], float(k * (1.0 if i == 0 else 0.7)), 0)
    return fr
def motes(fr, t, n=30, seed=3, col=(150, 170, 180), k=0.7):
    r = random.Random(seed); ov = np.zeros_like(fr)
    for i in range(n):
        bx, by = r.uniform(0, W), r.uniform(0, H); ph = r.uniform(0, 6.28); rad = r.uniform(1.0, 2.6); v = r.uniform(0.3, 1.0)
        x = (bx + 26 * math.sin(t * 0.21 * v + ph) + t * 6 * v) % W; y = (by + 18 * math.sin(t * 0.33 * v + ph * 2) - t * 4 * v) % H
        tw = 0.45 + 0.55 * math.sin(t * 1.3 * v + ph * 3) ** 2
        cv2.circle(ov, (int(x * 8), int(y * 8)), int(rad * 8), tuple(int(c * tw * k * 0.8) for c in col), -1, cv2.LINE_AA, 3)
    return cv2.add(fr, ov)
def vignette(fr):
    if _vig[0] is None:
        yy, xx = np.mgrid[0:H // 4, 0:W // 4].astype(np.float32); d = np.sqrt(((xx - W / 8) / (W / 8)) ** 2 + ((yy - H / 8) / (H / 8)) ** 2)
        v = cv2.resize(1 - np.clip((d - 0.55) / 0.9, 0, 1) ** 1.6 * 0.72, (W, H)); _vig[0] = cv2.merge([(v * 255).astype(np.uint8)] * 3)
    return cv2.multiply(fr, _vig[0], scale=1 / 255.0)
def grain(fr, i, k=0.3):
    if not _gr:
        for s in range(7):
            n = np.random.default_rng(100 + s).normal(128, 15, (H * 3 // 4, W * 3 // 4)).clip(0, 255).astype(np.uint8)
            n = cv2.resize(n, (W, H), interpolation=cv2.INTER_LINEAR); _gr.append(cv2.merge([n, n, n]))
    return cv2.addWeighted(fr, 1.0, _gr[i % 7], k, -128 * k)
def white(fr, k): return fr if k <= 0.003 else cv2.addWeighted(fr, 1 - k, np.full_like(fr, 255), k, 0)
def desat(fr, k):
    if k <= 0.003: return fr
    g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY); g3 = cv2.merge([cv2.convertScaleAbs(g, alpha=1.06), g, cv2.convertScaleAbs(g, alpha=0.92)])
    return cv2.addWeighted(fr, 1 - k, g3, k, 0)

# ------------------------------------------------------------------ Bangla text
_fc, _tc = {}, {}
RAQM = features.check('raqm')
def font(name, size):
    if (name, size) not in _fc:
        _fc[(name, size)] = ImageFont.truetype(os.path.join(FD, name), size, layout_engine=ImageFont.Layout.RAQM if RAQM else ImageFont.Layout.BASIC)
    return _fc[(name, size)]
def tsurf(parts, size, fname=HS, stroke=0, scol=(0, 0, 0), sh=12, sha=0.85, box=None):
    """parts: str or [(text,(r,g,b)),...]; box=(r,g,b) draws a filled box behind the text -> (premultiplied bgr, alpha)"""
    if isinstance(parts, str): parts = [(parts, WHT)]
    parts = [(a, tuple(b)) for a, b in parts if a]
    key = (tuple(parts), size, fname, stroke, scol, sh, box)
    if key in _tc: return _tc[key]
    f = font(fname, size); full = ''.join(p[0] for p in parts)
    bb = f.getbbox(full, stroke_width=stroke); pad = sh * 3 + stroke + 26
    w, h = bb[2] - bb[0] + 2 * pad, int(size * 1.75) + 2 * pad; by = pad + int(size * 0.18)
    im = Image.new('RGBA', (w, h), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    if box:
        d.rounded_rectangle((pad - 22, by + int(size * 0.20), w - pad + 22, by + int(size * 1.36)), int(size * 0.14), fill=tuple(box) + (255,))
    elif sh:
        m = Image.new('L', (w, h), 0); ImageDraw.Draw(m).text((pad - bb[0], by + 5), full, font=f, fill=255, stroke_width=stroke + 3, stroke_fill=255)
        m = m.filter(ImageFilter.GaussianBlur(sh)).point(lambda v: int(min(255, v * 1.5) * sha)); im.paste(Image.new('RGBA', (w, h), (0, 0, 0, 255)), (0, 0), m)
    x = pad - bb[0]
    for txt, col in parts:
        d.text((x, by), txt, font=f, fill=col + (255,), stroke_width=stroke, stroke_fill=tuple(scol) + (255,)); x += f.getlength(txt)
    arr = np.asarray(im).astype(np.float32); a = arr[..., 3] / 255.0; ys, xs = np.where(a > 0.004)
    if len(ys) == 0: _tc[key] = (np.zeros((2, 2, 3), np.float32), np.zeros((2, 2), np.float32)); return _tc[key]
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1; a = a[y0:y1, x0:x1]
    _tc[key] = (arr[y0:y1, x0:x1][..., [2, 1, 0]] * a[..., None], a); return _tc[key]
def blit(fr, surf, x, y, a=1.0, scale=1.0, anchor='c'):
    p, al = surf
    if a <= 0.004: return
    if abs(scale - 1) > 0.004:
        sz = (max(1, int(al.shape[1] * scale)), max(1, int(al.shape[0] * scale))); p = cv2.resize(p, sz, interpolation=cv2.INTER_LINEAR); al = cv2.resize(al, sz, interpolation=cv2.INTER_LINEAR)
    h, w = al.shape; FH, FW = fr.shape[:2]
    x0 = int(x - w / 2) if anchor == 'c' else (int(x) if anchor == 'l' else int(x - w)); y0 = int(y - h / 2)
    X0, Y0, X1, Y1 = max(x0, 0), max(y0, 0), min(x0 + w, FW), min(y0 + h, FH)
    if X1 <= X0 or Y1 <= Y0: return
    pp = p[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]; aa = al[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0, None] * a
    fr[Y0:Y1, X0:X1] = np.clip(fr[Y0:Y1, X0:X1].astype(np.float32) * (1 - aa) + pp * a, 0, 255).astype(np.uint8)
def band(fr, a, top):
    if a <= 0.004: return
    FH, FW = fr.shape[:2]; g = np.linspace(1.0, 0.28, FH - top).astype(np.float32)
    roi = fr[top:]; dk = (roi.astype(np.float32) * g[:, None, None]).astype(np.uint8); fr[top:] = cv2.addWeighted(roi, 1 - a, dk, a, 0)
def bn(n): return ''.join('০১২৩৪৫৬৭৮৯'[int(ch)] for ch in str(int(n)))
def hi_parts(text, hi, col=YEL, base=WHT):
    text = (text or '').strip(); hi = (hi or '').strip()
    if hi and hi in text and hi != text:
        i = text.index(hi); return [(text[:i], base), (hi, col), (text[i + len(hi):], base)]
    return [(text, base)]
def wrap(text, size, maxw, fname=HS):
    f = font(fname, size); lines, cur = [], ''
    for wd in text.split():
        if cur and f.getlength(cur + ' ' + wd) > maxw: lines.append(cur); cur = wd
        else: cur = (cur + ' ' + wd).strip()
    if cur: lines.append(cur)
    return lines
def fit(parts, size, maxw, fname=HS):
    f = font(fname, size); full = ''.join(p[0] for p in parts)
    while size > 40 and f.getlength(full) > maxw: size -= 4; f = font(fname, size)
    return size

# ------------------------------------------------------------------ one scene
def scene_image(sc, pl, t, dur, k, first=False):
    """picture only (camera + light + weather), 1920x1080 BGR"""
    mood, motion, wx = sc.get('mood', 'calm'), sc.get('motion') or MOTIONS[k % 6], sc.get('weather', 'none')
    fx = FOCUS.get(sc.get('focus'), 0.5); e = ease(t / max(dur, 0.1)); cut = dur > 7.0 and t >= dur * 0.52
    if cut:                       # second half of a long scene: tighter framing on the focus point
        e2 = ease((t - dur * 0.52) / (dur * 0.48)); z, cx, cy = lerp(1.34, 1.44, e2), lerp(fx, fx + 0.02 * (1 if k % 2 else -1), e2), lerp(0.47, 0.45, e2)
    else:
        z0, z1, x0, x1, y0, y1 = {'in': (1.05, 1.19, 0.5, fx, 0.5, 0.47), 'out': (1.20, 1.06, fx, 0.5, 0.47, 0.5), 'left': (1.16, 1.16, 0.60, 0.40, 0.5, 0.5),
                                  'right': (1.16, 1.16, 0.40, 0.60, 0.5, 0.5), 'up': (1.16, 1.18, fx, fx, 0.58, 0.42), 'down': (1.18, 1.16, fx, fx, 0.42, 0.58)}[motion if motion in MOTIONS else 'in']
        z, cx, cy = lerp(z0, z1, e), lerp(x0, x1, e), lerp(y0, y1, e)
    sx = sy = 0.0; rot = 0.25 * nz(t * 0.5, k)
    if mood == 'shock':
        imp = pulse(t, 0.0, 0.02, 0.22); z *= 1 + 0.07 * eout(t / 0.22); sx, sy = math.sin(t * 71) * 16 * imp, math.cos(t * 87) * 11 * imp
    if mood == 'tense': z *= 1 + 0.03 * e; sx, sy = nz(t * 2.1, k) * 2.5, nz(t * 2.6, k + 3) * 2.0
    fr = cam(pl, cx, cy, z, sx, sy, rot)
    if wx == 'rain': fr = rain(fr, t + k * 3.7, 0.30); fr = fog(fr, t + k * 9, 0.13, band=(H // 2, H))
    elif wx == 'fog': fr = fog(fr, t + k * 9, 0.24, col=(125, 120, 112), seed=2)
    elif wx == 'dust': fr = motes(fr, t, 40, seed=k + 3, col=(175, 165, 130), k=0.8)
    else: fr = motes(fr, t, 14, seed=k + 3, k=0.45)
    b = 1.0
    if mood == 'tense': b = 0.94 - 0.16 * max(0.0, flick(t * 0.55, k) - 0.72) / 0.28
    elif mood == 'reveal': b = lerp(0.22, 1.0, ease(t / max(0.8, dur * 0.35)))
    elif mood == 'shock': b = 1.06 - 0.3 * pulse(t, 0.25, 0.03, 0.18) * flick(t * 2.0)
    b *= ramp(t, 0.0, 0.9 if first else 0.14) * 0.9 + 0.1
    fr = dim(fr, b)
    if mood == 'sad': fr = desat(fr, 0.4)
    if mood == 'shock': fr = white(fr, 0.75 * math.exp(-t / 0.13) if t < 0.9 else 0.0)
    if cut: fr = dim(fr, ramp(t, dur * 0.52, dur * 0.52 + 0.12) * 0.5 + 0.5)
    return fr

def overlays_wide(fr, sc, t, dur, mark=True):
    capt, card = sc.get('caption'), sc.get('card')
    if card and card.get('big'):
        a = min(ramp(t, 0.5, 0.8), 1 - ramp(t, dur - 0.45, dur - 0.15)); s = lerp(1.16, 1.0, eout(ramp(t, 0.5, 1.05)))
        if a > 0:
            dk = dim(fr, 0.62); fr[:] = cv2.addWeighted(fr, 1 - a, dk, a, 0)
            big = str(card['big'])[:14]; blit(fr, tsurf(big, 300 if len(big) <= 5 else 190, MINA, sh=22), W / 2, 430, a, scale=s)
            if card.get('small'):
                a2 = min(ramp(t, 1.5, 1.9), a); w2 = int(250 * eout(ramp(t, 1.5, 2.1)))
                if a2 > 0:
                    ov = fr.copy(); cv2.line(ov, (W // 2 - w2, 660), (W // 2 + w2, 660), (64, 214, 255), 4, cv2.LINE_AA); fr[:] = cv2.addWeighted(fr, 1 - a2, ov, a2, 0)
                    blit(fr, tsurf(str(card['small'])[:40], 88), W / 2, 752 + 14 * (1 - eout(ramp(t, 1.5, 1.95))), a2)
    elif capt:
        t0 = min(0.6, dur * 0.2); a = min(ramp(t, t0, t0 + 0.28), 1 - ramp(t, dur - 0.3, dur - 0.08))
        if a > 0:
            parts = hi_parts(capt, sc.get('hi'), RED if sc.get('mood') in ('shock', 'reveal') else YEL); size = fit(parts, 70, W - 260)
            band(fr, a * 0.85, 700); blit(fr, tsurf(parts, size), W / 2, 952 + 18 * (1 - eout(ramp(t, t0, t0 + 0.28))), a)
    if sc.get('chapter') and sc.get('chap_no', 0) > 1:                 # a new chapter starts: its number and name, top left
        end = min(4.6, dur - 0.2); a = min(ramp(t, 0.35, 0.7), 1 - ramp(t, end - 0.4, end)); k = eout(ramp(t, 0.35, 0.9))
        if a > 0:
            blit(fr, tsurf([('অধ্যায় ' + bn(sc['chap_no']), WHT)], 40, HS, box=(214, 32, 32), sh=0), 84 - 40 * (1 - k), 112, a, anchor='l')
            nm = [(sc['chapter'], WHT)]; blit(fr, tsurf(nm, fit(nm, 84, 1100), sh=14), 78 - 60 * (1 - k), 204, a, anchor='l')
            ov = fr.copy(); cv2.line(ov, (90, 268), (90 + int(360 * k), 268), (64, 214, 255), 4, cv2.LINE_AA); fr[:] = cv2.addWeighted(fr, 1 - a, ov, a, 0)
    if mark: blit(fr, tsurf(CHANNEL, 34, GAL, sh=6), W - 46, 52, 0.42, anchor='r')
    return fr

def to_short(img, sc, t, dur, title, last_tail=0.0):
    """1920x1080 picture -> 1080x1920: blurred backdrop + 4:5 crop, title on top, caption below"""
    fx = FOCUS.get(sc.get('focus'), 0.5); x0 = int(clamp(fx * W - 432, 0, W - 864)); crop = cv2.resize(img[:, x0:x0 + 864], (1080, 1350), interpolation=cv2.INTER_CUBIC)
    bg = cv2.resize(cv2.GaussianBlur(cv2.resize(img, (240, 135)), (0, 0), 7), (3414, 1920))[:, 1167:2247]; cv = dim(bg, 0.32); cv[285:1635] = crop
    y = 150
    for ln in title[:2]: blit(cv, tsurf(ln, 66, HS, sh=10), 540, y); y += 92
    capt = sc.get('caption') or (sc.get('card') or {}).get('big')
    if last_tail and t > dur - last_tail: capt, hi = 'পুরো ঘটনা দেখুন চ্যানেলে ▶', 'চ্যানেলে'
    else: hi = sc.get('hi')
    if capt:
        a = min(ramp(t, 0.3, 0.6), 1 - ramp(t, dur - 0.3, dur - 0.08)) if not (last_tail and t > dur - last_tail) else ramp(t, dur - last_tail, dur - last_tail + 0.3)
        parts = hi_parts(capt, hi, YEL); size = fit(parts, 74, 1000); blit(cv, tsurf(parts, size, sh=10), 540, 1740, a)
    blit(cv, tsurf(CHANNEL, 46, GAL, sh=6), 540, 1850, 0.6)
    return cv

def end_card(pl, t, dur, q):
    fr = dim(cv2.GaussianBlur(cam(pl, 0.5, 0.5, 1.1 + 0.02 * t), (0, 0), 14), 0.3)
    a = ramp(t, 0.2, 0.8); blit(fr, tsurf(CHANNEL, 190, GAL, sh=18), W / 2, 400, a, scale=lerp(1.08, 1.0, eout(ramp(t, 0.2, 1.0))))
    ov = fr.copy(); w2 = int(300 * eout(ramp(t, 0.6, 1.3))); cv2.line(ov, (W // 2 - w2, 540), (W // 2 + w2, 540), (64, 214, 255), 4, cv2.LINE_AA); fr = cv2.addWeighted(fr, 1 - a, ov, a, 0)
    blit(fr, tsurf([('নতুন রহস্য পেতে ', WHT), ('সাবস্ক্রাইব', RED), (' করে রাখুন', WHT)], 62), W / 2, 640, ramp(t, 0.9, 1.4))
    y = 770
    for ln in wrap(q or '', 50, W - 420)[:2]: blit(fr, tsurf([(ln, PALE)], 50), W / 2, y, ramp(t, 1.3, 1.8)); y += 74
    return dim(fr, 1 - ramp(t, dur - 0.8, dur - 0.1))

# ------------------------------------------------------------------ timeline + render
def timeline(ep, voice_dir, fmt='wide', limit=None):
    items, t = [], 0.0
    for k, sc in enumerate(ep['scenes']):
        wav = os.path.join(voice_dir, sc['id'] + '.wav'); vd = A.wav_dur(wav)
        chap = bool(k and sc.get('chapter')); lead = 0.7 if k == 0 else 1.2 if chap else 0.3; tail = 0.5 + (0.25 if sc.get('mood') in ('shock', 'reveal') else 0.0)
        d = round((lead + vd + tail) * FPS) / FPS
        if limit and t + d > limit and items: break
        items.append({'k': k, 'sc': sc, 'start': t, 'dur': d, 'voice': wav, 'lead': lead, 'sfx': sc.get('sfx') or [], 'mood': sc.get('mood', 'calm'), 'weather': sc.get('weather', 'none'), 'chapter': chap}); t += d
    if fmt == 'short' and items: items[-1]['dur'] += 2.2; items[-1]['tail'] = 2.2; t += 2.2
    return items, t

def _job(a):
    it, img, out, fmt, title, first = a
    if img is None: import bh_kit
    pl = plate(img) if img else None; n = int(round(it['dur'] * FPS)); size = '1080x1920' if fmt == 'short' else '%dx%d' % (W, H); tmp = out + '.tmp.mp4'
    p = subprocess.Popen(['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', size, '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-crf', '23',
                          '-preset', 'veryfast', '-pix_fmt', 'yuv420p', '-r', str(FPS), tmp], stdin=subprocess.PIPE)
    for i in range(n):
        t = i / FPS
        if pl is None: fr = dim(bh_kit.frame(it['sc'], t, it['dur'], it['k']), ramp(t, 0.0, 0.9 if first else 0.14) * 0.9 + 0.1); fr = grain(vignette(fr), i + it['k'] * 13, 0.26)
        else: fr = scene_image(it['sc'], pl, t, it['dur'], it['k'], first); fr = grain(vignette(fr), i + it['k'] * 13, 0.3)
        fr = to_short(fr, it['sc'], t, it['dur'], title, it.get('tail', 0.0)) if fmt == 'short' else overlays_wide(fr, it['sc'], t, it['dur'])
        p.stdin.write(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB).tobytes())
    p.stdin.close()
    if p.wait() != 0: raise RuntimeError('ffmpeg failed on scene ' + it['sc']['id'])
    os.replace(tmp, out); return out

def _end_job(a):
    img, out, q, dur = a
    pl = plate(img) if isinstance(img, str) else img; n = int(round(dur * FPS)); tmp = out + '.tmp.mp4'
    p = subprocess.Popen(['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % (W, H), '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-crf', '23',
                          '-preset', 'veryfast', '-pix_fmt', 'yuv420p', '-r', str(FPS), tmp], stdin=subprocess.PIPE)
    for i in range(n): p.stdin.write(cv2.cvtColor(grain(vignette(end_card(pl, i / FPS, dur, q)), i, 0.3), cv2.COLOR_BGR2RGB).tobytes())
    p.stdin.close()
    if p.wait() != 0: raise RuntimeError('ffmpeg failed on end card')
    os.replace(tmp, out); return out

def img_path(img_dir, sid, must=True):
    for ext in ('.jpg', '.png', '.jpeg', '.webp'):
        p = os.path.join(img_dir or '', sid + ext)
        if os.path.exists(p): return p
    if must: raise RuntimeError('missing picture for scene ' + sid)
    return None
def kit_plate(sc, k=0, t=None):
    """a still of a code-drawn scene, as a plate (for the end card and the thumbnail)"""
    import bh_kit
    fr = bh_kit.frame(dict(sc, motion='in'), 3.2 if t is None else t, 6.0, k); return cv2.resize(fr, (PW, PH), interpolation=cv2.INTER_CUBIC)

def render(ep, voice_dir, img_dir, out, fmt='wide', work=None):
    """returns duration in seconds"""
    work = work or (out + '_parts'); os.makedirs(work, exist_ok=True)
    if abs(VOICE_PITCH - 1) > 0.005 or abs(VOICE_TEMPO - 1) > 0.005:          # deeper, calmer narrator
        vfx = os.path.join(work, 'voice'); os.makedirs(vfx, exist_ok=True)
        for sc in ep['scenes']:
            src, dst = os.path.join(voice_dir, sc['id'] + '.wav'), os.path.join(vfx, sc['id'] + '.wav')
            if not os.path.exists(dst):
                subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', src, '-af', 'asetrate=48000*%.4f,aresample=48000,atempo=%.4f' % (VOICE_PITCH, VOICE_TEMPO / VOICE_PITCH), '-ar', '48000', '-ac', '1', dst], check=True)
        voice_dir = vfx
    items, total = timeline(ep, voice_dir, fmt, limit=55.0 if fmt == 'short' else None)
    if fmt == 'wide': MARKS[:] = [(0.0, items[0]['sc'].get('chapter') or 'শুরু')] + [(it['start'], it['sc']['chapter']) for it in items[1:] if it['sc'].get('chapter')]
    title = wrap(ep.get('short_title') or ep['title'], 66, 980)
    jobs = [(it, img_path(img_dir, it['sc'].get('img') or it['sc']['id'], must=not it['sc'].get('set')), os.path.join(work, '%s_%s.mp4' % (fmt, it['sc']['id'])), fmt, title, i == 0) for i, it in enumerate(items)]
    todo = [j for j in jobs if not os.path.exists(j[2])]
    END = 4.5
    with mp.get_context('fork').Pool(max(1, min(4, os.cpu_count() or 2))) as pool:
        r = pool.map_async(_job, todo, chunksize=1); endf = None
        if fmt == 'wide':
            endf = os.path.join(work, 'wide_end.mp4')
            if not os.path.exists(endf): pool.apply(_end_job, ((jobs[-1][1] or kit_plate(items[-1]['sc'], items[-1]['k']), endf, ep.get('comment_q', ''), END),))
        r.get()
    files = [j[2] for j in jobs] + ([endf] if endf else [])
    tl = [dict(it) for it in items]
    if endf: total += END
    lst = os.path.join(work, fmt + '_list.txt'); open(lst, 'w').write(''.join("file '%s'\n" % os.path.abspath(f) for f in files))
    vid = os.path.join(work, fmt + '_video.mp4'); aud = os.path.join(work, fmt + '_audio.m4a')
    subprocess.run(['ffmpeg', '-y', '-v', 'error', '-f', 'concat', '-safe', '0', '-i', lst, '-c', 'copy', vid], check=True)
    A.mix(tl, total, aud, seed=sum(map(ord, ep['title'])) % 97)
    subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', vid, '-i', aud, '-map', '0:v', '-map', '1:a', '-c', 'copy', '-shortest', '-movflags', '+faststart', out], check=True)
    return total

def thumbnail(ep, img_dir, out):
    """1280x720: one strong picture + 2-4 big words, one of them in a red box"""
    sc = ep['scenes'][min(len(ep['scenes']) - 1, max(0, int(ep.get('thumb_scene', 0) or 0)))]
    ip = img_path(img_dir, sc.get('img') or sc['id'], must=not sc.get('set'))
    pl = plate(ip) if ip else kit_plate(dict(sc, mood='calm'), ep['scenes'].index(sc), 4.2); fr = cam(pl, 0.5, 0.5, 1.0); fr = cv2.convertScaleAbs(fr, alpha=1.25, beta=6)
    g = 1 - 0.62 * np.clip((np.linspace(0, 1, H) - 0.30) / 0.70, 0, 1) ** 1.2
    fr = (fr.astype(np.float32) * g[:, None, None]).astype(np.uint8)
    txt = (ep.get('thumb_text') or ep['title']).strip(); hi = (ep.get('thumb_hi') or '').strip(); words = txt.split()
    if not hi or hi not in txt: hi = words[-1]
    rest = txt.replace(hi, '').strip()
    size = 190
    while size > 90 and max(font(HS, size).getlength(rest or ' '), font(HS, size).getlength(hi)) > W - 220: size -= 10
    y = H - 150 - (int(size * 1.25) if rest else 0)
    if rest: blit(fr, tsurf(rest, size, HS, stroke=6, scol=(10, 10, 16), sh=16), 90, y, anchor='l'); y += int(size * 1.28)
    blit(fr, tsurf([(hi, WHT)], size, HS, box=(214, 32, 32), sh=0), 78, y, anchor='l')
    blit(fr, tsurf(CHANNEL, 60, GAL, sh=8), W - 70, 80, 0.9, anchor='r')
    cv2.imwrite(out, cv2.resize(fr, (1280, 720), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 90])
