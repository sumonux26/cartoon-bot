"""Automatic cartoon renderer: episode script (JSON) + per-line voice wavs -> 16:9 episode and 9:16 short."""
import math, os, json, random, subprocess, sys
import numpy as np, cv2
import cairocffi as cairo
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, '..', 'assets')
sys.path.insert(0, HERE)
import chars2, fx
from rig2d import R, T, S, to_surface, ik2

FPS = 24
FONT_B = os.path.join(ASSETS, 'fonts', 'hind700.ttf')
FONT_M = os.path.join(ASSETS, 'fonts', 'hind600.ttf')
NAMES = {'bhola': 'ভোলা', 'mini': 'মিনি', 'tommy': 'টমি'}
SCALE = {'bhola': 0.40, 'mini': 0.385, 'tommy': 0.395}
STRIDE = {'bhola': 72.0, 'mini': 90.0, 'tommy': 105.0}
WALKERS = ('bhola', 'tommy')
GY = 1000  # feet line (world px) for all locations
STAGING = os.environ.get('CB_STAGING', '1') == '1'
LOCATIONS = ['tea_stall', 'mess_room', 'bazaar', 'atm_booth', 'rooftop',
             'cox_bazar', 'saint_martin', 'sajek', 'srimangal', 'sundarbans', 'old_dhaka', 'ratargul', 'paharpur']

def ss(x):
    x = min(1.0, max(0.0, x)); return x * x * (3 - 2 * x)

def env(t, a, b, rise=0.35, fall=0.35):
    """0..1 envelope that is 1 inside [a,b] with smooth edges"""
    if t < a - rise or t > b + fall: return 0.0
    if t < a: return ss((t - (a - rise)) / rise)
    if t > b: return 1 - ss((t - b) / fall)
    return 1.0

# ------------------------------------------------------------------ text
_FONTS = {}
def font(path, size):
    k = (path, size)
    if k not in _FONTS: _FONTS[k] = ImageFont.truetype(path, size, layout_engine=ImageFont.Layout.RAQM)
    return _FONTS[k]

def text_surface(txt, size, col=(255, 255, 255, 255), bold=True, stroke=0, scol=(0, 0, 0, 255)):
    f = font(FONT_B if bold else FONT_M, size)
    d = ImageDraw.Draw(Image.new('RGBA', (8, 8)))
    bb = d.textbbox((0, 0), txt, font=f, stroke_width=stroke)
    w, h = bb[2] - bb[0] + 10, bb[3] - bb[1] + 10
    im = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(im).text((5 - bb[0], 5 - bb[1]), txt, font=f, fill=col, stroke_width=stroke, stroke_fill=scol)
    a = np.array(im).astype(np.float32); a[..., :3] *= a[..., 3:4] / 255.0
    bgra = np.ascontiguousarray(a[..., [2, 1, 0, 3]].astype(np.uint8))
    return cairo.ImageSurface.create_for_data(bytearray(bgra.tobytes()), cairo.FORMAT_ARGB32, w, h, w * 4), w, h

def wrap(txt, maxw, size):
    f = font(FONT_B, size); d = ImageDraw.Draw(Image.new('RGBA', (8, 8)))
    words = txt.split(); rows = []; cur = ''
    for wd in words:
        tst = (cur + ' ' + wd).strip()
        if d.textlength(tst, font=f) > maxw and cur: rows.append(cur); cur = wd
        else: cur = tst
    if cur: rows.append(cur)
    return rows

def rrect(cx, x, y, w, h, r):
    cx.new_sub_path(); cx.arc(x + w - r, y + r, r, -math.pi / 2, 0); cx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    cx.arc(x + r, y + h - r, r, math.pi / 2, math.pi); cx.arc(x + r, y + r, r, math.pi, 1.5 * math.pi); cx.close_path()

# ------------------------------------------------------------------ lip sync
MOUTHS = 'XABCDEFGH'
def lipsync(wav):
    rb = os.environ.get('RHUBARB')
    js = wav + '.lip.json'
    if os.path.exists(js) and os.path.getmtime(js) >= os.path.getmtime(wav):
        return json.load(open(js))
    cues = None
    if rb and os.path.exists(rb):
        try:
            subprocess.run([rb, '-q', '-r', 'phonetic', '--extendedShapes', 'GHX', '-f', 'json', '-o', js, wav], check=True, timeout=300)
            cues = json.load(open(js))['mouthCues']
        except Exception:
            cues = None
    if cues is None:  # amplitude fallback
        x = read_wav(wav); sr = 48000; hop = int(sr * 0.06)
        r = np.array([np.sqrt(np.mean(x[i:i + hop] ** 2)) for i in range(0, len(x), hop)])
        r = r / (np.percentile(r, 90) + 1e-6)
        cues = []; rnd = random.Random(len(x))
        for i, v in enumerate(r):
            s = 'X' if v < 0.12 else ('B' if v < 0.35 else rnd.choice('CCE') if v < 0.7 else rnd.choice('DCH'))
            cues.append({'start': i * 0.06, 'end': (i + 1) * 0.06, 'value': s})
    json.dump(cues, open(js, 'w'))
    return cues

def read_wav(p, sr=48000):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', p, '-ar', str(sr), '-ac', '1', '-f', 's16le', 'pipe:1'], capture_output=True).stdout
    return np.frombuffer(raw, '<i2').astype(np.float32) / 32768

def probe_dur(path):
    out = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', path],
                         capture_output=True, text=True).stdout.strip()
    return float(out or 0)

def wav_dur(p):
    return len(read_wav(p)) / 48000

# ------------------------------------------------------------------ backgrounds
_BG = {}
def bg_surface(loc):
    if loc not in _BG:
        p = os.path.join(ASSETS, 'bg', loc + '.png')
        if not os.path.exists(p): p = p[:-4] + '.jpg'
        im = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
        im = cv2.resize(im, (1920, 1080), interpolation=cv2.INTER_CUBIC)
        a = np.dstack([im, np.full(im.shape[:2], 255, np.uint8)])
        _BG[loc] = to_surface(a)
    return _BG[loc]

# ------------------------------------------------------------------ gestures
ACTIONS = {
    'bhola': ['none', 'explain', 'point', 'phone', 'scratch', 'shrug', 'wave', 'facepalm', 'call', 'cheer', 'jump'],
    'mini': ['none', 'explain', 'stop', 'show_phone', 'sip', 'point', 'jump'],
    'tommy': ['none', 'explain', 'angry', 'shrug', 'point', 'relief', 'cheer', 'facepalm', 'head_hold', 'what', 'cross', 'jump'],
}
EMOTIONS = ['calm', 'happy', 'laugh', 'surprised', 'panic', 'angry', 'sad', 'confused']

def gesture_bhola(act, g, t, emo):
    L = {}
    s5 = math.sin(t * 5); s9 = math.sin(t * 9)
    up = 0.35  # phone held slightly up always
    if act == 'phone': up = 1.0
    L['armR_up'] = R(-12 * (up * (1 if act != 'phone' else 1)) * (g if act == 'phone' else 1) - (0 if act == 'phone' else 0))
    L['armR_up'] = R(-4 - 8 * (g if act == 'phone' else 0))
    L['armR_lo'] = R(-6 - 14 * (g if act == 'phone' else 0) + (3 * s9 * g if (act == 'phone' and emo in ('panic', 'surprised')) else 0))
    L['armR_hand'] = R(5 * math.sin(t * 2))
    au = al = ah = 0.0
    if act == 'explain': au, al, ah = 14 * (0.7 + 0.3 * s5), -22, 8 * math.sin(t * 6)
    elif act == 'point': au, al, ah = 26, -40, -10
    elif act == 'scratch': au, al, ah = 140, 95 + 6 * math.sin(t * 14), 0     # hand on head, scratching
    elif act == 'facepalm': au, al, ah = 140, 95, 0
    elif act == 'shrug': au, al, ah = 18, -10, 15
    elif act in ('wave', 'jump'): au, al, ah = 150, 10 + 18 * math.sin(t * 9), 12 * math.sin(t * 9)
    elif act == 'cheer': au, al, ah = 150, 10, 0
    if act == 'call':  # phone to the ear
        L['armR_up'] = R(-140 * g); L['armR_lo'] = R(-95 * g)
    if act == 'cheer':
        L['armR_up'] = R(-150 * g); L['armR_lo'] = R(-10 * g)
    L['armL_up'] = R(au * g); L['armL_lo'] = R(al * g); L['armL_hand'] = R(ah * g)
    return L

def gesture_tommy(act, g, t, emo):
    L = {}
    shake = math.sin(t * 16) * 6
    a = {'none': (0, 0, 0, 0, 0, 0), 'explain': (16, 22, 0, 0, 0, 0), 'angry': (24, 32, -24, -32, -15, 15),
         'shrug': (20, 40, -20, -40, -20, 20), 'point': (0, 0, -30, -55, 0, 10), 'relief': (-4, 0, 6, 0, 0, 0),
         'cheer': (150, 10, -150, -10, 0, 0), 'jump': (150, 10, -150, -10, 0, 0), 'facepalm': (0, 0, -140, -95, 0, 0),
         'head_hold': (140, 95, -140, -95, 0, 0), 'what': (40, 120, -40, -120, 10, -10), 'cross': (-120, -20, 120, 20, 0, 0)
         }.get(act, (0, 0, 0, 0, 0, 0))
    sh = shake if act == 'angry' else (2 * math.sin(t * 5) if act == 'explain' else (5 * math.sin(t * 11) if act == 'cheer' else 0))
    L['armL_up'] = R(a[0] * g); L['armL_lo'] = R(a[1] * g + sh * g)
    L['armR_up'] = R(a[2] * g); L['armR_lo'] = R(a[3] * g - sh * g)
    L['armL_hand'] = R(a[4] * g); L['armR_hand'] = R(a[5] * g)
    return L

def gesture_mini(act, g, t, emo):
    L = {}
    lo = {'none': 0, 'explain': -45 - 8 * math.sin(t * 4), 'stop': -80, 'show_phone': -92, 'sip': 0, 'point': -72}.get(act, 0)
    L['armL_lo'] = R(lo * g)
    sip = g if act == 'sip' else 0
    L['armR_lo'] = R(-24 * sip + 2 * math.sin(t * 1.5))
    return L

GESTURE = {'bhola': gesture_bhola, 'mini': gesture_mini, 'tommy': gesture_tommy}

# ------------------------------------------------------------------ timeline
class Actor:
    def __init__(self, name):
        self.name = name
        self.P = getattr(chars2, 'build_' + name)()
        self.scale = SCALE[name]

class Timeline:
    def __init__(self, ep, voice_dir, only_scene=None, intro=True, outro=True):
        self.ep = ep
        self.items = []  # scenes with absolute timing
        t = 0.0
        self.intro = (0.0, 1.6) if intro else None  # short title card: the hook must come fast
        if intro: t = 1.6
        if only_scene is None:
            scenes = ep['scenes']
        elif isinstance(only_scene, (list, tuple)):  # [scene, first_line, end_line] -> a Short clip
            si_, l0, l1 = only_scene
            sc = json.loads(json.dumps(ep['scenes'][si_]))
            sc['lines'] = sc['lines'][l0:l1]
            if l0 > 0:
                sc['present'] = sc.get('present', []) + sc.get('enter', []); sc['enter'] = []
            scenes = [sc]
        else:
            scenes = [ep['scenes'][only_scene]]
        for si, sc in enumerate(scenes):
            present = [c for c in sc.get('present', []) if c in NAMES]
            enter = [c for c in sc.get('enter', []) if c in NAMES and c not in present]
            enter_walk = [c for c in enter if c in WALKERS]
            present += [c for c in enter if c not in WALKERS]
            speakers = [l['who'] for l in sc['lines'] if l['who'] in NAMES]
            for c in speakers:
                if c not in present and c not in enter_walk: present.append(c)
            cast = present + enter_walk
            order = sorted(cast, key=lambda c: (sc.get('order', cast).index(c) if c in sc.get('order', cast) else 9))
            # staging: a different arrangement per scene (seeded by the scene's first line, so Shorts match the episode)
            rs = random.Random((sc['lines'][0].get('id', '') if sc.get('lines') else '') + sc.get('location', '') + str(len(order)))
            n_ = min(3, len(order))
            LAYOUTS = {1: [([960], [0]), ([760], [0]), ([1160], [0])],
                       2: [([700, 1230], [0, 0]), ([800, 1120], [0, 0]), ([620, 1330], [0, 1]), ([600, 1300], [1, 0])],
                       3: [([500, 960, 1420], [0, 0, 0]), ([640, 960, 1290], [0, 0, 0]), ([560, 840, 1380], [0, 0, 1]),
                           ([540, 1080, 1360], [1, 0, 0]), ([420, 960, 1500], [0, 1, 0]), ([600, 900, 1350], [0, 0, 0])]}
            # consecutive scenes never share an arrangement; real scene index keeps Shorts identical to the episode
            rsi = (only_scene[0] if isinstance(only_scene, (list, tuple)) else only_scene) if only_scene is not None else si
            base = sum(ord(ch) for ch in ep.get('title', '')) 
            slots, far = LAYOUTS[n_][(base + rsi) % len(LAYOUTS[n_])] if STAGING else LAYOUTS[n_][0]
            pos = {c: slots[i] for i, c in enumerate(order[:3])}
            # far = standing a bit further back: smaller and higher on screen
            depth = {c: ((0.86, GY - 55) if far[i] else (1.0, GY)) for i, c in enumerate(order[:3])}
            start = t
            walk_d = 2.4 if enter_walk else 0.0
            t += 0.7 + walk_d
            lines = []
            prev = None
            for li, l in enumerate(sc['lines']):
                if l['who'] not in NAMES: continue
                wav = os.path.join(voice_dir, l['id'] + '.wav')
                d = wav_dur(wav)
                if prev and prev != l['who']: t += 0.18
                lines.append(dict(l, start=t, dur=d, wav=wav, cues=lipsync(wav)))
                t += d + 0.38
                prev = l['who']
            t += 0.7
            # facing: left half faces right, right half faces left; middle faces toward most frequent other speaker
            face = {}
            for c in order:
                if len(order) == 1: face[c] = 1
                elif pos[c] < 960: face[c] = 1
                elif pos[c] > 960: face[c] = -1
                else:
                    others = [l['who'] for l in lines if l['who'] != c]
                    lx = sum(1 for o in others if pos.get(o, 960) < 960); rx = len(others) - lx
                    face[c] = -1 if lx >= rx else 1
            walks = {}
            for c in enter_walk:
                x1 = pos[c]; x0 = -260 if x1 <= 960 else 2180
                walks[c] = [(start + 0.3, start + 0.3 + walk_d, x0, x1)]
            if STAGING:
                # mid-scene moves: an angry / panicking walker steps toward the others; a relieved one steps back
                cur = dict(pos)
                for l in lines:
                    c = l['who']
                    if c not in WALKERS or c not in cur: continue
                    emo = l.get('emotion'); others = [o for o in order if o != c]
                    if not others: continue
                    tgt = min(others, key=lambda o: abs(cur[o] - cur[c]))
                    d = 1 if cur[tgt] > cur[c] else -1
                    gap = abs(cur[tgt] - cur[c])
                    if emo in ('angry', 'panic') and gap > 330 and rs.random() < 0.8:
                        step = min(170, gap - 300)
                    elif emo in ('happy', 'laugh') and l.get('action') in ('jump', 'cheer') and rs.random() < 0.5:
                        step = -90
                    else:
                        continue
                    x0 = cur[c]; x1 = x0 + d * step
                    t0 = l['start'] + 0.05; seg = (t0, t0 + 0.75, x0, x1)
                    if c in walks and walks[c][-1][1] > t0 - 0.2: continue
                    walks.setdefault(c, []).append(seg); cur[c] = x1
            self.items.append(dict(scene=sc, start=start, end=t, pos=pos, face=face, lines=lines, walks=walks, depth=depth,
                                   loc=sc.get('location', 'tea_stall') if sc.get('location') in LOCATIONS else 'tea_stall', order=order))
        self.outro = (t, t + 4.5) if outro else None
        self.total = t + (4.5 if outro else 0.0)
        # blinks
        rnd = random.Random(7)
        self.blinks = {n: sorted(rnd.uniform(0, self.total) for _ in range(int(self.total / 3.4) + 1)) for n in NAMES}

    def scene_at(self, t):
        for it in self.items:
            if it['start'] <= t < it['end']: return it
        return self.items[-1] if t >= self.items[-1]['start'] else self.items[0]

# ------------------------------------------------------------------ per-character pose at time t
def walk_state(c, it, t):
    segs = it['walks'].get(c)
    if not segs: return it['pos'][c], 0.0, 0.0, 0.0
    if isinstance(segs, tuple): segs = [segs]
    seg = segs[0]
    for sg in segs:
        if t >= sg[0]: seg = sg
    t0, t1, x0, x1 = seg
    def X(tt): return x0 + (x1 - x0) * ss((tt - t0) / (t1 - t0))
    x = X(t)
    dist = abs(X(t) - x0)
    v = (X(t + 1e-3) - X(t - 1e-3)) / 2e-3
    vmax = abs(x1 - x0) / (t1 - t0) * 1.5
    w = min(1.0, abs(v) / (0.3 * vmax)) if vmax > 0 else 0
    ph = dist / SCALE[c] / (4 * STRIDE[c])
    return x, v, ph, w

def gait(p, S, lift=48):
    p %= 1
    if p < 0.5: return S - 4 * S * p, 0.0, 0.0
    u = (p - 0.5) / 0.5
    x = -S + 2 * S * (0.5 - 0.5 * math.cos(math.pi * u))
    return x, lift * math.sin(math.pi * u) ** 1.2, 12 * math.sin(math.pi * u) - 6 * math.sin(2 * math.pi * u)

def legs(P, name, ph, w, root):
    loc = {}
    for side, off in (('L', 0.5), ('R', 0.0)):
        L = P.legs[side]
        Hh, K, A = (np.array(L[k], float) for k in ('H', 'K', 'A'))
        gx, gl, ga = gait(ph + off, STRIDE[name])
        tl = np.linalg.inv(root) @ np.array([A[0] + gx * w, A[1] - gl * w, 1.0])
        d0, d1 = ik2(Hh, K, A, tl[:2], bend=1)
        loc[L['th']] = R(d0); loc[L['sh']] = R(d1); loc[L['ft']] = R(-(d0 + d1) - ga * w * 0.8)
    return loc

def hop(t, t0, h, d=0.4):
    if t0 <= t < t0 + d:
        u = (t - t0) / d; return -h * math.sin(math.pi * u), 1 - 0.07 * math.sin(math.pi * u * 2)
    if t0 + d <= t < t0 + d + 0.14:
        u = (t - t0 - d) / 0.14; return 0.0, 1 - 0.1 * math.sin(math.pi * u)
    return 0.0, 1.0

def mouth_at(line, t):
    lt = t - line['start']
    for c in line['cues']:
        if c['start'] <= lt < c['end']: return c['value']
    return 'X'

def pose(actor, it, tl, t):
    c = actor.name; P = actor.P
    x, v, ph, w = walk_state(c, it, t)
    cur = None; nxt = None
    for l in it['lines']:
        if l['who'] == c and l['start'] - 0.4 <= t < l['start'] + l['dur'] + 0.4: cur = l
    speaking = cur is not None and cur['start'] <= t < cur['start'] + cur['dur']
    emo = cur.get('emotion', 'calm') if cur else 'calm'
    act = cur.get('action', 'none') if cur else 'none'
    if act not in ACTIONS[c]: act = 'none'
    g = env(t, cur['start'], cur['start'] + cur['dur'], 0.35, 0.45) if cur else 0.0
    if STAGING and cur and g > 0:  # anticipation + overshoot so gestures land with a little bounce
        u = min(1.0, max(0.0, (t - cur['start']) / 0.45))
        g = g * (1 + 0.16 * math.sin(math.pi * u) * (1 - u) * 2) if u < 1 else g
    # idle defaults
    if c == 'mini' and not cur:
        # occasional tea sips when idle
        ph_s = (t + 3.0) % 11.0
        if ph_s < 1.6: act, g = 'sip', env(ph_s, 0.4, 1.2, 0.35, 0.35)
    yj, sq = 0.0, 1.0
    if cur and emo in ('surprised', 'panic') and c != 'mini':
        a, b = hop(t, cur['start'] + 0.05, 55 / actor.scale * 0.6, 0.38); yj, sq = a, b
    if cur and act == 'jump':  # two happy hops
        for k in range(2):
            a, b = hop(t, cur['start'] + 0.1 + k * 0.62, 95 / actor.scale * 0.6, 0.45)
            if a or b != 1.0: yj, sq = a, b
    if cur and emo == 'laugh':
        sq = 1 - 0.03 * abs(math.sin(t * 9)) * g
    seed = sum(map(ord, c))
    breath = 1 + (0.008 * math.sin(t * 2.2 + seed) if STAGING else 0)  # breathing
    sq *= breath
    bob = (9 * w * math.cos(4 * math.pi * ph)) / actor.scale * 0.6 + 4 * math.sin(t * 2.1 + hash(c) % 5)
    lean = 3 * w + (-4 * g if act == 'relief' else 0) + (3 * g if emo == 'angry' else 0)
    if STAGING:
        lean += 1.6 * math.sin(t * 0.55 + seed)                      # slow weight shift
        if emo == 'laugh': lean += 7 * g * (0.6 + 0.4 * abs(math.sin(t * 7)))   # bend forward laughing
        if emo == 'sad': lean -= 3 * g
        if emo == 'panic' and g > 0.2: lean += 2.2 * math.sin(t * 31) * g     # shiver
        # lean toward whoever is talking when listening
        if not cur:
            for l in it['lines']:
                if l['start'] <= t < l['start'] + l['dur'] and l['who'] != c:
                    px = it['pos'].get(l['who'], x); lean += 2.0 * (1 if px > x else -1) * it['face'][c]
    gx, gy = P.ground
    root = T(0, bob + yj) @ S(1 / math.sqrt(sq), sq, (gx, gy)) @ R(lean, (gx, gy - 500))
    loc = legs(P, c, ph, w, root) if (c in WALKERS and hasattr(P, 'legs')) else {}
    loc.update(GESTURE[c](act, g, t, emo))
    if w > 0.05 and c in WALKERS:
        sw = math.sin(2 * math.pi * ph) * w
        loc['armL_up'] = loc.get('armL_up', np.eye(3)) @ R(-10 * sw)
        if c == 'tommy': loc['armR_up'] = loc.get('armR_up', np.eye(3)) @ R(-10 * sw)
        if c == 'bhola': loc['skirt'] = R(1.5 * sw)
    # head
    if speaking:
        hd = 2.0 * math.sin(t * 6.7) + 1.3 * math.sin(t * 2.9)
    else:
        hd = 0.9 * math.sin(t * 1.2 + len(c))
        # listener nod near ends of other lines
        for l in it['lines']:
            if l['who'] != c and l['start'] + l['dur'] - 0.6 <= t < l['start'] + l['dur'] + 0.2:
                hd += 3 * math.sin(math.pi * (t - (l['start'] + l['dur'] - 0.6)) / 0.8)
    if emo == 'sad': hd -= 5 * g
    if emo == 'laugh': hd += 4 * math.sin(t * 12) * g
    if emo == 'angry' and c == 'tommy': hd += 2 * math.sin(t * 15) * g
    if emo == 'confused': hd += 6 * g
    loc['head'] = R(hd)
    if c == 'mini':
        for i, b in enumerate(('tail1', 'tail2', 'tail3', 'tail4')):
            loc[b] = R(5 * math.sin(t * 1.7 - i * 0.7) + (2 if i else 0))
    if c == 'tommy':
        angry = (emo == 'angry' and g > 0.1)
        wag = math.sin(t * (5 if angry else 13)) * (4 if angry else 12)
        loc['tail1'] = R(wag * 0.6); loc['tail2'] = R(wag)
    # blink
    bl = 0.0
    for b in tl.blinks[c]:
        if b <= t < b + 0.16: bl = math.sin(math.pi * (t - b) / 0.16)
    mouth = 'X'
    if speaking:
        a = chars2.mouth_open(mouth_at(cur, t)); b2 = chars2.mouth_open(mouth_at(cur, t - 0.045))
        mouth = tuple(0.6 * p + 0.4 * q for p, q in zip(a, b2))
    # facing: walkers face walk direction while walking
    f = it['face'][c]
    for (t0, t1, x0, x1) in (it['walks'].get(c) or []):
        if t < t1 + 0.1 and abs(x1 - x0) > 400:  # long walk-in: face the way you walk (short steps keep facing)
            f = 1 if x1 > x0 else -1
    ds, dgy = (it.get('depth') or {}).get(c, (1.0, GY))
    return dict(loc=loc, root=root, x=x, face=f, blink=bl, mouth=mouth, phone=(c == 'mini' and act == 'show_phone' and g > 0.25),
                emo=emo if cur else None, g=g, speaking=speaking, line=cur, s=actor.scale * ds, gy=dgy)

def draw_phone(cx):
    cx.save(); cx.rotate(math.radians(-8))
    rrect(cx, -34, -120, 68, 124, 12); cx.set_source_rgb(0.12, 0.16, 0.26); cx.fill_preserve()
    cx.set_source_rgb(*chars2.NAVY); cx.set_line_width(5); cx.stroke()
    rrect(cx, -26, -110, 52, 100, 6); cx.set_source_rgb(0.55, 0.85, 0.95); cx.fill()
    cx.set_source_rgb(0.95, 0.4, 0.3); cx.rectangle(-18, -98, 36, 10); cx.fill()
    cx.set_source_rgb(1, 1, 1)
    for i in range(4): cx.rectangle(-18, -80 + i * 14, 36 - (i % 2) * 12, 5); cx.fill()
    cx.restore()

def render_actor(actor, st):
    P = actor.P
    M = P.matrices(st['loc'], st['root'])
    img = P.render(M)
    surf = to_surface(img); cx = cairo.Context(surf); rs = P.rs
    def setm(m):
        mm = np.array([[rs, 0, P.ox], [0, rs, P.oy], [0, 0, 1]]) @ m
        cx.set_matrix(cairo.Matrix(mm[0, 0], mm[1, 0], mm[0, 1], mm[1, 1], mm[0, 2], mm[1, 2]))
    setm(M[P.bi['head']])
    chars2.draw_eyes(cx, P, st['blink']); chars2.draw_mouth(cx, P, st['mouth'])
    if st['phone']:
        setm(M[P.bi['armL_lo']]); cx.translate(300, 880); cx.rotate(math.radians(80)); cx.scale(0.9, 0.9); draw_phone(cx)
    surf.flush()
    return surf, M

FX_TOP = {'bhola': (575, 70), 'mini': (560, 40), 'tommy': (560, 55)}
FX_SIDE = {'bhola': (700, 170), 'mini': (660, 190), 'tommy': (720, 240)}
FX_BACK = {'bhola': (420, 90), 'mini': (420, 110), 'tommy': (370, 120)}

def head_world(actor, st):
    """approx face center in world coords"""
    P = actor.P; gx, gy = P.ground
    hx, hy = P.bones[P.bi['head']].pivot
    sc_ = st.get('s', actor.scale); g_ = st.get('gy', GY)
    fx = (hx + 40 - gx) * sc_ * st['face'] + st['x']
    fy = g_ + (hy - 110 - gy) * sc_
    return fx, fy

# ------------------------------------------------------------------ camera
def clamp_cam(cxw, cyw, z, vw=1920, vh=1080):
    hw, hh = vw / 2 / z, vh / 2 / z
    cxw = min(max(cxw, hw), 1920 - hw); cyw = min(max(cyw, hh), 1080 - hh)
    return cxw, cyw, z

def plan_camera(tl, actors):
    shots = []  # (t0, t1, (cx,cy,z0),(cx,cy,z1))
    for it in tl.items:
        # face positions at rest
        fp = {}
        for c in it['order']:
            a = actors[c]; P = a.P; gx, gy = P.ground
            hx, hy = P.bones[P.bi['head']].pivot
            ds, dgy = (it.get('depth') or {}).get(c, (1.0, GY)); sc_ = a.scale * ds
            fp[c] = ((hx + 40 - gx) * sc_ * it['face'][c] + it['pos'][c], dgy + (hy - 110 - gy) * sc_)
        t0 = it['start']
        first_line = it['lines'][0]['start'] if it['lines'] else it['end']
        shots.append((t0, first_line - 0.1, (960, 540, 1.0), (960, 545, 1.05) if not STAGING else (990, 560, 1.12), 'push'))
        prev_speaker = None; n = 0
        for li, l in enumerate(it['lines']):
            a = l['start'] - 0.1
            b = it['lines'][li + 1]['start'] - 0.1 if li + 1 < len(it['lines']) else it['end']
            c = l['who']; emo = l.get('emotion', 'calm')
            fx, fy = fp[c]
            if c == prev_speaker and shots:
                s = shots[-1]; shots[-1] = (s[0], b, s[2], s[3], s[4]); continue
            n += 1
            kind = 'push'
            if not STAGING:
                if emo in ('surprised', 'panic', 'angry'):
                    z = 2.15; tgt = (fx, fy + 60); kind = 'punch'
                elif n % 3 == 0 and prev_speaker and prev_speaker in fp:
                    px, py = fp[prev_speaker]; z = max(1.15, min(1.5, 1920 / (abs(px - fx) + 900)))
                    tgt = ((px + fx) / 2, (py + fy) / 2 + 200)
                else:
                    z = 1.6; tgt = (fx, fy + 170)
                s0 = clamp_cam(tgt[0], tgt[1], z); s1 = clamp_cam(tgt[0], tgt[1] - 6, z * 1.05)
                shots.append((a, b, s0, s1, kind)); prev_speaker = c
                continue
            rsc = random.Random(l.get('id', '') + str(n))
            act = l.get('action', 'none')
            if emo in ('surprised', 'panic', 'angry'):
                z = 2.35 if emo != 'angry' else 2.1; tgt = (fx, fy + 55); kind = 'punch'          # snap close-up
            elif act in ('jump', 'cheer', 'wave', 'what') or emo == 'laugh':
                z = 1.12; tgt = (fx, 640); kind = 'push'                                          # wide: show the whole body
            elif prev_speaker and prev_speaker in fp and rsc.random() < 0.4:
                px, py = fp[prev_speaker]; z = max(1.15, min(1.55, 1920 / (abs(px - fx) + 900)))  # two-shot
                tgt = ((px + fx) / 2, (py + fy) / 2 + 200); kind = 'pan'
            else:
                z = rsc.choice([1.45, 1.7, 1.9]); tgt = (fx, fy + (170 if z < 1.8 else 110))     # medium / close
                kind = rsc.choice(['push', 'push', 'drift'])
            s0 = clamp_cam(tgt[0], tgt[1], z)
            s1 = clamp_cam(tgt[0] + (40 if kind == 'drift' else 0), tgt[1] - 6, z * (1.07 if kind != 'drift' else 1.0))
            dur = b - a
            # reaction insert: during a long line, cut to a listener's face for a moment
            others = [o for o in it['order'] if o != c and o in fp]
            if dur > 5.0 and others and emo not in ('surprised', 'panic') and rsc.random() < 0.7:
                o = rsc.choice(others); ox, oy = fp[o]
                m1 = a + dur * 0.55; m2 = min(b - 0.6, m1 + 1.3)
                r0 = clamp_cam(ox, oy + 100, 2.0); r1 = clamp_cam(ox, oy + 96, 2.08)
                shots.append((a, m1, s0, s1, kind)); shots.append((m1, m2, r0, r1, 'push'))
                shots.append((m2, b, s1, clamp_cam(s1[0], s1[1] - 4, s1[2] * 1.03), 'push'))
            else:
                shots.append((a, b, s0, s1, kind))
            prev_speaker = c
    return shots

def cam_at(shots, t):
    for i_, (a, b, s0, s1, kind) in enumerate(shots):
        if a <= t < b and kind == 'pan' and i_ > 0 and t < a + 0.55:
            p = shots[i_ - 1][3]; u = ss((t - a) / 0.55)
            return tuple(pp + (qq - pp) * u for pp, qq in zip(p, s0))
        if a <= t < b:
            u = 0.5 - 0.5 * math.cos(math.pi * min(1, (t - a) / max(0.01, b - a)))
            cxw, cyw, z = (p + (q - p) * u for p, q in zip(s0, s1))
            if kind == 'punch':
                d = max(0.0, 1 - (t - a) / 0.28)
                z = max(1.0, z * (1 - 0.28 * d * d))
                cxw, cyw, z = clamp_cam(cxw, cyw, z)
            return (cxw, cyw, z)
    return shots[-1][3] if shots else (960, 540, 1.0)

def shake_at(tl, t):
    for it in tl.items:
        if not (it['start'] <= t < it['end']): continue
        for l in it['lines']:
            if l.get('emotion') in ('angry', 'panic') and l['start'] <= t < l['start'] + min(1.2, l['dur']):
                d = 1 - (t - l['start']) / min(1.2, l['dur'])
                a = (9 if l['emotion'] == 'angry' else 6) * d
                return a * math.sin(t * 47), a * math.sin(t * 61 + 1)
    return 0.0, 0.0

# ------------------------------------------------------------------ renderer
class Renderer:
    def __init__(self, ep, voice_dir, fmt='wide', only_scene=None, channel='ভোলা · মিনি · টমি'):
        self.ep, self.fmt = ep, fmt
        self.short = fmt == 'short'
        self.tl = Timeline(ep, voice_dir, only_scene, intro=not self.short, outro=True)
        self.actors = {c: Actor(c) for c in NAMES}
        self.shots = plan_camera(self.tl, self.actors)
        self.W, self.H = (1080, 1920) if self.short else (1920, 1080)
        self.channel = channel
        self.subs = {}
        self.title_s = None
        self.short_title = None

    def sub(self, line):
        k = line['id']
        if k not in self.subs:
            size = 46 if not self.short else 50
            rows = wrap(line['text'], (1500 if not self.short else 940), size)
            self.subs[k] = ([text_surface(r, size) for r in rows[:3]], text_surface(NAMES[line['who']], 32 if not self.short else 36, (255, 214, 102, 255)))
        return self.subs[k]

    def draw_sub(self, cx, t, it):
        for l in it['lines']:
            if l['start'] - 0.05 <= t < l['start'] + l['dur'] + 0.25:
                rows, (ns, nw, nh) = self.sub(l)
                lh = rows[0][2] - 4
                bw = max(r[1] for r in rows) + 60; bh = lh * len(rows) + 26
                x0 = (self.W - bw) / 2; y0 = (self.H - 70 - bh) if not self.short else self.H * 0.70
                rrect(cx, x0, y0, bw, bh, 18); cx.set_source_rgba(0.1, 0.08, 0.16, 0.74); cx.fill()
                px0 = (self.W - nw) / 2 - 14
                rrect(cx, px0, y0 - nh - 2, nw + 28, nh + 6, 8); cx.set_source_rgba(0.1, 0.08, 0.16, 0.74); cx.fill()
                cx.set_source_surface(ns, (self.W - nw) / 2, y0 - nh + 1); cx.paint()
                for i, (s, w, h) in enumerate(rows):
                    cx.set_source_surface(s, (self.W - w) / 2, y0 + 13 + i * lh); cx.paint()
                return

    def world(self, cx, t, it, cam, vw, vh):
        cxw, cyw, z = cam
        cx.save()
        cx.translate(self.W / 2, self.H / 2); cx.scale(z * self.W / vw, z * self.W / vw); cx.translate(-cxw, -cyw)
        cx.set_source_surface(bg_surface(it['loc']), 0, 0); cx.get_source().set_filter(cairo.FILTER_GOOD); cx.paint()
        sts = {c: pose(self.actors[c], it, self.tl, t) for c in it['order']}
        # shadows
        for c in it['order']:
            st = sts[c]; a = self.actors[c]
            cx.save(); cx.translate(st['x'], st['gy'] + 4); cx.scale(1, 0.17); cx.arc(0, 0, 120 * st['s'] / 0.4, 0, 2 * math.pi)
            cx.set_source_rgba(0.15, 0.12, 0.2, 0.18); cx.fill(); cx.restore()
        # depth order: farther (higher feet) first; same line -> sort by distance to center (speaker on top)
        order = sorted(it['order'], key=lambda c: (sts[c]['gy'], -abs(sts[c]['x'] - 960)))
        for c in order:
            st = sts[c]; a = self.actors[c]; P = a.P
            surf, M = render_actor(a, st)
            gx, gy = P.ground; s = st['s']
            cx.save(); cx.translate(st['x'], st['gy']); cx.scale(st['face'] * s / P.rs, s / P.rs); cx.translate(-(gx * P.rs + P.ox), -(gy * P.rs + P.oy))
            cx.set_source_surface(surf, 0, 0); cx.get_source().set_filter(cairo.FILTER_GOOD); cx.paint()
            cx.restore()
            self.draw_fx(cx, a, st, M, t)
        cx.restore()
        return sts

    def draw_fx(self, cx, a, st, M, t):
        emo, g = st.get('emo'), st.get('g', 0)
        if not emo or g < 0.03 or emo == 'calm': return
        P = a.P; gx, gy = P.ground; s = st['s']; f = st['face']
        def W(px, py):
            q = M[P.bi['head']] @ np.array([px, py, 1.0])
            return st['x'] + f * (q[0] - gx) * s, st['gy'] + (q[1] - gy) * s
        top = W(*FX_TOP[a.name]); side = W(*FX_SIDE[a.name]); back = W(*FX_BACK[a.name])
        k = s / 0.4 * 1.3  # size relative to default scale
        u = min(1.0, (t - st['line']['start'] + 0.35) / 0.6) if st.get('line') else g
        u = min(u, g)
        if emo == 'angry':
            fx.anger(cx, back[0], back[1], 1.0 * k, t, u)
        elif emo == 'panic':
            fx.sweat(cx, back[0], back[1] + 10 * k, 1.0 * k, t, g, -f)
            fx.exclaim(cx, top[0], top[1] - 5 * k, 0.9 * k, t, u)
        elif emo == 'surprised':
            fx.exclaim(cx, top[0], top[1] - 5 * k, 1.0 * k, t, u)
        elif emo == 'confused':
            if not hasattr(self, '_q'): self._q = text_surface('?', 90, (31, 26, 43, 255), stroke=5, scol=(255, 255, 255, 255))
            fx.question(cx, top[0] + f * 10 * k, top[1] - 25 * k, 0.8 * k, t, u, self._q)
        elif emo == 'happy':
            fx.sparkle(cx, side[0] + f * 20 * k, top[1] + 5 * k, 1.2 * k, t, u)
        elif emo == 'laugh':
            if not hasattr(self, '_ha'): self._ha = text_surface('হা হা!', 64, (230, 59, 46, 255), stroke=6, scol=(255, 255, 255, 255))
            fx.laugh(cx, side[0] + f * 45 * k, top[1] + 10 * k, 0.8 * k, t, u, self._ha)
        elif emo == 'sad':
            fx.gloom(cx, back[0], back[1], 0.9 * k, t, g)

    def frame(self, t, surf):
        cx = cairo.Context(surf)
        cx.set_source_rgb(0, 0, 0); cx.paint()
        tl = self.tl
        if tl.intro and t < tl.intro[1]:
            return self.draw_intro(cx, t)
        if tl.outro and t >= tl.outro[0]:
            return self.draw_outro(cx, t)
        it = tl.scene_at(t)
        if self.short:
            cam = self.short_cam(it, t)
            self.world(cx, t, it, cam, 1080 * 1080 / 1920, 1920)
        else:
            cam = cam_at(self.shots, t)
            dx, dy = shake_at(self.tl, t)
            cam = (cam[0] + dx / cam[2], cam[1] + dy / cam[2], cam[2])
            self.world(cx, t, it, cam, 1920, 1080)
        # scene fades
        fa = max(0.0, 1 - (t - it['start']) / 0.3, 1 - (it['end'] - t) / 0.3)
        if fa > 0: cx.set_source_rgba(0, 0, 0, min(1, fa)); cx.paint()
        if self.short: self.draw_short_banner(cx)
        self.draw_sub(cx, t, it)

    # ---- shorts camera: view 9:16 window over world
    def short_cam(self, it, t):
        sp = None
        for l in it['lines']:
            if l['start'] - 0.2 <= t < l['start'] + l['dur'] + 0.2: sp = l['who']
        xs = [it['pos'][c] for c in it['order']]
        if sp is None:
            # nearest upcoming speaker
            up = [l for l in it['lines'] if l['start'] > t]
            sp = up[0]['who'] if up else it['order'][0]
        tx = it['pos'][sp]
        # smooth follow
        if not hasattr(self, '_scx'): self._scx = tx; self._st = t
        dt = max(0.0, t - self._st); self._st = t
        self._scx += (tx - self._scx) * min(1, dt * 3.0) if dt < 1 else (tx - self._scx)
        z = 1.0
        vw = 1080 / 1920 * 1080  # world width visible at z=1 when view height=1080
        cxw = min(max(self._scx, vw / 2), 1920 - vw / 2)
        return (cxw, 540, z)

    def draw_short_banner(self, cx):
        if self.title_s is None:
            rows = wrap(self.short_title or self.ep.get('short_title') or self.ep['title'], 960, 60)
            self.title_s = [text_surface(r, 60, (31, 26, 43, 255)) for r in rows[:2]]
        h = sum(s[2] for s in self.title_s) + 50
        cx.rectangle(0, 0, self.W, h + 40); cx.set_source_rgba(1, 0.95, 0.8, 0.94); cx.fill()
        y = 45
        for s, w, hh in self.title_s:
            cx.set_source_surface(s, (self.W - w) / 2, y); cx.paint(); y += hh - 6

    def draw_intro(self, cx, t):
        it = self.tl.items[0]
        cx.save(); cx.scale(self.W / 1920, self.H / 1080) if not self.short else None
        cx.set_source_surface(bg_surface(it['loc']), 0, 0); cx.paint(); cx.restore()
        cx.set_source_rgba(1, 0.95, 0.82, 0.86); cx.paint()
        u = ss(t / 0.35)
        if not hasattr(self, '_intro'):
            self._intro = (text_surface(self.channel, 50, (230, 59, 46, 255)), [text_surface(r, 96, (31, 26, 43, 255)) for r in wrap(self.ep['title'], 1600, 96)[:2]])
        (cs, cw, ch), rows = self._intro
        cx.set_source_surface(cs, (self.W - cw) / 2, 330 - (1 - u) * 30); cx.paint_with_alpha(u)
        y = 430
        for s, w, h in rows:
            cx.set_source_surface(s, (self.W - w) / 2, y + (1 - u) * 40); cx.paint_with_alpha(u); y += h
        # three characters peeking at bottom
        for i, c in enumerate(('bhola', 'mini', 'tommy')):
            a = self.actors[c]; P = a.P
            st = dict(loc={'head': R(3 * math.sin(t * 3 + i))}, root=np.eye(3), x=0, face=1, blink=0.0, mouth='X', phone=False)
            surf, _ = render_actor(a, st)
            s = 0.33; gx, gy = P.ground
            yo = 1180 + (1 - ss((t - 0.1 - i * 0.1) / 0.4)) * 300
            cx.save(); cx.translate(700 + i * 260, yo); cx.scale(s / P.rs, s / P.rs); cx.translate(-(gx * P.rs + P.ox), -(gy * P.rs + P.oy))
            cx.set_source_surface(surf, 0, 0); cx.paint(); cx.restore()
        fo = max(0.0, (t - (self.tl.intro[1] - 0.3)) / 0.3)
        if fo > 0: cx.set_source_rgba(0, 0, 0, fo); cx.paint()

    def draw_outro(self, cx, t):
        it = self.tl.items[-1]; t0 = self.tl.outro[0]
        cx.save()
        sc = self.H / 1080 if self.short else 1
        if self.short: cx.translate(-(1920 * sc - self.W) / 2, 0)
        cx.scale(sc, sc); cx.set_source_surface(bg_surface(it['loc']), 0, 0); cx.paint(); cx.restore()
        u = ss((t - t0) / 0.6)
        cx.set_source_rgba(1, 0.95, 0.82, 0.92 * u); cx.paint()
        if not hasattr(self, '_outro'):
            les = self.ep.get('lesson', '')
            mw = 1600 if not self.short else 940
            self._outro = ([text_surface(r, 76 if not self.short else 70, (31, 26, 43, 255)) for r in wrap(les, mw, 76 if not self.short else 70)[:3]],
                           text_surface('ভালো লাগলে সাবস্ক্রাইব করুন, শেয়ার করুন!', 42, (230, 59, 46, 255)))
        rows, (ss_, sw, sh) = self._outro
        y = (self.H / 2 - 160) if not self.short else self.H * 0.32
        for s, w, h in rows:
            cx.set_source_surface(s, (self.W - w) / 2, y + (1 - u) * 30); cx.paint_with_alpha(u); y += h
        cx.set_source_surface(ss_, (self.W - sw) / 2, y + 40); cx.paint_with_alpha(u)
        for i, c in enumerate(('bhola', 'mini', 'tommy')):
            a = self.actors[c]; P = a.P
            st = dict(loc={'head': R(4 * math.sin(t * 4 + i))}, root=np.eye(3), x=0, face=1, blink=0.0, mouth='X', phone=False)
            surf, _ = render_actor(a, st)
            s = 0.24; gx, gy = P.ground
            cx.save(); cx.translate(self.W / 2 - 240 + i * 240, self.H - 40); cx.scale(s / P.rs, s / P.rs); cx.translate(-(gx * P.rs + P.ox), -(gy * P.rs + P.oy))
            cx.set_source_surface(surf, 0, 0); cx.paint_with_alpha(u); cx.restore()
        fo = max(0.0, (t - (self.tl.total - 0.4)) / 0.4)
        if fo > 0: cx.set_source_rgba(0, 0, 0, fo); cx.paint()

# ------------------------------------------------------------------ audio mix
def mix_audio(r, out_wav, music=False):
    from music import make_music
    SR = 48000; N = int(r.tl.total * SR) + SR
    mix = np.zeros(N, np.float32); voice_env = np.zeros(N, np.float32)
    for it in r.tl.items:
        for l in it['lines']:
            x = read_wav(l['wav']); i = int(l['start'] * SR); n = min(len(x), N - i)
            mix[i:i + n] += x[:n]; voice_env[i:i + n] = 1
    # footsteps: soft low thuds (no hiss), well below the voices
    for it in r.tl.items:
        for c, segs in it['walks'].items():
            for (t0, t1, x0, x1) in segs:
                dist = abs(x1 - x0); steps = int(dist / SCALE[c] / (2 * STRIDE[c]))
                for k in range(steps):
                    tt = t0 + (t1 - t0) * (k + 0.5) / steps; i = int(tt * SR); n = int(0.09 * SR)
                    if i >= N: continue
                    tt_ = np.arange(n) / SR
                    thud = np.sin(2 * np.pi * (95 + 40 * np.exp(-tt_ * 40)) * tt_) * np.exp(-tt_ * 38) * (1 - np.exp(-tt_ * 900))
                    m_ = max(0, min(n, N - i)); mix[i:i + m_] += (thud * 0.05)[:m_]
    if music:
        m = make_music(N / SR, SR)[:N]
        k = int(0.25 * SR)
        duck = np.convolve(voice_env, np.ones(k) / k, 'same')
        gain = 0.08 * (1 - 0.65 * np.clip(duck, 0, 1))
        mix[:len(m)] += m * gain[:len(m)]
    # static gain (no AGC): speech at about -18 dBFS RMS, gentle peak limiting
    sp = mix[voice_env > 0]
    rms = np.sqrt(np.mean(sp ** 2)) if len(sp) else 0.1
    mix = mix * (10 ** (-18 / 20) / max(rms, 1e-4))
    mix = np.tanh(mix * 1.1) / np.tanh(1.1)
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'f32le', '-ar', str(SR), '-ac', '1', '-i', 'pipe:0', '-c:a', 'pcm_s16le', out_wav],
                   input=np.clip(mix, -1, 1).astype('<f4').tobytes(), check=True)

# ------------------------------------------------------------------ parallel render entry
def render_range(args):
    ep_path, voice_dir, fmt, only_scene, a, b, out = args
    ep = json.load(open(ep_path))
    r = Renderer(ep, voice_dir, fmt, only_scene)
    surf = cairo.ImageSurface(cairo.FORMAT_RGB24, r.W, r.H)
    ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgra', '-s', f'{r.W}x{r.H}', '-r', str(FPS), '-i', '-',
                           '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '19', '-preset', 'veryfast', out], stdin=subprocess.PIPE)
    for i in range(a, b):
        r.frame(i / FPS, surf); surf.flush(); ff.stdin.write(bytes(surf.get_data()))
    ff.stdin.close(); ff.wait()
    return out

def render(ep_path, voice_dir, out_mp4, fmt='wide', only_scene=None, workers=None, music=None):
    ep = json.load(open(ep_path))
    r = Renderer(ep, voice_dir, fmt, only_scene)
    n = int(r.tl.total * FPS)
    workers = workers or max(1, (os.cpu_count() or 2))
    tmp = out_mp4 + '.parts'; os.makedirs(tmp, exist_ok=True)
    cuts = [n * k // workers for k in range(workers + 1)]
    jobs = [(ep_path, voice_dir, fmt, only_scene, cuts[k], cuts[k + 1], os.path.join(tmp, f'p{k:02d}.mp4')) for k in range(workers)]
    procs = [subprocess.Popen([sys.executable, os.path.abspath(__file__), '--range', json.dumps(j)]) for j in jobs]
    for p in procs:
        if p.wait() != 0: raise RuntimeError('render worker failed')
    with open(os.path.join(tmp, 'list.txt'), 'w') as f:
        for j in jobs: f.write(f"file '{os.path.abspath(j[-1])}'\n")
    if music is None:
        try: music = json.load(open(os.path.join(ASSETS, '..', 'config.json'))).get('music', False)
        except Exception: music = False
    wav = out_mp4 + '.wav'
    mix_audio(r, wav, music)
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', os.path.join(tmp, 'list.txt'), '-i', wav,
                    '-c:v', 'copy', '-c:a', 'aac', '-b:a', '160k', '-shortest', '-movflags', '+faststart', out_mp4], check=True)
    return r.tl.total

def srt(ep, voice_dir, key='en'):
    """subtitle file (SRT) for the full episode from each line's translation"""
    tl = Timeline(ep, voice_dir)
    def ts(x):
        ms = int(round(x * 1000)); return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"
    out, n = [], 0
    for it in tl.items:
        for l in it['lines']:
            txt = (l.get(key) or '').strip()
            if not txt: continue
            n += 1; out.append(f"{n}\n{ts(l['start'])} --> {ts(l['start'] + l['dur'])}\n{txt}\n")
    return '\n'.join(out)

def thumbnail(ep, voice_dir, out_png):
    r = Renderer(ep, voice_dir, 'wide')
    it = r.tl.items[0]
    # pick the most emotional line
    best = None
    for it2 in sorted(r.tl.items, key=lambda x: -len(x['order'])):
        for l in it2['lines']:
            if l.get('emotion') in ('panic', 'surprised', 'angry', 'laugh'): best = (it2, l); break
        if best: break
    if not best:
        it2 = max(r.tl.items, key=lambda x: len(x['order'])); best = (it2, it2['lines'][0])
    it, l = best
    t = l['start'] + min(1.0, l['dur'] / 2)
    surf = cairo.ImageSurface(cairo.FORMAT_RGB24, 1920, 1080); cx = cairo.Context(surf)
    r.world(cx, t, it, (960, 640, 1.45), 1920, 1080)
    words = ep.get('thumb_text') or ep['title']
    rows = wrap(words, 1600, 150)[:2]
    surfs = [text_surface(row, 150, (255, 236, 80, 255), stroke=12, scol=(31, 26, 43, 255)) for row in rows]
    hh = sum(h - 14 for _, _, h in surfs) + 50
    cx.set_source_rgba(0.85, 0.12, 0.1, 0.92); cx.rectangle(0, 0, 1920, hh); cx.fill()
    y = 25
    for s, w, h in surfs:
        cx.set_source_surface(s, (1920 - w) / 2, y); cx.paint(); y += h - 14
    surf.write_to_png(out_png)
    im = Image.open(out_png).convert('RGB').resize((1280, 720), Image.LANCZOS); im.save(out_png.replace('.png', '.jpg'), quality=88)

if __name__ == '__main__':
    if sys.argv[1] == '--range':
        render_range(json.loads(sys.argv[2]))
