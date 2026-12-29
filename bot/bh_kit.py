"""Shadow-style 2D scene kit for ভয়ের মানচিত্র: every picture is drawn by code (silhouettes, light, weather), nothing is downloaded.
A scene is described by a few words (set, prop, actors, action, event, weather) and drawn frame by frame with parallax camera moves."""
import math, random
import numpy as np, cv2, cairocffi as cairo
import bh_engine as E
W, H = 1920, 1080
lerp, ramp, ease, eout, clamp, nz, flick, pulse = E.lerp, E.ramp, E.ease, E.eout, E.clamp, E.nz, E.flick, E.pulse
def er(t, a, b): return ease(ramp(t, a, b))
def rgb(h): h = h.lstrip('#'); return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
def mix(a, b, k): return tuple(lerp(a[i], b[i], k) for i in range(3))

SETS = ['sea', 'coast', 'house', 'street', 'village', 'forest', 'room', 'corridor', 'graveyard', 'mountain', 'road', 'castle', 'desk', 'sky', 'map',
        'office', 'hall', 'stairs', 'window', 'field', 'river', 'rail', 'cave', 'deck']
TIMES = ['night', 'dusk', 'dawn', 'overcast']
PROPS = ['none', 'chair', 'table', 'bed', 'clock', 'cupboard', 'mirror', 'cradle', 'doll', 'radio', 'phone', 'candle', 'book', 'letter', 'photo', 'recorder', 'newspaper', 'camera',
         'car', 'carriage', 'boat', 'ship', 'well', 'tent', 'lighthouse', 'tree', 'coat']
ACTORS = ['man', 'woman', 'child', 'old', 'officer', 'figure']
ACTIONS = ['stand', 'walk', 'run', 'lantern', 'sit']
EVENTS = ['none', 'lightning', 'door_opens', 'light_flicker', 'object_moves', 'shadow_appears', 'lights_in_sky', 'vanish', 'fog_rolls']
WHITE, WARM = (0.9, 0.93, 0.97), (1.0, 0.74, 0.34)
TIME = 'night'      # time of day of the scene being drawn (set by frame)
SMALL = ('doll', 'radio', 'phone', 'candle', 'book', 'letter', 'photo', 'recorder', 'newspaper')
PAL = {  # sky top, sky bottom, haze, far, mid, near, ink
    'night': ('#0a1525', '#3b5a78', '#3a5876', '#27405c', '#152538', '#0a121d', '#04070c'),
    'forest': ('#07171a', '#2f5a58', '#2f5552', '#1f403f', '#11292a', '#08171a', '#030a0b'),
    'storm': ('#0b1018', '#394b5e', '#38495b', '#263444', '#161f2b', '#0b1017', '#04060a'),
    'snow': ('#101a2c', '#5d7896', '#7f97b0', '#5a7390', '#33475f', '#1a2738', '#070c14'),
    'dusk': ('#141026', '#8a4a52', '#5a3d5c', '#3c2c4c', '#231b33', '#120e1c', '#06050b'),
    'dawn': ('#1b2740', '#b48d8c', '#8d8398', '#655f7c', '#3c3a53', '#1d1d2d', '#090a12'),
    'overcast': ('#36424f', '#8d9aa6', '#808d9a', '#62707f', '#414c59', '#232b35', '#0b0f14'),
    'indoor': ('#232a33', '#39424f', '#39424f', '#2b333f', '#1c2129', '#141920', '#05070a')}

class Cv:
    def __init__(s):
        s.surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H); s.c = cairo.Context(s.surf); s.c.set_antialias(cairo.ANTIALIAS_BEST)
        s.gs = cairo.ImageSurface(cairo.FORMAT_ARGB32, W // 4, H // 4); s.g = cairo.Context(s.gs); s.cam = (0.0, 0.0, 1.0)
    def begin(s, bg):
        s.c.identity_matrix(); s.c.set_source_rgb(*bg); s.c.paint()
        s.g.identity_matrix(); s.g.set_operator(cairo.OPERATOR_SOURCE); s.g.set_source_rgba(0, 0, 0, 1); s.g.paint(); s.g.set_operator(cairo.OPERATOR_ADD)
    def layer(s, d):
        """depth 0 = far sky, 1 = the stage, >1 = foreground; the camera moves near layers more (parallax)"""
        px, py, z = s.cam; zz = 1 + (z - 1) * (0.35 + 0.65 * d)
        for g, k in ((s.c, 1.0), (s.g, 0.25)):
            g.identity_matrix(); g.scale(k, k); g.translate(W / 2, H / 2); g.scale(zz, zz); g.translate(-W / 2 - px * d, -H / 2 - py * d)
    def sx(s, x, y, d=1.0):
        px, py, z = s.cam; zz = 1 + (z - 1) * (0.35 + 0.65 * d); return (x - W / 2 - px * d) * zz + W / 2, (y - H / 2 - py * d) * zz + H / 2
    def img(s):
        a = np.frombuffer(s.surf.get_data(), np.uint8).reshape(H, W, 4)[:, :, :3].copy()
        g = np.frombuffer(s.gs.get_data(), np.uint8).reshape(H // 4, W // 4, 4)[:, :, :3]
        g = cv2.GaussianBlur(g, (0, 0), 9); g2 = cv2.GaussianBlur(g, (0, 0), 3)
        return cv2.add(a, cv2.resize(cv2.addWeighted(g, 0.9, g2, 0.7, 0), (W, H), interpolation=cv2.INTER_LINEAR))
    def glow(s, x, y, r, col, a=1.0):
        p = cairo.RadialGradient(x, y, 0, x, y, r); p.add_color_stop_rgba(0, col[0], col[1], col[2], a); p.add_color_stop_rgba(1, col[0], col[1], col[2], 0)
        s.g.set_source(p); s.g.arc(x, y, r, 0, 6.2832); s.g.fill()
    def beam(s, x, y, ang, ln, spread, col, a=0.5):
        p = cairo.RadialGradient(x, y, 0, x, y, ln); p.add_color_stop_rgba(0, col[0], col[1], col[2], a); p.add_color_stop_rgba(1, col[0], col[1], col[2], 0)
        s.g.set_source(p); s.g.move_to(x, y); s.g.arc(x, y, ln, ang - spread, ang + spread); s.g.close_path(); s.g.fill()
K = None; c = None
def init():
    global K, c
    if K is None: K = Cv(); c = K.c

def poly(pts, col, a=1.0):
    c.move_to(*pts[0])
    for p in pts[1:]: c.line_to(*p)
    c.close_path(); c.set_source_rgba(col[0], col[1], col[2], a); c.fill()
def rect(x, y, w, h, col, a=1.0): c.rectangle(x, y, w, h); c.set_source_rgba(col[0], col[1], col[2], a); c.fill()
def circ(x, y, r, col, a=1.0): c.arc(x, y, r, 0, 6.2832); c.set_source_rgba(col[0], col[1], col[2], a); c.fill()
def ell(x, y, rx, ry, col, a=1.0, rot=0.0):
    c.save(); c.translate(x, y); c.rotate(rot); c.scale(rx, ry); c.arc(0, 0, 1, 0, 6.2832); c.restore(); c.set_source_rgba(col[0], col[1], col[2], a); c.fill()
def line(x0, y0, x1, y1, w, col, a=1.0, cap=True):
    c.set_line_cap(cairo.LINE_CAP_ROUND if cap else cairo.LINE_CAP_BUTT); c.set_line_width(w); c.move_to(x0, y0); c.line_to(x1, y1); c.set_source_rgba(col[0], col[1], col[2], a); c.stroke()
def vgrad(y0, y1, c0, c1, x=-400, w=W + 800):
    p = cairo.LinearGradient(0, y0, 0, y1); p.add_color_stop_rgb(0, *c0); p.add_color_stop_rgb(1, *c1); c.set_source(p); c.rectangle(x, y0, w, y1 - y0); c.fill()
def halo(x, y, r, col, a):
    p = cairo.RadialGradient(x, y, 0, x, y, r); p.add_color_stop_rgba(0, col[0], col[1], col[2], a); p.add_color_stop_rgba(1, col[0], col[1], col[2], 0); c.set_source(p); c.arc(x, y, r, 0, 6.2832); c.fill()

# ------------------------------------------------------------------ nature
def sky(t, P, moon=(1500, 250), clouds=0.5, flash=0.0, stars=True, seed=5):
    if TIME in ('dawn', 'overcast'): stars = False; moon = None; clouds = max(clouds, 0.6 if TIME == 'overcast' else clouds)
    K.layer(0.04); vgrad(-200, 800, mix(P['top'], WHITE, flash * 0.5), mix(P['bot'], WHITE, flash * 0.6))
    r = random.Random(seed)
    if stars:
        for i in range(90):
            x, y, s = r.uniform(-100, W + 100), r.uniform(0, 520), r.uniform(0.8, 2.2); circ(x, y, s, WHITE, (0.25 + 0.5 * r.random()) * (0.6 + 0.4 * math.sin(t * r.uniform(0.6, 2.5) + i)) * (1 - clouds * 0.7))
    if moon:
        halo(moon[0], moon[1], 560, (0.45, 0.6, 0.8), 0.42 * (1 - clouds * 0.4)); halo(moon[0], moon[1], 170, (0.8, 0.88, 1.0), 0.55 * (1 - clouds * 0.4))
        circ(moon[0], moon[1], 58, (0.9, 0.93, 0.97), 0.95 * (1 - clouds * 0.45)); circ(moon[0] - 16, moon[1] - 10, 13, (0.72, 0.77, 0.84), 0.35); circ(moon[0] + 20, moon[1] + 18, 9, (0.72, 0.77, 0.84), 0.3)
    K.layer(0.1)
    for i in range(int(6 + 12 * clouds)):
        bx, by, rw, rh, sp = r.uniform(-300, W + 300), r.uniform(40, 520), r.uniform(260, 640), r.uniform(36, 95), r.uniform(6, 20)
        x = (bx + t * sp + 500) % (W + 1000) - 500; ell(x, by, rw, rh, mix(P['top'], WHITE, flash * 0.6), r.uniform(0.2, 0.55) * (0.5 + clouds * 0.7))

def ridge(y, amp, seed, col, x0=-300, x1=W + 300, rough=1.0, a=1.0, step=24):
    r = random.Random(seed); ph = [r.uniform(0, 6.28) for _ in range(4)]; f = [r.uniform(0.0016, 0.003), r.uniform(0.004, 0.007), r.uniform(0.011, 0.018), r.uniform(0.03, 0.05)]
    pts = [(x, y - amp * (0.55 * math.sin(x * f[0] + ph[0]) + 0.3 * math.sin(x * f[1] + ph[1]) + rough * 0.12 * math.sin(x * f[2] + ph[2]) + rough * 0.05 * math.sin(x * f[3] + ph[3]))) for x in range(x0, x1 + step, step)]
    poly([(x0, H + 300)] + pts + [(x1, H + 300)], col, a); return pts
def peaks(y, amp, seed, col, snow=None, n=7):
    r = random.Random(seed); xs = sorted(r.uniform(-200, W + 200) for _ in range(n)); pts = [(-400, y)]
    for x in xs: h = amp * r.uniform(0.55, 1.0); pts += [(x - h * r.uniform(0.7, 1.1), y), (x, y - h), (x + h * r.uniform(0.7, 1.1), y)]
    poly(pts + [(W + 400, y), (W + 400, H + 300), (-400, H + 300)], col)
    if snow:
        for i in range(2, len(pts), 3): x, yy = pts[i]; h = y - yy; poly([(x, yy), (x - h * 0.22, yy + h * 0.3), (x - h * 0.08, yy + h * 0.24), (x + h * 0.03, yy + h * 0.36), (x + h * 0.13, yy + h * 0.25), (x + h * 0.24, yy + h * 0.32)], snow, 0.85)
def waves(t, y0, n=5, amp=16, cols=None, speed=1.0, shine=0.35, seed=0):
    x0, x1 = -400, W + 400
    for i in range(n):
        k = i / max(1, n - 1); y = y0 + k * k * (H + 200 - y0) * 0.92; a = amp * (0.5 + k * 1.4); ph = seed + i * 1.7; sp = speed * (0.5 + k); col = mix(cols[0], cols[1], k)
        pts = [(x, y + a * math.sin(x * 0.006 / (0.5 + k * 0.7) + t * sp + ph) + a * 0.45 * math.sin(x * 0.017 / (0.5 + k * 0.7) - t * sp * 1.6 + ph * 2)) for x in range(x0, x1 + 30, 30)]
        poly([(x0, H + 300)] + pts + [(x1, H + 300)], col)
        if shine:
            c.set_line_width(2.2 + k * 2); c.set_source_rgba(0.6, 0.72, 0.85, shine * (0.5 - 0.35 * k))
            for j in range(0, len(pts) - 3, 4):
                if (j + i * 3) % 8 < 4: c.move_to(*pts[j]); c.line_to(*pts[j + 1]); c.line_to(*pts[j + 2])
            c.stroke()
def tree(x, y, s, kind, col, t=0.0, seed=0):
    r = random.Random(seed * 7 + int(x)); sw = math.sin(t * 0.8 + seed) * 0.02
    c.save(); c.translate(x, y); c.rotate(sw); c.scale(s, s)
    if kind == 'pine':
        rect(-7, -60, 14, 60, col)
        for i in range(5): w = 78 - i * 14; yy = -50 - i * 50; poly([(-w, yy), (0, yy - 92), (w, yy)], col)
    elif kind == 'palm':
        c.set_line_width(13); c.set_line_cap(cairo.LINE_CAP_ROUND); c.move_to(0, 0); c.curve_to(10, -120, -20, -230, 14, -330); c.set_source_rgb(*col); c.stroke()
        for i in range(8):
            a = -math.pi * (0.06 + i / 7 * 0.88); ex, ey = 14 + 150 * math.cos(a), -330 + 105 * math.sin(a) + 52
            c.move_to(14, -330); c.curve_to(14 + 70 * math.cos(a), -330 + 70 * math.sin(a) - 34, ex - 20 * math.cos(a), ey - 44, ex, ey); c.curve_to(ex - 30 * math.cos(a), ey - 16, 14 + 60 * math.cos(a), -330 + 60 * math.sin(a), 14, -330); c.set_source_rgb(*col); c.fill()
    elif kind == 'round':
        rect(-10, -150, 20, 150, col)
        for i in range(7): ell(r.uniform(-80, 80), -190 + r.uniform(-70, 60), r.uniform(60, 95), r.uniform(50, 80), col)
    else:   # bare, twisted
        def br(x0, y0, ang, ln, w, dep):
            x1, y1 = x0 + ln * math.sin(ang), y0 - ln * math.cos(ang); line(x0, y0, x1, y1, w, col)
            if dep > 0:
                for da in (r.uniform(-0.75, -0.3), r.uniform(0.3, 0.75)): br(x1, y1, ang + da, ln * r.uniform(0.62, 0.78), max(1.6, w * 0.62), dep - 1)
        br(0, 0, r.uniform(-0.08, 0.08), 130, 22, 5)
    c.restore()
def grass(y, col, seed=1, n=150, hgt=46, t=0.0):
    r = random.Random(seed); c.set_source_rgb(*col)
    for i in range(n):
        x = r.uniform(-300, W + 300); h = r.uniform(0.4, 1.0) * hgt; b = r.uniform(-12, 12) + 5 * math.sin(t * 1.3 + i); c.move_to(x - 4, y + 8); c.line_to(x + b, y - h); c.line_to(x + 4, y + 8); c.close_path()
    c.fill()
def fence(x0, x1, y, col, h=70, gap=34):
    for x in range(int(x0), int(x1), gap): poly([(x - 5, y), (x - 5, y - h), (x, y - h - 12), (x + 5, y - h), (x + 5, y)], col)
    line(x0, y - h * 0.3, x1, y - h * 0.3, 5, col, cap=False); line(x0, y - h * 0.75, x1, y - h * 0.75, 5, col, cap=False)
def lamp_post(x, y, s, col, on=1.0):
    line(x, y, x, y - 250 * s, 7 * s, col); line(x, y - 250 * s, x + 46 * s, y - 262 * s, 5 * s, col); rect(x + 34 * s, y - 262 * s, 26 * s, 30 * s, col)
    if on > 0.02:
        rect(x + 38 * s, y - 256 * s, 18 * s, 22 * s, WARM, on); K.glow(x + 47 * s, y - 244 * s, 230 * s, (1.0, 0.7, 0.3), 0.55 * on); K.glow(x + 47 * s, y - 244 * s, 46 * s, (1.0, 0.9, 0.6), 0.9 * on)
        p = cairo.LinearGradient(0, y - 240 * s, 0, y); p.add_color_stop_rgba(0, 1, 0.75, 0.35, 0.16 * on); p.add_color_stop_rgba(1, 1, 0.75, 0.35, 0.0)
        c.set_source(p); c.move_to(x + 38 * s, y - 234 * s); c.line_to(x + 56 * s, y - 234 * s); c.line_to(x + 190 * s, y); c.line_to(x - 96 * s, y); c.close_path(); c.fill()

# ------------------------------------------------------------------ buildings and vehicles
def window(x, y, w, h, frame, lit=0.0, col=WARM, glow=True):
    rect(x, y, w, h, (0.02, 0.03, 0.05) if lit < 0.02 else col, 1.0 if lit < 0.02 else 0.35 + 0.65 * lit)
    line(x + w / 2, y, x + w / 2, y + h, max(2, w * 0.07), frame, cap=False); line(x, y + h / 2, x + w, y + h / 2, max(2, w * 0.07), frame, cap=False)
    if lit > 0.02 and glow: K.glow(x + w / 2, y + h / 2, max(w, h) * 2.2, (1.0, 0.7, 0.3), 0.5 * lit)
def house(x, y, s, col, kind='cottage', lit=1.0, door=0.0, seed=0, dark=None):
    """x = centre, y = ground. Returns the door rectangle (x, y, w, h)."""
    r = random.Random(seed); dark = dark or mix(col, (0, 0, 0), 0.5)
    if kind == 'hut':
        rect(x - 110 * s, y - 120 * s, 220 * s, 120 * s, col); poly([(x - 150 * s, y - 112 * s), (x - 40 * s, y - 230 * s), (x + 40 * s, y - 230 * s), (x + 150 * s, y - 112 * s)], col)
        for i in range(-6, 7): line(x + i * 22 * s, y - 112 * s, x + i * 22 * s + 6 * s, y - 96 * s, 5 * s, col)
        window(x + 44 * s, y - 86 * s, 34 * s, 34 * s, col, lit * 0.8); d = (x - 60 * s, y - 92 * s, 46 * s, 92 * s)
    elif kind == 'mansion':
        rect(x - 300 * s, y - 300 * s, 600 * s, 300 * s, col); poly([(x - 320 * s, y - 296 * s), (x - 250 * s, y - 380 * s), (x + 250 * s, y - 380 * s), (x + 320 * s, y - 296 * s)], col)
        rect(x - 90 * s, y - 440 * s, 180 * s, 150 * s, col); poly([(x - 104 * s, y - 436 * s), (x, y - 540 * s), (x + 104 * s, y - 436 * s)], col); rect(x - 240 * s, y - 440 * s, 26 * s, 70 * s, col); rect(x + 214 * s, y - 440 * s, 26 * s, 70 * s, col)
        for i in range(6):
            for j in range(2):
                wx = x - 262 * s + i * 96 * s + (20 * s if i > 2 else 0); wy = y - 262 * s + j * 120 * s
                if abs(wx + 20 * s - x) < 50 * s and j == 1: continue
                window(wx, wy, 44 * s, 70 * s, col, lit if r.random() < 0.3 else 0.0)
        window(x - 22 * s, y - 410 * s, 44 * s, 60 * s, col, lit * (r.random() < 0.7)); d = (x - 34 * s, y - 120 * s, 68 * s, 120 * s)
        for sx_ in (-56, 56): rect(x + sx_ * s - 7 * s, y - 150 * s, 14 * s, 150 * s, col)
        poly([(x - 80 * s, y - 150 * s), (x, y - 190 * s), (x + 80 * s, y - 150 * s)], col)
    elif kind == 'town':
        rect(x - 200 * s, y - 330 * s, 400 * s, 330 * s, col); poly([(x - 216 * s, y - 326 * s), (x, y - 430 * s), (x + 216 * s, y - 326 * s)], col); rect(x + 110 * s, y - 440 * s, 34 * s, 90 * s, col)
        for i in range(3):
            window(x - 160 * s + i * 120 * s, y - 280 * s, 60 * s, 84 * s, col, lit if i == 1 else 0.0)
            if i != 1: window(x - 160 * s + i * 120 * s, y - 130 * s, 60 * s, 84 * s, col, 0.0)
        d = (x - 34 * s, y - 126 * s, 68 * s, 126 * s)
    else:   # cottage
        rect(x - 190 * s, y - 180 * s, 380 * s, 180 * s, col); poly([(x - 220 * s, y - 174 * s), (x - 60 * s, y - 310 * s), (x + 80 * s, y - 310 * s), (x + 220 * s, y - 174 * s)], col); rect(x + 80 * s, y - 350 * s, 36 * s, 90 * s, col)
        window(x - 150 * s, y - 130 * s, 70 * s, 70 * s, col, 0.0); window(x + 80 * s, y - 130 * s, 70 * s, 70 * s, col, lit); window(x - 14 * s, y - 262 * s, 44 * s, 44 * s, col, 0.0)
        d = (x - 36 * s, y - 118 * s, 62 * s, 118 * s)
    rect(d[0], d[1], d[2], d[3], (0.0, 0.004, 0.008))
    if door < 0.98: w2 = d[2] * (1 - 0.8 * door); poly([(d[0], d[1]), (d[0] + w2, d[1] + 8 * s * door), (d[0] + w2, d[1] + d[3] - 5 * s * door), (d[0], d[1] + d[3])], dark)
    return d
def church(x, y, s, col):
    rect(x - 150 * s, y - 170 * s, 300 * s, 170 * s, col); poly([(x - 166 * s, y - 166 * s), (x, y - 270 * s), (x + 166 * s, y - 166 * s)], col)
    rect(x - 210 * s, y - 330 * s, 74 * s, 330 * s, col); poly([(x - 216 * s, y - 326 * s), (x - 173 * s, y - 470 * s), (x - 130 * s, y - 326 * s)], col)
    line(x - 173 * s, y - 470 * s, x - 173 * s, y - 520 * s, 5 * s, col); line(x - 190 * s, y - 500 * s, x - 156 * s, y - 500 * s, 5 * s, col)
    for i in range(3): c.move_to(x - 90 * s + i * 80 * s, y - 40 * s); c.line_to(x - 90 * s + i * 80 * s, y - 110 * s); c.arc(x - 72 * s + i * 80 * s, y - 110 * s, 18 * s, math.pi, 0); c.line_to(x - 54 * s + i * 80 * s, y - 40 * s); c.close_path(); c.set_source_rgb(0.02, 0.03, 0.05); c.fill()
def castle(x, y, s, col, ruin=0.5, seed=1):
    r = random.Random(seed); rect(x - 330 * s, y - 210 * s, 660 * s, 210 * s, col)
    for i in range(-8, 9):
        if r.random() > ruin * 0.35: rect(x + i * 40 * s - 14 * s, y - 236 * s, 28 * s, 30 * s, col)
    for tx, th, tw in ((-330, 380, 96), (330, 330, 96), (-60, 470, 130)):
        hh = th * (1 - ruin * 0.25 * r.random()); rect(x + tx * s - tw * s / 2, y - hh * s, tw * s, hh * s, col)
        for i in range(-1, 2): rect(x + tx * s + i * tw * 0.36 * s - 10 * s, y - hh * s - 24 * s, 20 * s, 26 * s, col)
        for j in range(2): c.rectangle(x + tx * s - 8 * s, y - hh * s + 60 * s + j * 110 * s, 16 * s, 44 * s); c.set_source_rgb(0.02, 0.03, 0.05); c.fill()
    c.move_to(x + 150 * s, y); c.line_to(x + 150 * s, y - 110 * s); c.arc(x + 190 * s, y - 110 * s, 40 * s, math.pi, 0); c.line_to(x + 230 * s, y); c.close_path(); c.set_source_rgb(0.01, 0.015, 0.025); c.fill()
def lighthouse(x, y, s, col, lit=0.0, t=0.0):
    poly([(x - 34 * s, y), (x + 34 * s, y), (x + 22 * s, y - 300 * s), (x - 22 * s, y - 300 * s)], col); rect(x - 34 * s, y - 306 * s, 68 * s, 9 * s, col); rect(x - 30 * s, y - 318 * s, 60 * s, 3 * s, col)
    for i in range(-3, 4): line(x + i * 9.5 * s, y - 318 * s, x + i * 9.5 * s, y - 306 * s, 1.6 * s, col, cap=False)
    rect(x - 18 * s, y - 348 * s, 36 * s, 42 * s, col); c.move_to(x - 22 * s, y - 346 * s); c.curve_to(x - 20 * s, y - 380 * s, x + 20 * s, y - 380 * s, x + 22 * s, y - 346 * s); c.close_path(); c.set_source_rgb(*col); c.fill()
    line(x, y - 372 * s, x, y - 392 * s, 2.4 * s, col); rect(x - 13 * s, y - 342 * s, 26 * s, 30 * s, (0.10, 0.16, 0.24) if not lit else (1.0, 0.9, 0.6), 0.9)
    for wy in (90, 170, 250): rect(x - 5 * s, y - wy * s, 10 * s, 16 * s, (0.02, 0.03, 0.05))
    rect(x - 150 * s, y - 62 * s, 120 * s, 62 * s, col); poly([(x - 158 * s, y - 60 * s), (x - 90 * s, y - 98 * s), (x - 22 * s, y - 60 * s)], col); rect(x - 126 * s, y - 108 * s, 14 * s, 34 * s, col)
    if lit:
        K.glow(x, y - 328 * s, 150 * s, (1.0, 0.9, 0.6), 0.9 * lit)
        for d in (0, math.pi): K.beam(x, y - 328 * s, t * 0.8 + d, 1500 * s, 0.07, (1.0, 0.93, 0.7), 0.5 * lit)
def island(x, y, s, col):
    pts = [(-560, 60), (-520, -40), (-470, -70), (-430, -150), (-360, -175), (-310, -235), (-240, -250), (-170, -300), (-60, -318), (60, -322), (150, -310), (210, -262), (290, -240), (330, -170), (400, -150), (440, -80), (500, -50), (560, 60)]
    poly([(x + px * s, y + py * s) for px, py in pts], col); return x + 10 * s, y - 318 * s
def ship(x, y, s, col, t, sail=False):
    b = math.sin(t * 1.1) * 6 * s; c.save(); c.translate(x, y + b); c.rotate(math.sin(t * 0.9 + 1) * 0.02); c.scale(s, s)
    poly([(-330, -40), (300, -40), (350, -74), (372, -74), (330, 14), (-300, 14), (-340, -16)], col)
    if sail:
        for mx, mh in ((-190, 330), (-20, 390), (150, 310)):
            line(mx, -40, mx, -40 - mh, 7, col)
            for j in range(3): yy = -80 - j * mh * 0.29; w = (150 - j * 26); poly([(mx - w / 2, yy), (mx + w / 2, yy), (mx + w / 2 - 8, yy - mh * 0.24), (mx - w / 2 + 8, yy - mh * 0.24)], mix(col, (0.5, 0.56, 0.62), 0.35), 0.92)
        line(350, -74, 470, -110, 5, col); line(-190, -360, 470, -110, 1.6, col); line(-330, -40, -190, -300, 1.6, col)
    else:
        rect(-150, -86, 220, 46, col); rect(-120, -112, 130, 28, col); rect(-60, -180, 46, 70, col); rect(-66, -186, 58, 10, col)
        line(-250, -40, -250, -190, 6, col); line(210, -40, 210, -170, 6, col); line(-250, -180, -60, -150, 2, col); line(210, -160, -10, -150, 2, col)
        for i in range(7): circ(-130 + i * 30, -62, 5.5, WARM, 0.9)
    c.restore()
    if not sail:
        for i in range(7): K.glow(x + (-130 + i * 30) * s, y + b - 62 * s, 26 * s, (1.0, 0.7, 0.3), 0.5)
        for i in range(14):
            ph = (t * 0.22 + i / 14.0) % 1.0; circ(x + (-37 - ph * 330 - 30 * math.sin(i * 2.1)) * s, y + b + (-190 - ph * 150 - 22 * math.sin(i * 1.3 + t * 0.4)) * s, (16 + ph * 60) * s, (0.05, 0.08, 0.12), 0.5 * (1 - ph))
def boat(x, y, s, t, col, crew=3):
    b = math.sin(t * 1.6) * 5 * s; c.save(); c.translate(x, y + b); c.rotate(math.sin(t * 1.3) * 0.03); c.scale(s, s)
    c.move_to(-150, -20); c.curve_to(-120, 26, 120, 26, 160, -26); c.line_to(120, -14); c.line_to(-120, -14); c.close_path(); c.set_source_rgb(*col); c.fill(); st = math.sin(t * 2.2)
    for i, bx in enumerate((-70, -10, 50)[:crew]):
        lean = st * 9; circ(bx + lean, -62, 11, col); poly([(bx - 14 + lean * 0.6, -52), (bx + 14 + lean * 0.6, -52), (bx + 16, -12), (bx - 16, -12)], col); line(bx + 6 + lean, -40, bx + 70 + st * 34, 16 + abs(st) * 8, 5, col)
    c.restore()
def car(x, y, s, col, t, face=1, lights=1.0):
    c.save(); c.translate(x, y + math.sin(t * 9) * 1.2 * s); c.scale(s * face, s)
    c.move_to(-210, -40); c.line_to(-200, -92); c.line_to(-110, -100); c.line_to(-70, -160); c.line_to(70, -160); c.line_to(120, -100); c.line_to(200, -90); c.line_to(212, -40); c.close_path(); c.set_source_rgb(*col); c.fill()
    poly([(-58, -150), (-4, -150), (-4, -104), (-92, -104)], (0.08, 0.13, 0.2)); poly([(8, -150), (62, -150), (100, -104), (8, -104)], (0.08, 0.13, 0.2))
    for wx in (-125, 125): circ(wx, -34, 40, (0.01, 0.015, 0.02)); circ(wx, -34, 17, mix(col, WHITE, 0.25))
    if lights: circ(205, -70, 9, (1.0, 0.92, 0.7), lights)
    c.restore()
    if lights: hx, hy = x + 205 * s * face, y - 70 * s; K.glow(hx, hy, 70 * s, (1.0, 0.9, 0.6), 0.9 * lights); K.beam(hx, hy, 0.04 if face > 0 else math.pi - 0.04, 900 * s, 0.16, (1.0, 0.92, 0.7), 0.42 * lights)
def carriage(x, y, s, col, t):
    b = math.sin(t * 7) * 2 * s; c.save(); c.translate(x, y + b); c.scale(s, s)
    rect(-150, -190, 210, 130, col); poly([(-160, -186), (-140, -214), (50, -214), (70, -186)], col); rect(-110, -160, 60, 54, (0.08, 0.12, 0.18)); rect(60, -120, 70, 14, col)
    for wx, wr in ((-110, 56), (20, 44)):
        c.set_line_width(8); c.set_source_rgb(*col); c.arc(wx, -wr, wr, 0, 6.2832); c.stroke()
        for i in range(6): a = i * math.pi / 3 + t * 2.4; line(wx, -wr, wx + wr * math.cos(a), -wr + wr * math.sin(a), 4, col)
    hx = 250; ell(hx, -110, 92, 40, col); poly([(hx + 60, -130), (hx + 104, -196), (hx + 128, -186), (hx + 100, -110)], col); ell(hx + 122, -190, 34, 15, col, rot=0.5)   # horse
    for i, lx in enumerate((hx - 60, hx - 30, hx + 46, hx + 72)): sw = math.sin(t * 7 + i * 1.6) * 16; line(lx, -84, lx + sw, -6, 11, col)
    line(60, -112, hx - 70, -112, 4, col); c.move_to(hx - 88, -122); c.curve_to(hx - 130, -110, hx - 120, -60, hx - 136, -40); c.set_line_width(8); c.stroke(); c.restore()
    K.glow(x + 64 * s, y - 150 * s, 110 * s, (1.0, 0.7, 0.3), 0.6); circ(x + 64 * s, y - 150 * s, 7 * s, (1.0, 0.85, 0.5))
def tent(x, y, s, col):
    poly([(x - 170 * s, y), (x, y - 150 * s), (x + 170 * s, y)], col); poly([(x - 26 * s, y), (x, y - 100 * s), (x + 26 * s, y)], (0.01, 0.015, 0.025)); line(x - 170 * s, y, x - 215 * s, y - 14 * s, 3 * s, col); line(x + 170 * s, y, x + 215 * s, y - 14 * s, 3 * s, col)
def well(x, y, s, col):
    rect(x - 62 * s, y - 70 * s, 124 * s, 70 * s, col); ell(x, y - 70 * s, 62 * s, 14 * s, (0.01, 0.015, 0.025)); line(x - 56 * s, y - 70 * s, x - 56 * s, y - 190 * s, 9 * s, col); line(x + 56 * s, y - 70 * s, x + 56 * s, y - 190 * s, 9 * s, col)
    poly([(x - 84 * s, y - 186 * s), (x, y - 236 * s), (x + 84 * s, y - 186 * s)], col); line(x, y - 190 * s, x, y - 120 * s, 2 * s, col); rect(x - 12 * s, y - 124 * s, 24 * s, 24 * s, col)
def tomb(x, y, s, col, kind=0):
    if kind == 0: c.move_to(x - 30 * s, y); c.line_to(x - 30 * s, y - 70 * s); c.arc(x, y - 70 * s, 30 * s, math.pi, 0); c.line_to(x + 30 * s, y); c.close_path(); c.set_source_rgb(*col); c.fill()
    elif kind == 1: rect(x - 9 * s, y - 120 * s, 18 * s, 120 * s, col); rect(x - 38 * s, y - 92 * s, 76 * s, 16 * s, col)
    else: poly([(x - 26 * s, y), (x - 20 * s, y - 96 * s), (x, y - 122 * s), (x + 20 * s, y - 96 * s), (x + 26 * s, y)], col)

# ------------------------------------------------------------------ people
def person(x, y, s, kind='man', walk=0.0, face=1, lantern=False, arm=0.25, col=(0.016, 0.027, 0.047), a=1.0, eyes=0.0, sit=False):
    """a silhouette; y = feet. Returns the lantern position (or None)."""
    if kind == 'child': s *= 0.62
    if kind == 'figure': s *= 1.18
    sw = math.sin(walk) * 20 * s; y0 = y - (abs(math.cos(walk)) * 3 * s if walk else 0); hip = y0 - 92 * s; lean = (10 * s * face) if kind == 'old' else 0
    if sit: y0 += 34 * s; hip = y0 - 60 * s
    long_ = kind in ('woman', 'figure')
    if not long_ and not sit:
        line(x - 5 * s, hip, x - sw, y, 17 * s, col, a); line(x + 5 * s, hip, x + sw, y, 17 * s, col, a)
        for fx in (x - sw, x + sw): ell(fx + face * 7 * s, y - 3 * s, 13 * s, 6 * s, col, a)
    if sit: line(x, hip, x + face * 44 * s, hip + 4 * s, 18 * s, col, a); line(x + face * 44 * s, hip + 4 * s, x + face * 46 * s, y, 16 * s, col, a)
    top = y0 - 158 * s; hem = (y + (2 * s if kind == 'figure' else -4 * s)) if long_ else y0 - (62 * s if kind != 'child' else 80 * s); hw = (46 if kind == 'figure' else 40) * s if long_ else 34 * s
    wob = math.sin(walk * 2) * 5 * s if long_ else 0
    c.move_to(x - 25 * s + lean, top); c.line_to(x + 25 * s + lean, top); c.line_to(x + hw + wob, hem); c.line_to(x - hw + wob, hem); c.close_path(); c.set_source_rgba(col[0], col[1], col[2], a); c.fill()
    hx, hy = x + face * 2 * s + lean * 1.5, y0 - 178 * s; circ(hx, hy, 17 * s, col, a); rect(hx - 9 * s, hy + 12 * s, 18 * s, 12 * s, col, a)
    if kind == 'figure':
        poly([(hx - 30 * s, hy + 40 * s), (hx - 24 * s, hy - 8 * s), (hx, hy - 34 * s), (hx + 24 * s, hy - 8 * s), (hx + 30 * s, hy + 40 * s)], col, a)
        if eyes > 0.02:
            for ex in (-7, 7): circ(hx + ex * s, hy - 1 * s, 2.6 * s, (0.95, 0.97, 1.0), eyes * a); K.glow(hx + ex * s, hy - 1 * s, 16 * s, (0.8, 0.9, 1.0), 0.8 * eyes * a)
    elif kind == 'woman': poly([(hx - 20 * s, hy - 8 * s), (hx - 4 * s, hy - 20 * s), (hx + 14 * s, hy - 14 * s), (hx + 18 * s, hy + 6 * s), (hx - face * 26 * s, hy + 70 * s), (hx - face * 8 * s, hy + 30 * s)], col, a)
    elif kind == 'officer': rect(hx - 20 * s, hy - 22 * s, 40 * s, 12 * s, col, a); rect(hx - 14 * s, hy - 40 * s, 28 * s, 20 * s, col, a); rect(hx - 20 * s + (face > 0) * 16 * s, hy - 13 * s, 24 * s, 5 * s, col, a)
    elif kind == 'old': rect(hx - 20 * s, hy - 19 * s, 40 * s, 8 * s, col, a); rect(hx - 13 * s, hy - 28 * s, 26 * s, 11 * s, col, a)
    elif kind == 'man': rect(hx - 18 * s, hy - 19 * s, 36 * s, 11 * s, col, a); rect(hx - 18 * s + (face > 0) * 14 * s, hy - 11 * s, 22 * s, 5 * s, col, a)
    sh = (x - face * 4 * s + lean, y0 - 150 * s)
    if kind != 'figure': line(sh[0] - face * 16 * s, sh[1], sh[0] - face * 22 * s - sw * 0.5, y0 - 88 * s, 13 * s, col, a)
    if kind == 'old' and not lantern: line(sh[0] + face * 18 * s, sh[1], x + face * 40 * s, y0 - 96 * s, 13 * s, col, a); line(x + face * 40 * s, y0 - 100 * s, x + face * 46 * s, y, 5 * s, col, a); return None
    if lantern:
        ax, ay = x + face * (40 + 10 * arm) * s, y0 - (112 + 46 * arm) * s; line(sh[0] + face * 18 * s, sh[1], ax, ay, 13 * s, col, a); lx, ly = ax, ay + 30 * s + math.sin(walk * 2) * 2 * s
        line(ax, ay, lx, ly - 14 * s, 2 * s, col, a); rect(lx - 9 * s, ly - 14 * s, 18 * s, 24 * s, (1.0, 0.82, 0.45), a); rect(lx - 11 * s, ly - 17 * s, 22 * s, 5 * s, col, a); rect(lx - 11 * s, ly + 9 * s, 22 * s, 5 * s, col, a)
        K.glow(lx, ly, 150 * s, (1.0, 0.72, 0.32), 0.55 * a); K.glow(lx, ly, 34 * s, (1.0, 0.9, 0.6), 0.9 * a); return lx, ly
    if kind != 'figure': line(sh[0] + face * 16 * s, sh[1], sh[0] + face * 22 * s + sw * 0.5, y0 - 88 * s, 13 * s, col, a)
    return None

# ------------------------------------------------------------------ things on the stage (x = centre, y = floor)
def prop(name, x, y, s, t, P, wood=None, lit=1.0):
    wood = wood or P['near']; ink = P['ink']
    if name == 'chair': rect(x - 34 * s, y - 190 * s, 12 * s, 190 * s, wood); rect(x - 34 * s, y - 96 * s, 80 * s, 12 * s, wood); line(x + 40 * s, y - 90 * s, x + 44 * s, y, 11 * s, wood); rect(x - 30 * s, y - 180 * s, 6 * s, 70 * s, wood); rect(x - 34 * s, y - 196 * s, 16 * s, 10 * s, wood)
    elif name == 'table': rect(x - 170 * s, y - 130 * s, 340 * s, 16 * s, wood); line(x - 146 * s, y - 114 * s, x - 154 * s, y, 13 * s, wood); line(x + 146 * s, y - 114 * s, x + 154 * s, y, 13 * s, wood)
    elif name == 'bed':
        rect(x - 260 * s, y - 100 * s, 520 * s, 26 * s, wood); rect(x - 260 * s, y - 200 * s, 22 * s, 200 * s, wood); rect(x + 240 * s, y - 150 * s, 22 * s, 150 * s, wood)
        c.move_to(x - 238 * s, y - 100 * s); c.curve_to(x - 190 * s, y - 160 * s, x - 120 * s, y - 95 * s, x - 50 * s, y - 140 * s); c.curve_to(x + 10 * s, y - 180 * s, x + 60 * s, y - 100 * s, x + 130 * s, y - 132 * s); c.curve_to(x + 180 * s, y - 150 * s, x + 220 * s, y - 110 * s, x + 240 * s, y - 100 * s); c.close_path(); c.set_source_rgb(0.56, 0.58, 0.62); c.fill()
        ell(x - 180 * s, y - 132 * s, 52 * s, 22 * s, (0.72, 0.74, 0.78), rot=-0.25)
    elif name == 'clock':
        y2 = y - 420 * s; circ(x, y2, 74 * s, wood); circ(x, y2, 62 * s, (0.79, 0.76, 0.66))
        for i in range(12): a = i * math.pi / 6; line(x + 50 * s * math.sin(a), y2 - 50 * s * math.cos(a), x + 57 * s * math.sin(a), y2 - 57 * s * math.cos(a), 3 * s, wood)
        line(x, y2, x + 30 * s * math.sin(4.36), y2 - 30 * s * math.cos(4.36), 6 * s, ink); line(x, y2, x + 46 * s * math.sin(1.31), y2 - 46 * s * math.cos(1.31), 4 * s, ink)
        rect(x - 26 * s, y2 + 68 * s, 52 * s, 150 * s, wood); line(x, y2 + 74 * s, x, y2 + 176 * s, 3 * s, (0.55, 0.52, 0.41)); circ(x, y2 + 182 * s, 15 * s, (0.55, 0.52, 0.41))
    elif name == 'cupboard':
        rect(x - 110 * s, y - 380 * s, 220 * s, 380 * s, wood); rect(x - 122 * s, y - 392 * s, 244 * s, 16 * s, wood); line(x, y - 370 * s, x, y - 10 * s, 3 * s, ink)
        for dx in (-14, 14): circ(x + dx * s, y - 190 * s, 6 * s, (0.55, 0.48, 0.3))
    elif name == 'mirror':
        ell(x, y - 300 * s, 92 * s, 130 * s, wood); ell(x, y - 300 * s, 78 * s, 116 * s, (0.2, 0.28, 0.36)); c.save(); ell(x - 20 * s, y - 330 * s, 16 * s, 70 * s, (0.6, 0.7, 0.8), 0.25, rot=0.3); c.restore(); rect(x - 70 * s, y - 170 * s, 140 * s, 170 * s, wood)
    elif name == 'cradle':
        k = math.sin(t * 1.8) * 0.12; c.save(); c.translate(x, y - 30 * s); c.rotate(k); c.scale(s, s)
        poly([(-110, -90), (110, -90), (90, -20), (-90, -20)], wood); rect(-116, -150, 14, 70, wood); c.move_to(-110, -150); c.curve_to(-110, -230, 0, -230, 0, -150); c.set_line_width(10); c.set_source_rgb(*wood); c.stroke()
        c.move_to(-120, 10); c.curve_to(-60, 44, 60, 44, 120, 10); c.set_line_width(12); c.stroke(); line(-80, -20, -86, 22, 8, wood); line(80, -20, 86, 22, 8, wood); c.restore()
    elif name == 'doll':
        circ(x, y - 150 * s, 30 * s, wood); poly([(x - 20 * s, y - 124 * s), (x + 20 * s, y - 124 * s), (x + 50 * s, y - 20 * s), (x - 50 * s, y - 20 * s)], wood); line(x - 22 * s, y - 110 * s, x - 62 * s, y - 60 * s, 12 * s, wood); line(x + 22 * s, y - 110 * s, x + 62 * s, y - 60 * s, 12 * s, wood)
        line(x - 20 * s, y - 20 * s, x - 26 * s, y, 13 * s, wood); line(x + 20 * s, y - 20 * s, x + 26 * s, y, 13 * s, wood)
        for ex in (-10, 10): circ(x + ex * s, y - 152 * s, 5 * s, (0.9, 0.92, 0.95), 0.9)
    elif name == 'radio':
        rect(x - 110 * s, y - 130 * s, 220 * s, 130 * s, wood); rect(x - 92 * s, y - 112 * s, 110 * s, 80 * s, ink); rect(x + 30 * s, y - 108 * s, 66 * s, 30 * s, (1.0, 0.72, 0.3), 0.5 + 0.5 * lit * (0.8 + 0.2 * flick(t)))
        for i in range(6): line(x - 84 * s, y - 104 * s + i * 13 * s, x + 10 * s, y - 104 * s + i * 13 * s, 3 * s, wood, cap=False)
        circ(x + 46 * s, y - 46 * s, 13 * s, ink); circ(x + 82 * s, y - 46 * s, 13 * s, ink); line(x + 96 * s, y - 130 * s, x + 150 * s, y - 250 * s, 3 * s, wood); K.glow(x + 62 * s, y - 92 * s, 120 * s, (1.0, 0.7, 0.3), 0.5 * lit)
    elif name == 'phone':
        poly([(x - 80 * s, y), (x - 60 * s, y - 70 * s), (x + 60 * s, y - 70 * s), (x + 80 * s, y)], wood); circ(x, y - 34 * s, 26 * s, ink); circ(x, y - 34 * s, 9 * s, wood)
        c.move_to(x - 96 * s, y - 86 * s); c.curve_to(x - 96 * s, y - 120 * s, x + 96 * s, y - 120 * s, x + 96 * s, y - 86 * s); c.set_line_width(20 * s); c.set_line_cap(cairo.LINE_CAP_ROUND); c.set_source_rgb(*wood); c.stroke()
    elif name == 'candle':
        rect(x - 13 * s, y - 110 * s, 26 * s, 110 * s, (0.78, 0.74, 0.62)); ell(x, y, 40 * s, 9 * s, wood); fl = 0.85 + 0.15 * flick(t * 0.8); fy = y - 118 * s
        c.move_to(x, fy - 44 * s * fl); c.curve_to(x + 16 * s, fy - 12 * s, x + 9 * s, fy + 4 * s, x, fy + 4 * s); c.curve_to(x - 9 * s, fy + 4 * s, x - 16 * s, fy - 12 * s, x, fy - 44 * s * fl); c.set_source_rgb(1.0, 0.82, 0.4); c.fill()
        K.glow(x, fy - 14 * s, 260 * s, (1.0, 0.68, 0.28), 0.6 * fl * lit); K.glow(x, fy - 14 * s, 44 * s, (1.0, 0.92, 0.65), 1.0)
    elif name == 'book': poly([(x - 150 * s, y - 20 * s), (x - 6 * s, y - 44 * s), (x - 6 * s, y - 8 * s), (x - 150 * s, y + 6 * s)], (0.72, 0.68, 0.56)); poly([(x + 150 * s, y - 20 * s), (x + 6 * s, y - 44 * s), (x + 6 * s, y - 8 * s), (x + 150 * s, y + 6 * s)], (0.64, 0.6, 0.5)); [line(x - 130 * s, y - 18 * s + i * 7 * s - 0, x - 22 * s, y - 34 * s + i * 7 * s, 2 * s, wood, 0.6) for i in range(4)]
    elif name == 'letter':
        c.save(); c.translate(x, y - 14 * s); c.rotate(-0.08); rect(-130 * s, -84 * s, 260 * s, 168 * s, (0.78, 0.74, 0.62))
        for i in range(7): line(-104 * s, -58 * s + i * 20 * s, (104 - (i * 37) % 60) * s, -58 * s + i * 20 * s, 3 * s, (0.3, 0.28, 0.24), 0.8, cap=False)
        c.restore()
    elif name == 'newspaper':
        c.save(); c.translate(x, y - 16 * s); c.rotate(-0.06); rect(-150 * s, -100 * s, 300 * s, 200 * s, (0.74, 0.71, 0.6)); rect(-132 * s, -84 * s, 264 * s, 20 * s, (0.2, 0.19, 0.17)); rect(-132 * s, -54 * s, 170 * s, 9 * s, (0.3, 0.28, 0.24))
        rect(-132 * s, -34 * s, 104 * s, 86 * s, (0.42, 0.41, 0.38)); circ(-80 * s, 0, 17 * s, (0.2, 0.2, 0.2)); poly([(-112 * s, 52 * s), (-102 * s, 22 * s), (-58 * s, 22 * s), (-48 * s, 52 * s)], (0.2, 0.2, 0.2))
        for i in range(8): line(-14 * s, -30 * s + i * 12 * s, (128 - (i * 29) % 40) * s, -30 * s + i * 12 * s, 2.4 * s, (0.3, 0.28, 0.24), 0.8, cap=False)
        for i in range(3): line(-132 * s, 64 * s + i * 11 * s, (120 - i * 30) * s, 64 * s + i * 11 * s, 2.4 * s, (0.3, 0.28, 0.24), 0.8, cap=False)
        c.restore()
    elif name == 'camera':                                 # an old box camera on its tripod
        for dx in (-70, 8, 76): line(x, y - 210 * s, x + dx * s, y, 8 * s, ink)
        rect(x - 62 * s, y - 290 * s, 124 * s, 84 * s, ink); rect(x + 62 * s, y - 268 * s, 44 * s, 40 * s, ink); circ(x + 112 * s, y - 248 * s, 24 * s, ink); circ(x + 116 * s, y - 248 * s, 12 * s, (0.3, 0.38, 0.48), 0.9)
        rect(x - 40 * s, y - 304 * s, 30 * s, 16 * s, ink); poly([(x - 62 * s, y - 286 * s), (x - 120 * s, y - 300 * s), (x - 120 * s, y - 196 * s), (x - 62 * s, y - 210 * s)], ink, 0.9)
    elif name == 'photo':
        c.save(); c.translate(x, y - 130 * s); c.rotate(0.05); rect(-100 * s, -124 * s, 200 * s, 248 * s, wood); rect(-82 * s, -106 * s, 164 * s, 212 * s, (0.62, 0.6, 0.52))
        circ(0, -20 * s, 34 * s, (0.2, 0.2, 0.2)); poly([(-56 * s, 100 * s), (-40 * s, 28 * s), (40 * s, 28 * s), (56 * s, 100 * s)], (0.2, 0.2, 0.2)); c.restore()
    elif name == 'recorder':
        rect(x - 210 * s, y - 150 * s, 420 * s, 150 * s, wood); rect(x - 190 * s, y - 40 * s, 380 * s, 26 * s, ink)
        for rx in (-95, 95):
            circ(x + rx * s, y - 96 * s, 68 * s, (0.5, 0.52, 0.55)); circ(x + rx * s, y - 96 * s, 22 * s, ink)
            for i in range(3): a = t * 2.2 + i * 2.094; ell(x + rx * s + 40 * s * math.cos(a), y - 96 * s + 40 * s * math.sin(a), 15 * s, 15 * s, wood)
        for i in range(2): rect(x - 40 * s + i * 46 * s, y - 36 * s, 34 * s, 18 * s, (1.0, 0.72, 0.3), 0.6 + 0.4 * flick(t * (1 + i)))
    elif name == 'coat':                                   # a coat left hanging on its hook, swaying a little
        hy = y - 500 * s; rect(x - 150 * s, hy - 10 * s, 300 * s, 12 * s, wood)
        for k2 in (-1, 0, 1): circ(x + k2 * 100 * s, hy, 7 * s, ink)
        c.save(); c.translate(x, hy); c.rotate(0.05 * math.sin(t * 1.5) + 0.02 * math.sin(t * 3.7)); c.scale(s, s); c.set_source_rgb(0.69, 0.56, 0.16)
        c.move_to(-34, 6); c.line_to(34, 6); c.line_to(62, 250); c.line_to(-62, 250); c.close_path(); c.fill(); c.move_to(-34, 6); c.line_to(-88, 190); c.line_to(-58, 196); c.line_to(-22, 50); c.close_path(); c.fill()
        c.move_to(34, 6); c.line_to(88, 190); c.line_to(58, 196); c.line_to(22, 50); c.close_path(); c.fill(); c.move_to(-20, 6); c.curve_to(-22, -30, 22, -30, 20, 6); c.close_path(); c.fill(); c.restore()
    elif name == 'well': well(x, y, s * 1.3, wood)
    elif name == 'tent': tent(x, y, s * 1.4, wood)
    elif name == 'car': car(x, y, s * 0.95, ink, t)
    elif name == 'carriage': carriage(x, y, s * 0.9, ink, t)
    elif name == 'tree': tree(x, y, s * 1.6, 'bare', ink, t, seed=3)
    elif name == 'lighthouse': lighthouse(x, y, s * 1.2, wood)

def lightmask(fr, amb, lights):
    q = 8; h, w = H // q, W // q; yy, xx = np.mgrid[0:h, 0:w].astype(np.float32); m = np.full((h, w), amb, np.float32)
    for (x, y, r, k) in lights: m += k * np.exp(-(((xx - x / q) ** 2 + (yy - y / q) ** 2) / ((r / q) ** 2)) * 2.2)
    m = cv2.resize(np.clip(m, 0, 1.25), (W, H), interpolation=cv2.INTER_LINEAR); return np.clip(fr.astype(np.float32) * m[..., None], 0, 255).astype(np.uint8)
def snow(fr, t, k=0.8, seed=9):
    r = random.Random(seed); ov = np.zeros_like(fr)
    for i in range(170):
        bx, by, v, rad = r.uniform(0, W), r.uniform(0, H), r.uniform(40, 130), r.uniform(1.2, 3.4)
        cv2.circle(ov, (int((bx + 40 * math.sin(t * 0.7 + i) + t * 30) % W), int((by + t * v) % H)), int(rad), (int(230 * k), int(235 * k), int(240 * k)), -1, cv2.LINE_AA)
    return cv2.add(fr, cv2.GaussianBlur(ov, (0, 0), 1.2))

# ------------------------------------------------------------------ sets: each draws the backdrop and returns where the stage is
def _trunks(n, y, s, col, kind, seed, t, x0=-200, x1=W + 200):
    r = random.Random(seed)
    for i in range(n): tree(r.uniform(x0, x1), y + r.uniform(-10, 14), s * r.uniform(0.75, 1.25), kind, col, t, seed=seed + i)

def set_sea(sc, t, u, P, R, ev):
    sky(t, P, moon=(1300, 300), clouds=0.45, flash=ev['flash'])
    K.layer(0.25); waves(t, 690, 2, 8, (P['haze'], P['far']), shine=0.25, seed=1)
    K.layer(0.4); bx, by = island(1260, 742, 0.8, P['mid'])
    lighthouse(bx, by, 0.6, P['mid'], lit=ev['lit'] if sc.get('light') == 'on' else 0.0, t=t)
    K.layer(0.7); waves(t, 745, 3, 15, (P['far'], P['mid']), seed=2)
    K.layer(1.0)
    if sc.get('prop') == 'boat': boat(lerp(520, 820, u), 846, 1.2, t, P['ink'])
    elif sc.get('prop') == 'ship': ship(lerp(420, 760, u), 852, 1.15, P['ink'], t, sail=(sc.get('variant') == 'old'))
    def front(): K.layer(1.25); waves(t, 850, 4, 28, (P['mid'], P['ink']), speed=1.5, seed=4)
    return {'ground': None, 'front': front}

def set_coast(sc, t, u, P, R, ev):
    sky(t, P, moon=(480, 230), clouds=0.5, flash=ev['flash'])
    K.layer(0.3); waves(t, 700, 3, 10, (P['haze'], P['far']), seed=3)
    K.layer(0.55); poly([(1180, 1300), (1210, 780), (1300, 740), (1360, 600), (1450, 560), (1470, 430), (1520, 330), (1560, 300), (2400, 290), (2400, 1300)], P['mid']); lighthouse(1730, 292, 0.62, P['mid'], lit=ev['lit'] if sc.get('light') == 'on' else 0.0, t=t)
    K.layer(0.8); waves(t, 800, 2, 16, (P['far'], P['mid']), seed=6)
    if sc.get('prop') == 'boat': boat(lerp(360, 560, eout(u)), 812, 1.0, t, P['ink'])
    K.layer(1.0); ridge(880, 26, 11, P['near']); rect(250, 842, 300, 14, P['ink']); line(290, 856, 290, 930, 10, P['ink']); line(500, 856, 500, 930, 10, P['ink'])
    def front(): K.layer(1.3); ridge(1010, 40, 5, P['ink'], rough=2.0)
    return {'ground': 872, 'slots': [860, 1010, 1160], 'prop': (700, 874, 1.0), 'shadow': (1420, 872, 1.0), 'front': front}

def set_house(sc, t, u, P, R, ev):
    sky(t, P, moon=(420, 220), clouds=0.4, flash=ev['flash'])
    K.layer(0.2); ridge(700, 70, 3, P['haze']); K.layer(0.4); ridge(760, 40, 8, P['far']); _trunks(9, 770, 0.8, P['far'], R.choice(['pine', 'bare', 'round']), 21, t)
    K.layer(0.75); kind = sc.get('variant') if sc.get('variant') in ('cottage', 'mansion', 'hut', 'town') else R.choice(['cottage', 'mansion', 'town'])
    ridge(852, 12, 2, P['mid']); s = {'mansion': 0.95, 'town': 1.05, 'hut': 1.25}.get(kind, 1.2)
    d = house(1220, 850, s, P['near'], kind, lit=ev['lit'], door=ev['door'], seed=R.randint(0, 99)); tree(1700, 852, 1.5, 'bare', P['near'], t, seed=4)
    K.layer(1.0); rect(-400, 850, W + 800, 500, P['ink']); fence(-300, 760, 856, P['ink']); poly([(d[0] - 10, 850), (d[0] + d[2] + 10, 850), (d[0] + d[2] + 110, 1300), (d[0] - 190, 1300)], mix(P['ink'], P['mid'], 0.5))
    def front(): K.layer(1.3); grass(1010, P['ink'], 3, 120, 70, t); tree(-60, 1100, 2.6, 'bare', P['ink'], t, seed=9)
    return {'ground': 862, 'slots': [640, 800, 480], 'prop': (930, 862, 1.0), 'shadow': (d[0] + d[2] / 2, 850, 0.6 * s), 'front': front}

def set_street(sc, t, u, P, R, ev):
    sky(t, P, moon=(1560, 200), clouds=0.5, flash=ev['flash'])
    K.layer(0.3)
    for i in range(9): x = -200 + i * 270; h = R.randint(230, 360); rect(x, 800 - h, 250, h, P['far']); poly([(x - 10, 800 - h), (x + 125, 800 - h - R.randint(50, 100)), (x + 260, 800 - h)], P['far']); rect(x + R.randint(30, 180), 800 - h - 70, 26, 70, P['far'])
    K.layer(0.7)
    for i in range(4): house(-80 + i * 560, 850, 1.05, P['mid'], 'town', lit=ev['lit'] if i == 2 else 0.0, door=ev['door'] if i == 2 else 0.0, seed=i)
    K.layer(1.0); rect(-400, 850, W + 800, 500, P['ink'])
    for i in range(28): line(-300 + i * 90, 880 + (i % 3) * 30, -260 + i * 90, 880 + (i % 3) * 30, 3, P['mid'], 0.5)
    lamp_post(420, 852, 1.0, P['ink'], on=ev['lit']); lamp_post(1560, 852, 1.0, P['ink'], on=ev['lit'] * (0.6 + 0.4 * flick(t * 0.4, 3)))
    return {'ground': 866, 'slots': [720, 880, 1040], 'prop': (1230, 868, 1.0), 'shadow': (1640, 866, 1.0), 'front': None}

def set_village(sc, t, u, P, R, ev):
    sky(t, P, moon=(1500, 230), clouds=0.35, flash=ev['flash'])
    K.layer(0.25); ridge(720, 46, 5, P['haze']); _trunks(7, 740, 0.7, P['haze'], 'palm', 31, t)
    K.layer(0.5); ridge(790, 26, 6, P['far'])
    for i, x in enumerate((240, 620, 1560)): house(x, 800, 0.8, P['far'], 'hut', lit=ev['lit'] * (i == 1), seed=i)
    _trunks(4, 800, 0.9, P['far'], 'palm', 33, t)
    K.layer(0.8); ridge(858, 10, 7, P['mid']); d = house(1280, 858, 1.35, P['near'], 'hut', lit=ev['lit'], door=ev['door'], seed=5); tree(1640, 860, 1.25, 'palm', P['near'], t, seed=2); tree(1010, 860, 1.5, 'round', P['near'], t, seed=5)
    K.layer(1.0); rect(-400, 858, W + 800, 500, P['ink'])
    def front(): K.layer(1.3); grass(1015, P['ink'], 4, 130, 80, t); tree(-90, 1090, 1.7, 'palm', P['ink'], t, seed=7)
    return {'ground': 868, 'slots': [620, 770, 470], 'prop': (880, 868, 1.0), 'shadow': (d[0] + d[2] / 2, 858, 0.74), 'front': front}

def set_forest(sc, t, u, P, R, ev):
    sky(t, P, moon=(960, 240), clouds=0.3, flash=ev['flash'])
    kind = sc.get('variant') if sc.get('variant') in ('pine', 'bare') else R.choice(['pine', 'bare'])
    K.layer(0.2); ridge(760, 30, 4, P['haze']); _trunks(22, 770, 1.0, P['haze'], kind, 41, t)
    K.layer(0.45); ridge(810, 24, 6, P['far']); _trunks(13, 820, 1.5, P['far'], kind, 42, t)
    p = cairo.LinearGradient(0, 640, 0, 900); p.add_color_stop_rgba(0, *P['haze'], 0.0); p.add_color_stop_rgba(0.6, *P['haze'], 0.38); p.add_color_stop_rgba(1, *P['haze'], 0.0); c.set_source(p); c.rectangle(-400, 640, W + 800, 260); c.fill()
    K.layer(0.75); ridge(862, 18, 8, P['mid']); _trunks(6, 866, 2.2, P['mid'], kind, 43, t)
    K.layer(1.0); ridge(884, 14, 9, P['ink'])
    def front(): K.layer(1.3); tree(30, 1120, 3.6, kind, P['ink'], t, seed=1); tree(1900, 1130, 3.8, kind, P['ink'], t, seed=2); grass(1020, P['ink'], 6, 110, 70, t)
    return {'ground': 880, 'slots': [800, 950, 1100], 'prop': (1240, 882, 1.0), 'shadow': (1500, 876, 1.1), 'front': front}

def set_room(sc, t, u, P, R, ev):
    K.layer(0.9); wall, floor, wood = rgb('#39424f'), rgb('#232a33'), rgb('#141920'); fl = ev['flash']
    vgrad(-300, 800, rgb('#2b333f'), wall); rect(-400, 800, W + 800, 600, floor)
    for i in range(16): line(-300 + i * 190, 800, -400 + i * 220, 1300, 2, wood, 0.6)
    rect(-400, 786, W + 800, 16, wood)
    rect(1050, 250, 250, 300, mix(rgb('#0b1420'), WHITE, fl))                                                 # window, storm outside
    for i in (1, 2): line(1050 + i * 83, 250, 1050 + i * 83, 550, 7, wood, cap=False)
    line(1050, 400, 1300, 400, 7, wood, cap=False); c.set_line_width(12); c.set_source_rgb(*wood); c.rectangle(1050, 250, 250, 300); c.stroke()
    if sc.get('weather') == 'rain':
        r = random.Random(2)
        for i in range(26): x = 1056 + r.uniform(0, 238); ph = (t * r.uniform(0.5, 1.1) + r.random()) % 1.0; line(x, 256 + ph * 280, x - 3, 272 + ph * 280, 1.6, (0.6, 0.7, 0.8), 0.45)
    if fl > 0.02: K.glow(1175, 400, 420, (0.75, 0.85, 1.0), 0.8 * fl)
    rect(150, 380, 190, 420, wood); rect(166, 396, 158, 404, (0.0, 0.004, 0.008))                             # door on the left
    if ev['door'] < 0.98: w2 = 158 * (1 - 0.8 * ev['door']); poly([(166, 396), (166 + w2, 396 + 14 * ev['door']), (166 + w2, 800 - 8 * ev['door']), (166, 800)], rgb('#33261c')); circ(166 + w2 * 0.85, 610, 7, rgb('#8d7a4a'))
    pr = sc.get('prop') or 'none'
    if pr != 'bed': prop('bed', 1620, 800, 0.9, t, P, wood)
    if pr != 'clock': prop('clock', 640, 800, 0.8, t, P, wood)
    lamp = ev['lit']; line(880, -200, 880, 170, 3, wood); poly([(840, 210), (860, 170), (900, 170), (920, 210)], wood)
    if lamp > 0.02: circ(880, 216, 13, (1.0, 0.86, 0.5), lamp); K.glow(880, 220, 330, (1.0, 0.72, 0.32), 0.5 * lamp); K.glow(880, 220, 60, (1.0, 0.9, 0.6), 0.9 * lamp)
    K.layer(1.0)
    return {'ground': 812, 'slots': [470, 1330, 610], 'prop': (880, 808, 1.0), 'shadow': (245, 800, 0.95), 'front': None, 'amb': 0.34 + 0.5 * fl,
            'lights': [(880, 520, 620, 0.95 * lamp), (1175, 560, 520, 0.30 + 0.28 * (1 - lamp))], 'table': pr in SMALL}

def set_corridor(sc, t, u, P, R, ev):
    K.layer(0.9); wood = rgb('#141920'); back = (760, 330, 1160, 750)
    poly([(-400, -300), (W + 400, -300), (back[2], back[1]), (back[0], back[1])], rgb('#2c3440')); poly([(-400, 1400), (W + 400, 1400), (back[2], back[3]), (back[0], back[3])], rgb('#252c36'))
    poly([(-400, -300), (back[0], back[1]), (back[0], back[3]), (-400, 1400)], rgb('#46505e')); poly([(W + 400, -300), (back[2], back[1]), (back[2], back[3]), (W + 400, 1400)], rgb('#3e4856'))
    rect(back[0], back[1], back[2] - back[0], back[3] - back[1], rgb('#39424f'))
    for k in (0.25, 0.55, 0.8):                                                                               # doors along both walls
        for side in (-1, 1):
            xa = lerp(back[0] if side < 0 else back[2], -400 if side < 0 else W + 400, k); xb = lerp(back[0] if side < 0 else back[2], -400 if side < 0 else W + 400, k + 0.1)
            ya = lerp(back[3], 1400, k); yb = lerp(back[3], 1400, k + 0.1); ta = lerp(back[1] + 90, -160, k); tb = lerp(back[1] + 90, -160, k + 0.1); poly([(xa, ta), (xb, tb), (xb, yb), (xa, ya)], wood)
    rect(900, 450, 120, 300, wood); rect(910, 460, 100, 290, (0.0, 0.004, 0.008))
    if ev['door'] < 0.98: w2 = 100 * (1 - 0.8 * ev['door']); poly([(910, 460), (910 + w2, 460 + 8 * ev['door']), (910 + w2, 750 - 5 * ev['door']), (910, 750)], rgb('#33261c'))
    lights = []
    for i, (lx, ly, s) in enumerate(((960, 380, 0.5), (960, 250, 0.9), (960, 30, 1.6))):
        on = ev['lit'] * (0.55 + 0.45 * flick(t * 0.5, i * 3)); line(lx, ly - 120 * s, lx, ly, 3 * s, wood); poly([(lx - 30 * s, ly + 26 * s), (lx - 14 * s, ly), (lx + 14 * s, ly), (lx + 30 * s, ly + 26 * s)], wood)
        if on > 0.02: circ(lx, ly + 30 * s, 9 * s, (1.0, 0.86, 0.5), on); K.glow(lx, ly + 34 * s, 300 * s, (1.0, 0.72, 0.32), 0.45 * on); lights.append((lx, ly + 240 * s, 420 * s, 0.6 * on))
    K.layer(1.0)
    return {'ground': 1010, 'slots': [520, 700], 'scale': 1.35, 'prop': (1330, 1000, 1.15), 'shadow': (960, 750, 0.56), 'front': None, 'amb': 0.44, 'lights': lights}

def set_graveyard(sc, t, u, P, R, ev):
    sky(t, P, moon=(1380, 250), clouds=0.45, flash=ev['flash'])
    K.layer(0.25); ridge(740, 60, 12, P['haze']); church(520, 742, 0.9, P['haze'])
    K.layer(0.5); ridge(800, 24, 13, P['far']); r = random.Random(7)
    for i in range(16): tomb(r.uniform(-150, W + 150), 806 + r.uniform(-6, 8), r.uniform(0.6, 0.85), P['far'], r.randint(0, 2))
    tree(1640, 806, 1.7, 'bare', P['far'], t, seed=6)
    K.layer(0.8); ridge(858, 16, 14, P['mid'])
    for i in range(7): x = r.choice((r.uniform(-100, 600), r.uniform(1250, W + 100))); tomb(x, 862, r.uniform(1.0, 1.3), P['mid'], r.randint(0, 2))
    K.layer(1.0); ridge(884, 12, 15, P['ink']); fence(-300, 520, 890, P['ink'], h=90)
    def front(): K.layer(1.3); tomb(250, 1090, 2.6, P['ink'], 1); tomb(1700, 1100, 2.4, P['ink'], 0); grass(1030, P['ink'], 8, 90, 60, t)
    return {'ground': 880, 'slots': [840, 990, 700], 'prop': (1190, 882, 1.0), 'shadow': (1420, 876, 1.08), 'front': front}

def set_mountain(sc, t, u, P, R, ev):
    sky(t, P, moon=(520, 220), clouds=0.4, flash=ev['flash'])
    snowc = (0.72, 0.8, 0.88); K.layer(0.15); peaks(760, 420, 3, P['haze'], snow=snowc); K.layer(0.35); peaks(800, 300, 5, P['far'], snow=snowc, n=6)
    K.layer(0.6); ridge(820, 30, 6, P['mid']); _trunks(16, 826, 0.9, P['mid'], 'pine', 51, t)
    K.layer(1.0); ridge(872, 18, 7, (0.56, 0.65, 0.76)); ridge(930, 26, 9, (0.44, 0.53, 0.65))
    def front(): K.layer(1.3); tree(90, 1110, 3.2, 'pine', P['ink'], t, seed=1); ridge(1040, 30, 10, (0.3, 0.38, 0.5))
    return {'ground': 868, 'slots': [800, 940, 1080], 'prop': (1290, 870, 1.0), 'shadow': (1560, 866, 1.05), 'front': front}

def set_road(sc, t, u, P, R, ev):
    sky(t, P, moon=(1420, 210), clouds=0.4, flash=ev['flash'])
    K.layer(0.2); ridge(720, 60, 4, P['haze']); K.layer(0.45); ridge(790, 30, 6, P['far']); _trunks(12, 800, 1.1, P['far'], R.choice(['bare', 'pine', 'round']), 61, t)
    K.layer(0.75)
    for i in range(6): x = -200 + i * 440; line(x, 852, x, 600, 9, P['mid']); line(x - 44, 630, x + 44, 630, 7, P['mid']); c.move_to(x - 40, 632); c.curve_to(x + 110, 690, x + 330, 690, x + 400, 632); c.set_line_width(2); c.set_source_rgb(*P['mid']); c.stroke()
    K.layer(1.0); rect(-400, 852, W + 800, 500, P['near']); rect(-400, 900, W + 800, 500, P['ink'])
    for i in range(14): rect(-300 + i * 190 - (t * 0 % 190), 874, 90, 7, P['far'], 0.6)
    pr = sc.get('prop') if sc.get('prop') in ('car', 'carriage') else 'car'
    if pr == 'car': car(lerp(240, 700, u), 900, 1.0, P['ink'], t, lights=ev['lit'])
    else: carriage(lerp(200, 620, u), 900, 0.95, P['ink'], t)
    def front(): K.layer(1.3); grass(1030, P['ink'], 5, 110, 60, t)
    return {'ground': 884, 'slots': [1250, 1390], 'prop': None, 'shadow': (1600, 880, 1.05), 'front': front}

def set_castle(sc, t, u, P, R, ev):
    sky(t, P, moon=(1010, 300), clouds=0.4, flash=ev['flash'])
    K.layer(0.25); ridge(760, 70, 3, P['haze']); K.layer(0.5); ridge(700, 110, 21, P['far'], rough=0.5); castle(1000, 640, 0.95, P['far'], ruin=1.0 if sc.get('variant') == 'ruin' else 0.2, seed=R.randint(0, 9))
    K.layer(0.8); ridge(850, 30, 5, P['mid']); _trunks(5, 856, 1.3, P['mid'], 'bare', 71, t, x0=-200, x1=500); _trunks(4, 856, 1.3, P['mid'], 'bare', 72, t, x0=1500, x1=W + 200)
    K.layer(1.0); ridge(888, 14, 6, P['ink'])
    def front(): K.layer(1.3); grass(1030, P['ink'], 7, 100, 60, t); tree(1900, 1120, 3.0, 'bare', P['ink'], t, seed=3)
    return {'ground': 882, 'slots': [700, 850, 560], 'prop': (1260, 884, 1.0), 'shadow': (1190, 640, 0.42), 'front': front}

def set_desk(sc, t, u, P, R, ev):
    K.layer(0.9); vgrad(-300, 700, rgb('#1f262f'), rgb('#2f3743')); poly([(-400, 660), (W + 400, 660), (W + 400, 1400), (-400, 1400)], rgb('#3a2c20')); rect(-400, 660, W + 800, 14, rgb('#241a12'))
    for i in range(7): line(-300, 720 + i * 62, W + 300, 716 + i * 62, 2, rgb('#2c2018'), 0.7, cap=False)
    lamp = ev['lit']; line(330, 660, 330, 330, 12, P['ink']); line(330, 330, 520, 250, 12, P['ink']); poly([(470, 300), (500, 210), (600, 230), (640, 330)], P['ink']); ell(330, 662, 70, 14, P['ink'])
    if lamp > 0.02:
        p = cairo.LinearGradient(0, 300, 0, 900); p.add_color_stop_rgba(0, 1, 0.8, 0.45, 0.20 * lamp); p.add_color_stop_rgba(1, 1, 0.8, 0.45, 0.0); c.set_source(p); c.move_to(486, 318); c.line_to(630, 330); c.line_to(1500, 1000); c.line_to(300, 1000); c.close_path(); c.fill(); K.glow(556, 320, 220, (1.0, 0.75, 0.35), 0.7 * lamp)
    K.layer(1.0); pr = sc.get('prop') if sc.get('prop') in SMALL else 'letter'
    if pr != 'candle': prop('candle', 1480, 760, 1.1, t, P, P['ink'], lit=0.7)
    return {'ground': None, 'prop': (960, 790 if pr in ('letter', 'book', 'newspaper') else 800, 1.8 if pr != 'newspaper' else 1.6), 'force_prop': pr, 'shadow': (1560, 1000, 1.9), 'front': None, 'amb': 0.40, 'lights': [(900, 760, 660, 0.9 * lamp), (1480, 640, 320, 0.45)], 'wall_shadow': True}

def orbs(sc, t, u, ev):
    """strange lights in the sky"""
    if ev['orbs'] > 0.02:
        K.layer(0.3)
        if sc.get('mood') == 'shock':                                                                          # one bright streak across the sky
            k = eout(ramp(u, 0.15, 0.6)); x, y = lerp(-100, 1500, k), lerp(80, 520, k); K.glow(x, y, 300, (1.0, 0.9, 0.7), ev['orbs']); K.glow(x, y, 70, (1, 1, 1), 1.0)
            for j in range(14): K.glow(x - j * 46, y - j * 17, 60 - j * 3, (1.0, 0.8, 0.5), ev['orbs'] * (1 - j / 14))
        else:
            for i in range(3): x = 760 + i * 220 + 60 * math.sin(t * 0.5 + i * 2); y = 330 + 50 * math.sin(t * 0.7 + i); a = ev['orbs'] * (0.75 + 0.25 * flick(t * 0.4, i)); K.glow(x, y, 190, (0.7, 0.9, 1.0), 0.6 * a); K.glow(x, y, 46, (1, 1, 1), a)

def set_sky(sc, t, u, P, R, ev):
    sky(t, P, moon=(360, 260), clouds=0.15, flash=ev['flash'])
    K.layer(0.4); ridge(860, 50, 3, P['far']); _trunks(14, 866, 0.9, P['far'], 'pine', 81, t)
    K.layer(1.0); ridge(930, 26, 5, P['ink']); house(1500, 925, 0.7, P['ink'], 'cottage', lit=1.0, seed=2)
    orbs(sc, t, u, ev)
    return {'ground': 930, 'slots': [640, 760, 880], 'scale': 0.72, 'prop': None, 'front': None}

def set_map(sc, t, u, P, R, ev):
    K.layer(0.6); vgrad(-300, 1400, rgb('#1d1a16'), rgb('#2c251c'))
    for i in range(-2, 16): line(-400, i * 110, W + 400, i * 110 + 30, 1.5, (0.5, 0.45, 0.35), 0.18, cap=False); line(i * 170, -300, i * 170 + 40, 1400, 1.5, (0.5, 0.45, 0.35), 0.18, cap=False)
    r = random.Random(R.randint(0, 999))
    for i in range(6):                                                                                        # land shapes, like an old sea chart
        cx, cy, rr = r.uniform(100, W - 100), r.uniform(120, H - 120), r.uniform(150, 360); pts = []
        for j in range(26): a = j / 26 * 6.2832; q = rr * (0.7 + 0.2 * math.sin(a * 3 + i) + 0.12 * math.sin(a * 7 + i * 2)); pts.append((cx + q * math.cos(a) * 1.4, cy + q * math.sin(a)))
        poly(pts, (0.36, 0.31, 0.22), 0.55); c.set_line_width(3); c.set_source_rgba(0.62, 0.54, 0.38, 0.6); c.move_to(*pts[0]); [c.line_to(*p_) for p_ in pts[1:]]; c.close_path(); c.stroke()
    K.layer(1.0); px, py = 1180, 600; n = int(30 * eout(ramp(u, 0.05, 0.5)))
    for j in range(n): a = j / 30; circ(lerp(260, px, a), lerp(900, py, a) - 160 * math.sin(a * math.pi), 5, (0.85, 0.75, 0.5), 0.8)
    k = eout(ramp(u, 0.45, 0.6))
    if k > 0:
        for j in range(3): rr = ((t * 0.6 + j / 3) % 1.0); c.set_line_width(4); c.set_source_rgba(0.93, 0.25, 0.2, (1 - rr) * 0.8); c.arc(px, py, 20 + rr * 130, 0, 6.2832); c.stroke()
        yy = py - 300 * (1 - k); circ(px, yy - 70, 34, (0.9, 0.2, 0.17)); poly([(px - 26, yy - 50), (px + 26, yy - 50), (px, yy)], (0.9, 0.2, 0.17)); circ(px, yy - 70, 13, rgb('#1d1a16')); K.glow(px, yy - 60, 200, (1.0, 0.3, 0.2), 0.4)
    c.set_line_width(4); c.set_source_rgba(0.7, 0.62, 0.45, 0.7); c.arc(1660, 220, 90, 0, 6.2832); c.stroke()
    for j in range(8): a = j * math.pi / 4 + 0.1 * math.sin(t * 0.5); ln = 120 if j % 2 == 0 else 60; poly([(1660 + ln * math.cos(a), 220 + ln * math.sin(a)), (1660 + 14 * math.cos(a + 1.57), 220 + 14 * math.sin(a + 1.57)), (1660 + 14 * math.cos(a - 1.57), 220 + 14 * math.sin(a - 1.57))], (0.7, 0.62, 0.45), 0.75)
    return {'ground': None, 'front': None, 'flat': True}

# ------------------------------------------------------------------ more places (added for the 7-8 minute episodes)
def set_office(sc, t, u, P, R, ev):
    K.layer(0.9); wall, floor, wood = rgb('#343c46'), rgb('#20262e'), rgb('#141920'); lamp = ev['lit']
    vgrad(-300, 800, rgb('#272e38'), wall); rect(-400, 800, W + 800, 600, floor); rect(-400, 786, W + 800, 16, wood)
    for i in range(16): line(-300 + i * 190, 800, -400 + i * 220, 1300, 2, wood, 0.6)
    bx, by, bw, bh = 1000, 210, 660, 410; rect(bx - 14, by - 14, bw + 28, bh + 28, wood); rect(bx, by, bw, bh, rgb('#5d4832'))      # the evidence board
    r = random.Random(R.randint(0, 999)); pins = []
    for i in range(9):
        px, py = bx + 110 + (i % 3) * 220 + r.uniform(-34, 34), by + 76 + (i // 3) * 128 + r.uniform(-18, 18); w2, h2 = r.uniform(84, 124), r.uniform(62, 88)
        c.save(); c.translate(px, py); c.rotate(r.uniform(-0.12, 0.12)); rect(-w2 / 2, -h2 / 2, w2, h2, (0.72, 0.69, 0.58) if i % 3 else (0.58, 0.6, 0.62))
        if i % 3 == 0: circ(0, -6, 13, (0.18, 0.18, 0.2)); poly([(-24, h2 / 2), (-16, 10), (16, 10), (24, h2 / 2)], (0.18, 0.18, 0.2))
        else:
            for k in range(4): line(-w2 / 2 + 10, -h2 / 2 + 14 + k * 14, w2 / 2 - 10 - (k * 23) % 30, -h2 / 2 + 14 + k * 14, 2.2, (0.3, 0.28, 0.24), 0.8, cap=False)
        c.restore(); pins.append((px, py - h2 / 2 + 7))
    for a, b in ((0, 4), (4, 2), (4, 6), (1, 5), (5, 8), (3, 7)): line(pins[a][0], pins[a][1], pins[b][0], pins[b][1], 2.4, (0.86, 0.2, 0.17), 0.85)
    for px, py in pins: circ(px, py, 6, (0.9, 0.22, 0.18))
    rect(1730, 420, 230, 380, wood)                                                                           # filing cabinet
    for i in range(3): rect(1746, 436 + i * 122, 200, 106, rgb('#1e242c')); rect(1822, 478 + i * 122, 48, 8, (0.46, 0.47, 0.5))
    rect(150, 250, 300, 320, rgb('#0b1420'))                                                                  # window with blinds
    for i in range(12): line(150, 262 + i * 26, 450, 262 + i * 26, 9, rgb('#2a323c'), cap=False)
    c.set_line_width(12); c.set_source_rgb(*wood); c.rectangle(150, 250, 300, 320); c.stroke()
    line(820, -200, 820, 150, 3, wood); poly([(770, 196), (796, 150), (844, 150), (870, 196)], wood)
    if lamp > 0.02: circ(820, 202, 13, (1.0, 0.86, 0.5), lamp); K.glow(820, 206, 330, (1.0, 0.72, 0.32), 0.5 * lamp); K.glow(820, 206, 60, (1.0, 0.9, 0.6), 0.9 * lamp)
    K.layer(1.0); pr = sc.get('prop') or 'none'
    return {'ground': 812, 'slots': [690, 540, 400], 'prop': (1330, 808, 1.0), 'shadow': (300, 800, 0.95), 'front': None, 'amb': 0.36,
            'lights': [(820, 520, 640, 0.9 * lamp), (1330, 420, 520, 0.42 + 0.25 * (1 - lamp))], 'table': pr in SMALL}

def set_hall(sc, t, u, P, R, ev):
    K.layer(0.8); wall, floor, stone = rgb('#2a313b'), rgb('#1b2028'), rgb('#12161c'); fl = ev['flash']; lamp = ev['lit']
    vgrad(-300, 760, rgb('#1a2029'), wall); rect(-400, 760, W + 800, 700, floor)
    for i in range(-6, 17): line(960 + (i - 5) * 150, 760, 960 + (i - 5) * 520, 1400, 2, stone, 0.7)
    for j in range(6): y = 760 + (j + 1) ** 1.7 * 16; line(-400, y, W + 400, y, 2, stone, 0.5, cap=False)
    for i in range(3):                                                                                        # tall arched windows, moonlight on the floor
        x = 560 + i * 400; c.move_to(x - 80, 700); c.line_to(x - 80, 330); c.arc(x, 330, 80, math.pi, 0); c.line_to(x + 80, 700); c.close_path(); c.set_source_rgb(*mix(rgb('#27405e'), WHITE, fl * 0.7)); c.fill()
        line(x, 250, x, 700, 6, stone, cap=False)
        for yy in (400, 520, 620): line(x - 80, yy, x + 80, yy, 5, stone, cap=False)
        K.glow(x, 470, 300, (0.45, 0.6, 0.85), 0.32 + 0.5 * fl)
        g = cairo.LinearGradient(0, 760, 0, 1120); g.add_color_stop_rgba(0, 0.5, 0.65, 0.9, 0.17 + 0.2 * fl); g.add_color_stop_rgba(1, 0.5, 0.65, 0.9, 0.0)
        c.set_source(g); c.move_to(x - 80, 760); c.line_to(x + 80, 760); c.line_to(x + 330, 1130); c.line_to(x + 60, 1130); c.close_path(); c.fill()
    for x in (360, 760, 1160, 1560):                                                                          # pillars between the windows
        rect(x - 26, 120, 52, 640, stone); rect(x - 40, 120, 80, 22, stone); rect(x - 40, 738, 80, 22, stone)
    rect(-400, -300, W + 800, 430, rgb('#141920'))
    if lamp > 0.02:
        line(960, -300, 960, 150, 4, stone); line(840, 190, 1080, 190, 7, stone)
        for k in range(5): x = 840 + k * 60; line(x, 190, x, 168, 5, (0.78, 0.74, 0.62)); K.glow(x, 160, 120, (1.0, 0.7, 0.3), 0.5 * lamp * (0.8 + 0.2 * flick(t * 0.7, k))); K.glow(x, 160, 22, (1.0, 0.92, 0.65), lamp)
    K.layer(1.0)
    def front():
        K.layer(1.3)
        for x in (-170, 2090): rect(x - 130, -500, 260, 2100, (0.012, 0.015, 0.022)); rect(x - 160, 930, 320, 700, (0.012, 0.015, 0.022))
    return {'ground': 905, 'slots': [700, 860, 540], 'scale': 1.12, 'prop': (1290, 905, 1.05), 'shadow': (960, 760, 0.62), 'front': front, 'amb': 0.36 + 0.5 * fl,
            'lights': [(560, 800, 430, 0.5), (960, 800, 430, 0.55), (1360, 800, 430, 0.5), (960, 330, 560, 0.5 * lamp)]}

def set_stairs(sc, t, u, P, R, ev):
    K.layer(0.9); wall, floor, wood, panel = rgb('#414b59'), rgb('#262d37'), rgb('#141920'), rgb('#2f3743'); lamp = ev['lit']; fl = ev['flash']
    vgrad(-300, 900, rgb('#2b333f'), wall); rect(-400, 900, W + 800, 500, floor); rect(-400, 886, W + 800, 16, wood)
    rect(1640, 120, 170, 230, mix(rgb('#0b1420'), WHITE, fl)); line(1725, 120, 1725, 350, 7, wood, cap=False); line(1640, 235, 1810, 235, 7, wood, cap=False)      # landing window
    c.set_line_width(12); c.set_source_rgb(*wood); c.rectangle(1640, 120, 170, 230); c.stroke(); K.glow(1725, 235, 300, (0.5, 0.65, 0.9), 0.3 + 0.5 * fl)
    for i, (fx, fy) in enumerate(((250, 330), (420, 250), (600, 360))):                                       # picture frames along the wall
        rect(fx, fy, 110, 140, wood); rect(fx + 12, fy + 12, 86, 116, (0.3, 0.33, 0.38)); circ(fx + 55, fy + 60, 17, wood); poly([(fx + 26, fy + 128), (fx + 36, fy + 84), (fx + 74, fy + 84), (fx + 84, fy + 128)], wood)
    n, x0, y0, sw, sh = 10, 760, 900, 78, 50; pts = [(x0, y0)]
    for i in range(n): pts += [(x0 + i * sw, y0 - (i + 1) * sh), (x0 + (i + 1) * sw, y0 - (i + 1) * sh)]
    tx, ty = x0 + n * sw, y0 - n * sh; poly(pts + [(W + 400, ty), (W + 400, y0)], panel)                    # the side of the staircase and the landing
    for i in range(n): line(x0 + i * sw, y0 - (i + 1) * sh, x0 + (i + 1) * sw + 6, y0 - (i + 1) * sh, 7, wood, cap=False)
    line(tx, ty, W + 400, ty, 9, wood, cap=False)
    for i in range(4): line(900 + i * 260, y0 - 20, 900 + i * 260, max(ty + 30, y0 - (((900 + i * 260) - x0) // sw + 1) * sh + 30), 3, wood, 0.6, cap=False)
    for i in range(n + 1):                                                                                     # banister
        bx, by = x0 + i * sw + 20, y0 - min(n, i + 1) * sh; line(bx, by, bx, by - 112, 6, wood, cap=False)
    line(x0 + 20, y0 - sh - 112, tx + 20, ty - 112, 10, wood); line(tx + 20, ty - 112, W + 400, ty - 112, 10, wood)
    for i in range(1, 9): bx = tx + 20 + i * 78; line(bx, ty, bx, ty - 112, 6, wood, cap=False)
    rect(x0 - 2, y0 - sh - 150, 18, 150 + sh, wood); circ(x0 + 7, y0 - sh - 156, 15, wood)
    line(470, -200, 470, 120, 3, wood); poly([(424, 166), (448, 120), (492, 120), (516, 166)], wood)
    if lamp > 0.02: circ(470, 172, 13, (1.0, 0.86, 0.5), lamp); K.glow(470, 176, 330, (1.0, 0.72, 0.32), 0.5 * lamp); K.glow(470, 176, 60, (1.0, 0.9, 0.6), 0.9 * lamp)
    K.layer(1.0); pr = sc.get('prop') or 'none'
    return {'ground': 912, 'slots': [520, 370, 660], 'prop': (1260, 906, 0.9), 'shadow': (tx + 130, ty, 0.78), 'front': None, 'amb': 0.44 + 0.5 * fl,
            'lights': [(470, 520, 700, 0.95 * lamp), (1725, 330, 560, 0.5 + 0.3 * (1 - lamp)), (1150, 700, 520, 0.25)], 'table': pr in SMALL}

def set_window(sc, t, u, P, R, ev):
    N = dict(zip(('top', 'bot', 'haze', 'far', 'mid', 'near', 'ink'), map(rgb, PAL[TIME if TIME != 'night' else ('storm' if sc.get('weather') == 'rain' else 'night')])))
    fl = ev['flash']; x0, y0, x1, y1 = 400, 110, 1520, 850; wall, wood = rgb('#1b2028'), rgb('#0e1217')
    K.layer(0.12); vgrad(-300, 900, mix(N['top'], WHITE, fl * 0.5), mix(N['bot'], WHITE, fl * 0.6))
    if TIME in ('night', 'dusk'): halo(1190, 300, 420, (0.45, 0.6, 0.8), 0.4); circ(1190, 300, 50, (0.9, 0.93, 0.97), 0.9)
    K.layer(0.3); ridge(650, 50, 31, N['haze']); K.layer(0.45); ridge(710, 30, 32, N['far']); _trunks(8, 716, 0.85, N['far'], R.choice(['bare', 'pine', 'round']), 33, t, x0=300, x1=1650)
    K.layer(0.6); ridge(790, 16, 34, N['mid']); house(720, 792, 0.5, N['mid'], 'cottage', lit=1.0, seed=3); tree(1340, 800, 1.6, 'bare', N['near'], t, seed=5)
    if sc.get('weather') == 'rain':
        r = random.Random(2)
        for i in range(90): x = x0 + r.uniform(0, x1 - x0); ph = (t * r.uniform(0.7, 1.3) + r.random()) % 1.0; line(x, y0 + ph * (y1 - y0), x - 6, y0 + 34 + ph * (y1 - y0), 2, (0.6, 0.7, 0.8), 0.4)
    if sc.get('weather') == 'fog' or ev['fog'] > 0.02: rect(x0, y0, x1 - x0, y1 - y0, N['haze'], 0.25 + 0.4 * ev['fog'])
    K.layer(1.0); rect(-500, -400, x0 + 500, 1900, wall); rect(x1, -400, 900, 1900, wall); rect(x0 - 2, -400, x1 - x0 + 4, y0 + 400, wall); rect(x0 - 2, y1, x1 - x0 + 4, 900, wall)
    c.set_line_width(26); c.set_source_rgb(*wood); c.rectangle(x0, y0, x1 - x0, y1 - y0); c.stroke()
    for k in (1, 2): xx = x0 + k * (x1 - x0) / 3; line(xx, y0, xx, y1, 14, wood, cap=False)
    line(x0, 390, x1, 390, 14, wood, cap=False); rect(x0 - 50, y1 + 8, x1 - x0 + 100, 30, wood)
    for sd in (-1, 1):                                                                                         # curtains
        xe = x0 - 20 if sd < 0 else x1 + 20; pts = [(xe - sd * 190, y0 - 60)]
        for j in range(13): yy = y0 - 60 + j * 78; pts.append((xe + sd * (60 + 26 * math.sin(j * 1.1 + t * 0.9 + sd) + j * 3), yy))
        poly(pts + [(xe - sd * 190, y0 - 60 + 12 * 78)], rgb('#2a2230')); 
    rect(-500, y0 - 96, W + 1000, 30, wood); rect(-500, 1030, W + 1000, 500, rgb('#11151a'))
    pr = sc.get('prop') or 'none'
    return {'ground': 1050, 'slots': [690, 1200, 940], 'scale': 1.95, 'prop': (1330, y1 + 8, 0.8) if pr in SMALL else None, 'shadow': (960, y1 - 6, 1.0), 'front': None, 'amb': 0.30 + 0.5 * fl,
            'lights': [(960, 470, 800, 0.85)]}

def set_field(sc, t, u, P, R, ev):
    sky(t, P, moon=(1480, 230), clouds=0.35, flash=ev['flash'])
    K.layer(0.2); ridge(730, 50, 41, P['haze']); K.layer(0.4); ridge(790, 22, 42, P['far']); _trunks(6, 796, 0.8, P['far'], 'round', 43, t, x0=-200, x1=700)
    house(1500, 794, 0.55, P['far'], 'cottage', lit=ev['lit'], seed=4); rect(1640, 700, 70, 94, P['far']); poly([(1632, 702), (1675, 660), (1718, 702)], P['far'])
    K.layer(0.7); ridge(846, 10, 44, P['mid'])
    for i in range(9): x = 120 + i * 230 + (i * 67) % 90; c.move_to(x - 60, 850); c.curve_to(x - 56, 770, x + 56, 770, x + 60, 850); c.close_path(); c.set_source_rgb(*P['mid']); c.fill()      # haystacks
    K.layer(1.0); ridge(884, 8, 45, P['near']); rect(-400, 900, W + 800, 500, P['ink'])
    for i in range(22): line(-300 + i * 120, 884, -500 + i * 150, 1300, 3, P['ink'], 0.8)
    if (sc.get('prop') or 'none') == 'none':                                                                   # a scarecrow
        x, y = 1300, 886; line(x, y, x, y - 250, 9, P['ink']); line(x - 110, y - 190, x + 110, y - 190, 8, P['ink']); circ(x, y - 262, 26, P['ink']); poly([(x - 44, y - 284), (x, y - 330), (x + 44, y - 284)], P['ink'])
        poly([(x - 100, y - 200), (x + 100, y - 200), (x + 60, y - 90 + 6 * math.sin(t * 1.4)), (x - 60, y - 90 + 6 * math.sin(t * 1.4 + 1))], P['ink'])
    def front(): K.layer(1.3); grass(1040, P['ink'], 11, 170, 110, t)
    return {'ground': 890, 'slots': [640, 790, 490], 'prop': (1300, 888, 1.0), 'shadow': (1640, 884, 1.05), 'front': front}

def set_river(sc, t, u, P, R, ev):
    sky(t, P, moon=(520, 230), clouds=0.4, flash=ev['flash'])
    K.layer(0.2); ridge(650, 60, 51, P['haze']); K.layer(0.35); ridge(700, 26, 52, P['far']); _trunks(10, 706, 0.8, P['far'], R.choice(['round', 'bare', 'pine']), 53, t)
    K.layer(0.5); by = 640; rect(-400, by, W + 800, 44, P['mid']); rect(-400, by - 26, W + 800, 10, P['mid'])       # a stone bridge
    for x in range(-360, W + 400, 60): line(x, by - 22, x, by, 5, P['mid'], cap=False)
    for i in range(5):
        x = -80 + i * 480; rect(x - 36, by + 40, 72, 300, P['mid']); c.move_to(x + 36, by + 44); c.line_to(x + 444, by + 44); c.line_to(x + 444, by + 150); c.curve_to(x + 444, by + 60, x + 36, by + 60, x + 36, by + 150); c.close_path(); c.set_source_rgb(*P['mid']); c.fill()
    K.layer(0.6); waves(t, 760, 3, 9, (P['far'], P['mid']), speed=0.7, shine=0.3, seed=7)
    if sc.get('prop') == 'boat': K.layer(0.8); boat(lerp(1100, 1400, u), 860, 0.9, t, P['ink'], crew=2)
    K.layer(1.0); poly([(-400, 1300), (-400, 850), (300, 862), (760, 886), (1050, 940), (1250, 1010), (1400, 1300)], P['ink'])
    r = random.Random(5)
    for i in range(46): x = r.uniform(900, 1420); yb = 900 + (x - 900) * 0.23 + r.uniform(0, 30); h = r.uniform(70, 150); b = 10 * math.sin(t * 1.2 + i); line(x, yb + 40, x + b, yb - h, 4, P['ink']); ell(x + b, yb - h - 12, 5, 18, P['ink'])
    def front(): K.layer(1.3); grass(1050, P['ink'], 13, 60, 80, t)
    return {'ground': 872, 'slots': [520, 370, 670], 'prop': (190, 866, 0.95) if sc.get('prop') != 'boat' else None, 'shadow': (1330, by - 2, 0.5), 'front': front}

def set_rail(sc, t, u, P, R, ev):
    sky(t, P, moon=(420, 230), clouds=0.4, flash=ev['flash'])
    K.layer(0.2); ridge(720, 60, 61, P['haze']); K.layer(0.4); ridge(790, 26, 62, P['far']); _trunks(8, 796, 0.9, P['far'], R.choice(['bare', 'pine']), 63, t, x0=-200, x1=1000)
    K.layer(0.7)
    for i in range(5): x = -260 + i * 520; line(x, 880, x, 610, 9, P['mid']); line(x - 50, 640, x + 50, 640, 7, P['mid']); line(x - 40, 668, x + 40, 668, 6, P['mid'])
    for k in (640, 668): c.set_line_width(2); c.set_source_rgb(*P['mid']); [(c.move_to(-260 + i * 520, k), c.curve_to(-90 + i * 520, k + 50, 90 + i * 520, k + 50, 260 + i * 520, k)) for i in range(5)]; c.stroke()
    K.layer(1.0); rect(-400, 896, W + 800, 500, P['near']); rect(-400, 930, W + 800, 500, P['ink'])
    for i in range(40): rect(-380 + i * 62, 900, 26, 12, P['ink'])                                              # sleepers and rails
    rect(-400, 886, W + 800, 7, mix(P['mid'], WHITE, 0.25)); rect(-400, 912, W + 800, 8, mix(P['mid'], WHITE, 0.15))
    sx, sy = 300, 890; line(sx, sy, sx, sy - 330, 10, P['ink']); rect(sx - 26, sy - 400, 52, 84, P['ink']); on = 0.6 + 0.4 * flick(t * 0.4)      # the signal
    circ(sx, sy - 372, 13, (0.93, 0.2, 0.16), on); K.glow(sx, sy - 372, 150, (1.0, 0.25, 0.2), 0.6 * on); circ(sx, sy - 340, 13, (0.05, 0.08, 0.06))
    rect(1010, 850, W, 60, P['ink']); rect(1010, 846, W, 8, mix(P['mid'], WHITE, 0.1))                          # the platform and the station house
    hx = 1690; rect(hx - 190, 610, 420, 240, P['near']); poly([(hx - 250, 616), (hx - 190, 540), (hx + 260, 540), (hx + 260, 616)], P['ink']); rect(hx - 250, 610, 520, 12, P['ink'])
    window(hx - 130, 680, 80, 100, P['ink'], lit=ev['lit']); rect(hx + 10, 690, 80, 160, (0.0, 0.004, 0.008)); rect(hx - 150, 560, 160, 34, mix(P['mid'], WHITE, 0.2)); line(hx - 120, 577, hx - 20, 577, 5, P['ink'], cap=False)
    lamp_post(1180, 850, 1.0, P['ink'], on=ev['lit'])
    def front(): K.layer(1.3); grass(1050, P['ink'], 15, 90, 60, t)
    return {'ground': 852, 'slots': [1330, 1450, 1120], 'prop': (1560, 852, 0.85), 'shadow': (640, 896, 1.05), 'front': front}

def set_cave(sc, t, u, P, R, ev):
    rock = (0.016, 0.02, 0.028); fl = ev['flash']
    if sc.get('variant') == 'mine':                                                                            # a mine tunnel: timber frames, rails, hanging lamps
        K.layer(0.9); rect(-400, -300, W + 800, 1700, rgb('#161a20')); cx, cy = 960, 560; lights = []
        poly([(cx - 90, cy - 90), (cx + 90, cy - 90), (cx + 90, cy + 110), (cx - 90, cy + 110)], (0.0, 0.003, 0.006))
        for k in (0.0, 0.3, 0.55, 0.75, 0.9):
            s = lerp(0.12, 1.25, k ** 1.4); w2, h2 = 760 * s, 640 * s; xa, xb, yt, yb = cx - w2, cx + w2, cy - h2 * 0.75, cy + h2; th = 60 * s; col = mix(rgb('#0b0e12'), rgb('#3a2c20'), 0.35 + 0.5 * k)
            rect(xa - th, yt, th, yb - yt, col); rect(xb, yt, th, yb - yt, col); rect(xa - th * 1.4, yt - th, (xb - xa) + th * 2.8, th, col)
            if k in (0.3, 0.75):
                on = ev['lit'] * (0.6 + 0.4 * flick(t * 0.5, k * 9)); lx, ly = cx + (xb - cx) * 0.55, yt + th * 1.6; line(lx, yt, lx, ly, 3 * s + 1, rock)
                if on > 0.02: circ(lx, ly, 12 * s + 3, (1.0, 0.86, 0.5), on); K.glow(lx, ly, 380 * s + 60, (1.0, 0.7, 0.3), 0.5 * on); lights.append((lx, ly + 120 * s, 520 * s + 120, 0.75 * on))
        for sd in (-1, 1): poly([(cx + sd * 26, cy + 110), (cx + sd * 34, cy + 110), (cx + sd * 420, 1400), (cx + sd * 340, 1400)], rgb('#2b313a'))
        for i in range(9): k = (i / 9) ** 1.8; y = lerp(cy + 120, 1300, k); w2 = lerp(46, 470, k); rect(cx - w2, y, 2 * w2, lerp(4, 30, k), rgb('#1d1712'))
        K.layer(1.0)
        return {'ground': 1000, 'slots': [560, 400], 'scale': 1.3, 'prop': (1400, 990, 1.0), 'shadow': (960, cy + 112, 0.42), 'front': None, 'amb': 0.26, 'lights': lights}
    N = dict(zip(('top', 'bot', 'haze', 'far', 'mid', 'near', 'ink'), map(rgb, PAL[TIME if TIME != 'night' else 'night'])))
    K.layer(0.12); vgrad(-300, 900, mix(N['top'], WHITE, fl * 0.5), mix(N['bot'], WHITE, fl * 0.6))
    if TIME in ('night', 'dusk'): halo(1120, 330, 420, (0.45, 0.6, 0.8), 0.4); circ(1120, 330, 46, (0.9, 0.93, 0.97), 0.9)
    K.layer(0.3); ridge(700, 60, 71, N['haze']); K.layer(0.5); ridge(770, 30, 72, N['far']); _trunks(7, 776, 0.9, N['far'], 'pine', 73, t, x0=300, x1=1650)
    K.layer(0.75); ridge(850, 16, 74, N['mid'])
    K.layer(1.0); r = random.Random(R.randint(0, 99)); hole = []
    for j in range(40):                                                                                        # the mouth of the cave, seen from inside
        a = j / 40 * 6.2832; q = 1 + 0.10 * math.sin(a * 3 + 1) + 0.07 * math.sin(a * 7 + 2) + 0.05 * r.uniform(-1, 1); hole.append((960 + 640 * q * math.cos(a), 520 + (380 if math.sin(a) < 0 else 360) * q * math.sin(a)))
    c.set_fill_rule(cairo.FILL_RULE_EVEN_ODD); c.rectangle(-600, -500, W + 1200, 2200); c.move_to(*hole[0]); [c.line_to(*h) for h in hole[1:]]; c.close_path(); c.set_source_rgb(*rock); c.fill(); c.set_fill_rule(cairo.FILL_RULE_WINDING)
    for i in range(9): x = 420 + i * 135 + r.uniform(-30, 30); h = r.uniform(60, 190); poly([(x - 26, 150), (x + 26, 150), (x + r.uniform(-8, 8), 150 + h)], rock)      # stalactites
    rect(-400, 872, W + 800, 600, rock); ridge(884, 14, 75, rock)
    def front(): K.layer(1.3); poly([(-400, 1300), (-400, 700), (-80, 820), (120, 1010), (200, 1300)], (0.006, 0.008, 0.012)); poly([(W + 400, 1300), (W + 400, 640), (W + 60, 800), (W - 150, 1020), (W - 220, 1300)], (0.006, 0.008, 0.012))
    return {'ground': 880, 'slots': [800, 950, 650], 'scale': 1.1, 'prop': (1230, 878, 0.9), 'shadow': (1300, 876, 1.0), 'front': front, 'amb': 0.3 + 0.5 * fl, 'lights': [(960, 520, 820, 0.85)]}

def set_deck(sc, t, u, P, R, ev):
    bob = 12 * math.sin(t * 0.7); sky(t, P, moon=(520, 240), clouds=0.5, flash=ev['flash'])
    K.layer(0.2); c.save(); c.translate(0, bob); waves(t, 600, 4, 12, (P['haze'], P['mid']), speed=0.9, seed=3); c.restore()
    K.layer(1.0); wood, ink = P['near'], P['ink']; old = sc.get('variant') == 'old'
    poly([(-400, 1400), (-400, 800), (W + 400, 770), (W + 400, 1400)], wood)                                    # deck planks
    for i in range(12): y = 800 + i * i * 2.6 + i * 14; line(-400, y, W + 400, y - 30, 2.5, ink, 0.7, cap=False)
    for x in range(-340, W + 400, 110): yy = 800 - (x + 400) * 0.0129; line(x, yy, x, yy - 150, 9, ink, cap=False)                # the rail
    for dy in (150, 96, 44): line(-400, 800 - dy, W + 400, 770 - dy, 8 if dy == 150 else 4, ink, cap=False)
    mx = 1290; rect(mx - 26, -400, 52, 1190, ink); rect(mx - 60, 760, 120, 30, ink)                              # the mast and its ropes
    for dx in (-520, -330, 330, 520): line(mx, 60, mx + dx, 800 - (mx + dx + 400) * 0.0129 - 150, 3, ink, 0.9)
    for k in range(5): yy = 140 + k * 110; line(mx - 520 * (yy - 60) / 600, yy, mx + 520 * (yy - 60) / 600, yy, 2, ink, 0.7, cap=False)
    if old:
        sw = 10 * math.sin(t * 0.8)
        c.move_to(mx - 430, 20); c.line_to(mx + 430, 20); c.curve_to(mx + 400 + sw, 150, mx + 380 + sw, 260, mx + 410, 330); c.line_to(mx - 410, 330); c.curve_to(mx - 380 + sw, 260, mx - 400 + sw, 150, mx - 430, 20); c.set_source_rgba(*mix(ink, (0.5, 0.56, 0.62), 0.4), 0.92); c.fill()
        line(mx - 450, 20, mx + 450, 20, 10, ink)
    else:
        rect(250, 520, 230, 280, ink); rect(230, 506, 270, 20, ink); window(290, 580, 60, 70, ink, lit=ev['lit']); window(380, 580, 60, 70, ink, lit=ev['lit'])            # the wheelhouse
    lit = ev['lit']; line(mx - 26, 430, mx - 90, 430, 5, ink); lx, ly = mx - 90, 468 + 5 * math.sin(t * 1.3); line(mx - 90, 430, lx, ly - 16, 2, ink); rect(lx - 11, ly - 16, 22, 30, (1.0, 0.82, 0.45) if lit > 0.02 else ink)
    if lit > 0.02: K.glow(lx, ly, 240, (1.0, 0.72, 0.32), 0.55 * lit); K.glow(lx, ly, 40, (1.0, 0.9, 0.6), 0.9 * lit)
    wx, wy = 1640, 690; line(wx, 790, wx, wy, 14, ink); circ(wx, wy, 74, ink); circ(wx, wy, 58, wood)                                                              # the ship's wheel
    for i in range(8): a = i * math.pi / 4 + 0.3 * math.sin(t * 0.6); line(wx, wy, wx + 92 * math.cos(a), wy + 92 * math.sin(a), 7, ink)
    circ(wx, wy, 16, ink)
    def front():                                                                                              # rope ladder close to the camera
        K.layer(1.3); line(-200, -100, 500, 1300, 9, ink); line(-420, -100, 240, 1300, 9, ink)
        for k in range(8): y = 20 + k * 150; line(-420 + 660 * (y + 100) / 1400, y, -200 + 700 * (y + 100) / 1400, y, 6, ink)
    return {'ground': 846, 'slots': [640, 780, 910], 'scale': 1.05, 'prop': (1060, 842, 0.85), 'shadow': (820, 800, 0.85), 'front': front}


SETFN = {n: globals()['set_' + n] for n in SETS}
TONE = {'forest': 'forest', 'mountain': 'snow', 'sea': 'storm', 'coast': 'storm', 'deck': 'storm', 'room': 'indoor', 'corridor': 'indoor', 'desk': 'indoor', 'village': 'dusk',
        'office': 'indoor', 'hall': 'indoor', 'stairs': 'indoor', 'window': 'indoor', 'cave': 'indoor'}
INDOOR = ('room', 'corridor', 'desk', 'office', 'hall', 'stairs', 'map')

def lightning(t, times):
    return max([0.0] + [pulse(t, t0, 0.03, 0.10) * (0.55 + 0.45 * flick(t * 3, t0)) + 0.6 * pulse(t, t0 + 0.22, 0.03, 0.16) for t0 in times])

def frame(sc, t, dur, k):
    """one 1920x1080 BGR picture of the scene at time t (no captions)"""
    init(); u = clamp(t / max(dur, 0.1)); e = ease(u); mood = sc.get('mood', 'calm'); evn = sc.get('event', 'none'); wx = sc.get('weather', 'none')
    global TIME
    name = sc.get('set') if sc.get('set') in SETFN else 'house'; TIME = sc.get('time') if sc.get('time') in TIMES and name not in INDOOR else 'night'
    tone = TONE.get(name, 'storm' if wx == 'rain' else 'night')
    if TIME != 'night' and tone != 'indoor': tone = TIME                 # dusk, dawn or an overcast day instead of the usual night
    P = dict(zip(('top', 'bot', 'haze', 'far', 'mid', 'near', 'ink'), map(rgb, PAL[tone])))
    seed = sum(map(ord, sc.get('id', 's'))) * 31 + len(sc.get('text', '')); R = random.Random(seed); flip = name != 'map' and random.Random(seed * 7 + 3).random() < 0.5
    mo = sc.get('motion', 'in'); px = py = 0.0; z = 1.05
    if mo == 'in': z = lerp(1.0, 1.15, e)
    elif mo == 'out': z = lerp(1.15, 1.0, e)
    elif mo == 'left': px = lerp(80, -80, e)
    elif mo == 'right': px = lerp(-80, 80, e)
    elif mo == 'up': py = lerp(34, -34, e)
    else: py = lerp(-34, 34, e)
    if mood == 'shock': imp = pulse(t, 0.0, 0.02, 0.22); z *= 1 + 0.06 * eout(t / 0.22); px += math.sin(t * 71) * 14 * imp; py += math.cos(t * 87) * 9 * imp
    if mood == 'tense': z *= 1 + 0.03 * e; px += nz(t * 2.1, k) * 2.5
    lit = 0.0 if sc.get('light') == 'off' else 1.0
    if evn == 'light_flicker': lit = 0.0 if u > 0.62 else (1.0 if u < 0.32 else 0.35 + 0.65 * (flick(t * 1.6, k) > 0.45))
    ev = {'flash': lightning(t, (0.3 * dur, 0.68 * dur)) if evn == 'lightning' or (mood == 'shock' and wx == 'rain') else 0.0, 'door': er(u, 0.4, 0.62) if evn == 'door_opens' else 0.0, 'lit': lit,
          'move': er(u, 0.38, 0.62) if evn == 'object_moves' else 0.0, 'shadow': er(u, 0.4, 0.66) if evn == 'shadow_appears' else 0.0, 'orbs': er(u, 0.15, 0.45) if evn == 'lights_in_sky' else 0.0,
          'van': ramp(u, 0.4, 0.85) if evn == 'vanish' else 0.0, 'fog': er(u, 0.15, 0.8) if evn == 'fog_rolls' else 0.0}
    K.cam = (px, py, z); K.begin(P['top']); info = SETFN[name](sc, t, u, P, R, ev); K.layer(1.0); lights = list(info.get('lights') or [])
    g = info.get('ground'); sca = info.get('scale', 1.0)
    pr = info.get('force_prop') or sc.get('prop') or 'none'
    if info.get('prop') and pr != 'none':
        x, y, s = info['prop']; x += ev['move'] * 190 + (math.sin(t * 46) * 3 * math.sin(math.pi * ev['move']) if 0 < ev['move'] < 1 else 0)
        if info.get('table'): prop('table', x, y, s, t, P, rgb('#141920')); y -= 130 * s; s *= 0.8
        if ev['move'] > 0.9: c.push_group(); prop(pr, x - 190, y, s, t, P); c.pop_group_to_source(); c.paint_with_alpha(0.16)
        prop(pr, x, y, s, t, P, rgb('#141920') if info.get('amb') else None)
        if pr == 'candle': lights.append(K.sx(x, y - 120 * s) + (360 * s, 0.7))
    if info.get('wall_shadow') and ev['shadow'] > 0.02: x, y, s = info['shadow']; person(x, y, s, 'figure', col=(0.01, 0.012, 0.02), a=0.55 * ev['shadow'])
    elif info.get('shadow') and ev['shadow'] > 0.02: x, y, s = info['shadow']; person(x, y, s, 'figure', col=(0.0, 0.004, 0.01), a=ev['shadow'], eyes=ev['shadow'])
    if g and sc.get('actors'):
        act = sc.get('action', 'stand'); slots = info['slots']
        for i, kind in enumerate(sc['actors'][:len(slots)]):
            x = slots[i]; a = 1 - er(ev['van'], i * 0.25, i * 0.25 + 0.5) if evn == 'vanish' else 1.0; walk = 0.0; face = 1 if x < 1000 else -1
            if a < 0.02: continue
            if act in ('walk', 'run', 'lantern'):
                sp = 2.2 if act == 'run' else 1.0; k2 = eout(ramp(u, 0.0, 0.75 / sp)); x0 = x - face * (520 if act == 'run' else 300); x = lerp(x0, x, k2); walk = (t * (11 if act == 'run' else 6.5) + i) if k2 < 0.985 else 0.0
            lp = person(x, g, sca, kind, walk=walk, face=face, lantern=(act == 'lantern' and i == 0), arm=0.25 + 0.5 * er(u, 0.6, 0.8), col=P['ink'] if not info.get('amb') else (0.03, 0.035, 0.045), a=a, sit=(act == 'sit'))
            if lp: lights.append(K.sx(*lp) + (430 * sca, 0.6))
    if ev['orbs'] > 0.02 and name not in ('sky',) and info.get('amb') is None and not info.get('flat'): orbs(sc, t, u, ev)
    if info.get('front'): info['front']()
    fr = K.img()
    if info.get('amb') is not None: fr = lightmask(fr, info['amb'], [(K.sx(x, y)[0], K.sx(x, y)[1], r, kk) if i < len(info.get('lights') or []) else (x, y, r, kk) for i, (x, y, r, kk) in enumerate(lights)])
    elif lights: fr = lightmask(fr, 0.8, lights)
    if info.get('flat'): return fr
    if flip: fr = cv2.flip(fr, 1)                                        # half of the scenes are mirrored, so a place does not look the same every time
    indoor = info.get('amb') is not None
    if wx == 'rain' and not indoor: fr = E.rain(fr, t + k * 3.7, 0.30)
    if wx == 'snow' or (name == 'mountain' and wx in ('none', 'fog')): fr = snow(fr, t + k)
    fogk = (0.22 if wx == 'fog' else 0.10 if not indoor else 0.0) + 0.25 * ev['fog']
    if fogk > 0.01: fr = E.fog(fr, t + k * 9, fogk, col=(125, 112, 96), seed=1 + k % 3)
    if indoor or wx == 'dust': fr = E.motes(fr, t, 26, seed=k + 3, col=(170, 150, 110), k=0.55)
    if ev['flash'] > 0.02: fr = E.white(fr, 0.28 * ev['flash'])
    return fr
