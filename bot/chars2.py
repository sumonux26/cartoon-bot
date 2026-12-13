import numpy as np, cv2, math, os
import cairocffi as cairo
from rig2d import Bone, Part, Puppet, rigid, chain, premult, R, T, S, ss, ik2

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'assets', 'chars') + os.sep

def load(n):
    a = cv2.cvtColor(cv2.imread(D + f'{n}_rgba.png', cv2.IMREAD_UNCHANGED), cv2.COLOR_BGRA2RGBA)
    al = (a[..., 3] > 20).astype(np.uint8)
    num, lab, st, _ = cv2.connectedComponentsWithStats(al, 8)
    k = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])
    main = (lab == k).astype(np.uint8)
    near = cv2.dilate(main, np.ones((9, 9), np.uint8))
    keep = np.zeros_like(al)
    for i in range(1, num):
        comp = lab == i
        if i == k or (near[comp].any() and st[i, cv2.CC_STAT_AREA] > 3):
            keep[comp] = 1
    a[..., 3] = a[..., 3] * keep
    return a

def poly(shape, pts):
    m = np.zeros(shape[:2], np.uint8); cv2.fillPoly(m, [np.array(pts, np.int32)], 1); return m.astype(bool)

def masked(rgba, m):
    o = rgba.copy(); o[..., 3] = (o[..., 3] * m).astype(np.uint8); return o

def inpaint_holes(rgba, hole, radius=7):
    """fill hole region (where part was removed) by inpainting rgb & alpha"""
    pm = rgba.astype(np.float32)
    h8 = cv2.dilate(hole.astype(np.uint8), np.ones((3, 3), np.uint8))
    rgb = cv2.inpaint(rgba[..., :3], h8, radius, cv2.INPAINT_TELEA)
    al = cv2.inpaint(rgba[..., 3], h8, radius, cv2.INPAINT_TELEA)
    out = rgba.copy()
    hm = h8.astype(bool)
    out[hm, :3] = rgb[hm]
    out[hm, 3] = np.where(al[hm] > 128, 255, 0)
    return out

def extend_up(rgba, m, y_from, y_to, x0, x1):
    """copy the leg row at y_from upward to y_to (under clothing)"""
    o = rgba.copy(); mm = m.copy()
    row = rgba[y_from, x0:x1].copy(); rm = m[y_from, x0:x1].copy()
    for y in range(y_to, y_from):
        o[y, x0:x1][rm] = row[rm]; mm[y, x0:x1] |= rm
    return o, mm

def main_comp(m, seed):
    n, lab = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)
    l = lab[seed[1], seed[0]]
    if l == 0:
        ys, xs = np.nonzero(m); d = (xs - seed[0]) ** 2 + (ys - seed[1]) ** 2; i = np.argmin(d); l = lab[ys[i], xs[i]]
    return lab == l

def lerpx(y, ys, xs):
    return np.interp(y, ys, xs)

class Char:
    pass

def build_mini():
    a = load('mini'); H, W = a.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W]
    al = a[..., 3] > 0
    bones = [Bone('root', None, (500, 1450)), Bone('head', 'root', (545, 318)), Bone('armL_lo', 'root', (362, 652)),
             Bone('armR_lo', 'root', (684, 606)), Bone('tail1', 'root', (338, 975)), Bone('tail2', 'tail1', (220, 1002)),
             Bone('tail3', 'tail2', (118, 950)), Bone('tail4', 'tail3', (95, 840))]
    P = Puppet('mini', a, bones); bi = P.bi
    m_tail = poly(a.shape, [(345, 930), (350, 1030), (200, 1040), (70, 1010), (40, 880), (60, 760), (120, 700), (200, 705), (175, 760),
                            (140, 840), (150, 915), (210, 950), (260, 958), (300, 920), (330, 918)]) & al
    m_armL = poly(a.shape, [(318, 622), (402, 628), (405, 700), (380, 760), (348, 835), (340, 918), (236, 918), (236, 830), (290, 790), (318, 700)]) & al & ~m_tail
    m_armR = poly(a.shape, [(642, 568), (660, 632), (708, 642), (714, 600), (748, 540), (792, 450), (792, 344), (662, 344), (664, 460), (690, 480), (672, 560)]) & al
    m_head = (yy < 360) & al & ~poly(a.shape, [(330, 330), (470, 330), (470, 400), (330, 400)])
    head_only = m_head & (yy < 312)
    body = a.copy(); body[..., 3] = (body[..., 3] * ~(m_tail | head_only)).astype(np.uint8)
    body = inpaint_holes(body, (m_armR & ~poly(a.shape, [(640, 560), (720, 560), (720, 650), (640, 650)])) | head_only)
    # arm L hole -> transparent (it hangs over background) except over dupatta edge
    body[..., 3] = np.where(m_armL & (yy > 660), 0, body[..., 3])
    body[..., 3] = np.where(m_armR & (yy < 560) & (xx > 700), 0, body[..., 3])
    pm = lambda x: premult(x)
    P.add(Part('tail', pm(masked(a, m_tail)), (30, 690, 360, 1050),
               chain([(338, 975), (220, 1002), (118, 950), (95, 840)], [bi['root'], bi['tail1'], bi['tail2'], bi['tail3'], bi['tail4']], r=[16, 22, 22, 22]), 0))
    P.add(Part('body', pm(body), (0, 0, W, H), rigid(bi['root']), 1, step=16))
    P.add(Part('armL', pm(masked(a, m_armL)), (230, 615, 412, 925), chain([(362, 652)], [bi['root'], bi['armL_lo']], r=16, dirs_override=[(-0.27, 1)]), 2))
    P.add(Part('armR', pm(masked(a, m_armR)), (636, 322, 798, 650), chain([(684, 606)], [bi['root'], bi['armR_lo']], r=16, dirs_override=[(0.33, -1)]), 3))
    P.add(Part('head', pm(masked(a, m_head)), (300, 0, 800, 362), chain([(545, 330)], [bi['root'], bi['head']], r=22, dirs_override=[(0, -1)]), 4))
    P.ground = (520, 1490)
    P.eyes = [dict(c=(521, 203), rx=30, ry=17, lid=(226, 150, 68), kind='lid'), dict(c=(607, 206), rx=23, ry=14, lid=(234, 172, 88), kind='lid')]
    P.mouth = dict(c=(556, 264), w=58, h=24, patch=(246, 224, 186), prx=40, pry=15)
    P.facing_src = 1
    return P

def build_bhola():
    a = load('bhola'); H, W = a.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W]
    al = a[..., 3] > 0
    R_, G_, B_ = [a[..., i].astype(int) for i in range(3)]
    blue = (B_ > R_ + 40) & (B_ > 120)
    bones = [Bone('root', None, (500, 1480)), Bone('head', 'root', (545, 325)),
             Bone('armL_up', 'root', (330, 470)), Bone('armL_lo', 'armL_up', (240, 690)), Bone('armL_hand', 'armL_lo', (212, 845)),
             Bone('armR_up', 'root', (615, 420)), Bone('armR_lo', 'armR_up', (672, 622)), Bone('armR_hand', 'armR_lo', (772, 565)),
             Bone('thighL', 'root', (372, 1000)), Bone('shinL', 'thighL', (372, 1170)), Bone('footL', 'shinL', (370, 1352)),
             Bone('thighR', 'root', (606, 1000)), Bone('shinR', 'thighR', (607, 1185)), Bone('footR', 'shinR', (612, 1372)),
             Bone('skirt', 'root', (500, 900))]
    P = Puppet('bhola', a, bones); bi = P.bi
    gam = poly(a.shape, [(330, 318), (480, 325), (520, 800), (380, 800)]) & ((R_ > 170) & (G_ < 150) | (R_ > 200) & (G_ > 190) & (B_ > 170))
    gam_area = poly(a.shape, [(330, 318), (480, 325), (525, 800), (370, 800)])
    m_head = (yy < 410) & al & ~gam_area
    head_only = m_head & (yy < 300)
    edgeL = lerpx(yy, [380, 520, 620, 1100], [372, 393, 348, 338])
    m_armL = main_comp(al & (xx < edgeL) & (yy > 380) & (yy < 1040) & ~gam_area, (215, 845))
    edgeR = lerpx(yy, [360, 455, 620, 700], [596, 622, 640, 646])
    m_armR = main_comp(al & (xx > edgeR) & (yy > 370) & (yy < 700), (772, 565))
    m_legL = al & (yy > 1262) & (xx < 480) & ~blue
    m_legR = al & (yy > 1294) & (xx > 540) & ~blue
    legL_img, m_legL2 = extend_up(a, m_legL, 1266, 1205, 330, 420)
    legR_img, m_legR2 = extend_up(a, m_legR, 1298, 1235, 575, 650)
    body = a.copy()
    body[..., 3] = (body[..., 3] * ~(head_only | m_armL | m_armR | m_legL | m_legR)).astype(np.uint8)
    body = inpaint_holes(body, head_only)
    pm = premult
    P.add(Part('legR', pm(masked(legR_img, m_legR2)), (560, 1150, 830, 1500),
               chain([(607, 1185), (612, 1372)], [bi['thighR'], bi['shinR'], bi['footR']], r=[10, 14]), 0))
    P.add(Part('legL', pm(masked(legL_img, m_legL2)), (180, 1150, 480, 1500),
               chain([(372, 1170), (370, 1352)], [bi['thighL'], bi['shinL'], bi['footL']], r=[10, 14]), 1))
    P.add(Part('body', pm(body), (0, 0, W, H), chain([(500, 1060)], [bi['root'], bi['skirt']], r=120, dirs_override=[(0, 1)]), 2, step=16))
    P.add(Part('armL', pm(masked(a, m_armL)), (80, 375, 400, 1045),
               chain([(330, 470), (240, 690), (212, 845)], [bi['root'], bi['armL_up'], bi['armL_lo'], bi['armL_hand']], r=[40, 20, 16]), 3))
    P.add(Part('armR', pm(masked(a, m_armR)), (590, 365, 880, 705),
               chain([(615, 420), (672, 622), (772, 565)], [bi['root'], bi['armR_up'], bi['armR_lo'], bi['armR_hand']], r=[34, 18, 16]), 4))
    P.add(Part('head', pm(masked(a, m_head)), (360, 30, 760, 415), chain([(545, 335)], [bi['root'], bi['head']], r=30, dirs_override=[(0, -1)]), 5))
    P.ground = (500, 1485)
    P.eyes = [dict(c=(497, 147), rx=36, ry=36, lid=(150, 186, 72), kind='lid'), dict(c=(636, 139), rx=29, ry=29, lid=(150, 186, 72), kind='lid')]
    P.mouth = dict(kind='frog', a=(447, 256), b=(676, 232), h=30)
    P.facing_src = 1
    P.legs = dict(L=dict(th='thighL', sh='shinL', ft='footL', H=(372, 1000), K=(372, 1170), A=(370, 1352)),
                  R=dict(th='thighR', sh='shinR', ft='footR', H=(606, 1000), K=(607, 1185), A=(612, 1372)))
    return P

def build_tommy():
    a = load('tommy'); H, W = a.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W]
    al = a[..., 3] > 0
    R_, G_, B_ = [a[..., i].astype(int) for i in range(3)]
    brown = (R_ > 90) & (R_ < 190) & (G_ > 60) & (G_ < 140) & (B_ < 100) & (R_ > B_ + 30)
    bones = [Bone('root', None, (520, 1470)), Bone('head', 'root', (520, 395)),
             Bone('armL_up', 'root', (300, 560)), Bone('armL_lo', 'armL_up', (210, 770)), Bone('armL_hand', 'armL_lo', (200, 860)),
             Bone('armR_up', 'root', (720, 560)), Bone('armR_lo', 'armR_up', (800, 770)), Bone('armR_hand', 'armR_lo', (835, 860)),
             Bone('thighL', 'root', (360, 1000)), Bone('shinL', 'thighL', (360, 1170)), Bone('footL', 'shinL', (355, 1350)),
             Bone('thighR', 'root', (655, 1000)), Bone('shinR', 'thighR', (655, 1175)), Bone('footR', 'shinR', (655, 1335)),
             Bone('tail1', 'root', (336, 955)), Bone('tail2', 'tail1', (270, 990))]
    P = Puppet('tommy', a, bones); bi = P.bi
    m_head = (yy < 430) & al
    head_only = m_head & (yy < 365)
    edgeL = lerpx(yy, [440, 560, 690, 960], [335, 362, 318, 320])
    edgeR = lerpx(yy, [440, 560, 690, 800, 960], [680, 672, 706, 716, 722])
    red = (R_ > 170) & (G_ < 120) & (B_ < 110)
    eR = np.array(edgeR[:, 0], float).copy(); eL = np.array(edgeL[:, 0], float).copy()
    for y in range(690, 960):
        rx = np.nonzero(red[y, 600:760])[0]
        if len(rx): eR[y] = max(eR[y], 600 + rx.max() + 7)
        lx = np.nonzero(red[y, 280:420])[0]
        if len(lx): eL[y] = min(eL[y], 280 + lx.min() - 7)
    edgeR = eR[:, None] * np.ones((1, W)); edgeL = eL[:, None] * np.ones((1, W))
    m_armR = main_comp(al & (xx > edgeR) & (yy > 430) & (yy < 960), (840, 880))
    m_armL = main_comp(al & (xx < edgeL) & (yy > 430) & (yy < 960), (200, 880))
    m_tail = poly(a.shape, [(340, 930), (346, 980), (300, 1012), (240, 1050), (185, 1050), (185, 995), (240, 985), (290, 955), (322, 930)]) & al & ~m_armL
    m_legL = al & (yy > 1252) & (xx < 480) & ~brown
    m_legR = al & (yy > 1262) & (xx > 540) & ~brown
    legL_img, m_legL2 = extend_up(a, m_legL, 1258, 1150, 300, 420)
    legR_img, m_legR2 = extend_up(a, m_legR, 1268, 1150, 595, 715)
    body = a.copy()
    body[..., 3] = (body[..., 3] * ~(head_only | m_armL | m_armR | m_legL | m_legR | m_tail)).astype(np.uint8)
    body = inpaint_holes(body, head_only)
    pm = premult
    P.add(Part('tail', pm(masked(a, m_tail)), (180, 925, 350, 1055), chain([(336, 955), (270, 990)], [bi['root'], bi['tail1'], bi['tail2']], r=[12, 18]), 0))
    P.add(Part('legL', pm(masked(legL_img, m_legL2)), (180, 1140, 440, 1485),
               chain([(360, 1170), (355, 1350)], [bi['thighL'], bi['shinL'], bi['footL']], r=[10, 14]), 1))
    P.add(Part('legR', pm(masked(legR_img, m_legR2)), (580, 1140, 860, 1475),
               chain([(655, 1175), (655, 1335)], [bi['thighR'], bi['shinR'], bi['footR']], r=[10, 14]), 1))
    P.add(Part('body', pm(body), (0, 0, W, H), rigid(bi['root']), 2, step=16))
    P.add(Part('armL', pm(masked(a, m_armL)), (120, 425, 370, 965),
               chain([(300, 560), (210, 770), (200, 860)], [bi['root'], bi['armL_up'], bi['armL_lo'], bi['armL_hand']], r=[40, 14, 8]), 3, step=5))
    P.add(Part('armR', pm(masked(a, m_armR)), (660, 425, 910, 965),
               chain([(720, 560), (800, 770), (835, 860)], [bi['root'], bi['armR_up'], bi['armR_lo'], bi['armR_hand']], r=[40, 14, 8]), 3, step=5))
    P.add(Part('head', pm(masked(a, m_head)), (260, 40, 760, 435), chain([(520, 395)], [bi['root'], bi['head']], r=28, dirs_override=[(0, -1)]), 5))
    P.ground = (520, 1472)
    P.eyes = [dict(c=(531, 227), rx=22, ry=22, lid=(32, 44, 66), kind='lid'), dict(c=(623, 214), rx=14, ry=15, lid=(244, 236, 212), kind='lid')]
    P.mouth = dict(c=(652, 352), w=62, h=26, patch=(245, 236, 210), prx=40, pry=17)
    P.facing_src = 1
    P.legs = dict(L=dict(th='thighL', sh='shinL', ft='footL', H=(360, 1000), K=(360, 1170), A=(355, 1350)),
                  R=dict(th='thighR', sh='shinR', ft='footR', H=(655, 1000), K=(655, 1175), A=(655, 1335)))
    return P

# ------------------------------------------------------------------ overlays (eyes / mouth) drawn with cairo in source coords
NAVY = (0.09, 0.16, 0.27)

def _ell(cx, x, y, rx, ry):
    cx.save(); cx.translate(x, y); cx.scale(rx, ry); cx.arc(0, 0, 1, 0, 2 * math.pi); cx.restore()

def draw_eyes(cx, P, blink):
    if blink <= 0.02: return
    for e in P.eyes:
        x, y = e['c']; rx, ry = e['rx'], e['ry']
        col = tuple(c / 255 for c in e['lid'])
        cx.save(); _ell(cx, x, y, rx * 1.08, ry * 1.12); cx.clip()
        yl = y - ry * 1.15 + 2.3 * ry * blink
        cx.rectangle(x - rx * 1.3, y - ry * 1.4, rx * 2.6, yl - (y - ry * 1.4)); cx.set_source_rgb(*col); cx.fill()
        cx.restore()
        if blink > 0.5:
            cx.move_to(x - rx * 1.05, y + ry * 0.05); cx.curve_to(x - rx * 0.4, y + ry * 0.55, x + rx * 0.4, y + ry * 0.55, x + rx * 1.05, y + ry * 0.05)
            cx.set_source_rgb(*NAVY); cx.set_line_width(max(3, rx * 0.12)); cx.set_line_cap(cairo.LINE_CAP_ROUND); cx.stroke()

MSHAPE = {  # w, h, round, teeth, tongue
    'X': (0, 0, 0, 0, 0), 'A': (0, 0, 0, 0, 0), 'B': (0.75, 0.28, 0, 1, 0), 'C': (0.85, 0.55, 0, 1, 1), 'D': (1.0, 0.9, 0, 1, 1),
    'E': (0.62, 0.55, 1, 0, 1), 'F': (0.42, 0.32, 1, 0, 0), 'G': (0.75, 0.2, 0, 1, 0), 'H': (0.8, 0.5, 0, 1, 1)}

def mouth_open(shape):
    return MSHAPE[shape] if isinstance(shape, str) else shape

def draw_mouth(cx, P, shape):
    w, h, rnd, teeth, tg = mouth_open(shape)
    if h < 0.04: return
    M = P.mouth
    inner = (0.36, 0.09, 0.12); tongue = (0.93, 0.45, 0.5)
    if M.get('kind') == 'frog':
        (ax, ay), (bx, by) = M['a'], M['b']
        mx, my = (ax + bx) / 2, (ay + by) / 2
        hw = (bx - ax) / 2 * (0.55 + 0.45 * w)
        ang = math.atan2(by - ay, bx - ax)
        hh = M['h'] * h * 1.25
        cx.save(); cx.translate(mx, my); cx.rotate(ang)
        def pth():
            cx.move_to(-hw, 0); cx.curve_to(-hw * 0.5, 2, hw * 0.5, 2, hw, 0)
            cx.curve_to(hw * 0.8, hh * 1.1, -hw * 0.8, hh * 1.1, -hw, 0); cx.close_path()
        pth(); cx.set_source_rgb(*inner); cx.fill()
        cx.save(); pth(); cx.clip()
        if tg: _ell(cx, hw * 0.1, hh * 0.95, hw * 0.45, hh * 0.38); cx.set_source_rgb(*tongue); cx.fill()
        cx.restore()
        pth(); cx.set_source_rgb(*NAVY); cx.set_line_width(5); cx.set_line_join(cairo.LINE_JOIN_ROUND); cx.stroke()
        cx.restore(); return
    x, y = M['c']; W_, H_ = M['w'], M['h']
    pc = tuple(c / 255 for c in M['patch'])
    _ell(cx, x, y + 2, M['prx'] * (0.7 + 0.3 * w), M['pry'] * (0.8 + 0.5 * h)); cx.set_source_rgb(*pc); cx.fill()
    hw = W_ * w / 2; hh = H_ * h
    up = hh * (0.35 if rnd else 0.1)
    def pth():
        cx.move_to(x - hw, y - hh * 0.2)
        cx.curve_to(x - hw * 0.4, y - hh * 0.2 - up, x + hw * 0.4, y - hh * 0.2 - up, x + hw, y - hh * 0.2)
        cx.curve_to(x + hw * 0.85, y + hh, x - hw * 0.85, y + hh, x - hw, y - hh * 0.2); cx.close_path()
    pth(); cx.set_source_rgb(*inner); cx.fill()
    cx.save(); pth(); cx.clip()
    if tg: _ell(cx, x + hw * 0.1, y + hh * 0.75, hw * 0.45, hh * 0.35); cx.set_source_rgb(*tongue); cx.fill()
    if teeth: cx.rectangle(x - hw, y - hh, hw * 2, hh * 0.95); cx.set_source_rgb(1, 0.98, 0.93); cx.fill()
    cx.restore()
    pth(); cx.set_source_rgb(*NAVY); cx.set_line_width(3.5); cx.set_line_join(cairo.LINE_JOIN_ROUND); cx.stroke()
