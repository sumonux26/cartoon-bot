"""Comic emotion marks drawn next to a character's head (anger vein, sweat, !, ?, sparkles, laugh, gloom)."""
import math
NAVY = (0.09, 0.16, 0.27)

def _pop(u):
    """pop-in scale with a small overshoot"""
    if u <= 0: return 0.0
    if u < 0.5: return 1.2 * u / 0.5
    if u < 1: return 1.2 - 0.2 * (u - 0.5) / 0.5
    return 1.0

def anger(cx, x, y, s, t, g):
    k = _pop(g) * (1 + 0.12 * math.sin(t * 14))
    cx.save(); cx.translate(x, y); cx.scale(s * k, s * k); cx.rotate(0.25)
    cx.set_line_cap(1); cx.set_line_join(1)
    for sx, sy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
        cx.move_to(sx * 7, sy * 30); cx.curve_to(sx * 7, sy * 12, sx * 12, sy * 7, sx * 30, sy * 7)
    cx.set_source_rgb(*NAVY); cx.set_line_width(16); cx.stroke_preserve()
    cx.set_source_rgb(0.93, 0.2, 0.2); cx.set_line_width(9); cx.stroke()
    cx.restore()

def sweat(cx, x, y, s, t, g, side=1):
    for i in range(2):
        ph = (t * 0.9 + i * 0.5) % 1.0
        dx = side * (10 + 18 * i); dy = 60 * ph
        a = g * (1 - ph)
        if a <= 0.02: continue
        cx.save(); cx.translate(x + dx * s, y + dy * s); cx.scale(s, s)
        cx.move_to(0, -18); cx.curve_to(12, 0, 12, 14, 0, 14); cx.curve_to(-12, 14, -12, 0, 0, -18); cx.close_path()
        cx.push_group()
        cx.set_source_rgb(0.55, 0.82, 1.0); cx.fill_preserve(); cx.set_source_rgb(*NAVY); cx.set_line_width(4); cx.stroke()
        cx.move_to(-4, 2); cx.line_to(-4, 7); cx.set_source_rgb(1, 1, 1); cx.set_line_width(3); cx.stroke()
        cx.pop_group_to_source(); cx.paint_with_alpha(a)
        cx.restore()

def exclaim(cx, x, y, s, t, g):
    k = _pop(min(1, g * 1.6))
    cx.save(); cx.translate(x, y); cx.scale(s * k, s * k)
    for ang in (-35, 0, 35):
        cx.save(); cx.rotate(math.radians(ang))
        cx.move_to(0, -18); cx.line_to(0, -52)
        cx.set_source_rgb(*NAVY); cx.set_line_width(9); cx.set_line_cap(1); cx.stroke()
        cx.restore()
    cx.restore()

def question(cx, x, y, s, t, g, txt_surf):
    if txt_surf is None: return
    surf, w, h = txt_surf
    for i, (dx, ph) in enumerate(((0, 0.0), (34, 0.4))):
        bob = 6 * math.sin(t * 3 + ph * 6)
        k = _pop(min(1, g * 1.5 - ph * 0.5)) * (0.8 if i else 1.0)
        if k <= 0: continue
        cx.save(); cx.translate(x + dx * s, y + bob * s); cx.scale(s * k, s * k); cx.rotate(0.2 * (1 if i else -1))
        cx.set_source_surface(surf, -w / 2, -h / 2); cx.paint_with_alpha(min(1, g * 1.4)); cx.restore()

def sparkle(cx, x, y, s, t, g):
    pts = ((0, 0, 1.0, 0.0), (40, 30, 0.7, 0.33), (-30, 40, 0.6, 0.66))
    for dx, dy, sz, ph in pts:
        tw = 0.6 + 0.4 * math.sin(t * 6 + ph * 6)
        k = _pop(min(1, g * 1.4)) * sz * tw
        if k <= 0.02: continue
        cx.save(); cx.translate(x + dx * s, y + dy * s); cx.scale(s * k, s * k)
        cx.move_to(0, -22)
        for i in range(4):
            a = i * math.pi / 2
            cx.curve_to(4 * math.sin(a + 0.8), -4 * math.cos(a + 0.8), 4 * math.sin(a + 0.8), -4 * math.cos(a + 0.8),
                        22 * math.sin(a + math.pi / 2), -22 * math.cos(a + math.pi / 2))
        cx.close_path()
        cx.set_source_rgb(1.0, 0.85, 0.25); cx.fill_preserve(); cx.set_source_rgb(*NAVY); cx.set_line_width(3.5); cx.stroke()
        cx.restore()

def laugh(cx, x, y, s, t, g, txt_surf):
    if txt_surf is None: return
    surf, w, h = txt_surf
    k = _pop(min(1, g * 1.5))
    wob = math.sin(t * 10) * 0.08
    cx.save(); cx.translate(x, y - 6 * s * abs(math.sin(t * 8))); cx.scale(s * k, s * k); cx.rotate(-0.15 + wob)
    cx.set_source_surface(surf, -w / 2, -h / 2); cx.paint_with_alpha(min(1, g * 1.4)); cx.restore()

def gloom(cx, x, y, s, t, g):
    cx.save(); cx.translate(x, y); cx.scale(s, s)
    for i in range(4):
        L = 40 + 10 * math.sin(t * 2 + i)
        cx.move_to(-30 + i * 20, -10); cx.line_to(-30 + i * 20, -10 + L * g)
    cx.set_source_rgba(0.25, 0.3, 0.55, 0.8 * g); cx.set_line_width(5); cx.set_line_cap(1); cx.stroke()
    cx.restore()

def speed_lines(cx, x, y, s, t, g, side=-1):
    """motion puffs behind a hopping/rushing character"""
    for i in range(3):
        cx.move_to(x + side * (60 + i * 6) * s, y + (i - 1) * 40 * s)
        cx.line_to(x + side * (110 + i * 6) * s, y + (i - 1) * 40 * s)
    cx.set_source_rgba(*NAVY, 0.7 * g); cx.set_line_width(5 * s); cx.set_line_cap(1); cx.stroke()
