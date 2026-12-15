"""Layered raster puppet rig: parts as skinned meshes (LBS), rendered with moderngl (EGL)."""
import math, numpy as np, cv2, moderngl, cairocffi as cairo

CTX = None
PROG = None

VS = '''
#version 330
in vec2 in_pos; in vec2 in_uv; in vec4 in_w; in vec4 in_b;
uniform mat3 B[32];
uniform mat3 view;
uniform vec2 canvas;
out vec2 uv;
void main(){
  vec3 p = vec3(in_pos, 1.0);
  vec3 q = in_w.x*(B[int(in_b.x)]*p) + in_w.y*(B[int(in_b.y)]*p) + in_w.z*(B[int(in_b.z)]*p) + in_w.w*(B[int(in_b.w)]*p);
  vec3 f = view*q;
  gl_Position = vec4(f.x/canvas.x*2.0-1.0, f.y/canvas.y*2.0-1.0, 0.0, 1.0);
  uv = in_uv;
}'''
FS = '''
#version 330
uniform sampler2D tex; in vec2 uv; out vec4 o;
void main(){ o = texture(tex, uv); }'''

def init():
    global CTX, PROG
    if CTX is None:
        CTX = moderngl.create_standalone_context(backend='egl')
        PROG = CTX.program(vertex_shader=VS, fragment_shader=FS)

def T(x, y):
    m = np.eye(3); m[0, 2] = x; m[1, 2] = y; return m

def R(deg, c=(0, 0)):
    r = math.radians(deg); co, si = math.cos(r), math.sin(r)
    return T(*c) @ np.array([[co, -si, 0], [si, co, 0], [0, 0, 1.]]) @ T(-c[0], -c[1])

def S(sx, sy, c=(0, 0)):
    return T(*c) @ np.diag([sx, sy, 1.]) @ T(-c[0], -c[1])

def ss(x):
    x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)

class Bone:
    def __init__(self, name, parent, pivot):
        self.name, self.parent, self.pivot = name, parent, np.array(pivot, float)

class Part:
    def __init__(self, name, tex_rgba, box, weights_fn, z, step=8):
        self.name, self.z = name, z
        x0, y0, x1, y1 = box
        self.box = box
        crop = tex_rgba[y0:y1, x0:x1].copy()
        self.crop = crop
        h, w = crop.shape[:2]
        xs = np.arange(0, w + step, step); ys = np.arange(0, h + step, step)
        xs = np.minimum(xs, w); ys = np.minimum(ys, h)
        nx, ny = len(xs), len(ys)
        gx, gy = np.meshgrid(xs, ys)
        pos = np.stack([gx.ravel() + x0, gy.ravel() + y0], 1).astype(np.float32)
        uv = np.stack([gx.ravel() / w, gy.ravel() / h], 1).astype(np.float32)
        wts, idx = weights_fn(pos)
        alpha = crop[..., 3]
        a_int = cv2.integral(( alpha > 2).astype(np.uint8))
        tris = []
        for j in range(ny - 1):
            for i in range(nx - 1):
                ax0, ax1 = max(0, xs[i] - 2), min(w, xs[i + 1] + 2); ay0, ay1 = max(0, ys[j] - 2), min(h, ys[j + 1] + 2)
                s = a_int[ay1, ax1] - a_int[ay0, ax1] - a_int[ay1, ax0] + a_int[ay0, ax0]
                if s > 0:
                    v0 = j * nx + i; v1 = v0 + 1; v2 = v0 + nx; v3 = v2 + 1
                    tris += [v0, v1, v2, v1, v3, v2]
        self.ntri = len(tris)
        vbo = np.concatenate([pos, uv, wts.astype(np.float32), idx.astype(np.float32)], 1).astype('f4')
        init()
        self.vbo = CTX.buffer(vbo.tobytes())
        self.ibo = CTX.buffer(np.array(tris, 'i4').tobytes())
        self.vao = CTX.vertex_array(PROG, [(self.vbo, '2f 2f 4f 4f', 'in_pos', 'in_uv', 'in_w', 'in_b')], self.ibo)
        self.tex = CTX.texture((w, h), 4, np.ascontiguousarray(crop).tobytes())
        self.tex.build_mipmaps(); self.tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR); self.tex.anisotropy = 4

def rigid(bi):
    def f(pos):
        n = len(pos); w = np.zeros((n, 4)); w[:, 0] = 1; idx = np.zeros((n, 4)); idx[:, 0] = bi; return w, idx
    return f

def chain(joints, bones, r=14, dirs_override=None):
    """joints J0..Jn-1 ; bones list length len(joints)+? : bones[0] before J0, bones[k+1] after Jk"""
    J = [np.array(j, float) for j in joints]
    dirs = []
    for k in range(len(J)):
        if len(J) == 1: dirs.append(np.array([0, 1.])); continue
        a = J[k + 1] - J[k] if k + 1 < len(J) else J[k] - J[k - 1]
        b = J[k] - J[k - 1] if k > 0 else a
        d = a / (np.linalg.norm(a) + 1e-9) + b / (np.linalg.norm(b) + 1e-9)
        dirs.append(d / (np.linalg.norm(d) + 1e-9))
    if dirs_override is not None:
        dirs = [np.array(d, float) / np.linalg.norm(d) for d in dirs_override]
    rr = r if isinstance(r, (list, tuple)) else [r] * len(J)
    def f(pos):
        n = len(pos); nb = len(bones)
        Wfull = np.zeros((n, nb)); acc = np.ones(n)
        for k in range(len(J)):
            s = ss((((pos - J[k]) @ dirs[k]) + rr[k]) / (2 * rr[k]))
            Wfull[:, k] = acc * (1 - s); acc = acc * s
        Wfull[:, len(J)] = acc
        order = np.argsort(-Wfull, 1)[:, :4]
        w = np.take_along_axis(Wfull, order, 1); w = w / w.sum(1, keepdims=True)
        idx = np.array(bones)[order]
        if idx.shape[1] < 4:
            pad = 4 - idx.shape[1]; idx = np.pad(idx, ((0, 0), (0, pad))); w = np.pad(w, ((0, 0), (0, pad)))
        return w, idx
    return f

class Puppet:
    def __init__(self, name, rgba, bones, rs=0.9):
        self.name, self.rgba, self.bones = name, rgba, bones
        self.H, self.W = rgba.shape[:2]
        self.rs = rs
        self.parts = []
        self.bi = {b.name: i for i, b in enumerate(bones)}
        init()
        # padding around the drawing so raised/stretched arms and legs never leave the canvas (were being cut off)
        self.px, self.pt, self.pb = int(self.W * 0.28), int(self.H * 0.30), int(self.H * 0.06)
        self.ox, self.oy = self.px * rs, self.pt * rs  # canvas offset of puppet origin (canvas px)
        self.fw, self.fh = int((self.W + 2 * self.px) * rs), int((self.H + self.pt + self.pb) * rs)
        self.fbo = CTX.simple_framebuffer((self.fw, self.fh), components=4)
    def add(self, part): self.parts.append(part); self.parts.sort(key=lambda p: p.z)
    def matrices(self, local, root):
        """local: dict bone name -> 3x3 local transform about its pivot (in parent space); root 3x3"""
        M = []
        for b in self.bones:
            P = root if b.parent is None else M[self.bi[b.parent]]
            L = local.get(b.name, np.eye(3))
            M.append(P @ T(*b.pivot) @ L @ T(*(-b.pivot)))
        return M
    def render(self, M):
        self.fbo.use(); self.fbo.clear(0, 0, 0, 0)
        CTX.enable(moderngl.BLEND); CTX.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
        arr = np.zeros((32, 3, 3), 'f4')
        for i, m in enumerate(M): arr[i] = m
        PROG['B'].write(np.ascontiguousarray(arr.transpose(0, 2, 1)).tobytes())
        view = np.array([[self.rs, 0, self.ox], [0, self.rs, self.oy], [0, 0, 1]], 'f4')
        PROG['view'].write(np.ascontiguousarray(view.T).tobytes())
        PROG['canvas'].value = (self.fw, self.fh)
        for p in self.parts:
            p.tex.use(0); p.vao.render()
        data = np.frombuffer(self.fbo.read(components=4, alignment=1), np.uint8).reshape(self.fh, self.fw, 4)
        return data  # rows: y from 0 at top because we map y up directly (gl y=0 bottom ↔ row 0)

def to_surface(rgba_premult):
    h, w = rgba_premult.shape[:2]
    bgra = np.ascontiguousarray(rgba_premult[..., [2, 1, 0, 3]])
    return cairo.ImageSurface.create_for_data(bytearray(bgra.tobytes()), cairo.FORMAT_ARGB32, w, h, w * 4)

def premult(rgba):
    out = rgba.astype(np.float32)
    out[..., :3] *= out[..., 3:4] / 255.0
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)

def ik2(H, K, A, target, bend=1):
    """two-bone IK in 2D; rest hip H, knee K, ankle A; returns (d0,d1) rotation deltas (deg)"""
    L1 = np.linalg.norm(K - H); L2 = np.linalg.norm(A - K)
    d = target - H; dist = min(np.linalg.norm(d), L1 + L2 - 0.5); dist = max(dist, abs(L1 - L2) + 0.5)
    base = math.atan2(d[1], d[0])
    ca = (L1 * L1 + dist * dist - L2 * L2) / (2 * L1 * dist)
    a = math.acos(max(-1, min(1, ca)))
    th = base - bend * a
    Kn = H + L1 * np.array([math.cos(th), math.sin(th)])
    rest_th = math.atan2(*(K - H)[::-1])
    d0 = math.degrees(th - rest_th)
    sh = math.atan2(*(target - Kn)[::-1]) if np.linalg.norm(target - Kn) > 1e-6 else th
    rest_sh = math.atan2(*(A - K)[::-1])
    d1 = math.degrees(sh - rest_sh) - d0
    return d0, d1
