"""Draws a `Scene` with OpenGL (ModernGL, off screen): the picture, and for each pixel what kind of thing it shows.

Simple shapes and the smooth human shapes from `people.npz` are placed many times. Each lamp casts soft shadows, drawn
once per scene, since nothing but fans and handles moves while the lights are on. A second pass darkens corners and
adds a glow around the lamps. The lamps stay at one dim blue level: fades, flicker and black are added to finished
pictures by plain code, never learned by the model.
"""
import math
import os
import sys

import moderngl
import numpy as np

from . import world as W

RES = (144, 256)
SS = 2                              # drawn at twice the size and averaged down
FOV = math.radians(75.0)            # across the picture
EYE, SEATED_EYE = 1.55, 1.18
KINDS = ["coach", "passenger", "man", "lookalike", "pole", "door", "bag", "fan", "window"]
K = {n: i for i, n in enumerate(KINDS)}
with np.load(os.path.join(os.path.dirname(__file__), "people.npz")) as _z:      # made by tools/make_people.py
    # "body/pose/part" -> triangles: position, normal and either one tone or a colour of their own
    OWN = {k for k in _z.files if _z[k].ndim == 2 and _z[k].shape[1] == 9}
    PEOPLE = {k: _z[k].astype("f4") if _z[k].shape[1] == 9 else np.repeat(_z[k].astype("f4"), [1] * 6 + [3], 1) for k in _z.files if _z[k].ndim == 2}
    HIPS = {k[:-3]: _z[k] for k in _z.files if k.endswith("/hip")}
BOX, CYL, RND, SOFT = 0, 1, 2, 3
SHAPE = {n: 4 + i for i, n in enumerate(PEOPLE)}
PLAIN, WALL, FLOOR, CEIL, METAL, BENCH, GLASS, LAMP, NIGHT, CLOTH, SKINNY, PLASTIC, HAIR, SHIRT, CHECK, WET = range(16)
LAMP_Z, LAMP_Y, TILE = 0.57, 2.45, 512      # a lamp each side of every bay, and the size of its shadow picture
SKIN = [(0.62, 0.385, 0.245), (0.52, 0.305, 0.18), (0.43, 0.24, 0.135), (0.33, 0.175, 0.098)]
TROUSERS = [(0.05, 0.05, 0.07), (0.13, 0.14, 0.19), (0.17, 0.13, 0.09)]

VERT = """
#version 330
uniform mat4 vp;
in vec3 pos; in vec3 nrm; in vec3 tone;
in vec4 m0; in vec4 m1; in vec4 m2; in vec4 col; in vec2 what;
out vec3 wp; out vec3 n; out vec3 lp; out vec3 c; flat out int mat; flat out int kind;
void main() {
    vec4 p = vec4(pos, 1.0);
    wp = vec3(dot(m0, p), dot(m1, p), dot(m2, p));
    mat3 R = transpose(mat3(m0.xyz, m1.xyz, m2.xyz));
    vec3 s2 = vec3(dot(R[0], R[0]), dot(R[1], R[1]), dot(R[2], R[2]));
    n = R * (nrm / s2);
    lp = pos; c = col.rgb * tone; mat = int(what.x + .5); kind = int(what.y + .5);
    gl_Position = vp * vec4(wp, 1.0);
}
"""

SHADOW_VERT = """
#version 330
uniform mat4 vp;
in vec3 pos; in vec4 m0; in vec4 m1; in vec4 m2;
void main() { vec4 p = vec4(pos, 1.); gl_Position = vp * vec4(dot(m0, p), dot(m1, p), dot(m2, p), 1.); }
"""

FRAG = """
#version 330
uniform vec3 eye; uniform float lamps[9]; uniform float t; uniform float seed;
uniform sampler2DShadow shade; uniform mat4 lampvp[18];
in vec3 wp; in vec3 n; in vec3 lp; in vec3 c; flat in int mat; flat in int kind;
layout(location = 0) out vec4 rgb;
layout(location = 1) out vec4 what;
float h1(float x) { return fract(sin(x * 127.1 + seed) * 43758.5453); }
float h2(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7)) + seed) * 43758.5453); }
float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p); f = f * f * (3. - 2. * f);
    return mix(mix(h2(i), h2(i + vec2(1, 0)), f.x), mix(h2(i + vec2(0, 1)), h2(i + vec2(1, 1)), f.x), f.y);
}
vec3 night(vec2 p, float dirt) {
    // darkness outside, lamps going past, rain running back along the glass
    float x = p.x - t * 9.0, cell = floor(x / 7.0), fx = fract(x / 7.0) * 7.0;
    float on = step(.45, h1(cell)), y0 = 1.15 + .5 * h1(cell + 9.);
    float d = length(vec2((fx - 3.5) * .45, p.y - y0));
    vec3 o = vec3(.004, .007, .014) + on * mix(vec3(1., .62, .25), vec3(.6, .8, 1.), step(.6, h1(cell + 3.))) * .16 * exp(-d * d * 14.);
    for (int j = 0; j < 2; j++) {                               // water: thin runs that waver, broken into drops
        float w = j == 0 ? 26. : 47., sp = j == 0 ? 1.5 : 2.6;
        float u = p.x * w + p.y * 7. + 1.6 * noise(vec2(p.x * 9., p.y * 6. + float(j) * 7.));
        float id = floor(u), fu = fract(u) - .5, v = p.y * 2.2 + t * sp * (.6 + .8 * h1(id + 31. * float(j))) + h1(id) * 9.;
        float on2 = step(.74, h2(vec2(id, floor(v)))), tail = fract(v);
        o += on2 * smoothstep(.42, .08, abs(fu)) * smoothstep(.0, .12, tail) * (1. - tail) * vec3(.020, .030, .044) * (j == 0 ? 1. : .6);
    }
    o += vec3(.007, .010, .014) * smoothstep(.72, .95, noise(p * 70.));
    return o + dirt * vec3(.010, .013, .015) * (.3 + .7 * noise(p * 5.));
}
float lit(int i, vec3 p) {
    // how much of lamp i this point sees: four soft samples, turned a quarter step between neighbouring pixels
    vec4 q = lampvp[i] * vec4(p, 1.);
    if (q.w < .06) return 1.;
    vec3 s = q.xyz / q.w * .5 + .5;
    if (any(lessThan(s.xy, vec2(.01))) || any(greaterThan(s.xy, vec2(.99)))) return .7;
    vec2 cell = vec2(i % 6, i / 6), px = mod(floor(gl_FragCoord.xy), 2.);
    float a = (px.x + 2. * px.y) * .3927, v = 0.;
    for (int k = 0; k < 4; k++, a += 1.5708)
        v += texture(shade, vec3((cell + clamp(s.xy + vec2(cos(a), sin(a)) * (.0035 + .0035 * float(k % 2)), .003, .997)) / vec2(6., 3.), s.z));
    return v * .25;
}
vec3 mirror(vec3 p, vec3 d, float blur) {
    // the lamps as seen in a shiny surface
    if (d.y < .03) return vec3(0);
    vec3 h = p + d * ((2.53 - p.y) / d.y);
    float i = clamp(floor((h.x + 9.) / 2.), 0., 8.), w = blur * length(h - p) + .02;
    float ax = max(abs(h.x + 8. - 2. * i) - .45, 0.), az = max(abs(abs(h.z) - .57) - .05, 0.);
    return vec3(.45, .72, 1.) * lamps[int(i)] * exp(-(ax * ax + az * az) / (w * w)) * .05 / (.05 + w) * step(abs(h.x), 9.2);
}
void main() {
    vec3 N = normalize(n), a = c; float spec = 0., gloss = 24., wrap = 0.;
    vec3 V = normalize(eye - wp);
    if (dot(N, V) < 0.) N = -N;
    what = vec4(float(kind) / 255., 0, 0, 1);
    if (mat == 7) { rgb = vec4(c, 1); return; }
    if (mat == 6 || mat == 8) {
        vec3 o = mat == 6 ? night(wp.xy, 1.) : night(wp.xy * vec2(.6, 1.), 0.);
        if (mat == 6) o += mirror(wp, reflect(-V, N), .05) * (.05 + .5 * pow(1. - max(dot(N, V), 0.), 4.));
        rgb = vec4(o, 1); return;
    }
    if (mat == 1) {
        float g = noise(wp.xy * vec2(1.5, 3.)) * .5 + noise(wp.xy * 7.) * .3;
        a = mix(c, c * vec3(.55, .48, .40), smoothstep(.25, .70, g) * .85);
        a *= 1. - .45 * smoothstep(.55, .9, noise(vec2(wp.x * 9., wp.y * .8)));     // water stains running down
        a = mix(a, a * .45, smoothstep(.5, .0, wp.y) * .7);
        float rust = smoothstep(.66, .90, noise(wp.xy * vec2(5., 2.2) + 11.) * .7 + noise(wp.xy * 19.) * .3 + .25 * smoothstep(.45, .0, wp.y));
        a = mix(a, vec3(.13, .055, .025), rust * .65);
        a *= 1. - .45 * smoothstep(.55, .8, noise(vec2(wp.x * 2.3 + 5., wp.y * 2.8))) * smoothstep(1.9, 1.2, wp.y);      // hands and shoulders
        if (abs(wp.y - 1.0) < .02) a *= .45;
        if (abs(fract(wp.x + .5) - .5) < .008) a *= .55;                            // joints between panels
        spec = .12;
    } else if (mat == 2) {
        float rib = smoothstep(.35, .5, abs(fract(wp.z * 6.) - .5));
        a = c * (.7 + .3 * rib) * (.55 + .65 * noise(wp.xz * 2.5));
        float wet = smoothstep(.36, .62, noise(wp.xz * vec2(1.1, 1.9)));
        a = mix(a, vec3(.075, .058, .042), .55 * smoothstep(.4, .8, noise(wp.xz * 4. + 7.)));
        a *= 1. - .45 * wet; spec = .12 + .75 * wet; gloss = 60.;
    } else if (mat == 3) {
        a = c * (.70 + .40 * noise(wp.xz * 2.)) * mix(vec3(1.), vec3(.55, .45, .34), smoothstep(.5, .85, noise(wp.xz * 1.1 + 3.))); if (fract(wp.x) < .03) a *= .5;
        if (abs(fract(wp.z * 2.5) - .5) < .03) a *= .75;
    } else if (mat == 4) {
        float r = smoothstep(.55, .8, noise(vec2(wp.x * 23. + wp.z * 31., wp.y * 13.)));
        a = mix(c * .8, vec3(.16, .08, .045), r * .75); spec = .7 * (1. - .85 * r); gloss = 40.;
    }
    else if (mat == 5) {
        vec2 q = vec2(wp.z, wp.x + wp.y);
        a = c * (.70 + .45 * noise(q * 5.));
        a = mix(a, vec3(.17, .16, .14), .55 * smoothstep(.62, .85, noise(q * vec2(6., 9.) + 2.)));                      // worn through
        a *= 1. - .5 * smoothstep(.6, .85, noise(q * 3.1 + 8.));                                                        // stains
        spec = .28; gloss = 18.;
    }
    else if (mat == 9 || mat >= 13) {
        // folds, and for shirts the strip and buttons down the front
        vec2 q = vec2(lp.z * 13. + lp.y * 5., lp.y * 9. - lp.x * 7.);
        float f0 = noise(q); vec2 g = vec2(noise(q + vec2(.35, 0.)) - f0, noise(q + vec2(0., .35)) - f0);
        N = normalize(N + .75 * (g.x * vec3(0., 0., 1.) + g.y * vec3(0., 1., 0.)));
        a *= .84 + .28 * f0; wrap = .15; spec = .03;
        if (mat == 15) {                                                            // damp: darker and clinging in places, a dull shine
            float w = smoothstep(.42, .72, noise(vec2(lp.z * 9. + 4., lp.y * 5.)) + .30 * smoothstep(1.15, 1.40, lp.y));
            a = mix(a, a * vec3(.66, .60, .55), .75 * w); spec = .05 + .22 * w; gloss = 16.;
        }
        if (mat == 14) {                                                            // a checked shirt
            vec2 b = step(.62, fract(vec2(lp.z, lp.y) * 17.));
            a *= 1. - .30 * (b.x + b.y);
        }
        if ((mat == 13 || mat == 14) && lp.y > .3 && abs(lp.z) < .03) {
            a *= 1. - .30 * smoothstep(.004, .001, abs(abs(lp.z) - .016));
            a *= 1. - .5 * smoothstep(.007, .004, length(vec2(lp.z, (fract(lp.y / .09) - .5) * .09)));
        }
    } else if (mat == 10) { a *= vec3(1.05, 1., .98); spec = .16; gloss = 14.; wrap = .2; }
    else if (mat == 12) { a *= .6 + 1.1 * noise(vec2(lp.z * 130., lp.x * 22. + lp.y * 22.)); spec = .05; gloss = 8.; }
    else if (mat == 11) {
        vec2 q = lp.xy * 9. + lp.z * 6.; float f0 = noise(q);
        N = normalize(N + .8 * vec3(noise(q + .4) - f0, noise(q - .4) - f0, noise(q.yx) - f0));
        spec = .7; gloss = 30.; wrap = .4;
    }
    vec3 L = vec3(0), sp = vec3(0); float near = 0.;
    for (int i = 0; i < 18; i++) {
        vec3 d = vec3(-8. + 2. * float(i / 2), 2.45, i % 2 == 0 ? -.57 : .57) - wp; float r2 = dot(d, d); d /= sqrt(r2);
        float k = .5 * lamps[i / 2] / (.35 + r2 * sqrt(r2) * .50);
        near += k;
        if (k < .004) continue;
        float f = max((dot(N, d) + wrap) / (1. + wrap), 0.);
        float v = lit(i, wp + N * .035 + d * .02);
        L += k * v * f; sp += k * v * pow(max(dot(N, normalize(d + V)), 0.), gloss);
    }
    // direct light, then what bounces off walls and floor: weaker low down, where the seats block it
    vec3 tint = mat == 10 ? vec3(.46, .62, .90) : vec3(.34, .60, 1.);
    float bounce = near * mix(.03, .10, smoothstep(0., 1.4, wp.y)) * (.75 + .25 * N.y);
    vec3 o = a * (tint * (L * .92 + bounce) + vec3(.005, .008, .015)) + spec * sp * vec3(.5, .75, 1.) * .8;
    if (mat == 2 || mat == 4) o += mirror(wp, reflect(-V, N), mat == 2 ? .16 : .3) * spec * (.06 + .5 * pow(1. - max(dot(N, V), 0.), 3.));
    float far = length(eye - wp);
    o = mix(vec3(.006, .011, .020), o, exp(-max(far - 2.5, 0.) * .11));             // damp air
    rgb = vec4(o, 1);
}
"""

POST_VERT = """
#version 330
out vec2 uv;
void main() { uv = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); gl_Position = vec4(uv * 2. - 1., 0., 1.); }
"""

POST_FRAG = """
#version 330
uniform sampler2D pic; uniform sampler2D dep; uniform vec2 lens;       // lens: half width and half height at 1 m
in vec2 uv; out vec4 rgb;
float dist(vec2 q) { float z = texture(dep, q).r * 2. - 1.; return 2. * 40. * .05 / (40.05 - z * 39.95); }
vec3 at(vec2 q) { float d = dist(q); return vec3((q * 2. - 1.) * lens * d, d); }
void main() {
    // corners and contacts are darker: each finished pixel averages four turns of eight samples
    vec3 p = at(uv), dx = dFdx(p), dy = dFdy(p), N = normalize(cross(dx, dy));
    if (N.z > 0.) N = -N;
    vec2 px = mod(floor(gl_FragCoord.xy), 2.);
    float occ = 0., a = (px.x + 2. * px.y) * .19635;
    for (int i = 0; i < 8; i++, a += .7854) {
        float r = .20 * (.25 + .75 * float((i * 3) % 8) / 7.);
        vec3 v = at(uv + vec2(cos(a), sin(a)) * r / (2. * lens * p.z)) - p;
        float l = length(v);
        occ += max(dot(v / (l + 1e-4), N) - .15, 0.) * smoothstep(.45, .10, l);
    }
    vec3 o = texture(pic, uv).rgb * (1. - min(occ / 8. * 1.7, .75));
    o += (textureLod(pic, uv, 3.).rgb * .05 + textureLod(pic, uv, 4.).rgb * .05 + textureLod(pic, uv, 5.).rgb * .05);
    o *= .72;
    o = o * (2.51 * o + .03) / (o * (2.43 * o + .59) + .14);
    rgb = vec4(pow(clamp(o, 0., 1.), vec3(1. / 2.2)), 1);
}
"""


# ---- shapes: unit size, centred on the origin (the cylinder stands along y)

def _box():
    v = []
    for ax in range(3):
        for s in (-1, 1):
            u, w = (ax + 1) % 3, (ax + 2) % 3
            q = []
            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, -1), (1, 1), (-1, 1)):
                p = [0, 0, 0]; p[ax], p[u], p[w] = s * .5, a * .5, b * .5
                m = [0, 0, 0]; m[ax] = s
                q.append(p + m)
            v += q
    return np.array(v, "f4")


def _cyl(k=12):
    v = []
    for i in range(k):
        a, b = 2 * math.pi * i / k, 2 * math.pi * (i + 1) / k
        A, B = (math.cos(a), 0, math.sin(a)), (math.cos(b), 0, math.sin(b))
        p = lambda n, y: [n[0] * .5, y, n[2] * .5, *n]
        v += [p(A, -.5), p(B, -.5), p(B, .5), p(A, -.5), p(B, .5), p(A, .5)]
        for y in (-.5, .5):
            up = [0, 2 * y, 0]
            v += [[0, y, 0, *up], [A[0] * .5, y, A[2] * .5, *up], [B[0] * .5, y, B[2] * .5, *up]]
    return np.array(v, "f4")


def _rounded(e=0.55, k=10):
    """A box with soft corners (a superellipsoid): heads, limbs, bags."""
    f = lambda c: math.copysign(abs(c) ** e, c)
    g = lambda c: math.copysign(abs(c) ** (2 - e), c)
    def at(i, j):
        u, w = -math.pi / 2 + math.pi * i / k, 2 * math.pi * j / (2 * k)
        p = [f(math.cos(u)) * f(math.cos(w)) * .5, f(math.sin(u)) * .5, f(math.cos(u)) * f(math.sin(w)) * .5]
        m = np.array([g(math.cos(u)) * g(math.cos(w)), g(math.sin(u)), g(math.cos(u)) * g(math.sin(w))])
        return p + list(m / (np.linalg.norm(m) + 1e-9))
    v = []
    for i in range(k):
        for j in range(2 * k):
            a, b, c, d = at(i, j), at(i, j + 1), at(i + 1, j + 1), at(i + 1, j)
            v += [a, b, c, a, c, d]
    return np.array(v, "f4")


# ---- small matrix helpers (4x4, column vectors)

def T(x, y, z):
    m = np.eye(4); m[:3, 3] = x, y, z; return m


def Ry(a):                          # turns +x towards +z, like the yaw used everywhere
    c, s = math.cos(a), math.sin(a); m = np.eye(4); m[0, 0] = m[2, 2] = c; m[0, 2] = -s; m[2, 0] = s; return m


def Rz(a):
    c, s = math.cos(a), math.sin(a); m = np.eye(4); m[0, 0] = m[1, 1] = c; m[0, 1] = -s; m[1, 0] = s; return m


def Rx(a):
    c, s = math.cos(a), math.sin(a); m = np.eye(4); m[1, 1] = m[2, 2] = c; m[1, 2] = -s; m[2, 1] = s; return m


def S(x, y, z):
    return np.diag([x, y, z, 1.0])


class Parts:
    """Collects placed shapes: 18 numbers each (a 3x4 matrix, a colour, the material and the kind)."""

    def __init__(self):
        self.rows = [[] for _ in range(4 + len(SHAPE))]

    def add(self, shape, m, col, mat=PLAIN, kind=0):
        self.rows[shape].append(np.concatenate((m[:3].ravel(), (*col, 1.0), (mat, kind))))

    def box(self, x0, x1, y0, y1, z0, z1, col, mat=PLAIN, kind=0):
        self.add(BOX, T((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2) @ S(x1 - x0, y1 - y0, z1 - z0), col, mat, kind)

    def soft(self, x0, x1, y0, y1, z0, z1, col, mat=PLAIN, kind=0):
        self.add(SOFT, T((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2) @ S(x1 - x0, y1 - y0, z1 - z0), col, mat, kind)

    def arrays(self):
        return [np.array(r, "f4").reshape(-1, 18) for r in self.rows]


CREAM, BLUE, STEEL = (0.46, 0.47, 0.40), (0.07, 0.17, 0.30), (0.45, 0.47, 0.50)


def coach_parts():
    """The parts of the coach that never move."""
    p, H, Z, X = Parts(), W.HEIGHT, W.HALF_W, W.LENGTH / 2
    p.box(-X, X, -.05, 0, -Z, Z, (.16, .15, .14), FLOOR)
    p.box(-X, X, H, H + .05, -Z, Z, (.42, .43, .40), CEIL)
    for s in (-1, 1):
        p.box(s * X - .03, s * X + .03, 0, H, -Z, Z, CREAM, WALL)
        p.box(s * X - s * .06, s * X - s * .03, 0, 2.05, -.42, .42, (.13, .20, .28), WALL)      # end door, always shut
        p.box(-X, X, 2.08, H, s * Z - .03, s * Z + .03, CREAM, WALL)
        for b in range(W.BAYS):
            x = W.BAY_X[b]
            if b in W.DOOR_BAYS:
                for e in (-1, 1):
                    a, c = sorted((x + e * .72, x + e * 1.0))
                    p.box(a, c, 0, 2.08, s * Z - .03, s * Z + .03, CREAM, WALL)
                    p.add(CYL, T(x + e * .97, H / 2, s * .50) @ S(.045, H, .045), STEEL, METAL, K["pole"])
                p.box(x - .72, x + .72, -.02, 2.08, s * (Z + .10), s * (Z + .12), (0, 0, 0), NIGHT, K["window"])
                continue
            p.box(x - 1, x + 1, 0, .98, s * Z - .03, s * Z + .03, CREAM, WALL)
            p.box(x - 1, x + 1, 1.78, 2.08, s * Z - .03, s * Z + .03, CREAM, WALL)
            for a, c in ((x - 1, x - .82), (x - .08, x + .08), (x + .82, x + 1)):
                p.box(a, c, .98, 1.78, s * Z - .03, s * Z + .03, CREAM, WALL)
            for a, c in ((x - .82, x - .08), (x + .08, x + .82)):
                p.box(a, c, .98, 1.78, s * (Z + .01), s * (Z + .03), (0, 0, 0), GLASS, K["window"])
                for y in (1.18, 1.38, 1.58):
                    p.box(a, c, y - .012, y + .012, s * (Z - .05), s * (Z - .03), (.20, .21, .22), METAL, K["window"])
            for i in range(4):                                                                  # the luggage rack
                p.add(CYL, T(x, 1.90 + .012 * i, s * (Z - .06 - .10 * i)) @ Rz(math.pi / 2) @ S(.022, 1.96, .022), STEEL, METAL)
            for e in (-.94, .94):
                p.box(x + e - .012, x + e + .012, 1.86, 1.90, *sorted((s * Z, s * (Z - .38))), (.20, .21, .22), METAL)
            for e in (-1, 1):                                                                   # two benches a side
                a, c = sorted((x + e * .50, x + e * .92))
                z0, z1 = sorted((s * .40, s * (Z - .03)))
                p.soft(a, c, .37, .455, z0, z1, BLUE, BENCH)
                a, c = sorted((x + e * .93, x + e * .99))
                p.soft(a, c, .30, .70, z0, z1, BLUE, BENCH)
                p.soft(a, c, .71, 1.09, z0, z1, BLUE, BENCH)
                p.box(*sorted((x + e * .55, x + e * .60)), 0, .38, *sorted((s * .44, s * .48)), (.12, .12, .13), METAL)
                p.add(CYL, T(x + e * .96, 1.45, s * .42) @ S(.04, 2.3, .04), STEEL, METAL, K["pole"])
        p.add(CYL, T(0, 2.12, s * .42) @ Rz(math.pi / 2) @ S(.035, W.LENGTH, .035), STEEL, METAL, K["pole"])
    return p.arrays()


def lamp_parts(sc):
    p = Parts()
    for x, l in zip(W.BAY_X, sc.lamps):
        g = 0.12 + 0.80 * min(l, 1.0)
        for s in (-1, 1):
            p.box(x - .50, x + .50, W.HEIGHT - .05, W.HEIGHT, s * LAMP_Z - .08, s * LAMP_Z + .08, (.30, .31, .30), PLAIN)
            p.box(x - .45, x + .45, W.HEIGHT - .08, W.HEIGHT - .05, s * LAMP_Z - .05, s * LAMP_Z + .05, (g * .62, g * .84, g), LAMP)
    return p


ACCENT = {"white": (.20, .05, .08), "red": (.55, .42, .20), "yellow": (.20, .30, .18), "green": (.50, .36, .12),
          "blue": (.55, .50, .42), "orange": (.18, .10, .22), "maroon": (.52, .40, .22), "grey": (.40, .12, .16)}
PALE = (.46, .44, .38)


def body_of(q):
    """Which of the made bodies this person has. Women (long hair) wear a kurta, a salwar kameez or a saree."""
    if q.kind != "passenger":
        return "man"
    if q.long_hair:
        return "f3" if q.trousers == 2 and q.shape == 1 else f"f{q.shape}"
    return ("m1", "m4", "m3")[q.trousers] if q.shape == 1 else f"m{q.shape}"


def person_parts(p, q):
    """One person. Upper and lower body are placed apart, so that someone seated can be turned towards the player."""
    k, who = {"man": K["man"], "lookalike": K["lookalike"]}.get(q.kind, K["passenger"]), body_of(q)
    name = f"{who}/{'stand' if q.standing else 'slump' if q.slumped and q.kind == 'passenger' else 'sit'}/"
    low = T(q.x, 0, q.z) @ Ry(q.yaw if q.standing else W.SEATS[q.seat].yaw)
    h = HIPS[name]
    up = low @ T(h[0], 0, h[2]) @ Ry(0 if q.standing else q.yaw - W.SEATS[q.seat].yaw) @ T(-h[0], 0, -h[2])
    main, other = W.SHIRTS[q.shirt], ACCENT[q.shirt]
    saree = who in ("f2", "f3")
    legs = PALE if who in ("m3", "m4") else other if who == "f1" else TROUSERS[q.trousers]
    hair = (.17, .165, .16) if who[1] == "3" else (.014, .012, .011)
    for part, m, c, mat in (("legs", low, legs, CLOTH), ("dark", low, (.045, .030, .022), SKINNY), ("skirt", low, main, CLOTH),
                            ("shirt", up, other if saree else main, CHECK if who == "m0" else SHIRT if who[0] == "m" else CLOTH),
                            ("wrap", up, main if saree else other, CLOTH), ("skin", up, SKIN[q.skin], SKINNY), ("hair", up, hair, HAIR),
                            ("eye", up, (.62, .60, .56), SKINNY)):
        if name + part in OWN:                                            # painted already: the man
            c, mat = (1.1, 1.14, 1.16) if part == "skin" else (1, 1, 1), WET if part == "shirt" else mat
        if name + part in SHAPE:
            p.add(SHAPE[name + part], m, c, mat, k)


def bag_parts(p, b):
    k, m = K["bag"], T(b.x, b.y, b.z)
    if b.shape == 3 and "bag/his/bag" in SHAPE:                           # his: thin pale plastic with handles
        p.add(SHAPE["bag/his/bag"], m @ Ry(math.pi / 2), (.85, .87, .84), PLASTIC, k)
        return
    if b.shape == 3:                                                      # pale plastic, tied at the top
        p.add(RND, m @ T(0, .13, 0) @ S(.27, .27, .20), (.66, .68, .64), PLASTIC, k)
        p.add(RND, m @ T(0, .27, 0) @ S(.12, .12, .09), (.66, .68, .64), PLASTIC, k)
        for s in (-1, 1):
            p.add(RND, m @ T(s * .035, .35, 0) @ Rz(s * .35) @ S(.03, .12, .05), (.66, .68, .64), PLASTIC, k)
        return
    sh, size = ((RND, (.24, .42, .34)), (RND, (.18, .26, .34)), (BOX, (.32, .26, .40)))[b.shape]
    p.add(sh, m @ T(0, size[1] / 2, 0) @ S(*size), W.BAG_COLOURS[b.colour], CLOTH, k)


def scene_parts(sc):
    p = lamp_parts(sc)
    for q in sc.people:
        person_parts(p, q)
    for b in sc.bags:
        bag_parts(p, b)
    for i, b in enumerate(W.DOOR_BAYS):
        x, o = W.BAY_X[b], sc.doors[i] * .68
        for s in (-1, 1):
            for e in (-1, 1):                                             # two leaves that slide behind the wall
                a, c = sorted((x + e * o, x + e * (o + .72)))
                z0, z1 = sorted((s * (W.HALF_W + .035), s * (W.HALF_W + .07)))
                p.box(a, c, 0, 2.08, z0, z1, (.13, .24, .34), WALL, K["door"])
                p.box(x + e * (o + .20) if e > 0 else x - o - .52, x + o + .52 if e > 0 else x - o - .20, 1.15, 1.70,
                      *sorted((s * (W.HALF_W + .025), s * (W.HALF_W + .035))), (0, 0, 0), GLASS, K["window"])
    return p.arrays()


def moving_parts(fan, swing):
    p = Parts()
    for b in W.SEAT_BAYS:
        c = T(W.BAY_X[b] + (.0), W.HEIGHT - .22, 0)
        p.add(CYL, c @ T(0, .11, 0) @ S(.05, .22, .05), (.10, .10, .11), METAL, K["fan"])
        p.add(CYL, c @ S(.20, .10, .20), (.13, .13, .14), PLAIN, K["fan"])
        for j in range(3):
            p.add(BOX, c @ Ry(fan + j * 2 * math.pi / 3) @ T(.30, 0, 0) @ Rx(.25) @ S(.44, .015, .17), (.24, .23, .20), PLAIN, K["fan"])
    for i in range(24):
        x, s = -8.4 + i * .73, (-1, 1)[i % 2]
        m = T(x, 2.12, s * .42) @ Rz(swing * (1 + .25 * math.sin(i * 2.4)))
        p.add(BOX, m @ T(0, -.13, 0) @ S(.025, .26, .012), (.30, .29, .25), PLAIN, K["pole"])
        for a, y, w, h in ((-.06, -.32, .02, .13), (.06, -.32, .02, .13), (0, -.385, .14, .02), (0, -.26, .14, .02)):
            p.add(BOX, m @ T(a, y, 0) @ S(w, h, .02), (.62, .62, .58), PLAIN, K["pole"])
    return p.arrays()


def view_matrix(x, y, z, yaw, pitch):
    f = np.array([math.cos(yaw) * math.cos(pitch), math.sin(pitch), math.sin(yaw) * math.cos(pitch)])
    r = np.array([-math.sin(yaw), 0, math.cos(yaw)])
    u = np.cross(r, f)
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3] = r, u, -f
    m[:3, 3] = -m[:3, :3] @ np.array([x, y, z])
    return m


def projection(near=0.05, far=40.0):
    fx = 1 / math.tan(FOV / 2)
    m = np.zeros((4, 4))
    m[0, 0], m[1, 1] = fx, fx * RES[1] / RES[0]
    m[2, 2], m[2, 3], m[3, 2] = (far + near) / (near - far), 2 * far * near / (near - far), -1
    return m


def lamp_matrices():
    """How each lamp looks down on the coach, for its shadow picture: a very wide view, lamps in order of bay then side."""
    near, far, wide = .05, 12.0, math.tan(math.radians(76))
    P = np.zeros((4, 4))
    P[0, 0] = P[1, 1] = 1 / wide
    P[2, 2], P[2, 3], P[3, 2] = (far + near) / (near - far), 2 * far * near / (near - far), -1
    down = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])        # looks along -y
    return [P @ down @ T(-x, -LAMP_Y, -s * LAMP_Z) for x in W.BAY_X for s in (-1, 1)]


class Renderer:
    def __init__(self):
        kw = {} if sys.platform == "win32" else {"backend": "egl"}
        self.gl = g = moderngl.create_context(standalone=True, **kw)
        self.prog = g.program(vertex_shader=VERT, fragment_shader=FRAG)
        self.post = g.program(vertex_shader=POST_VERT, fragment_shader=POST_FRAG)
        self.dark = g.program(vertex_shader=SHADOW_VERT, fragment_shader="#version 330\nvoid main() {}")
        self.size = (RES[1] * SS, RES[0] * SS)
        self.col, self.what, self.dep = g.texture(self.size, 4, dtype="f2"), g.texture(self.size, 4), g.depth_texture(self.size)
        self.col.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        self.col.repeat_x = self.col.repeat_y = self.dep.repeat_x = self.dep.repeat_y = False
        self.dep.compare_func = ""; self.dep.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.fbo = g.framebuffer([self.col, self.what], self.dep)
        self.out = g.texture(self.size, 4)
        self.last = g.framebuffer([self.out])
        self.screen = g.vertex_array(self.post, [])
        self.shade = g.depth_texture((6 * TILE, 3 * TILE))
        self.shade.compare_func = "<="; self.shade.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.shade_fbo = g.framebuffer(depth_attachment=self.shade)
        shp = [np.pad(a, ((0, 0), (0, 3)), constant_values=1) for a in (_box(), _cyl(), _rounded(), _rounded(.22))] + list(PEOPLE.values())
        self.vb = [g.buffer(s.tobytes()) for s in shp]
        self.nv = [len(s) for s in shp]
        self.sets = {"coach": self._set(coach_parts()), "scene": None, "moving": None}
        self.P = projection()
        self.lampvp = lamp_matrices()
        self.prog["lampvp"].write(np.stack([m.T for m in self.lampvp]).astype("f4").tobytes())
        self.prog["shade"].value, self.post["pic"].value, self.post["dep"].value = 2, 0, 1
        self.post["lens"].value = (1 / self.P[0, 0], 1 / self.P[1, 1])

    def _set(self, arrays, old=None):
        for ib, va, sh, _ in old or []:
            va.release(); sh.release(); ib.release()
        out = []
        for i, a in enumerate(arrays):
            if len(a):
                ib = self.gl.buffer(a.tobytes())
                out.append((ib, self.gl.vertex_array(self.prog, [
                    (self.vb[i], "3f 3f 3f", "pos", "nrm", "tone"), (ib, "4f 4f 4f 4f 2f/i", "m0", "m1", "m2", "col", "what")]),
                    self.gl.vertex_array(self.dark, [(self.vb[i], "3f 24x", "pos"), (ib, "4f 4f 4f 24x/i", "m0", "m1", "m2")]), (self.nv[i], len(a))))
        return out

    def scene(self, sc, seed=0):
        self.sets["scene"] = self._set(scene_parts(sc), self.sets["scene"])
        self.prog["lamps"].value = tuple(sc.lamps)
        self.prog["seed"].value = float(seed % 97)
        self.shade_fbo.use(); self.shade_fbo.clear(depth=1.0); self.gl.enable(moderngl.DEPTH_TEST)
        for i, m in enumerate(self.lampvp):
            if sc.lamps[i // 2] <= 0:
                continue
            self.shade_fbo.viewport = (i % 6 * TILE, i // 6 * TILE, TILE, TILE)
            self.dark["vp"].write(m.T.astype("f4").tobytes())
            for s in (self.sets["coach"], self.sets["scene"]):
                for _, _, va, (n, k) in s:
                    va.render(moderngl.TRIANGLES, vertices=n, instances=k)

    def draw(self, x, z, yaw, pitch, fan, t, y=EYE):
        """-> picture uint8 [144, 256, 3], kinds uint8 [144, 256] (indices into KINDS)"""
        self.sets["moving"] = self._set(moving_parts(fan, .10 * math.sin(t * 3.1)), self.sets["moving"])
        vp = self.P @ view_matrix(x, y, z, yaw, pitch)
        self.prog["vp"].write(vp.T.astype("f4").tobytes())
        self.prog["eye"].value = (x, y, z)
        self.prog["t"].value = t
        self.shade.use(2)
        self.fbo.use(); self.fbo.clear(0, 0, 0, 1); self.gl.enable(moderngl.DEPTH_TEST)
        for s in self.sets.values():
            for _, va, _, (n, k) in s:
                va.render(moderngl.TRIANGLES, vertices=n, instances=k)
        self.col.build_mipmaps()
        self.last.use(); self.gl.disable(moderngl.DEPTH_TEST)
        self.col.use(0); self.dep.use(1)
        self.screen.render(moderngl.TRIANGLES, vertices=3)
        H, Wd = RES
        a = np.frombuffer(self.out.read(), np.uint8).reshape(H, SS, Wd, SS, 4)[..., :3]
        pic = ((a.astype(np.uint16).sum((1, 3)) + SS * SS // 2) // (SS * SS)).astype(np.uint8)
        kinds = np.frombuffer(self.what.read(), np.uint8).reshape(H * SS, Wd * SS, 4)[::SS, ::SS, 0]
        return pic[::-1].copy(), kinds[::-1].copy()


def threat_map(sc, x, z, yaw, pitch, y=EYE):
    """What the model is told about the man: float [3, 9, 16]. Channel 0 is how much of each cell his outline covers,
    1 how near he is, 2 whether he stands. It comes from the game state alone, so whatever hides him is ignored."""
    out = np.zeros((3, 9, 16), np.float32)
    m = sc.man()
    if m is None:
        return out
    h = 1.72 if m.standing else 1.36
    ys, a = np.linspace(.05, h, 24), np.linspace(-.24, .24, 9)
    r = np.array([-math.sin(math.atan2(m.z - z, m.x - x)), math.cos(math.atan2(m.z - z, m.x - x))])   # facing the viewer
    pts = np.stack([np.stack([m.x + a * r[0], np.full_like(a, v), m.z + a * r[1], np.ones_like(a)], -1) for v in ys]).reshape(-1, 4)
    c = pts @ (projection() @ view_matrix(x, y, z, yaw, pitch)).T
    ok = c[:, 3] > .05
    if not ok.any():
        return out
    s = c[ok, :2] / c[ok, 3:4]
    u0, u1, v0, v1 = (s[:, 0].min() + 1) * 8, (s[:, 0].max() + 1) * 8, (1 - s[:, 1].max()) * 4.5, (1 - s[:, 1].min()) * 4.5
    cx, cy = np.arange(16), np.arange(9)
    cov = np.outer(np.clip(np.minimum(cy + 1, v1) - np.maximum(cy, v0), 0, 1), np.clip(np.minimum(cx + 1, u1) - np.maximum(cx, u0), 0, 1))
    out[0] = cov
    out[1] = cov * min(1.0, 1.0 / max(.5, math.hypot(m.x - x, m.z - z)))
    out[2] = cov * float(m.standing)
    return out
