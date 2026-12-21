"""Nine Livez: the flat print for the pedal's top, painted from code (no photo, no third-party artwork).

    python tools/face_paint.py          -> tools/chassis/face.png (5 px per face unit, face_geom.py positions)

The art is our own: a grey slanted wordmark, a tall outlined 9 that is the ringed tail of a black cat sitting on a tape
keyboard of our own drawing, the knob names, the numerals round the voice selector, the ruled voice list with a paw print
on every line, and the Greasy.wtf mark. The knobs, LED and footswitch are real geometry (render_pedal.py).
Coordinates in the drawing functions are the old 1280 x 628 page's (the face began at FX, FY); the face is cropped out.
Needs Pillow and numpy. Deterministic.
"""
import math
import os

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

import face_geom as G
import gc_mark

HERE = os.path.dirname(os.path.abspath(__file__))
FONT_GEO = os.path.join(HERE, "fonts", "Montserrat-VF.ttf")
FONT_JURA = os.path.join(HERE, "fonts", "Jura-VF.ttf")
OUT = os.path.join(HERE, "chassis")

W, HT = 1280, 628
FX, FY = 10, 6                            # where the face's top-left sat on that page
PS = 5                                    # print pixels per face unit
INK = (30, 30, 32)                # the bold black print, the cat
INK_SOFT = (122, 123, 119)        # the grey words (DRY, EFFECT)
KEYLINE = (132, 133, 129)         # the printed border and the big circle
SILVER = (128, 129, 124)          # the wordmark's silver ink
ART_FILL = (224, 225, 219)        # pale flats of the drawing
ART_FILL2 = (209, 210, 204)
ART_LINE = (160, 161, 156)
RED_LED = (255, 74, 32)
NX_L, NX_R = 226.0, 276.0
N_TOP, N_BOWL, N_HOOK = 251.0, 293.0, 396.0     # arc centres (y)
N_RAD = 25.0
TUBE_R = 10.5
RING_SOLID = 44.0                         # the tail is solid black this far from its root, then ringed
RINGS = ((3.6, 8.0), (4.6, 6.0), (5.6, 4.2), (6.6, 2.8), (7.6, 1.6))
NINE_LINE = (120, 121, 117)
CAT = (116, 459)                          # the cat's base centre
CIRC = (168, 441, 96)                     # the big printed circle
LIST_TEXT = ["ORCHESTRA", "CELLO", "STRINGS", "FLUTE", "CLARINET", "SAXOPHONE", "BRASS", "LOW CHOIR", "HIGH CHOIR"]


def vfont(path, size, wght=None):
    f = ImageFont.truetype(path, int(round(size)))
    if wght is not None:
        f.set_variation_by_axes([wght])
    return f


def rgba(rgb, a=255):
    return tuple(rgb) + (a,)


def mix(c1, c2, t):
    return tuple(int(round(c1[i] + (c2[i] - c1[i]) * t)) for i in range(3))


def downsample(im, w, h):
    return im.resize((w, h), Image.LANCZOS)


def to_img(rgb, alpha):
    a = np.dstack([np.clip(rgb, 0, 255), np.clip(alpha, 0, 1) * 255.0]).astype(np.uint8)
    return Image.fromarray(a, "RGBA")


class Print:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.im = Image.new("RGBA", (w * PS, h * PS), (0, 0, 0, 0))

    def d(self):
        return ImageDraw.Draw(self.im, "RGBA")

    def ink(self, mask, colour, at=(0, 0), alpha=255):
        """Lay ink through a mask (an L image at print scale) with its top-left corner at `at` (print pixels)."""
        if alpha != 255:
            mask = mask.point(lambda v: v * alpha // 255)
        lay = Image.new("RGBA", mask.size, rgba(colour))
        lay.putalpha(mask)
        self.im.alpha_composite(lay, (int(at[0]), int(at[1])))

    def erase(self, mask, at=(0, 0)):
        """Take ink away where the mask is (so the enamel shows again)."""
        x, y = int(at[0]), int(at[1])
        box = (x, y, x + mask.width, y + mask.height)
        reg = self.im.crop(box)
        a = ImageChops.multiply(reg.getchannel("A"), ImageChops.invert(mask))
        reg.putalpha(a)
        self.im.paste(reg, box)

    def text_mask(self, s, fnt, track=0.0, sx=1.0, stroke=0):
        """An L mask of the string and the offset of its baseline-left origin inside it."""
        pad = int(8 * PS + stroke * 2)
        asc, desc = fnt.getmetrics()
        if track:
            widths = [fnt.getlength(ch) for ch in s]
            total = sum(widths) + track * PS * (len(s) - 1)
        else:
            widths, total = None, fnt.getlength(s)
        m = Image.new("L", (int(total) + 2 * pad, asc + desc + 2 * pad), 0)
        dm = ImageDraw.Draw(m)
        if track:
            x = pad
            for ch, w_ in zip(s, widths):
                dm.text((x, pad + asc), ch, font=fnt, fill=255, anchor="ls", stroke_width=stroke, stroke_fill=255)
                x += w_ + track * PS
        else:
            dm.text((pad, pad + asc), s, font=fnt, fill=255, anchor="ls", stroke_width=stroke, stroke_fill=255)
        if sx != 1.0:
            m = m.resize((max(1, int(round(m.width * sx))), m.height), Image.LANCZOS)
        return m, (pad * sx, pad + asc), total * sx

    def text(self, xy, s, fnt, colour, anchor="mm", track=0.0, sx=1.0, rot=0, alpha=255, erase=0):
        """Print a string. anchor[0]: l / m / r; anchor[1]: m (centre of the capitals) or s (baseline). rot 90 = reads
        upwards. erase > 0 first clears that many pixels of ink round the letters (a halo)."""
        m, (ox, oy), total = self.text_mask(s, fnt, track, sx)
        cap = fnt.getbbox("H", anchor="ls")
        ymid = oy + (cap[1] + cap[3]) / 2.0
        ax = ox if anchor[0] == "l" else (ox + total / 2.0 if anchor[0] == "m" else ox + total)
        ay = ymid if anchor[1] == "m" else oy
        if rot:
            m2 = m.rotate(rot, expand=True, resample=Image.BICUBIC)
            if rot == 90:
                ax, ay = ay, m.width - ax
            m = m2
        at = (round(xy[0] * PS - ax), round(xy[1] * PS - ay))
        if erase:
            self.erase(m.filter(ImageFilter.MaxFilter(int(erase * PS) * 2 + 1)), at)
        self.ink(m, colour, at, alpha)
        return total / PS

    def flat(self):
        return self.im.resize((self.w, self.h), Image.LANCZOS)


def P3(pts):
    return [(x * PS, y * PS) for x, y in pts]


def catmull(pts, n=12, closed=True):
    out = []
    k = len(pts)
    rng = range(k) if closed else range(k - 1)
    for i in rng:
        p0, p1, p2, p3 = (pts[(i - 1) % k], pts[i], pts[(i + 1) % k], pts[(i + 2) % k]) if closed else \
            (pts[max(i - 1, 0)], pts[i], pts[i + 1], pts[min(i + 2, k - 1)])
        for j in range(n):
            t = j / n
            t2, t3 = t * t, t * t * t
            out.append(tuple(0.5 * ((2 * p1[a]) + (-p0[a] + p2[a]) * t + (2 * p0[a] - 5 * p1[a] + 4 * p2[a] - p3[a]) * t2 +
                                    (-p0[a] + 3 * p1[a] - 3 * p2[a] + p3[a]) * t3) for a in (0, 1)))
    if not closed:
        out.append(tuple(pts[-1]))
    return out


def paw(d, cx, cy, s, ang, fill):
    """A paw print: the big pad and four toes, turned by ang degrees."""
    ca, sa = math.cos(math.radians(ang)), math.sin(math.radians(ang))

    def T(px, py):
        return (cx + (px * ca - py * sa) * s, cy + (px * sa + py * ca) * s)

    pad = catmull([(-0.36, 0.42), (-0.40, 0.20), (-0.20, 0.00), (0.0, -0.06), (0.20, 0.00), (0.40, 0.20), (0.36, 0.42), (0.14, 0.50),
                   (0.0, 0.44), (-0.14, 0.50)], 6)
    d.polygon([T(*p) for p in pad], fill=fill)
    for tx, ty, tr in ((-0.42, -0.14, 0.145), (-0.16, -0.36, 0.16), (0.16, -0.36, 0.16), (0.42, -0.14, 0.145)):
        c = T(tx, ty)
        d.ellipse([c[0] - tr * s, c[1] - tr * s * 1.12, c[0] + tr * s, c[1] + tr * s * 1.12], fill=fill)


def list_line(text, num, w, h):
    """One line of the printed voice list: number, name, the rule under it and a pale paw at the end."""
    S = PS
    im = Image.new("RGBA", (w * S, h * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    f = vfont(FONT_GEO, 16 * S, 700)
    fn = vfont(FONT_GEO, 15 * S, 700)
    base = (h - 6.5) * S
    d.text((9 * S, base), str(num), font=fn, fill=rgba(INK), anchor="ms")
    m = Image.new("L", (w * S * 2, h * S), 0)
    ImageDraw.Draw(m).text((0, base), text, font=f, fill=255, anchor="ls")
    m = m.resize((int(m.width * 0.92), m.height), Image.LANCZOS)
    lay = Image.new("RGBA", m.size, rgba(INK))
    lay.putalpha(m)
    im.alpha_composite(lay, (22 * S, 0))
    y = (h - 1.5) * S
    d.line([(1 * S, y), ((w - 20) * S, y)], fill=rgba(KEYLINE), width=int(S * 1.0))
    tilt = 16 if num % 2 else -16
    paw(d, (w - 11.5 + (1.2 if num % 2 else -1.2)) * S, (h / 2.0 - 0.5) * S, 15.5 * S, tilt, (198, 199, 194, 255))
    return im


def tail_path():
    """Centre line of the tail as (x, y, radius, arc length): out of the cat along the lid, down into the 9's hook, up the
    stem, over the top of the bowl, down its left side and round until the tip rests on the stem again."""
    pts = []

    def add(x, y):
        pts.append((x, y))

    a, b, c, e = (136.0, 446.0), (182.0, 452.0), (214.0, N_HOOK + N_RAD), (NX_L + N_RAD, N_HOOK + N_RAD)
    for i in range(240):                                             # leaving the cat (a cubic Bezier)
        t = i / 240.0
        mt = 1 - t
        add(mt ** 3 * a[0] + 3 * mt * mt * t * b[0] + 3 * mt * t * t * c[0] + t ** 3 * e[0],
            mt ** 3 * a[1] + 3 * mt * mt * t * b[1] + 3 * mt * t * t * c[1] + t ** 3 * e[1])
    cx = NX_L + N_RAD
    for i in range(120):                                             # the hook
        an = math.radians(90 - 90 * i / 120.0)
        add(cx + N_RAD * math.cos(an), N_HOOK + N_RAD * math.sin(an))
    for i in range(300):                                             # the stem
        add(NX_R, N_HOOK + (N_TOP - N_HOOK) * i / 300.0)
    for i in range(240):                                             # over the top
        an = math.radians(-180 * i / 240.0)
        add(cx + N_RAD * math.cos(an), N_TOP + N_RAD * math.sin(an))
    for i in range(90):                                              # down the left side
        add(NX_L, N_TOP + (N_BOWL - N_TOP) * i / 90.0)
    end = 22.0
    for i in range(221):                                             # round the bottom of the bowl, the tip on the stem
        an = math.radians(180 - (180 - end) * i / 220.0)
        add(cx + N_RAD * math.cos(an), N_BOWL + N_RAD * math.sin(an))
    out, s = [], 0.0
    for i, (x, y) in enumerate(pts):
        if i:
            s += math.hypot(x - pts[i - 1][0], y - pts[i - 1][1])
        out.append([x, y, 0.0, s])
    total = s
    for q in out:
        s = q[3]
        rad = TUBE_R + 1.6 * max(0.0, 1.0 - s / 110.0)               # a little thicker at the root
        rad -= 3.6 * max(0.0, 1.0 - (total - s) / 46.0) ** 1.4       # and tapering at the tip
        q[2] = rad
    return out, total


def tube_fields(pts, x0, y0, w, h):
    """For every print pixel of the box: distance inside the tube (>0 inside) and the arc length of the nearest centre
    point."""
    nw, nh = w * PS, h * PS
    dmin = np.full((nh, nw), 1e9, np.float32)
    rr = np.zeros((nh, nw), np.float32)
    ss = np.zeros((nh, nw), np.float32)
    for (x, y, r, s) in pts:
        cx, cy, R = (x - x0) * PS, (y - y0) * PS, r * PS
        xa, xb = int(max(0, cx - R - 3)), int(min(nw, cx + R + 4))
        ya, yb = int(max(0, cy - R - 3)), int(min(nh, cy + R + 4))
        if xa >= xb or ya >= yb:
            continue
        gy, gx = np.mgrid[ya:yb, xa:xb]
        dd = np.hypot(gx + 0.5 - cx, gy + 0.5 - cy).astype(np.float32)
        sub = dmin[ya:yb, xa:xb]
        m = dd < sub
        sub[m] = dd[m]
        rr[ya:yb, xa:xb][m] = R
        ss[ya:yb, xa:xb][m] = s
    return rr - dmin, ss


def L_img(a):
    return Image.fromarray((np.clip(a, 0, 1) * 255.0).astype(np.uint8), "L")


def draw_tail(pr):
    """The tail: solid black where it leaves the cat, a few rings that thin out, then only its outline: the big 9
    (the tip closes the bowl on the stem, so the outline is one numeral)."""
    pts, total = tail_path()
    x0, y0, w, h = 110, 204, 190, 262
    tip_from = total - 40.0
    main = [q for q in pts if q[3] <= tip_from + 1.0]
    tip = [q for q in pts if q[3] >= tip_from - 8.0]
    lw = 1.9 * PS
    at = (x0 * PS, y0 * PS)
    edge, s = tube_fields(main, x0, y0, w, h)
    edge2, _ = tube_fields(tip, x0, y0, w, h)
    edge = np.maximum(edge, edge2)
    inside = np.clip(edge + 0.5, 0, 1)
    pr.erase(L_img(inside), at)                                      # hollow: the enamel shows through
    ringa = np.clip((RING_SOLID - s) * PS + 0.5, 0, 1)
    pos = RING_SOLID
    for gap, band in RINGS:
        a, b = pos + gap, pos + gap + band
        ringa = np.maximum(ringa, np.clip((s - a) * PS + 0.5, 0, 1) * np.clip((b - s) * PS + 0.5, 0, 1))
        pos = b
    t = np.clip((s - pos - 4.0) / 90.0, 0, 1)
    t = t * t * (3 - 2 * t)                                          # the outline goes from cat-black to keyline grey
    line = inside * np.clip(lw - edge + 0.5, 0, 1)
    col = np.array(INK, np.float32)[None, None, :] * (1 - t[..., None]) + np.array(NINE_LINE, np.float32)[None, None, :] * t[..., None]
    pr.im.alpha_composite(to_img(col, np.maximum(line, ringa * inside)), at)


def cat_masks(bx, by, k):
    """The sitting cat, front on, as print-scale masks: (silhouette, white details, whisker lines)."""
    size = (int(150 * PS), int(150 * PS))
    ox, oy = bx - 75, by - 130

    def T(px, py):
        return ((bx + px * k - ox) * PS, (by + py * k - oy) * PS)

    sil = Image.new("L", size, 0)
    d = ImageDraw.Draw(sil)
    body = catmull([(-25, 1), (-32, -7), (-33, -22), (-27, -40), (-19, -55), (-14, -66), (0, -70), (14, -66), (19, -55), (27, -40),
                    (33, -22), (32, -7), (25, 1), (10, 3), (0, 2), (-10, 3)], 10)
    d.polygon([T(*p) for p in body], fill=255)
    head = catmull([(-24, -80), (-22, -90), (-14, -98), (0, -100), (14, -98), (22, -90), (24, -80), (27, -72), (19, -66), (10, -62),
                    (0, -61), (-10, -62), (-19, -66), (-27, -72)], 10)
    d.polygon([T(*p) for p in head], fill=255)
    for sgn in (-1, 1):                                              # ears
        d.polygon([T(sgn * 23, -84), T(sgn * 21.5, -116), T(sgn * 3.5, -97)], fill=255)
    det = Image.new("L", size, 0)
    d = ImageDraw.Draw(det)
    for sgn in (-1, 1):
        # eye: an almond, the outer corner a little higher; the slit looks up and to the right, at the red dot
        ex, ey = sgn * 10.2, -82.0
        eye = [(ex - 6.4, ey + 1.2 * sgn), (ex - 2.5, ey - 3.6), (ex + 2.5, ey - 3.6), (ex + 6.4, ey - 1.2 * sgn), (ex + 2.5, ey + 3.4), (ex - 2.5, ey + 3.4)]
        d.polygon([T(*p) for p in catmull(eye, 8)], fill=255)
        px_, py_ = ex + 1.6, ey - 0.7
        d.ellipse([T(px_ - 1.5, 0)[0], T(0, py_ - 3.6)[1], T(px_ + 1.5, 0)[0], T(0, py_ + 3.6)[1]], fill=0)
        # inner ear
        d.line([T(sgn * 19.5, -90), T(sgn * 19, -108), T(sgn * 8.5, -96.5)], fill=255, width=int(1.1 * PS), joint="curve")
        # front legs and the haunch line
        d.line([T(sgn * 5.5, -30), T(sgn * 6.5, -4)], fill=255, width=int(1.2 * PS))
        hip = catmull([(sgn * 30, -20), (sgn * 24, -27), (sgn * 15, -24), (sgn * 12, -12), (sgn * 13, -2)], 8, closed=False)
        d.line([T(*p) for p in hip], fill=255, width=int(1.2 * PS), joint="curve")
    d.polygon([T(-2.6, -75.5), T(2.6, -75.5), T(0, -72.4)], fill=255)                 # nose
    d.line([T(0, -72.4), T(0, -70.2)], fill=255, width=int(1.0 * PS))
    d.arc([T(-4.6, -73.2)[0], T(0, -73.2)[1], T(0, 0)[0], T(0, -67.4)[1]], 10, 170, fill=255, width=int(1.0 * PS))
    d.arc([T(0, 0)[0], T(0, -73.2)[1], T(4.6, 0)[0], T(0, -67.4)[1]], 10, 170, fill=255, width=int(1.0 * PS))
    wh = Image.new("L", size, 0)
    d = ImageDraw.Draw(wh)
    for sgn in (-1, 1):
        for (x1, y1, x2, y2) in ((12, -73, 39, -79), (12.5, -71, 41, -71.5), (12, -69, 38, -63.5)):
            d.line([T(sgn * x1, y1), T(sgn * x2, y2)], fill=255, width=int(1.0 * PS))
    return sil, det, wh, (ox * PS, oy * PS)


def draw_cat(pr):
    sil, det, wh, at = cat_masks(CAT[0], CAT[1], 1.04)
    pr.erase(sil.filter(ImageFilter.MaxFilter(int(1.3 * PS) * 2 + 1)), at)            # a hair of enamel round it
    pr.ink(sil, INK, at)
    inside = ImageChops.multiply(ImageChops.lighter(det, wh), sil)
    pr.ink(inside, (246, 247, 244), at)
    pr.ink(ImageChops.multiply(wh, ImageChops.invert(sil.filter(ImageFilter.MaxFilter(int(1.3 * PS) * 2 + 1)))), INK, at, 210)


def draw_keyboard(pr):
    """Our tape keyboard, a cabinet seen from the front left and above: the lid (the cat's seat), a fascia with three
    knobs and a name plate, the keys on their shelf, hatched flanks. Pale flat print, clipped by the big circle."""
    layer = Image.new("RGBA", pr.im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer, "RGBA")
    U = (1.0, -0.10)
    V = (-0.40, -0.30)
    O = (76.0, 469.0)                                                # front-left corner of the lid
    Lk, Dl, Ds, Hf, Hs = 250.0, 62.0, 38.0, 22.0, 44.0

    def pt(u, v, z):
        return (O[0] + u * U[0] + v * V[0], O[1] + u * U[1] + v * V[1] + z)

    def quad(pts_, fill, line=ART_LINE, w=1.2):
        d.polygon(P3(pts_), fill=rgba(fill))
        if line:
            d.line(P3(pts_ + [pts_[0]]), fill=rgba(line), width=int(round(w * PS)), joint="curve")

    # flanks first (left ends)
    side_back = [pt(0, Dl, 0), pt(0, 0, 0), pt(0, 0, 80), pt(0, Dl, 80)]
    quad(side_back, ART_FILL2)
    for i in range(1, 40):                                           # diagonal hatching on the flank
        a = pt(0, Dl * (1 - i / 14.0), 0)
        b = pt(0, Dl, i * 80 / 14.0)
        if i > 14:
            a = pt(0, 0, (i - 14) * 80 / 14.0)
        if i * 80 / 14.0 > 80:
            b = pt(0, Dl * (1 - (i - 14) / 14.0), 80)
        if i < 28:
            d.line(P3([a, b]), fill=rgba((247, 248, 245)), width=int(0.9 * PS))
    # lid top
    quad([pt(0, 0, 0), pt(Lk, 0, 0), pt(Lk, Dl, 0), pt(0, Dl, 0)], (236, 237, 232))
    d.line(P3([pt(6, Dl - 8, 0), pt(Lk, Dl - 8, 0)]), fill=rgba(ART_LINE, 150), width=PS)           # the lid's hinge line
    # fascia
    quad([pt(0, 0, 0), pt(Lk, 0, 0), pt(Lk, 0, Hf), pt(0, 0, Hf)], ART_FILL2)
    for i, u in enumerate((13, 27, 41)):
        cx, cy = pt(u, 0, Hf * 0.5)
        d.ellipse([(cx - 4.3) * PS, (cy - 4.3) * PS, (cx + 4.3) * PS, (cy + 4.3) * PS], fill=(247, 248, 245, 255), outline=rgba(ART_LINE), width=PS)
        an = math.radians((-130, -70, -20)[i])
        d.line(P3([(cx, cy), (cx + 4.3 * math.cos(an), cy + 4.3 * math.sin(an))]), fill=rgba(ART_LINE), width=PS)
    quad([pt(54, 0, 5.5), pt(100, 0, 5.5), pt(100, 0, Hf - 5.5), pt(54, 0, Hf - 5.5)], (247, 248, 245), ART_LINE, 1.0)   # name plate
    for j in range(3):
        d.line(P3([pt(59, 0, 8.5 + j * 2.6), pt(95 - 9 * j, 0, 8.5 + j * 2.6)]), fill=rgba(ART_LINE, 200), width=max(1, int(0.6 * PS)))
    for u in np.arange(108, Lk - 4, 3.2):                            # the speaker slots
        d.line(P3([pt(u, 0, 5), pt(u, 0, Hf - 5)]), fill=rgba((247, 248, 245)), width=int(0.9 * PS))
    # the key shelf: flank, top with keys, key fronts, front panel
    quad([pt(0, 0, Hf), pt(0, -Ds, Hf), pt(0, -Ds, Hf + Hs + 30), pt(0, 0, Hf + Hs + 30)], (198, 199, 193))
    quad([pt(0, 0, Hf), pt(Lk, 0, Hf), pt(Lk, -Ds, Hf), pt(0, -Ds, Hf)], (249, 250, 247))
    key = 6.15
    nk = int(Lk / key)
    for i in range(1, nk):
        d.line(P3([pt(i * key, 0, Hf), pt(i * key, -Ds, Hf)]), fill=rgba(ART_LINE), width=max(1, int(0.75 * PS)))
    for i in range(nk - 1):
        if i % 7 in (0, 1, 3, 4, 5):                                 # the sharps
            u = (i + 1) * key
            d.polygon(P3([pt(u - 1.9, 0, Hf), pt(u + 1.9, 0, Hf), pt(u + 1.9, -Ds * 0.60, Hf), pt(u - 1.9, -Ds * 0.60, Hf)]), fill=rgba((150, 151, 146)))
    quad([pt(0, -Ds, Hf), pt(Lk, -Ds, Hf), pt(Lk, -Ds, Hf + 5.5), pt(0, -Ds, Hf + 5.5)], (240, 241, 237), ART_LINE, 0.8)
    for i in range(1, nk):
        d.line(P3([pt(i * key, -Ds, Hf), pt(i * key, -Ds, Hf + 5.5)]), fill=rgba(ART_LINE), width=max(1, int(0.75 * PS)))
    quad([pt(0, -Ds, Hf + 5.5), pt(Lk, -Ds, Hf + 5.5), pt(Lk, -Ds, Hf + 90), pt(0, -Ds, Hf + 90)], ART_FILL)
    for z in np.arange(Hf + 10.5, Hf + 90, 3.4):                     # fine rules along the front panel
        d.line(P3([pt(3, -Ds, z), pt(Lk, -Ds, z)]), fill=rgba((247, 248, 245)), width=int(0.9 * PS))
    # floor rules to the left of the cabinet, inside the circle
    for yy in np.arange(486.0, 540.0, 3.4):
        d.line(P3([(40, yy), (pt(0, Dl, 0)[0] + (yy - 450) * 0.02, yy)]), fill=rgba(ART_LINE, 170), width=max(1, int(0.7 * PS)))
    # fine diagonal hatching on the circle's far wall behind the cat (how a printed disc is shaded)
    for k in range(0, 52):
        x1 = 56.0 + k * 3.4
        ln = 105.0 * (1.0 - k / 70.0)
        d.line(P3([(x1, 470), (x1 + ln, 470 - ln)]), fill=rgba(ART_LINE, int(100 * (1.0 - k / 56.0))), width=max(1, int(0.7 * PS)))
    for k in range(0, 22):                                           # a cast shadow under the cabinet
        d.line(P3([(70 + k * 8.5, 541), (82 + k * 8.5, 531)]), fill=rgba(ART_LINE, 150), width=max(1, int(0.8 * PS)))
    # clip to the circle (inside the thick ring)
    clip = Image.new("L", pr.im.size, 0)
    cx, cy, r = CIRC
    ImageDraw.Draw(clip).ellipse([(cx - r + 3) * PS, (cy - r + 3) * PS, (cx + r - 3) * PS, (cy + r - 3) * PS], fill=255)
    layer.putalpha(ImageChops.multiply(layer.getchannel("A"), clip))
    pr.im.alpha_composite(layer)
    # the circle itself: a heavy arc and a hairline outside it, from under the footswitch round to behind the cat
    dd = pr.d()
    dd.arc([(cx - r) * PS, (cy - r) * PS, (cx + r) * PS, (cy + r) * PS], 20, 232, fill=rgba(KEYLINE), width=int(3.0 * PS))
    r2 = r + 5.5
    dd.arc([(cx - r2) * PS, (cy - r2) * PS, (cx + r2) * PS, (cy + r2) * PS], 26, 226, fill=rgba(KEYLINE, 190), width=int(1.0 * PS))


def draw_wordmark(pr):
    """Nine / Livez: a crisp slanted geometric bold in silver ink with one contour line standing off both words
    (a printed wordmark; the letters and the word are ours)."""
    f = vfont(FONT_GEO, 52 * PS, 800)
    shear = 0.21
    lines = (("Nine", 257, 36), ("Livez", 306, 36))
    x0, y0, w, h = 24, 200, 200, 130

    def canvas(stroke):
        m = Image.new("L", (w * PS, h * PS), 0)
        dm = ImageDraw.Draw(m)
        for txt, by, x in lines:
            dm.text(((x - x0) * PS, (by - y0) * PS), txt, font=f, fill=255, anchor="ls", stroke_width=stroke, stroke_fill=255)
        yb = (lines[-1][1] - y0) * PS                                # slant the block about the lower baseline
        return m.transform(m.size, Image.AFFINE, (1, shear, -shear * yb, 0, 1, 0), Image.BICUBIC)

    fill = canvas(0)
    ring = ImageChops.subtract(canvas(int(round(3.7 * PS))), canvas(int(round(2.5 * PS))))
    pr.ink(fill, SILVER, (x0 * PS, y0 * PS))
    pr.ink(ring, KEYLINE, (x0 * PS, y0 * PS), 230)
    pr.text((40, 327), "tape replay voices", vfont(FONT_JURA, 15 * PS, 560), (124, 125, 121), anchor="lm", track=0.5)

def draw_face_print(pr):
    cx0 = FX + G.FW // 2
    d = pr.d()
    # the printed keyline, broken where the jack names sit on it
    bx0, by0, bx1, by1 = FX + 20, FY + 20, FX + G.FW - 20, FY + G.FH - 20
    d.rounded_rectangle([bx0 * PS, by0 * PS, bx1 * PS, by1 * PS], radius=30 * PS, outline=rgba(KEYLINE), width=int(round(2.3 * PS)))
    f_side = vfont(FONT_GEO, 15 * PS, 800)
    for x, y, s in ((bx0 + 0.5, 300, "DRY"), (bx0 + 0.5, 392, "OUTPUT"), (bx0 + 0.5, 486, "EFFECT"), (bx1 - 0.5, 400, "INPUT")):
        m, _, total = pr.text_mask(s, f_side, track=0.8, sx=0.94)
        half = total / PS / 2 + 6
        pr.erase(Image.new("L", (16 * PS, int(half * 2 * PS)), 255), ((x - 8) * PS, (y - half) * PS))
        pr.text((x, y), s, f_side, INK, anchor="mm", track=0.8, sx=0.94, rot=90)

    draw_keyboard(pr)
    draw_wordmark(pr)
    draw_tail(pr)
    draw_cat(pr)

    # names under the four knobs: DRY and EFFECT in grey, VOL between them and ATTACK, SUSTAIN in bold black
    fb, fg = vfont(FONT_GEO, 18 * PS, 800), vfont(FONT_GEO, 18 * PS, 700)
    xs = [FX + G.KNOBS[n][0] for n in ("Dry", "Effect", "Attack", "Sustain")]
    ly = FY + G.NAME_V
    pr.text((xs[0], ly), "DRY", fg, INK_SOFT, track=0.5, sx=0.93)
    pr.text(((xs[0] + xs[1]) / 2.0, ly), "VOL", fb, INK, track=0.5, sx=0.93)
    pr.text((xs[1], ly), "EFFECT", fg, INK_SOFT, track=0.5, sx=0.93)
    pr.text((xs[2], ly), "ATTACK", fb, INK, track=0.5, sx=0.93)
    pr.text((xs[3], ly), "SUSTAIN", fb, INK, track=0.5, sx=0.93)
    # the voice selector's numerals
    fnum = vfont(FONT_GEO, 16 * PS, 800)
    for k in range(9):
        ang = math.radians(-90 - G.VOICE_SWEEP / 2 + G.VOICE_SWEEP / 8 * k)
        pr.text((FX + G.VOICE_C[0] + math.cos(ang) * G.VOICE_NUM_R, FY + G.VOICE_C[1] + math.sin(ang) * G.VOICE_NUM_R), str(k + 1), fnum, INK)
    # the voice list
    for k, t in enumerate(LIST_TEXT):
        line = list_line(t, k + 1, int(G.LIST_W), int(G.LIST_H))
        pr.im.alpha_composite(line, (int((FX + G.LIST_U) * PS), int((FY + G.LIST_V + k * G.LIST_PITCH) * PS)))
    # the Greasy.wtf mark (the family logo) and our tag line
    pr.ink(gc_mark.mask(int(G.MARK_W * PS)), INK, (int((cx0 - G.MARK_W / 2.0) * PS), int((FY + G.MARK_V) * PS)))
    pr.text((cx0, FY + G.TAG_V), "CRATE-DUG FILTH  \u00b7  MADE FOR MPC", vfont(FONT_GEO, 14 * PS, 600), INK_SOFT, track=1.8, sx=0.92)


def paint():
    pr = Print(W, HT)
    draw_face_print(pr)
    face = Image.new("RGBA", (G.FW * PS, G.FH * PS), G.ENAMEL + (255,))
    face.alpha_composite(pr.im.crop((FX * PS, FY * PS, (FX + G.FW) * PS, (FY + G.FH) * PS)))
    return face.convert("RGB")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    paint().save(os.path.join(OUT, "face.png"), optimize=True)
    print("face_paint: tools/chassis/face.png")
