#!/usr/bin/env python3
"""Nine Livez skin: writes Plugin Skins (TUI.json, Q-Links.json, every PNG) from code, plus screen previews.

The PEDAL page is a tape-replay pedal face, all drawn from code: a gloss white enamel box with a thin printed keyline, four smooth
black knobs with a short white pointer blade in a row across the top (DRY / VOL / EFFECT, ATTACK, SUSTAIN), a white
selector knob with the numerals 1..9 round it and the ruled voice list under it (each line is a touch button), a grey
slanted wordmark with a contour line, a tall outlined 9 with the red LED on its bowl, one chrome footswitch, a light
Greasy.wtf mark at the bottom. No photo or third-party artwork anywhere. Ours: the black cat sits on a tape
keyboard of our own drawing and its ringed tail curls up to become the outlined 9; nine paw prints tick off the voice
list (the red one is the chosen voice). Beside it the OURS unit, the pedal's black twin (black enamel, white keyline,
white knobs): LEVEL, TONE, WOW, TRACK, SPREAD, HISS, POLY and a drawn tape path.

Everything solid (boxes, knobs, footswitch, LED, jacks) is a height map lit by one top-left light, supersampled.

Two tabs (function keys):
  PEDAL   face + OURS. Four Q-Link banks: the four knobs (a row) | voice + footswitch |
          LEVEL TONE WOW TRACK | SPREAD HISS POLY.
  BENT    the circuit-bent replay-machine board (tools/bent_board.py, shared by the family; tools/bent_spec.py)

One layout table drives both TUI.json and the previews, so the previews show exactly the geometry the MPC gets.
Needs Pillow and numpy. Deterministic: no random numbers.

Usage:  make_skin.py <build/params.json> <out skins dir> [--preview <dir>]
"""
import argparse
import json
import math
import os
import shutil
import sys

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.environ.get("MPC_SDK") or os.path.join(HERE, "..", "..", ".."), "tools"))
from gen_ui import (Obj, obj, dump_json, entry, component_definition, action, knob_filmstrip_data,  # noqa: E402
                    button_data, knob_overlay_data, overlay_component)
import bent_board  # noqa: E402
import gc_mark     # noqa: E402
import bent_spec   # noqa: E402

FONT_SEMI = os.path.join(HERE, "fonts", "BarlowSemiCondensed-SemiBold.ttf")
FONT_MED = os.path.join(HERE, "fonts", "BarlowSemiCondensed-Medium.ttf")
FONT_GEO = os.path.join(HERE, "fonts", "Montserrat-VF.ttf")        # the geometric bold of the labels and the wordmark
FONT_JURA = os.path.join(HERE, "fonts", "Jura-VF.ttf")             # the wide light letter of the tag line

PARAMS = ["Level", "Dry", "Effect", "Attack", "Sustain", "Voice", "Engage", "Tone", "Wow", "Track", "Spread", "Hiss", "Poly",
          "Capstan", "Dropout", "Pinch", "Bias", "Hum", "Ghost", "Tape", "Bend"]
P = {n: i for i, n in enumerate(PARAMS)}
VOICES = ["Orchestra", "Cello", "Strings", "Flute", "Clarinet", "Sax", "Brass", "Low Choir", "High Choir"]
LIST_TEXT = ["ORCHESTRA", "CELLO", "STRINGS", "FLUTE", "CLARINET", "SAXOPHONE", "BRASS", "LOW CHOIR", "HIGH CHOIR"]
CHOICES = {"Voice": VOICES, "Tape": ["Stock", "Worn", "Raw"]}
BOOLS = ["Engage", "Bend"]


def H(name):
    return "Parameter %d" % P[name]


# ------------------------------------------------------------------------------------------------------------------
# Palette and layout
# ------------------------------------------------------------------------------------------------------------------
ENAMEL_HI = (247, 249, 246)       # gloss white enamel, lit side
ENAMEL_LO = (234, 236, 232)
INK = (30, 30, 32)                # the bold black print, the cat
INK_SOFT = (122, 123, 119)        # the grey words (DRY, EFFECT)
KEYLINE = (132, 133, 129)         # the printed border and the big circle
SILVER = (170, 171, 166)          # the wordmark's silver ink
ART_FILL = (224, 225, 219)        # pale flats of the drawing
ART_FILL2 = (209, 210, 204)
ART_LINE = (160, 161, 156)
RED_LED = (255, 74, 32)
SLOT_TEXT = (40, 40, 42)
OUT_HI, OUT_LO = (44, 44, 47), (15, 15, 16)     # the OURS unit: black enamel
OUT_LINE = (206, 207, 202)
OUT_TEXT = (238, 238, 233)
BG_TOP, BG_BOT = (66, 64, 62), (30, 29, 28)
W, HT = 1280, 628
MARK_Y, MARK_W = 538, 116         # the Greasy.wtf mark on the face: top edge and width
SS = 4                            # hardware supersampling
PS = 3                            # print supersampling

FX, FY, FW, FH = 10, 6, 492, 616          # the face
BOX_R = 34
KEY_IN = 20                               # keyline inset
OX, OW = 522, 748                         # the OURS unit
KNOB = 100                                # film-strip frame; the cap is 88 px across
KCY = 0.47                                # the cap's centre in its frame (room for the shadow below)
VAL_H = 22
ROW_Y = 104                               # frame centre of the four knobs
ROW_X = (79, 197, 315, 433)
NAME_DY, PILL_DY = 12, 24
VK = (374, 285)                           # voice selector frame centre
VK_SIZE = 100
VK_NUM_R = 59
LIST_X, LIST_Y, LIST_PITCH, LIST_W, LIST_H = 302, 328, 23, 156, 23
FS = (258, 482)
FS_SIZE = 96
LED = (251, 272)
LED_SIZE = 44
COL_C, COL_D = 612, 752
OUT_Y = (86, 222, 358, 494)
OUT_KNOB = 88
OUT_NAME_DY, OUT_PILL_DY = 13, 24
QGAP = 8

# the 9 / the tail (tube centre line)
NX_L, NX_R = 226.0, 276.0
N_TOP, N_BOWL, N_HOOK = 251.0, 293.0, 396.0     # arc centres (y)
N_RAD = 25.0
TUBE_R = 10.5
RING_SOLID = 44.0                         # the tail is solid black this far from its root, then ringed
RINGS = ((3.6, 8.0), (4.6, 6.0), (5.6, 4.2), (6.6, 2.8), (7.6, 1.6))
NINE_LINE = (120, 121, 117)
CAT = (116, 459)                          # the cat's base centre
CIRC = (168, 441, 96)                     # the big printed circle


def vfont(path, size, wght=None):
    f = ImageFont.truetype(path, int(round(size)))
    if wght is not None:
        f.set_variation_by_axes([wght])
    return f


def font(path, size):
    return ImageFont.truetype(path, size)


def rgba(rgb, a=255):
    return tuple(rgb) + (a,)


def argb(rgb, a=255):
    return "%02x%02x%02x%02x" % (a, rgb[0], rgb[1], rgb[2])


def mix(c1, c2, t):
    return tuple(int(round(c1[i] + (c2[i] - c1[i]) * t)) for i in range(3))


def tracked(d, xy, text, fnt, fill, track=1.5, anchor="mm"):
    widths = [d.textlength(ch, font=fnt) for ch in text]
    total = sum(widths) + track * (len(text) - 1)
    x = xy[0] - total / 2 if anchor[0] == "m" else (xy[0] - total if anchor[0] == "r" else xy[0])
    asc, desc = fnt.getmetrics()
    y = xy[1] - (asc + desc) / 2 + desc * 0.35 if anchor[1] == "m" else xy[1]
    for ch, w_ in zip(text, widths):
        d.text((x, y), ch, font=fnt, fill=fill)
        x += w_ + track
    return total


def downsample(im, w, h):
    return im.resize((w, h), Image.LANCZOS)


def linear(w, h, c1, c2):
    t = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    a = np.array(c1, np.float32)[None, None, :] * (1 - t) + np.array(c2, np.float32)[None, None, :] * t
    return Image.fromarray(np.broadcast_to(a, (h, w, 3)).astype(np.uint8), "RGB")


# ------------------------------------------------------------------------------------------------------------------
# Relief shading: a height map under one top-left light (the family's "lit" recipe, numpy only)
# ------------------------------------------------------------------------------------------------------------------
_L = np.array([-0.46, -0.62, 0.64])
_L /= np.linalg.norm(_L)
_HV = _L + np.array([0.0, 0.0, 1.0])
_HV /= np.linalg.norm(_HV)


def normals(Hm):
    gy, gx = np.gradient(Hm.astype(np.float32))
    inv = 1.0 / np.sqrt(gx * gx + gy * gy + 1.0)
    return -gx * inv, -gy * inv, inv


def lit(A, Hm, amb=0.55, gloss=0.12, shin=16):
    """Shade albedo A (h, w, 3) by height map Hm; a flat surface keeps its albedo. Returns float RGB 0..255."""
    nx, ny, nz = normals(Hm)
    diff = np.clip(nx * _L[0] + ny * _L[1] + nz * _L[2], 0.0, None)
    sh = (amb + (1.0 - amb) * diff) / (amb + (1.0 - amb) * _L[2])
    sp = np.clip(nx * _HV[0] + ny * _HV[1] + nz * _HV[2], 0.0, 1.0) ** shin - _HV[2] ** shin
    return np.clip(A * sh[..., None] + (255.0 * gloss * np.clip(sp, 0.0, None))[..., None], 0, 255)


def chrome_env(Hm, tint=(1.0, 1.0, 1.02)):
    """Mirror chrome: what the surface normal reflects. Straight up = the studio ceiling, a bright softbox ring just off
    it, a dark horizon band, and below the horizon the white enamel the part is sitting on."""
    nx, ny, nz = normals(Hm)
    rx, ry, rz = 2 * nz * nx, 2 * nz * ny, 2 * nz * nz - 1.0
    base = np.interp(rz, [-1.0, -0.25, 0.02, 0.22, 0.5, 0.78, 0.93, 1.0], [236, 214, 42, 58, 150, 236, 250, 196])
    side = (-rx * 0.46 - ry * 0.62)                                # towards the light
    v = np.clip(base + 46.0 * side * np.clip(1.0 - rz, 0, 1), 0, 255)
    return np.dstack([v * tint[0], v * tint[1], np.clip(v * tint[2], 0, 255)])


def to_img(rgb, alpha):
    a = np.dstack([np.clip(rgb, 0, 255), np.clip(alpha, 0, 1) * 255.0]).astype(np.uint8)
    return Image.fromarray(a, "RGBA")


def grid(w, h):
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    return x + 0.5, y + 0.5


def rrect_inside(w, h, r):
    """Distance to the edge of a rounded rectangle, positive inside."""
    x, y = grid(w, h)
    qx = np.abs(x - w / 2.0) - (w / 2.0 - r)
    qy = np.abs(y - h / 2.0) - (h / 2.0 - r)
    return r - (np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0))


def round_profile(d, bevel, height):
    t = np.clip(d / max(bevel, 1e-6), 0.0, 1.0)
    return height * np.sqrt(1.0 - (1.0 - t) ** 2)


def soft_shadow(size, box, alpha, blur, colour=(26, 28, 32)):
    lay = Image.new("L", size, 0)
    ImageDraw.Draw(lay).ellipse(box, fill=alpha)
    lay = lay.filter(ImageFilter.GaussianBlur(blur))
    out = Image.new("RGBA", size, rgba(colour, 0))
    out.putalpha(lay)
    return out


# ------------------------------------------------------------------------------------------------------------------
# Enclosures
# ------------------------------------------------------------------------------------------------------------------
def enamel_box(w, h, r, hi, lo, bevel=9.0, depth=5.5, amb=0.6, gloss=0.55, shin=26, S=2):
    """A die-cast box seen from above in gloss enamel: rounded corners, a rolled edge that catches the light top-left
    and falls into shade bottom-right, the paint a touch darker towards the far corner."""
    d = rrect_inside(w * S, h * S, r * S)
    Hm = round_profile(d, bevel * S, depth * S)
    x, y = grid(w * S, h * S)
    g = np.clip(0.72 * y / (h * S) + 0.28 * x / (w * S), 0, 1)[..., None]
    A = np.array(hi, np.float32)[None, None, :] * (1 - g) + np.array(lo, np.float32)[None, None, :] * g
    rgb = lit(A, Hm, amb, gloss, shin)
    edge = np.clip(1.0 - d / (1.4 * S), 0, 1)[..., None]            # the last hairline of the edge sits in shade
    rgb = rgb * (1.0 - 0.16 * edge)
    return downsample(to_img(rgb, d + 0.5), w, h)


def box_shadow(im, x, y, w, h, r):
    sh = Image.new("RGBA", im.size, (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle([x + 4, y + 9, x + w + 4, y + h + 9], radius=r, fill=(0, 0, 0, 170))
    im.alpha_composite(sh.filter(ImageFilter.GaussianBlur(9)))
    sh = Image.new("RGBA", im.size, (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle([x + 1, y + 3, x + w + 1, y + h + 3], radius=r, fill=(0, 0, 0, 150))
    im.alpha_composite(sh.filter(ImageFilter.GaussianBlur(3)))


def jack_stub(length, height, flip=False):
    """A jack's chrome nut and sleeve seen side-on, poking out of the box's flank."""
    S = SS
    w, h = length * S, height * S
    x, y = grid(w, h)
    cyl = np.sqrt(np.clip(1.0 - ((y - h / 2.0) / (h / 2.0)) ** 2, 0, 1)) * h * 0.5
    Hm = cyl.copy()
    v = chrome_env(Hm)
    # knurl lines on the sleeve
    band = ((x / S) % 3.0 < 1.0)[..., None]
    v = v * np.where(band, 0.82, 1.0)
    alpha = np.clip(np.minimum(y, h - y), 0, 1)
    im = downsample(to_img(v, alpha), length, height)
    return im.transpose(Image.FLIP_LEFT_RIGHT) if flip else im


# ------------------------------------------------------------------------------------------------------------------
# Hardware pieces
# ------------------------------------------------------------------------------------------------------------------
def knob_base(size, white=False):
    """The pedal's knob seen from above with a hint of its flank below. Black: a smooth matte cylinder with a rolled
    shoulder; the gloss of its flank picks up the white enamel. White: the selector, a satin dome-edged cap."""
    n = size * SS
    c, cy = n / 2.0, n * KCY
    R = 0.44 * n
    x, y = grid(n, n)
    r = np.hypot(x - c, y - cy)
    drop = 0.075 * n                                                 # how much flank shows below the cap
    im = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    im.alpha_composite(soft_shadow((n, n), [c - R * 0.96 + n * 0.035, cy - R * 0.9 + n * 0.075, c + R * 1.0 + n * 0.035, cy + R * 1.02 + n * 0.075],
                                   120 if not white else 92, n * 0.034))
    im.alpha_composite(soft_shadow((n, n), [c - R * 1.0, cy - R + drop * 0.9, c + R * 1.0, cy + R + drop * 1.12], 150 if not white else 110, n * 0.010))
    # the flank: a disc a little lower than the cap
    rf = np.hypot(x - c, y - (cy + drop))
    t = np.clip((y - cy) / (R + drop), 0, 1) ** 2.6                 # only the lowest part reflects the enamel
    side = np.clip((x - c) / R, -1, 1)
    if white:
        fl = np.array((206, 207, 202), np.float32) * (1 - 0.16 * t[..., None]) * (1.0 - 0.10 * np.clip(side, 0, 1)[..., None])
    else:
        lo_, hi_ = np.array((12, 12, 13), np.float32), np.array((176, 178, 176), np.float32)
        fl = lo_ + (hi_ - lo_) * (t * (1.0 - 0.35 * np.clip(side, 0, 1)))[..., None]
    im.alpha_composite(to_img(fl, R - rf + 0.5))
    # the cap
    if white:
        s, hs = 0.30 * R, 0.17 * R
        albedo = np.array((249, 249, 246), np.float32)
        amb, gloss, shin = 0.70, 0.30, 20
    else:
        s, hs = 0.13 * R, 0.13 * R
        albedo = np.array((27, 27, 29), np.float32)
        amb, gloss, shin = 0.38, 0.20, 9
    u = np.clip((r - (R - s)) / s, 0, 1)
    Hm = hs * np.sqrt(np.clip(1.0 - u * u, 0, 1)) + (0.012 * R) * (1.0 - np.clip(r / R, 0, 1) ** 2)
    A = np.broadcast_to(albedo, (n, n, 3)).copy()
    if not white:                                                   # matte top: a breath lighter towards the light
        A *= (1.0 + 0.22 * np.clip(1.0 - np.hypot(x - c + R * 0.3, y - cy + R * 0.35) / (1.5 * R), 0, 1))[..., None]
    rgb = lit(A, Hm, amb, gloss, shin)
    if white:
        rgb = rgb * (1.0 - 0.10 * np.clip((r - R + 2.2 * SS) / (2.2 * SS), 0, 1))[..., None]      # a soft edge line
    else:
        ring = np.exp(-((r - (R - s)) / (0.9 * SS)) ** 2)[..., None]            # the lit line where top meets shoulder
        rgb = rgb + ring * 20.0
    im.alpha_composite(to_img(rgb, R - r + 0.5))
    return im


def knob_strip(size, frames=127, sweep=300.0, white=False):
    """Film strip: the base never changes, only the pointer turns (exact per frame, drawn 4x and reduced)."""
    n = size * SS
    c, cy = n / 2.0, n * KCY
    R = 0.44 * n
    base = downsample(knob_base(size, white), size, size)
    strip = Image.new("RGBA", (size, size * frames), (0, 0, 0, 0))
    for fi in range(frames):
        v = fi / (frames - 1)
        ang = math.radians(-90 - sweep / 2 + sweep * v)
        ca, sa = math.cos(ang), math.sin(ang)

        def pt(rad, off):
            return (c + ca * rad - sa * off, cy + sa * rad + ca * off)

        m = Image.new("L", (n, n), 0)
        d = ImageDraw.Draw(m)
        if white:                                                   # a short dark line, round ends
            r0, r1, hw = 0.16 * R, 0.56 * R, 0.034 * R
            d.line([pt(r0, 0), pt(r1, 0)], fill=255, width=int(round(hw * 2)))
            for p in (pt(r0, 0), pt(r1, 0)):
                d.ellipse([p[0] - hw, p[1] - hw, p[0] + hw, p[1] + hw], fill=255)
            col = (58, 56, 54)
        else:                                                       # a white blade: square inside, pointed outside
            r0, r1, r2, hw = 0.36 * R, 0.70 * R, 0.80 * R, 0.040 * R
            d.polygon([pt(r0, -hw), pt(r1, -hw), pt(r2, 0), pt(r1, hw), pt(r0, hw)], fill=255)
            col = (250, 251, 250)
        fr = base.copy()
        fr.paste(Image.new("RGBA", (size, size), rgba(col)), (0, 0), downsample(m, size, size))
        strip.paste(fr, (0, fi * size))
    return strip


def stomp(size, pressed=False):
    """The footswitch: a chrome hex nut with chamfered corners, a round chrome collar and a satin nickel button."""
    n = size * SS
    u = n / 96.0
    c, cy = n / 2.0, n * 0.48
    x, y = grid(n, n)
    dx, dy = x - c, y - cy
    r = np.hypot(dx, dy)
    Rc = 41.0 * u                                                   # hex corner radius
    ap = Rc * math.cos(math.pi / 6)
    dh = np.full((n, n), 1e9, np.float32)
    for k in range(6):
        a = math.radians(60 * k)
        dh = np.minimum(dh, ap - (dx * math.cos(a) + dy * math.sin(a)))
    h_nut = 5.0 * u
    Hn = round_profile(dh, 2.4 * u, h_nut)
    Hn = np.minimum(Hn, np.clip(h_nut - (r - ap * 1.035) * 0.42, 0.15 * u, None))   # chamfer: only the corners slope away
    # collar: a rolled ring
    r0, r1 = 26.6 * u, 33.0 * u
    rm, hw = (r0 + r1) / 2, (r1 - r0) / 2
    Hc = h_nut + 4.6 * u * np.sqrt(np.clip(1.0 - ((r - rm) / hw) ** 2, 0, 1))
    Hm = np.where((r > r0) & (r < r1), Hc, Hn)
    rgb = chrome_env(Hm)
    # a wide, soft reflection across the nut's flat so it is not one grey
    flat = np.clip(0.80 + 0.30 * (-(dx * 0.46 + dy * 0.62) / Rc), 0.6, 1.12)[..., None]
    rgb = np.where(((r >= r1) & (dh > 2.4 * u))[..., None], rgb * flat, rgb)
    alpha = np.clip(dh + 0.5, 0, 1)
    im = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    im.alpha_composite(soft_shadow((n, n), [c - Rc * 0.92 + 3.5 * u, cy - Rc * 0.86 + 6 * u, c + Rc * 0.96 + 3.5 * u, cy + Rc * 0.96 + 6 * u], 120, 3.6 * u))
    im.alpha_composite(soft_shadow((n, n), [c - Rc * 0.93, cy - Rc * 0.90 + 1.5 * u, c + Rc * 0.93, cy + Rc * 0.93 + 1.5 * u], 120, 1.2 * u))
    im.alpha_composite(to_img(rgb, alpha))
    # the well between collar and button, then the button
    rb = 25.4 * u
    well = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    ImageDraw.Draw(well).ellipse([c - r0 - u * 0.3, cy - r0 - u * 0.3, c + r0 + u * 0.3, cy + r0 + u * 0.3], fill=(26, 26, 28, 255))
    im.alpha_composite(well)
    off = 1.3 * u if pressed else 0.0
    rr_ = np.hypot(dx, dy - off)
    Hb = round_profile(rb - rr_, 3.2 * u, 3.2 * u)
    A = np.empty((n, n, 3), np.float32)
    tone = 186.0 if not pressed else 172.0
    A[...] = np.array((tone, tone, tone - 3.0), np.float32)
    A *= (1.0 + 0.10 * (-(dx * 0.46 + dy * 0.62) / rb))[..., None]                  # satin: a slow gradient, no mirror
    rgbb = lit(A, Hb, 0.5, 0.55, 22)
    edge = np.exp(-((rr_ - (rb - 3.2 * u)) / (0.8 * u)) ** 2)[..., None]
    rgbb = rgbb + edge * (18.0 if not pressed else 8.0)
    im.alpha_composite(to_img(rgbb, rb - rr_ + 0.5))
    return downsample(im, size, size)


def led_strip(size, colours):
    """The LED: a bare 5 mm dome through a hole in the enamel. Lit: red-orange with a hot core and a glow on the paint."""
    n = size * SS
    c = n / 2.0
    x, y = grid(n, n)
    r = np.hypot(x - c, y - c)
    R = n * 0.265
    strip = Image.new("RGBA", (size, size * len(colours)), (0, 0, 0, 0))
    for fi, col in enumerate(colours):
        im = Image.new("RGBA", (n, n), (0, 0, 0, 0))
        if col:
            g = np.clip(1.0 - r / (n * 0.5), 0, 1) ** 1.7
            glow = np.empty((n, n, 3), np.float32)
            glow[...] = np.array((255, 96, 40), np.float32)
            im.alpha_composite(to_img(glow, g * 0.62))
        im.alpha_composite(soft_shadow((n, n), [c - R * 1.08, c - R * 1.0, c + R * 1.12, c + R * 1.16], 150 if not col else 70, n * 0.012, (40, 24, 20)))
        Hm = np.sqrt(np.clip(R * R - r * r, 0, None)) * 0.85
        A = np.empty((n, n, 3), np.float32)
        if col:
            k = np.clip(1.0 - (np.hypot(x - c + R * 0.08, y - c + R * 0.05) / R) ** 2, 0, 1)[..., None]
            A[...] = np.array(col, np.float32)
            A = A * (1 - k) + np.array((255, 176, 104), np.float32) * k
            rgb = np.clip(A + lit(A, Hm, 0.85, 0.9, 40) * 0.12, 0, 255)
        else:
            A[...] = np.array((132, 30, 22), np.float32)
            rgb = lit(A, Hm, 0.45, 1.0, 34)
        im.alpha_composite(to_img(rgb, R - r + 0.5))
        hl = Image.new("RGBA", (n, n), (0, 0, 0, 0))
        ImageDraw.Draw(hl).ellipse([c - R * 0.52, c - R * 0.62, c - R * 0.08, c - R * 0.26], fill=(255, 255, 255, 190 if col else 150))
        im.alpha_composite(hl.filter(ImageFilter.GaussianBlur(n * 0.008)))
        strip.paste(downsample(im, size, size), (0, fi * size))
    return strip


def slot_img(w, h, dark):
    """The little engraved window a live value sits in."""
    S = SS
    im = Image.new("RGBA", (w * S, h * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    rad = 5 * S
    if dark:
        lip, edge, fill = (255, 255, 255, 34), (0, 0, 0, 255), (17, 17, 18, 255)
    else:
        lip, edge, fill = (255, 255, 255, 230), (176, 178, 173, 255), (229, 231, 227, 255)
    d.rounded_rectangle([0, S * 1.0, w * S - 1, h * S - 1], radius=rad, fill=lip)
    d.rounded_rectangle([0, 0, w * S - 1, h * S - 1 - S * 1.0], radius=rad, fill=edge)
    d.rounded_rectangle([S * 0.9, S * 1.7, w * S - 1 - S * 0.9, h * S - 1 - S * 1.7], radius=rad - S, fill=fill)
    return downsample(im, w, h)


# ------------------------------------------------------------------------------------------------------------------
# Print: everything inked on the enamel, drawn 3x and reduced
# ------------------------------------------------------------------------------------------------------------------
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


def crate_icon(d, cx, cy, s, col, lw):
    """Our mark: a record crate, three records standing in it."""
    def T(px, py):
        return (cx + px * s, cy + py * s)
    for k, hgt in ((-0.26, 0.30), (0.0, 0.40), (0.26, 0.26)):
        d.arc([T(k - 0.30, -hgt - 0.12)[0], T(0, -hgt - 0.12)[1], T(k + 0.30, 0)[0], T(0, 0.50 - hgt)[1]], 200, 340, fill=col, width=lw)
    d.rounded_rectangle([T(-0.5, -0.08)[0], T(0, -0.08)[1], T(0.5, 0)[0], T(0, 0.5)[1]], radius=max(1, int(0.05 * s)), outline=col, width=lw)
    d.line([T(-0.5, 0.2), T(0.5, 0.2)], fill=col, width=lw)
    d.line([T(-0.14, 0.06), T(0.14, 0.06)], fill=col, width=lw)


def list_button(text, num, on, w, h):
    """One line of the printed voice list: number, name, the rule under it and a paw print at the end of the rule.
    The chosen line's paw is inked red (the others are a pale print), and its rule is drawn in black."""
    S = SS
    im = Image.new("RGBA", (w * S, h * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    f = vfont(FONT_GEO, 16 * S, 700)
    fn = vfont(FONT_GEO, 15 * S, 700 if not on else 800)
    base = (h - 6.5) * S
    d.text((9 * S, base), str(num), font=fn, fill=rgba(INK), anchor="ms")
    m = Image.new("L", (w * S * 2, h * S), 0)
    ImageDraw.Draw(m).text((0, base), text, font=f, fill=255, anchor="ls")
    m = m.resize((int(m.width * 0.92), m.height), Image.LANCZOS)
    lay = Image.new("RGBA", m.size, rgba(INK))
    lay.putalpha(m)
    im.alpha_composite(lay, (22 * S, 0))
    y = (h - 1.5) * S
    d.line([(1 * S, y), ((w - 20) * S, y)], fill=rgba(INK if on else KEYLINE), width=int(S * (1.6 if on else 1.0)))
    tilt = 16 if num % 2 else -16
    paw(d, (w - 9.5 + (1.2 if num % 2 else -1.2)) * S, (h / 2.0 - 0.5) * S, 15.5 * S, tilt, rgba(RED_LED) if on else (206, 207, 202, 255))
    return downsample(im, w, h)


# ------------------------------------------------------------------------------------------------------------------
# The drawing: the tape keyboard, the black cat, the tail that becomes the 9 (all ours)
# ------------------------------------------------------------------------------------------------------------------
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
    cx0 = FX + FW // 2
    d = pr.d()
    # the printed keyline, broken where the jack names sit on it
    bx0, by0, bx1, by1 = FX + KEY_IN, FY + KEY_IN, FX + FW - KEY_IN, FY + FH - KEY_IN
    d.rounded_rectangle([bx0 * PS, by0 * PS, bx1 * PS, by1 * PS], radius=(BOX_R - 4) * PS, outline=rgba(KEYLINE), width=int(round(2.3 * PS)))
    f_side = vfont(FONT_GEO, 15 * PS, 800)
    f_dim = vfont(FONT_GEO, 15 * PS, 700)
    for x, y, s, c in ((bx0 + 0.5, 300, "DRY", INK), (bx0 + 0.5, 392, "OUTPUT", INK), (bx0 + 0.5, 486, "EFFECT", INK)):
        m, _, total = pr.text_mask(s, f_dim, track=0.8, sx=0.94)
        half = total / PS / 2 + 5
        pr.erase(Image.new("L", (16 * PS, int(half * 2 * PS)), 255), ((x - 8) * PS, (y - half) * PS))
        pr.text((x, y), s, f_side, c, anchor="mm", track=0.8, sx=0.94, rot=90)
    for x, y, s in ((bx1 - 0.5, 400, "INPUT"),):
        m, _, total = pr.text_mask(s, f_side, track=0.8, sx=0.94)
        half = total / PS / 2 + 7
        hole = Image.new("L", (16 * PS, int(half * 2 * PS)), 255)
        pr.erase(hole, ((x - 8) * PS, (y - half) * PS))
        pr.text((x, y), s, f_side, INK, anchor="mm", track=0.8, sx=0.94, rot=90)
    # our small mark where the supply symbol sits
    d = pr.d()
    pr.text((cx0 - 11, 36), "GC", vfont(FONT_GEO, 15 * PS, 700), KEYLINE, anchor="mm", track=1.0)
    crate_icon(d, (cx0 + 11) * PS, 35.5 * PS, 12 * PS, rgba(KEYLINE), int(1.1 * PS))

    draw_keyboard(pr)
    draw_wordmark(pr)
    draw_tail(pr)
    draw_cat(pr)

    # names under the four knobs: DRY and EFFECT in grey, VOL between them and ATTACK, SUSTAIN in bold black
    fb, fg = vfont(FONT_GEO, 17 * PS, 800), vfont(FONT_GEO, 17 * PS, 700)
    ly = ROW_Y + KNOB // 2 + NAME_DY
    pr.text((ROW_X[0], ly), "DRY", fg, INK, track=0.5, sx=0.93)
    pr.text(((ROW_X[0] + ROW_X[1]) / 2.0, ly), "VOL", fb, INK, track=0.5, sx=0.93)
    pr.text((ROW_X[1], ly), "EFFECT", fg, INK, track=0.5, sx=0.93)
    pr.text((ROW_X[2], ly), "ATTACK", fb, INK, track=0.5, sx=0.93)
    pr.text((ROW_X[3], ly), "SUSTAIN", fb, INK, track=0.5, sx=0.93)
    # the voice selector's numerals
    fnum = vfont(FONT_GEO, 15 * PS, 800)
    vcx, vcy = VK[0], VK[1] - VK_SIZE / 2.0 + VK_SIZE * KCY
    for k in range(9):
        ang = math.radians(-90 - 120 + 30 * k)
        pr.text((vcx + math.cos(ang) * VK_NUM_R, vcy + math.sin(ang) * VK_NUM_R), str(k + 1), fnum, INK)
    # the Greasy.wtf mark (the family logo) and our tag line
    pr.ink(gc_mark.mask(MARK_W * PS), (110, 111, 107), ((cx0 - MARK_W / 2.0) * PS, MARK_Y * PS))
    pr.text((cx0, 592), "CRATE-DUG FILTH  ·  MADE FOR MPC", vfont(FONT_GEO, 15 * PS, 500), (128, 129, 125), track=2.0, sx=0.92)


def reel(d, cx, cy, r, pack, col, turn):
    """A tape reel in line: flange, the wound tape as fine rings, a three-window hub."""
    d.ellipse([(cx - r) * PS, (cy - r) * PS, (cx + r) * PS, (cy + r) * PS], outline=rgba(col), width=int(1.6 * PS))
    rr_ = 20.0
    while rr_ <= pack:
        d.ellipse([(cx - rr_) * PS, (cy - rr_) * PS, (cx + rr_) * PS, (cy + rr_) * PS], outline=rgba(col, 120 if rr_ < pack - 0.1 else 255),
                  width=int(round((0.6 if rr_ < pack - 0.1 else 1.4) * PS)))
        rr_ += 2.4 if rr_ + 2.4 <= pack or rr_ >= pack - 0.1 else (pack - rr_)
    d.ellipse([(cx - 18) * PS, (cy - 18) * PS, (cx + 18) * PS, (cy + 18) * PS], fill=rgba(OUT_LO), outline=rgba(col), width=int(1.4 * PS))
    for k in range(3):
        a = math.radians(turn + 120 * k)
        wx, wy = cx + math.cos(a) * (r * 0.62), cy + math.sin(a) * (r * 0.62)
        if r * 0.62 - 9 > pack + 2:                                  # windows only where the flange is not hidden by tape
            d.ellipse([(wx - 9) * PS, (wy - 9) * PS, (wx + 9) * PS, (wy + 9) * PS], outline=rgba(col, 170), width=int(1.0 * PS))
        d.line(P3([(cx + math.cos(a) * 5.5, cy + math.sin(a) * 5.5), (cx + math.cos(a) * 12, cy + math.sin(a) * 12)]), fill=rgba(col), width=int(1.6 * PS))
    d.ellipse([(cx - 5) * PS, (cy - 5) * PS, (cx + 5) * PS, (cy + 5) * PS], outline=rgba(col), width=int(1.4 * PS))


def tangent(c1, r1, c2, r2, side):
    """Outer tangent line between two circles (side = +1 / -1 picks which)."""
    dx, dy = c2[0] - c1[0], c2[1] - c1[1]
    dist = math.hypot(dx, dy)
    a = math.atan2(dy, dx) + side * math.acos((r1 - r2) / dist)
    return (c1[0] + r1 * math.cos(a), c1[1] + r1 * math.sin(a)), (c2[0] + r2 * math.cos(a), c2[1] + r2 * math.sin(a))


def draw_tape_path(pr, x, y):
    """The tape path: supply reel, guide, head and pressure pad, capstan and pinch roller, guide, take-up reel. Thin line
    on black."""
    d = pr.d()
    col = OUT_LINE
    lw = int(1.4 * PS)
    A, B = (x + 80, y + 76), (x + 312, y + 76)
    pa, pb = 58, 34
    reel(d, A[0], A[1], 70, pa, col, 15)
    reel(d, B[0], B[1], 70, pb, col, 50)
    yt = y + 190.0                                                   # the tape's run past the head
    g1, g2 = (x + 22, yt - 6.5), (x + 370, yt - 6.5)
    head, cap = (x + 170, yt), (x + 246, yt)
    tape = rgba((240, 240, 234))
    for c_, r_, g, side in ((A, pa, g1, 1), (B, pb, g2, -1)):
        cands = [tangent(c_, r_, g, 6.5, sd) for sd in (1, -1)]
        p, q = min(cands, key=lambda pq: side * pq[1][0])            # the outer tangent
        d.line(P3([p, q]), fill=tape, width=lw)
    d.line(P3([(g1[0], yt), (g2[0], yt)]), fill=tape, width=lw)
    for g in (g1, g2):
        d.ellipse([(g[0] - 6.5) * PS, (g[1] - 6.5) * PS, (g[0] + 6.5) * PS, (g[1] + 6.5) * PS], fill=rgba(OUT_LO), outline=rgba(col), width=lw)
        d.ellipse([(g[0] - 1.6) * PS, (g[1] - 1.6) * PS, (g[0] + 1.6) * PS, (g[1] + 1.6) * PS], fill=rgba(col))
    # head block (above the tape) with its gap, and the pressure pad under the tape
    d.rounded_rectangle([(head[0] - 18) * PS, (yt - 30) * PS, (head[0] + 18) * PS, (yt - 1.5) * PS], radius=5 * PS, outline=rgba(col), width=lw)
    d.line(P3([(head[0], yt - 11), (head[0], yt - 1.5)]), fill=rgba(col), width=int(1.0 * PS))
    for k in (-1, 1):
        d.line(P3([(head[0] + k * 9, yt - 24), (head[0] + k * 9, yt - 16)]), fill=rgba(col, 160), width=int(1.0 * PS))
    d.rounded_rectangle([(head[0] - 9) * PS, (yt + 3) * PS, (head[0] + 9) * PS, (yt + 9) * PS], radius=2 * PS, outline=rgba(col, 200), width=int(1.0 * PS))
    # capstan (above) and pinch roller (below)
    d.ellipse([(cap[0] - 3.6) * PS, (yt - 8.2) * PS, (cap[0] + 3.6) * PS, (yt - 1.0) * PS], fill=rgba(col))
    d.ellipse([(cap[0] - 12) * PS, (yt + 1.2) * PS, (cap[0] + 12) * PS, (yt + 25.2) * PS], fill=rgba(OUT_LO), outline=rgba(col), width=lw)
    d.ellipse([(cap[0] - 3) * PS, (yt + 10.2) * PS, (cap[0] + 3) * PS, (yt + 16.2) * PS], outline=rgba(col), width=int(1.0 * PS))
    fj = vfont(FONT_JURA, 15 * PS, 600)
    lab = mix(OUT_LINE, OUT_LO, 0.3)
    pr.text((head[0], yt + 24), "head", fj, lab, track=1.0)
    pr.text((cap[0] + 22, yt + 14), "capstan", fj, lab, anchor="lm", track=1.0)


def draw_ours_print(pr):
    d = pr.d()
    bx0, by0, bx1, by1 = OX + KEY_IN, FY + KEY_IN, OX + OW - KEY_IN, FY + FH - KEY_IN
    d.rounded_rectangle([bx0 * PS, by0 * PS, bx1 * PS, by1 * PS], radius=(BOX_R - 4) * PS, outline=rgba(OUT_LINE, 150), width=int(round(2.0 * PS)))
    fb = vfont(FONT_GEO, 16 * PS, 800)
    for cx, names in ((COL_C, ("LEVEL", "TONE", "WOW", "TRACK")), (COL_D, ("SPREAD", "HISS", "POLY"))):
        for y, n in zip(OUT_Y, names):
            pr.text((cx, y + OUT_KNOB // 2 + OUT_NAME_DY), n, fb, OUT_TEXT, track=0.8, sx=0.93)
    # our mark in the free fourth slot of the second column
    mw = 116
    pr.ink(gc_mark.mask(mw * PS), OUT_LINE, ((COL_D - mw / 2.0) * PS, (OUT_Y[3] + 6) * PS))
    # right half: title, the tape path, the notes
    rx = OX + 318
    pr.text((rx, 56), "OURS", vfont(FONT_GEO, 24 * PS, 800), OUT_TEXT, anchor="lm", track=6.0)
    pr.text((OX + OW - 40, 57), "what the real pedal does not have", vfont(FONT_JURA, 16 * PS, 520), mix(OUT_LINE, OUT_LO, 0.2), anchor="rm", track=0.5)
    draw_tape_path(pr, rx, 84)
    notes = [("LEVEL", "Output trim, -24 .. +12 dB"),
             ("TONE", "Dark .. flat .. bright: a tilt on the voices"),
             ("WOW", "More tape wobble on top of the tape's own"),
             ("TRACK", "How quietly you can play and still be heard"),
             ("SPREAD", "Spreads the voices across the stereo field"),
             ("HISS", "Tape hiss while notes sound"),
             ("POLY", "Most notes at once (1 .. 6)")]
    fk, ft = vfont(FONT_GEO, 15 * PS, 800), font(FONT_MED, 17 * PS)
    d = pr.d()
    for i, (k, t) in enumerate(notes):
        y = 360 + i * 26
        pr.text((rx, y), k, fk, OUT_TEXT, anchor="lm", track=0.8, sx=0.93)
        pr.text((rx + 76, y), t, ft, mix(OUT_TEXT, OUT_LO, 0.16), anchor="lm", track=0.2)
    d = pr.d()
    d.line(P3([(rx, 341), (OX + OW - 48, 341)]), fill=rgba(OUT_LINE, 90), width=PS)
    d.line(P3([(rx, 539), (OX + OW - 48, 539)]), fill=rgba(OUT_LINE, 90), width=PS)
    fj = vfont(FONT_JURA, 16 * PS, 520)
    pr.text((rx, 558), "Play notes, not noise: it listens from E2 to E6,", fj, mix(OUT_LINE, OUT_LO, 0.2), anchor="lm", track=0.6)
    pr.text((rx, 579), "one string at a time works best.", fj, mix(OUT_LINE, OUT_LO, 0.2), anchor="lm", track=0.6)


def draw_pedal_tab():
    im = linear(W, HT, BG_TOP, BG_BOT).convert("RGBA")
    box_shadow(im, FX, FY, FW, FH, BOX_R)
    box_shadow(im, OX, FY, OW, FH, BOX_R)
    # jacks: OUTPUT on the left flank, INPUT on the right (it reaches across to the OURS unit like a coupler)
    js = jack_stub(9, 30)
    im.alpha_composite(js, (FX - 8, 300 - 15))
    im.alpha_composite(js, (FX - 8, 486 - 15))
    jr = jack_stub(OX - (FX + FW) + 6, 30, flip=True)
    im.alpha_composite(jr, (FX + FW - 3, 400 - 15))
    im.alpha_composite(enamel_box(FW, FH, BOX_R, ENAMEL_HI, ENAMEL_LO), (FX, FY))
    im.alpha_composite(enamel_box(OW, FH, BOX_R, OUT_HI, OUT_LO, amb=0.5, gloss=0.9, shin=22), (OX, FY))
    pr = Print(W, HT)
    draw_face_print(pr)
    draw_ours_print(pr)
    im.alpha_composite(pr.flat())
    return im


# ------------------------------------------------------------------------------------------------------------------
# Layout table: every live control, shared by TUI.json and the previews
# ------------------------------------------------------------------------------------------------------------------
def face_widgets():
    wg = []
    for x, p in zip(ROW_X, ("Dry", "Effect", "Attack", "Sustain")):
        wg.append(dict(kind="knob", param=p, cx=x, cy=ROW_Y, size=KNOB, strip="knob_face.png", pill=PILL_DY, pw=64, pad=20, vcol=SLOT_TEXT))
    wg.append(dict(kind="lever", param="Voice", cx=VK[0], cy=VK[1], strip="knob_voice.png", frames=9, size=VK_SIZE))
    for k, t in enumerate(LIST_TEXT):
        wg.append(dict(kind="legend", param="Voice", idx=k, n=9, x=LIST_X, y=LIST_Y + k * LIST_PITCH, w=LIST_W, h=LIST_H,
                       img="lg_v%d" % k, text=t, num=k + 1))
    wg.append(dict(kind="led", param="Engage", cx=LED[0], cy=LED[1], size=LED_SIZE, strip="led_orange.png", frames=2))
    wg.append(dict(kind="stomp", param="Engage", cx=FS[0], cy=FS[1], size=FS_SIZE))
    for cx, names in ((COL_C, ("Level", "Tone", "Wow", "Track")), (COL_D, ("Spread", "Hiss", "Poly"))):
        for y, p in zip(OUT_Y, names):
            wg.append(dict(kind="knob", param=p, cx=cx, cy=y, size=OUT_KNOB, strip="knob_out.png", pill=OUT_PILL_DY, pw=84, pad=28, vcol=OUT_TEXT))
    return wg


# ------------------------------------------------------------------------------------------------------------------
# TUI
# ------------------------------------------------------------------------------------------------------------------
FONT_NAME = "Titillium Web"


def label(kind, colour, height, just="horizontallyCentred verticallyCentred", style="SemiBold"):
    return Obj([("version", 1),
                ("textStyle", obj(("version", 1),
                                  ("font", obj(("version", 1), ("name", FONT_NAME), ("style", style), ("height", float(height)))),
                                  ("colour", colour), ("justification", just), ("case", "Original"))),
                ("type", kind), ("handleName", "Data")])


def focus_child(w, h):
    return entry("focus", "Focus", obj(("version", 1), ("backgroundColour", "18ffffff"), ("outlineColour", "ffffffff"),
                                       ("backgroundInset", 2.0), ("outlineThickness", 1.0)),
                 "0 0 %d %d" % (w, h), "No", "Show", "WhenFocussed")


def acts(overlay="knob overlay"):
    return [action("Mouse Down", "Q-Link", "Data", ""), action("Double Click", "Show Overlay", "Data", overlay),
            action("Enter Pressed", "Show Overlay", "Data", overlay)]


def cell_size(wd):
    return wd["size"] + wd["pad"], wd["size"] + wd["pill"] + VAL_H


def knob_cell_def(wd):
    w, h = cell_size(wd)
    size = wd["size"]
    kx = (w - size) // 2
    pw = wd["pw"]
    children = [focus_child(w, h),
                entry("knob", "Knob", knob_filmstrip_data(wd["strip"], 127), "%d 0 %d %d" % (kx, size, size), "No", "Show", "Always"),
                entry("value", "Label", label("Value", argb(wd["vcol"]), 20.0), "%d %d %d %d" % ((w - pw) // 2, size + wd["pill"], pw, VAL_H),
                      "No", "Show", "Always")]
    return component_definition(acts(), children, "00000000")


def ring_box(wd):
    """The voice selector's widget box: the knob together with the numerals round it (so its Q-Link frame encloses both)."""
    vcy = wd["cy"] - wd["size"] // 2 + int(wd["size"] * KCY)
    e = VK_NUM_R + 7
    return wd["cx"] - e, vcy - e, 2 * e, 2 * e


def voice_def(wd):
    size = wd["size"]
    rx, ry, rw, rh = ring_box(wd)
    ox, oy = wd["cx"] - size // 2 - rx, wd["cy"] - size // 2 - ry
    children = [focus_child(rw, rh),
                entry("knob", "Knob", knob_filmstrip_data(wd["strip"], wd["frames"]), "%d %d %d %d" % (ox, oy, size, size), "No", "Show", "Always")]
    return component_definition(acts(), children, "00000000")


def cell_name(wd):
    return "knob_%s_%d_%d_%d_%s" % (wd["strip"].split(".")[0], wd["size"], wd["pill"], wd["pw"], "d" if wd["vcol"] == OUT_TEXT else "l")


def build_tui(widgets, cell_defs, cell_sizes):
    defs = list(cell_defs.items())
    bgc = "ff1c1816"
    defs.append(("knob overlay", overlay_component("KnobOverlay", knob_overlay_data(False), bgc)))

    ch = []
    for wd in widgets:
        p = wd["param"]
        remap = [("Data", H(p))]
        k = wd["kind"]
        if k == "knob":
            cw, chh = cell_sizes[cell_name(wd)]
            ch.append(entry(p, cell_name(wd), obj(("version", 1), ("handleName", "Data")),
                            "%d %d %d %d" % (wd["cx"] - cw // 2, wd["cy"] - wd["size"] // 2, cw, chh), "Yes", "Hide", "Always", remap=remap))
        elif k == "lever":
            ch.append(entry(p + " selector", "voice_selector", obj(("version", 1), ("handleName", "Data")),
                            "%d %d %d %d" % ring_box(wd), "Yes", "Hide", "Always", remap=remap))
        elif k == "legend":
            ch.append(entry("%s %d" % (p, wd["idx"]), "Button", button_data(wd["img"] + "_on.png", wd["img"] + "_off.png", wd["idx"], wd["n"]),
                            "%d %d %d %d" % (wd["x"], wd["y"], wd["w"], wd["h"]), "No", "Hide", "Always", remap=remap))
        elif k == "stomp":
            s = wd["size"]
            ch.append(entry(p, "Button", button_data("stomp_on.png", "stomp_off.png", 1, 1),
                            "%d %d %d %d" % (wd["cx"] - s // 2, wd["cy"] - s // 2, s, s), "Yes", "Hide", "Always", remap=remap))
        elif k == "led":
            s = wd["size"]
            strip = obj(("version", 2), ("imageType", "FilmStrip"), ("colour", "0"), ("image", wd["strip"]),
                        ("numFrames", wd["frames"]), ("handleName", "Data"))
            ch.append(entry(p + " led", "Image", strip, "%d %d %d %d" % (wd["cx"] - s // 2, wd["cy"] - s // 2, s, s), "No", "Hide", "Always", remap=remap))
    tabs = [obj(("version", 1), ("tabName", "PEDAL"), ("fnKeyIndex", 0), ("fnKeySubIndex", 0),
                ("componentDefinition", component_definition([], ch, "ff1c1816", bg_image="bg_pedal.png")),
                ("qlinkBoundsData", [qrect(c) for c in range(4)]))]
    bdefs, bchildren, brects = bent_board.tui_page(bent_spec.SPEC, H)
    defs.extend(bdefs.items())
    tabs.append(obj(("version", 1), ("tabName", "BENT"), ("fnKeyIndex", 1), ("fnKeySubIndex", 0),
                    ("componentDefinition", component_definition([], bchildren, "ff1c1816", bg_image="bg_bent.png")),
                    ("qlinkBoundsData", brects)))
    replacements = [obj(("key", H(n)), ("value", list(c))) for n, c in CHOICES.items()]
    replacements += [obj(("key", H(n)), ("value", ["Off", "On"])) for n in BOOLS]
    page = obj(("version", 1),
               ("componentDefinitions", obj(("version", 2), ("importFiles", []),
                                            ("localComponentDefinitions", [obj(("key", k), ("value", v)) for k, v in defs]))),
               ("replacementStrings", replacements),
               ("info", obj(("version", 1), ("type", "CompleteDescription"))),
               ("tabs", tabs))
    return obj(("pageData", page))


def widget_box(wd):
    k = wd["kind"]
    if k == "knob":
        cw, chh = cell_size(wd)
        return wd["cx"] - cw // 2, wd["cy"] - wd["size"] // 2, cw, chh
    if k == "lever":
        return ring_box(wd)
    if k in ("stomp", "led"):
        s = wd["size"]
        return wd["cx"] - s // 2, wd["cy"] - s // 2, s, s
    return wd["x"], wd["y"], wd["w"], wd["h"]


def bank_params(c):
    return [["Dry", "Effect", "Attack", "Sustain"], ["Voice", "Engage"], ["Level", "Tone", "Wow", "Track"], ["Spread", "Hiss", "Poly"]][c]


def qrect(c):
    """One Q-Link bank's rectangle: round every control of the bank (and everything of the same set that sits between them),
    with the same gap on every side."""
    names = bank_params(c)
    boxes = []
    for wd in face_widgets():
        if wd["param"] in names:
            boxes.append(widget_box(wd))
    l = min(b[0] for b in boxes) - QGAP
    t = min(b[1] for b in boxes) - QGAP
    r = max(b[0] + b[2] for b in boxes) + QGAP
    btm = max(b[1] + b[3] for b in boxes) + QGAP
    return "%d %d %d %d" % (l, t, r - l, btm - t)


def build_qlinks():
    def qmap(groups):
        m = {}
        for c, params in enumerate(groups):
            for r, p in enumerate(params):
                m[13 + c - 4 * r] = P[p]
        return Obj(("Q-Link %d" % q, m.get(q, -1)) for q in range(1, 17))

    face = [bank_params(c) for c in range(4)]
    entries = [obj(("Tab", 1), ("SubTab", 1), ("Bank Direction", "Column"), ("Q-Links", qmap(face))),
               obj(("Tab", 2), ("SubTab", 1), ("Bank Direction", "Column"), ("Q-Links", qmap(bent_spec.qlink_columns(bent_spec.SPEC))))]
    prog = qmap([["Dry", "Effect", "Attack", "Sustain"], ["Voice", "Tone", "Wow", "Track"], ["Level", "Spread", "Hiss", "Poly"]])
    return obj(("version", 4), ("info", obj(("version", 1), ("type", "CompleteDescription"))),
               ("Screen Mode Q-Links", obj(("version", 4), ("map", entries))),
               ("Program Mode Q-Links", prog))


# ------------------------------------------------------------------------------------------------------------------
# Previews
# ------------------------------------------------------------------------------------------------------------------
DEMO = {"Level": 24, "Dry": 60, "Effect": 70, "Attack": 12, "Sustain": 40, "Voice": 2, "Engage": 1, "Tone": 50, "Wow": 20, "Track": 50,
        "Spread": 50, "Hiss": 20, "Poly": 6}
DEMO_TEXT = {"Level": "+0.0 dB", "Dry": "60 %", "Effect": "70 %", "Attack": "20 ms", "Sustain": "0.5 s", "Tone": "Flat", "Wow": "1.4 ct",
             "Track": "-44 dB", "Spread": "50 %", "Hiss": "20 %", "Poly": "6"}
RANGE = {"Level": (-24, 12, 0), "Poly": (1, 6, 6)}


def norm_of(p):
    if p in CHOICES:
        return DEMO.get(p, 0) / max(1, len(CHOICES[p]) - 1)
    if p in BOOLS:
        return float(DEMO.get(p, 0))
    if p == "Level":
        return 24 / 36.0
    if p == "Poly":
        return 1.0
    return DEMO.get(p, 0) / 100.0


def frame(img, k, frames):
    hh = img.height // frames
    return img.crop((0, k * hh, img.width, (k + 1) * hh))


def render_preview(bg, widgets, assets, qr=None):
    im = bg.copy()
    d = ImageDraw.Draw(im, "RGBA")
    vf = font(FONT_SEMI, 17)
    for wd in widgets:
        p, k = wd["param"], wd["kind"]
        if k == "knob":
            s = wd["size"]
            im.alpha_composite(frame(assets[wd["strip"]], int(round(norm_of(p) * 126)), 127), (wd["cx"] - s // 2, wd["cy"] - s // 2))
            py_ = wd["cy"] - s // 2 + s + wd["pill"]
            tracked(d, (wd["cx"], py_ + VAL_H / 2), DEMO_TEXT.get(p, ""), vf, rgba(wd["vcol"]), track=0.5)
        elif k == "lever":
            s = wd["size"]
            im.alpha_composite(frame(assets[wd["strip"]], int(DEMO.get(p, 0)), wd["frames"]), (wd["cx"] - s // 2, wd["cy"] - s // 2))
        elif k == "legend":
            on = int(DEMO.get(p, 0)) == wd["idx"]
            im.alpha_composite(assets[wd["img"] + ("_on.png" if on else "_off.png")], (wd["x"], wd["y"]))
        elif k == "stomp":
            s = wd["size"]
            im.alpha_composite(assets["stomp_on.png" if DEMO.get(p, 0) else "stomp_off.png"], (wd["cx"] - s // 2, wd["cy"] - s // 2))
        elif k == "led":
            s = wd["size"]
            im.alpha_composite(frame(assets[wd["strip"]], int(DEMO.get(p, 0)), wd["frames"]), (wd["cx"] - s // 2, wd["cy"] - s // 2))
    if qr:
        x, y, w, h = map(int, qr.split())
        d.rounded_rectangle([x, y, x + w, y + h], radius=10, outline=(255, 162, 26, 255), width=3)
    return im


def check_params(params_json):
    with open(params_json, encoding="utf-8") as f:
        params = json.load(f)["params"]
    names = [p["name"] for p in params]
    if names != PARAMS:
        for i, (a, b) in enumerate(zip(names, PARAMS)):
            if a != b:
                sys.exit('make_skin: parameter %d is "%s", the skin expects "%s"' % (i, a, b))
        sys.exit("make_skin: the plugin has %d parameters, the skin expects %d" % (len(names), len(PARAMS)))
    for p in params:
        if p["name"] in CHOICES and p.get("choices") and p["choices"] != CHOICES[p["name"]]:
            sys.exit("make_skin: choices of %s differ: %s" % (p["name"], p["choices"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("params")
    ap.add_argument("out")
    ap.add_argument("--preview")
    a = ap.parse_args()
    check_params(a.params)
    if os.path.isdir(a.out):
        shutil.rmtree(a.out)
    os.makedirs(a.out)
    assets = {}

    def save(name, im):
        assets[name] = im
        im.save(os.path.join(a.out, name), optimize=True)

    save("knob_face.png", knob_strip(KNOB))
    save("knob_out.png", knob_strip(OUT_KNOB, white=True, sweep=300.0))
    save("knob_voice.png", knob_strip(VK_SIZE, frames=9, sweep=240.0, white=True))
    save("stomp_off.png", stomp(FS_SIZE))
    save("stomp_on.png", stomp(FS_SIZE, pressed=True))
    save("led_orange.png", led_strip(LED_SIZE, [None, RED_LED]))
    for wd in face_widgets():
        if wd["kind"] == "legend":
            for on in (0, 1):
                save(wd["img"] + ("_on.png" if on else "_off.png"), list_button(wd["text"], wd["num"], on, wd["w"], wd["h"]))

    bg_pedal = draw_pedal_tab()
    for wd in face_widgets():     # the value windows are part of the background
        if wd["kind"] == "knob":
            dark = wd["vcol"] == OUT_TEXT
            bg_pedal.alpha_composite(slot_img(wd["pw"], VAL_H, dark), (wd["cx"] - wd["pw"] // 2, wd["cy"] - wd["size"] // 2 + wd["size"] + wd["pill"]))
    bg_pedal.convert("RGB").save(os.path.join(a.out, "bg_pedal.png"), optimize=True)

    bg_bent = bent_board.render_page(bent_spec.SPEC)
    bg_bent.save(os.path.join(a.out, "bg_bent.png"), optimize=True)
    for n, im in bent_board.make_assets(bent_spec.SPEC).items():
        save(n, im)

    cell_defs, cell_sizes = {}, {}
    for wd in face_widgets():
        if wd["kind"] == "knob":
            n = cell_name(wd)
            if n not in cell_defs:
                cell_defs[n] = knob_cell_def(wd)
                cell_sizes[n] = cell_size(wd)
        if wd["kind"] == "lever":
            cell_defs["voice_selector"] = voice_def(wd)
    tui = build_tui(face_widgets(), cell_defs, cell_sizes)
    with open(os.path.join(a.out, "TUI.json"), "w", encoding="utf-8", newline="\n") as f:
        f.write(dump_json(tui) + "\n")
    with open(os.path.join(a.out, "Q-Links.json"), "w", encoding="utf-8", newline="\n") as f:
        f.write(dump_json(build_qlinks()) + "\n")

    if a.preview:
        os.makedirs(a.preview, exist_ok=True)
        render_preview(bg_pedal, face_widgets(), assets, qrect(0)).convert("RGB").save(os.path.join(a.preview, "Nine Livez - PEDAL.png"))
        for c in range(1, 4):
            render_preview(bg_pedal, face_widgets(), assets, qrect(c)).convert("RGB").save(os.path.join(a.preview, "Nine Livez - PEDAL bank %d.png" % (c + 1)))
        render_preview(bg_pedal, face_widgets(), assets, None).convert("RGB").save(os.path.join(a.preview, "Nine Livez - PEDAL (clean).png"))
        bent_board.page_with_widgets(bg_bent, bent_spec.SPEC, assets, bent_spec.DEMO).convert("RGB").save(
            os.path.join(a.preview, "Nine Livez - BENT.png"))
    total = sum(os.path.getsize(os.path.join(a.out, n)) for n in os.listdir(a.out))
    print("make_skin: %d files, %.1f KB" % (len(os.listdir(a.out)), total / 1024))


if __name__ == "__main__":
    main()
