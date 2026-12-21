"""bent_spec.py - Nine Livez's BENT page: the tape replay machine after a circuit bender got to it (drawn by
tools/bent_board.py, the family's shared board; this file only says what is on Nine Livez's board).

The board: U1 the pitch tracker (the chip that follows your notes), U2 the voice memory (the tapes, in flash), U3 the
DAC, the capstan motor with its supply trimmer, the tape head, the pinch roller, a 9 V battery. The bends:
  CAPSTAN   a pot in the motor supply                         -> the tape slows and weaves
  DROPOUT   a bodge wire shorting the head's gap line         -> oxide sheds: the sound drops out at random
  PINCH     a worn pinch roller on a spring                   -> fast flutter
  BIAS      the head-bias trimmer run hot                     -> the voices saturate to fuzz
  HUM       two body contacts on the input                    -> mains hum and hiss
  GHOST     a lead from the output back to the head           -> print-through: a pre-echo and its feedback
  TAPE      three jumpers on the tape type                    -> stock / worn (dark, wobbly) / raw (bright)
  BEND      the toggle that switches all of it in (down = the stock replay machine)
Sand-coloured solder mask, a black cat in the copper (it sits on the machine, watching the reels), REV GC-48.

Q-Links in COLUMNS (the house direction): left column (bank 1) Capstan, Dropout, Pinch, Bias; right column (bank 2)
Hum, Ghost, Tape, BEND. The two-column layout, the sand mask and the cat are registered here at import (the Stutterz
way), so bent_board.py stays identical to MoodRing's master.
"""

import math

import bent_board as bb

# ---- Nine Livez's own mask and mascot (added to the shared board's tables at import)
bb.MASKS.setdefault("sand", dict(sub=(92, 74, 44), pour=(196, 170, 118), hi=(212, 186, 134), hi2=(232, 208, 160),
                                 hatch=(224, 196, 140), panel=(44, 34, 18), line=(252, 246, 232),
                                 dim=(244, 232, 206), edge=(52, 40, 20), bevel=(214, 188, 136)))

_mascot_mask = bb.mascot_mask


def _cat_mask(kind, x, y, s=1.0):
    """A black cat sitting side-on, facing right: pricked ears, a long tail curled round its feet, whiskers in gold."""
    if kind != "cat":
        return _mascot_mask(kind, x, y, s)
    from PIL import Image, ImageDraw
    m = Image.new("L", (bb.W * bb.K, bb.H * bb.K), 0)
    d = ImageDraw.Draw(m)
    extras, dots = [], []

    def T(px, py):
        return (x + px * s, y + py * s)

    def ell(cx, cy, rx, ry, fill=255):
        ax, ay = T(cx, cy)
        bb._ell(d, ax, ay, rx * s, ry * s, fill)

    def poly(points, fill=255):
        d.polygon(bb.pts([T(*q) for q in points]), fill=fill)

    ell(88, 128, 46, 70)                                                   # chest and back
    ell(70, 168, 56, 46)                                                   # haunch
    poly([(110, 120), (140, 170), (150, 238), (112, 238), (116, 180)])    # front leg
    ell(128, 238, 24, 9)                                                   # paw
    ell(66, 232, 44, 11)                                                   # hind paw
    ell(124, 62, 36, 32)                                                   # head
    poly([(98, 44), (96, 4), (122, 30)])                                   # ear
    poly([(130, 30), (154, 2), (160, 46)])                                 # ear
    pts_ = bb.bezier(T(24, 190), T(-40, 190), T(-30, 236), T(40, 244), 30)   # the tail, a thick curl
    for (a, b) in zip(pts_[:-1], pts_[1:]):
        d.line(bb.pts([a, b]), fill=255, width=bb.PW(16 * s))
    ell(136, 56, 8, 11, 0)                                                 # eye
    ell(139, 56, 2.6, 8, 255)                                              # slit pupil
    poly([(150, 74), (160, 72), (156, 80)], 0)                             # nose
    for k, dy in enumerate((-2, 6, 14)):                                   # whiskers (gold lines)
        extras.append((bb.bezier(T(156, 80 + dy * 0.6), T(180, 74 + dy), T(196, 70 + dy * 1.6), T(210, 68 + dy * 2.2), 16), 1.4))
    extras.append((bb.bezier(T(100, 100), T(96, 150), T(92, 190), T(104, 226), 20), 1.6))   # a back line
    return m, extras, dots


bb.mascot_mask = _cat_mask

# ---- the two-column layout (registered into the shared board at import) --------------------------------------
COL_X = (40, 962)                 # left / right column of panels
ROW_Y = (44, 186, 328, 470)       # the four panels of a column, top to bottom


def _slot_box(row, col):
    return COL_X[row], ROW_Y[col], bb.SLOT_W, bb.SLOT_H


def _qlink_rects():
    return ["%d %d %d %d" % (x - 6, ROW_Y[0] - 6, bb.SLOT_W + 12, ROW_Y[3] + bb.SLOT_H - ROW_Y[0] + 12) for x in COL_X]


bb.slot_box = _slot_box
bb.qlink_rects = _qlink_rects
bb.SLOT_X = list(COL_X)


def qlink_columns(spec):
    return [[c["param"] for c in spec["top"]], [c["param"] for c in spec["bottom"]]]


LPAD = bb.SLOT_W + 14
RPAD = -14


def lpad(k):
    return (COL_X[0] + LPAD, ROW_Y[k] + bb.SLOT_H + 14)


def rpad(k):
    return (COL_X[1] + RPAD, ROW_Y[k] - 14)


# ---- the parts -------------------------------------------------------------------------------------------------
U1 = (470, 112)          # pitch tracker
U2 = (790, 112)          # voice memory
U3 = (790, 214)          # DAC
MOTOR = (480, 316)       # capstan motor
RV1 = (420, 446)         # capstan supply trimmer
HEAD = (650, 330)        # tape head
ROLLER = (610, 450)      # pinch roller
BATT = (770, 462)        # 9 V battery
CONTACTS = ((868, 330), (916, 330))   # body contacts (HUM)
JMP = (700, 420)         # tape-type jumpers
BIAS = (560, 232)        # head-bias trimmer


def parts(d, lyr):
    _ = lyr
    bb.dip(d, U1[0], U1[1], 8, 112, 58, ["TRACKER", "49 BAND"], print_size=14)
    bb.silk_text(d, (U1[0] - 90, U1[1] + 20), "U1", 14)
    bb.dip(d, U2[0], U2[1], 16, 150, 58, ["VOICES", "9 x 13"], print_size=14)
    bb.silk_text(d, (U2[0] - 110, U2[1] + 20), "U2", 14)
    bb.dip(d, U3[0], U3[1], 8, 112, 58, ["DAC", "16 BIT"], print_size=14)
    bb.silk_text(d, (U3[0] - 90, U3[1] + 20), "U3", 14)
    bb.motor(d, MOTOR[0], MOTOR[1], 34, "CAPSTAN")
    bb.silk_text(d, (MOTOR[0] - 70, MOTOR[1] - 40), "M1", 13)
    bb.trimpot(d, RV1[0], RV1[1], 28, 60)
    bb.silk_text(d, (RV1[0] - 12, RV1[1] + 22), "RV1", 13)
    bb.tape_head(d, HEAD[0], HEAD[1], 70, 40)
    bb.silk_text(d, (HEAD[0] - 20, HEAD[1] - 36), "HD1", 13)
    bb.motor(d, ROLLER[0], ROLLER[1], 24, "PINCH")
    bb.trimpot(d, BIAS[0], BIAS[1], 26, 10)
    bb.silk_text(d, (BIAS[0] - 12, BIAS[1] + 22), "RV2  BIAS", 13)
    bb.battery_9v(d, BATT[0], BATT[1], 150, 84)
    bb.silk_text(d, (BATT[0] + 40, BATT[1] - 22), "BT1  9V", 14, bold=True)
    for c in CONTACTS:
        bb.body_contact(d, c[0], c[1])
    for k in range(3):
        bb.silk_rect(d, (JMP[0] - 30 + k * 34 - 12, JMP[1] - 10, JMP[0] - 30 + k * 34 + 12, JMP[1] + 10), r=3)
    bb.silk_text(d, (JMP[0] - 40, JMP[1] + 16), "JP1  STOCK WORN RAW", 12)
    bb.film_box(d, 540, 540, 34, 18, "100n")
    bb.silk_text(d, (536, 564), "C7", 12)
    bb.resistor(d, 380, 450, 536)
    bb.silk_text(d, (410, 512), "R9", 13)


SPEC = dict(
    mask="sand",
    title="NINE LIVEZ",
    rev="REV GC-48",
    mascot=("cat", 560, 232, 0.52),
    seed=48,
    top=[
        dict(kind="knob", param="Capstan", name="Capstan", pad_dx=LPAD, to=(MOTOR[0] - 30, MOTOR[1] + 8),
             path=bb.route_hv(lpad(0), (MOTOR[0] - 30, MOTOR[1] + 8))),
        dict(kind="knob", param="Dropout", name="Dropout", pad_dx=LPAD, to=(HEAD[0] - 20, HEAD[1] + 24),
             path=bb.route_hv(lpad(1), (HEAD[0] - 20, HEAD[1] + 24))),
        dict(kind="knob", param="Pinch", name="Pinch", pad_dx=LPAD, to=(ROLLER[0] - 20, ROLLER[1] + 10),
             path=bb.route_hv(lpad(2), (ROLLER[0] - 20, ROLLER[1] + 10))),
        dict(kind="knob", param="Bias", name="Bias", pad_dx=LPAD, to=(BIAS[0] + 12, BIAS[1] + 4),
             path=bb.route_hv(lpad(3), (BIAS[0] + 12, BIAS[1] + 4))),
    ],
    bottom=[
        dict(kind="knob", param="Hum", name="Hum", pad_dx=RPAD, to=(CONTACTS[1][0], CONTACTS[1][1] - 12),
             path=bb.route_hv(rpad(0), (CONTACTS[1][0], CONTACTS[1][1] - 12))),
        dict(kind="knob", param="Ghost", name="Ghost", pad_dx=RPAD, to=(U3[0] + 66, U3[1]),
             path=bb.route_hv(rpad(1), (U3[0] + 66, U3[1]))),
        dict(kind="seg", param="Tape", name="Tape", options=["Stock", "Worn", "Raw"]),
        dict(kind="toggle", param="Bend", name="BEND"),
    ],
    traces=[
        [(U1[0] + 64, U1[1]), (U2[0] - 80, U2[1])],                              # tracker -> voice memory
        [(U2[0], U2[1] + 36), (U2[0], U3[1] - 36)],                              # memory -> DAC
        [(U1[0], U1[1] + 36), (U1[0], 250), (MOTOR[0], MOTOR[1] - 34)],          # tracker -> motor
        [(HEAD[0] + 36, HEAD[1]), (U3[0] - 64, U3[1])],                          # head <-> DAC
        [(BATT[0] + 70, BATT[1]), (BATT[0] + 70, 400), (RV1[0], 400), (RV1[0], RV1[1] - 14)],   # supply
    ],
    parts=parts,
    tape=[(520, 380, 70, 20, -8, 48)],
    wires=[
        ((HEAD[0] - 10, HEAD[1] + 26), (HEAD[0] - 40, HEAD[1] + 70), (HEAD[0] + 40, HEAD[1] + 70), (HEAD[0] + 14, HEAD[1] + 26), (240, 200, 40)),   # DROPOUT short
        ((U2[0] + 46, U2[1] + 30), (U2[0] + 80, U2[1] + 80), (U2[0] + 80, U2[1] + 10), (U2[0] + 56, U2[1] - 30), (60, 160, 236)),
    ],
    leads=[((U3[0] + 70, U3[1] + 4), (HEAD[0] + 40, HEAD[1] - 14), -20, 160, (220, 40, 40), 50)],     # GHOST: output -> head
    glue=[(RV1[0] + 18, RV1[1] + 8, 18, 12)],
    kapton=[(JMP[0] + 6, JMP[1] - 30, 56, 14, 8, 21)],
    sticker=(1190, 396),
    notes=[
        (404, 168, "who needs a band", 19, -3),
        (610, 160, "follow me", 19, 3),
        (300, 366, "slow the tape", 19, -4),
        (370, 488, "run it hot", 19, 4),
        (860, 290, "lick here", 19, -3),
        (760, 372, "ghost notes", 19, 4),
        (560, 60, "nine lives", 19, -3),
        (1130, 548, "feed it back", 20, -5),
    ],
    arrows=[[(900, 560), (920, 552), (944, 540)]],
    skulls=[(1150, 120, 10)],
    stars=[(360, 250), (944, 500)],
    tag=(840, 395),
    legend=(360, 560),
)

PRODUCT = "Nine Livez"
TABS = ["PEDAL", "BENT"]
ACTIVE = 1
DEMO = {"Capstan": (0.3, "30 %"), "Dropout": (0.0, "Off"), "Pinch": (0.25, "25 %"), "Bias": (0.4, "40 %"),
        "Hum": (0.1, "10 %"), "Ghost": (0.5, "50 %"), "Tape": (1, ""), "Bend": (1, "")}
