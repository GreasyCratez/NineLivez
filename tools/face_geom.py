"""Nine Livez face geometry, shared by the print (face_paint.py), the 3D bake (render_pedal.py) and the skin
(make_skin.py). No dependencies.

Face units = pixels of the flat print at 1:1: 492 wide x 616 tall (a portrait die-cast box, 4.0 x 5.01 in), origin top
left. Model space (Blender): inches, x to the right, y to the back (top of the pedal), z up, origin under the box's
centre.
"""
FW, FH = 492, 616
PED_W = 4.0                              # inches across
PED_L = PED_W * FH / FW                  # 5.01 deep
PED_H = 1.45                             # box height
UNIT = PED_W / FW                        # inches per face unit
ENAMEL = (231, 233, 229)                 # the white powder coat: the print's ground and the box walls

# the four black knobs in a row (parameter name -> face u, v), and the white voice selector
KNOBS = {"Dry": (69.0, 98.0), "Effect": (187.0, 98.0), "Attack": (305.0, 98.0), "Sustain": (423.0, 98.0)}
KNOB_R = 41.0                            # black knob radius, face units
KNOB_H = 0.46                            # inches tall
NAME_V = 160.0                           # the printed names under the knobs
VOICE_C = (364.0, 276.0)
VOICE_R = 33.0
VOICE_H = 0.40
VOICE_NUM_R = 59.0                       # the numerals 1..9 round it
VOICE_SWEEP = 240.0

LED = (241.0, 266.0)
LED_R = 9.0
FOOTSWITCH = (248.0, 474.0)

# the printed voice list: left edge, first line's top, pitch, width, line height, and the paw at each line's end
LIST_U, LIST_V, LIST_PITCH, LIST_W, LIST_H = 292.0, 322.0, 23.0, 156.0, 23.0
PAWS = [(LIST_U + LIST_W - 11.5 + (1.2 if (k + 1) % 2 else -1.2), LIST_V + k * LIST_PITCH + LIST_H / 2.0 - 0.5)
        for k in range(9)]
PAW_S = 15.5                             # paw size, face units
PAW_TILT = [16 if (k + 1) % 2 else -16 for k in range(9)]

MARK_V, MARK_W = 530.0, 118.0            # the Greasy.wtf mark: top edge and width
TAG_V = 586.0

# jacks in the side walls (face v): output + effect on the left, input on the right
JACKS_LEFT = (294.0, 480.0)
JACKS_RIGHT = (394.0,)


def model_xy(u, v):
    """Face units -> model x, y."""
    return (u - FW / 2.0) * UNIT, (FH / 2.0 - v) * UNIT
