# Nine Livez: design notes

A polyphonic pitch tracker that plays tape-voice samples: the idea of a tape-replay pedal, built from scratch for the
MPC. All code and art are our own; the sample sources are listed below.

## Controls and parameters

| Param | Control | Range / behaviour |
|---|---|---|
| 0 | `Level` | output trim, harmless (the host nudges parameter 0 on load) |
| 1 | `Dry` | level of the untouched input, 0 to 100 % |
| 2 | `Effect` | level of the voices |
| 3 | `Attack` | 3 ms to 1.2 s (squared law). Brass: a low-pass opens 450 Hz to 7 kHz over 40 ms to 1.4 s, amplitude attack 4 ms |
| 4 | `Sustain` | fade-out 40 ms to 3 s. Brass: fixed 250 ms release, Sustain = onset buzz (31 Hz tremolo + noise burst, 140 ms) |
| 5 | `Voice` | 9 choices, a knob plus a list of touch buttons |
| 6 | `Engage` | footswitch; off = the input untouched (bit exact, tested), 20 ms crossfade |
| 7-12 | `Tone`, `Wow`, `Track`, `Spread`, `Hiss`, `Poly` | tilt, extra wobble, sensitivity (0.02 to 0.002 input amplitude), stereo, hiss, 1 to 6 notes |
| 13-20 | BENT | Capstan, Dropout, Pinch, Bias, Hum, Ghost, Tape, Bend |

21 parameters. Order and ids are frozen.

## Engine

`src/nine_engine.h` (shared with `tests/dsp_test.cpp`), `src/NineLivez.cpp` (parameters, programs), `src/nine_params.h`.

**Note detection** (`nnl::Detector`). Mono sum, then a decimation chain (two 2nd-order low-passes per stage at 0.2 x the
stage's input rate, stages /2 /4 /8 /16 /32) into four octave groups: E2..D#3 at fs/32, E3..D#4 at fs/16, E4..D#5 at
fs/8, E5..E6 at fs/4. 49 semitone band-pass resonators (Q 18, constant 0 dB peak) with a rectify-and-smooth envelope
follower each (time constant max(10 ms, 3 / f)). Every 128 input samples: take the local maxima above max(threshold,
16 % of the loudest); drop a maximum when the note 12 / 19 / 24 / 28 / 31 semitones below is louder by
1.1 / 1.15 / 1.3 / 1.5 / 1.6 (its harmonics); hysteresis (2 hops on, 4 hops below 55 % of the threshold off); keep the
strongest `Poly` notes. About 0.1 % of a PC core.

**Voices** (`nnl::VoiceBank`, 6 players). `Content/voices/<voice>/<note>.wav`, nearest root pitched by cubic
interpolation, tape wow (0.55 Hz) and flutter (6.3 Hz) shared by all players, per-note level variation, stereo spread by
note, Attack / Sustain envelope, brass filter sweep, Tone tilt, hiss. The whole set stays in RAM as int16 (27.7 MB). No
allocation, locks, I/O or per-sample transcendental in `process()`.

**Latency**: the detector needs about 12 ms median (p90 36 ms) from the onset of a plucked note; chords 17 to 33 ms. The
players start at the next block after that. A 49-band tracker cannot name a note before it has heard a period or two of
the lowest strings. Pitch bends are not followed.

## Voice sets

Seven voices are made from CC0 recordings (VSCO 2 Community Edition and VCSL, Versilian Studios) by
`tools/make_voices_cc0.py <source folder>`; the two choirs are synthesised by `tools/make_voices.py` (numpy only,
deterministic), which can also make a fully synthesised fallback set. Both "print to tape": saturation, wow and flutter,
a roll-off near 6 kHz, hiss, an 8 s fade, per-key level variation. 9 voices x 13 roots (E2, G#2, C3 ... E6, a major
third apart) at 16 kHz / 16 bit / mono. Where a root lies outside a recording's range, the nearest recording is shifted
(up to 23 semitones at the extremes).

The loader tries `<note>.wav` ("C#3.wav", "A2.wav") and `<midi>.wav` ("040.wav") for every MIDI note 28..100 in each
voice folder (`orchestra`, `cello`, `strings`, `flute`, `clarinet`, `saxophone`, `brass`, `low-choir`, `high-choir`), at
any sample rate, mono or stereo, any root spacing. The loader caps a file at 8.6 s.

## BENT (GC-48)

Capstan (the tape slows by up to 5 semitones, weaving), Dropout (random dips, as when oxide sheds), Pinch (10.5 Hz
flutter up to +-45 cents), Bias (saturation up to a fuzz), Hum (60 Hz + harmonic + hiss), Ghost (170 ms pre-echo with
feedback), Tape (Stock / Worn: 2.4 kHz low-pass and double wow / Raw: bright high shelf, no playback EQ). Bend off is
bit-identical to stock (tested).

## MPC Sample (Knob FX)

`shortName` NINE LIVEZ. Knobs: Voice, Effect, Dry. SHIFT: Attack, Sustain, Tone. Everything else stays at program 0
(Init): engaged, Dry 60 %, Effect 70 %, Orchestra, Track 50 %, Poly 6. Nothing waits for a footswitch.

## Skin

0.2.0 (2026-12-21), the family's 3D pedal route (handbook pedal-3d-process.md, desk-and-margins.md):

- `tools/face_paint.py` paints the flat print (our own art: the black cat on a tape keyboard with its tail curling into a
  9, the voice list with paw prints, the Greasy.wtf mark via `tools/gc_mark.py`). `tools/face_geom.py` holds positions.
- `tools/render_pedal.py` (Blender 5.x) bakes `tools/chassis/`: the plate, the desk (`-- --desk`, after
  `python tools/desk_wood.py`) and the deck's knobs and footswitch (`-- --deck`). Checked in; a normal build needs no
  Blender.
- `tools/make_skin.py` draws the pointers, paw, LED and the black control deck (four columns, one per Q-Link bank; the
  voice column has nine tape keys). The BENT page is the family board, unchanged.
