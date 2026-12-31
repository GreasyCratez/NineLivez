# Nine Livez

![Nine Livez](docs/screenshots/nine-livez.png)

A tape-replay voice pedal for Akai MPC standalones. Play a guitar, bass or keys through it and it follows the notes you
play (polyphonically) and plays nine old-tape voices along with you: orchestra, cello, strings, flute, clarinet,
saxophone, brass, low choir and high choir. Effect plugin (stereo in and out). By GreasyCratez.

## Controls

| Control | What it does |
|---|---|
| Dry | the untouched input |
| Effect | the voices |
| Attack | swell speed (Brass: how fast its filter opens) |
| Sustain | fade-out after you stop (Brass: the amount of lip buzz at each note's start) |
| Voice | 1 Orchestra, 2 Cello, 3 Strings, 4 Flute, 5 Clarinet, 6 Sax, 7 Brass, 8 Low Choir, 9 High Choir |
| Engage | the footswitch: off = the input untouched (buffered bypass) |
| Level, Tone, Wow, Track, Spread, Hiss, Poly | output trim, dark to bright tilt, extra tape wobble, detection sensitivity, stereo spread, hiss, most notes at once (1 to 6) |

Two pages: **PEDAL** (the 3D pedal and its control deck) and **BENT** (circuit bends: Capstan, Dropout, Pinch, Bias, Hum,
Ghost, Tape, Bend; with Bend off the sound is bit-identical to stock).

Play notes, not noise: it listens from E2 to E6, and one instrument at a time works best.

## Q-Links (Key 61)

| Bank | Q-Link 1 to 4, top to bottom |
|---|---|
| 1 | Dry, Effect, Attack, Sustain |
| 2 | Voice, Engage |
| 3 | Level, Tone, Wow, Track |
| 4 | Spread, Hiss, Poly |
| BENT 1 / 2 | Capstan, Dropout, Pinch, Bias / Hum, Ghost, Tape, Bend |

## Programs (17)

Init, Full Orchestra, Lonely Cello, Small Strings, Flute Line, Clarinet Chords, Vintage Sax, Brass Section, Low Choir,
High Choir, Slow Swell Strings, Seasick Tape, Tight Pluck, and four "Bent: ..." programs (Dying Motor, Shedding Oxide,
Hot Bias, Ghost Tape). Init is level matched (within 1.2 dB of bypass on a plucked saw chord for every voice).

## Install

Copy the folder `GreasyCratez - VST - Nine Livez` into a `VST2 Plugins` folder at the top of an MPC drive. The MPC must
run MPC OS 3.10.1 or later with External plugins enabled (Preferences → Enhancements (Beta) → Enable Enhancements and
External Plugin Support).

## MPC Sample (Knob FX)

Nine Livez runs there as a Knob FX (firmware 1.4.0 or later; MIDI Config → Dev Enhancements (Beta), then Custom Plug-In
Support), installed through the microSD card in SD Card Access mode. These six knobs are all there is on it:

| Knob | Normal | SHIFT |
|---|---|---|
| 1 | Voice | Attack |
| 2 | Effect | Sustain |
| 3 | Dry | Tone |

Program 0 on the MPC Sample: engaged, Orchestra, Dry 60 %, Effect 70 %, Track 50 %, Poly 6. Nothing needs a footswitch.

## Credits: where the voices come from

- **Cello, strings, orchestra, flute, clarinet, brass:** made from recordings in the **VSCO 2 Community Edition** by
  Versilian Studios, released as CC0 1.0 (public domain dedication): <https://github.com/sgossner/VSCO-2-CE> (Cello,
  Violin and Viola Sections, Flute, Clarinet, Trumpet, Tenor Trombone and F Horn).
- **Saxophone:** made from the **Versilian Community Sample Library (VCSL)**, CC0 1.0:
  <https://github.com/sgossner/VCSL> (Tenor Saxophone, non-vibrato).
- **Low Choir and High Choir:** synthesised by us (`tools/make_voices.py`). No choir recordings are used.

Orchestra = violins + violas + F horn, Strings = violins + violas, Brass = trumpet + trombone + horn by range. Each
recording was tuned to A440 (worst correction 7.5 cents), resampled to 13 root notes per voice, then given wow and
flutter, saturation, a roll-off near 6 kHz, hiss and an 8 second tape fade. The original recordings are not included;
`tools/make_voices_cc0.py <source folder>` rebuilds the set from the downloads. The same credits travel with the plugin
in `Content/voices/CREDITS.txt`.

## How it works

49 semitone band-pass resonators (E2 to E6, in decimated octave groups) with envelope followers, harmonic suppression
and hysteresis name the notes you play; each name starts a player on a tape-voice sample (about 8 s per note, 6 players).
The voices are in `Content/voices` (27.7 MB, 16 kHz / 16 bit mono); a set with the same folder and note names replaces it
with no code change (docs/DESIGN.md, "Voice sets").

## Status

**Tested on an MPC Key 61** (MPC OS 3.11.0.12): 0.1.5 on 2026-12-20, 0.2.0 on 2026-12-21. 0.2.1 (note detector change) has not been tried on an MPC yet. Not tried on a 64-bit MPC or on an MPC Sample.

Measured on the PC (tests/dsp_test.cpp, 48 kHz, synthetic tones):

- plucked saw, every semitone E2 to E6: 49 of 49 clean, latency median 31 ms (p90 55 ms), no wrong-note hops; two-note
  chords (fifth, third, fourth, octave) 40 of 40 exact, triads 20 of 20, chord latency 33 to 55 ms;
- piano-like tones (weak low fundamental, inharmonic partials): single notes 49 of 49,
  fifths, thirds and fourths 30 of 30, triads 20 of 20, octave pairs 6 of 10 (the upper note is masked as a
  harmonic);
- voice pitch: worst error 6.2 cents over 9 voices x 4 notes (includes the baked wow);
- CPU: 0.3 % of one PC core for busy chords. The MPC's ARM core is slower and the load there has not been measured.
  Memory: 27.7 MB of samples per instance.

## Limits

- Pitch bends are not followed (semitone steps), and there are at most 6 notes at once.
- Latency is about 30 ms or more by design: a note cannot be named before a little of it has been heard.
- The range is E2 to E6.
- Some registers are stretched a long way from the nearest recording (the low end of the flute and the top of the brass
  most of all).
- The seven recorded voices carry their own vibrato and room; the two choirs are synthesised and sound it.
- There is one stereo output with the mix; no separate dry output.

## Changes

- **0.2.1** (2026-12-26): fewer wrong and extra notes on sources with strong harmonics, such as acoustic guitar and
  violin. A note has to hold longer before it starts and stops, so notes start about 20 ms later. It reduces false
  notes, it does not remove them ([issue 1](https://github.com/GreasyCratez/NineLivez/issues/1)).
- **0.2.0** (2026-12-21): new 3D look. The pedal is a path-traced box on a butcher-block desk with live knob pointers, LED
  and a red paw on the chosen voice; a black control deck beside it holds the four Q-Link banks and nine voice keys. Skin
  only: sound, parameters, programs and Q-Links are unchanged.
- **0.1.5** (2026-12-20): first public release. BENT Tape = Raw now does something: the bare tape head with no playback
  EQ, the opposite of Worn (a +9 dB high shelf from about 1 kHz, level-trimmed). The Greasy.wtf mark replaces the typed
  name on the pedal face and the OURS panel.
- 0.1.4 (not published): a preset pick in the MPC's PRESET menu moves the knobs to the preset's values.
- 0.1.3 (not published): status lamps glow when on and stay dark when off.
- 0.1.2 (not published): new gloss-white pedal skin.
- 0.1.1 (not published): seven voices rebuilt from CC0 recordings.
- 0.1.0 (not published): first build, all voices synthesised.

## Build

From the SDK root: `python "plugins/Nine Livez/tools/build_all.py"` (tests, native build, skin, arm32 + arm64, host_sim,
zip). Design notes: [docs/DESIGN.md](docs/DESIGN.md).

## Contact

Found a bug? Open an issue here with the plugin version, your MPC model and MPC OS version.
Anything else: [support@greasy.wtf](mailto:support@greasy.wtf). New releases and announcements:
[Discord](https://greasy.wtf/discord). Made something with it? We love being tagged:
[X @GreasyCratez](https://x.com/GreasyCratez) · [Instagram @greasy.wtf](https://instagram.com/greasy.wtf) ·
[Reddit u/GreasyCratez](https://www.reddit.com/user/GreasyCratez/),
or post it in #show-and-tell on [Discord](https://greasy.wtf/discord).
All GreasyCratez plugins: [greasy.wtf/cratez](https://greasy.wtf/cratez) and [mpcplug.com](https://mpcplug.com).
The plugins are free. [Leave a tip](https://ko-fi.com/greazy).

## Licence

MIT licence, Copyright (c) 2026 GreasyCratez. No third-party DSP code. The voices are derived from CC0 recordings or
synthesised by us (see Credits). The fonts in `tools/fonts/` used for the skin art are under the SIL Open Font License
(licence files beside them).
