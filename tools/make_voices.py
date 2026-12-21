#!/usr/bin/env python3
"""Nine Livez: makes our own tape-replay voice set (additive / formant / filtered-noise synthesis, "printed to tape").

    python tools/make_voices.py [--out Content/voices] [--force]

Writes Content/voices/<voice>/<note>.wav for the nine voices of the panel, 13 root notes each (E2, G#2, C3 ... E6, a
major third apart), 16 kHz, 16 bit, mono, 8 seconds, like a tape frame that runs out. Everything is generated from
code (no recordings, no third-party samples), numpy only. The plugin finds the files by voice folder + note name
("E2.wav", "G#2.wav"; "040.wav" with the MIDI number works too), so a CC0 set dropped into the same folders
replaces ours without any code change (docs/DESIGN.md, "Voice sets").

Per voice (the panel's list):
  orchestra  strings + a brass layer + an octave below       cello     bowed, body formants, delayed vibrato
  strings    four detuned players, each with own vibrato      flute     near-sine tone with breath noise
  clarinet   odd harmonics                                    saxophone reed formant, a little growl
  brass      bright attack that settles                       low choir / high choir  formant-filtered pulses, ensemble
Tape print: soft saturation, wow and flutter baked in (about 2 cents), a bandwidth roll-off near 6 kHz, hiss, an 8 s
fade, a deterministic per-key level variation.
"""
import argparse
import math
import os
import struct
import sys

import numpy as np

SR = 16000
SECONDS = 8.0
N = int(SR * SECONDS)
ROOTS = list(range(40, 89, 4))        # E2 .. E6
VOICES = ["orchestra", "cello", "strings", "flute", "clarinet", "saxophone", "brass", "low-choir", "high-choir"]
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def note_name(m):
    return "%s%d" % (NAMES[m % 12], m // 12 - 1)


def hz(m):
    return 440.0 * 2.0 ** ((m - 69) / 12.0)


T = np.arange(N) / SR


def fft_filter(x, gain_fn):
    spec = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1.0 / SR)
    return np.fft.irfft(spec * gain_fn(f), len(x))


def noise(rng, lo, hi):
    """Band-limited noise, unit RMS."""
    x = rng.standard_normal(N)
    y = fft_filter(x, lambda f: ((f >= lo) & (f <= hi)).astype(float) * 1.0)
    return y / (np.std(y) + 1e-12)


def ramp(t0, t1):
    return np.clip((T - t0) / max(t1 - t0, 1e-6), 0.0, 1.0)


def additive(f0, amp_fn, vib_depth=0.004, vib_rate=5.2, vib_delay=0.6, phase0=0.0, drift=0.0, rng=None, limit=6800.0):
    """Sum of harmonics n * f0 with weights amp_fn(n, f) and a vibrato that fades in after vib_delay seconds."""
    vib = vib_depth * np.sin(2 * np.pi * vib_rate * T + phase0) * ramp(vib_delay * 0.4, vib_delay + 0.8)
    if drift and rng is not None:
        w = fft_filter(rng.standard_normal(N), lambda f: (f < 0.8).astype(float))
        vib = vib + drift * w / (np.std(w) + 1e-12)
    inst = f0 * (1.0 + vib)
    ph = 2 * np.pi * np.cumsum(inst) / SR + phase0
    out = np.zeros(N)
    n = 1
    while n * f0 < limit:
        a = amp_fn(n, n * f0)
        if a > 1e-4:
            out += a * np.sin(n * ph)
        n += 1
    return out


def formant_gain(f, formants):
    """Resonance curve: sum of broad peaks (centre, gain, bandwidth)."""
    g = 0.03
    for c, a, bw in formants:
        g += a / (1.0 + ((f - c) / bw) ** 2)
    return g


def env_slow(rng, depth=0.12, rate=0.7):
    w = fft_filter(rng.standard_normal(N), lambda f: (f < rate).astype(float))
    w = w / (np.std(w) + 1e-12)
    return 1.0 + depth * w


# ---------------------------------------------------------------------------------------------------------------
def voice_cello(m, rng):
    f0 = hz(m)
    body = [(250, 1.0, 90), (600, 0.7, 160), (1500, 0.3, 400)]
    x = additive(f0, lambda n, f: n ** -0.95 * (0.6 + formant_gain(f, body)), 0.0045, 5.3, 0.7, rng=rng, drift=0.0008)
    x = x * env_slow(rng, 0.10)
    bow = noise(rng, 1500, 5000) * 0.02 * env_slow(rng, 0.3)
    return x + bow


def voice_strings(m, rng):
    f0 = hz(m)
    out = np.zeros(N)
    for k, det in enumerate((-7, -2.5, 3, 8)):
        f = f0 * 2 ** (det / 1200.0)
        out += additive(f, lambda n, ff: n ** -1.1 * (1.0 if ff < 3200 else 0.5), 0.0035 + 0.0005 * k, 4.8 + 0.35 * k, 0.5 + 0.2 * k,
                        phase0=1.7 * k, rng=rng, drift=0.0006)
    out = out / 4.0 * env_slow(rng, 0.08)
    return out + noise(rng, 2000, 6000) * 0.012


def voice_flute(m, rng):
    f0 = hz(m)
    x = additive(f0, lambda n, f: {1: 1.0, 2: 0.22, 3: 0.07, 4: 0.025}.get(n, 0.01 / n), 0.003, 5.0, 1.0, rng=rng, drift=0.0006)
    br = noise(rng, f0 * 1.5, f0 * 4.5 + 300) * 0.055
    return x * env_slow(rng, 0.06, 0.5) + br


def voice_clarinet(m, rng):
    f0 = hz(m)
    x = additive(f0, lambda n, f: (n ** -1.0) if n % 2 == 1 else 0.04 / n, 0.0015, 5.0, 1.5, rng=rng, drift=0.0004)
    return x * env_slow(rng, 0.05) + noise(rng, 1000, 4000) * 0.01


def voice_sax(m, rng):
    f0 = hz(m)
    reed = [(1250, 1.0, 380), (2600, 0.4, 600)]
    x = additive(f0, lambda n, f: n ** -0.75 * (0.25 + formant_gain(f, reed)), 0.0035, 5.6, 0.8, rng=rng, drift=0.0007)
    growl = 1.0 + 0.10 * np.sin(2 * np.pi * 31.0 * T)
    return x * growl * env_slow(rng, 0.08) + noise(rng, 800, 4500) * 0.02


def voice_brass(m, rng):
    f0 = hz(m)
    out = np.zeros(N)
    # brightness settles from a bright blat: the harmonic weights decay with time in two bands
    base = additive(f0, lambda n, f: n ** -0.55 if f < 2600 else 0.0, 0.0025, 5.0, 1.2, rng=rng, drift=0.0005)
    hi = additive(f0, lambda n, f: n ** -0.55 if 2600 <= f < 6500 else 0.0, 0.0025, 5.0, 1.2, rng=rng, drift=0.0005)
    out = base + hi * (0.25 + 0.75 * np.exp(-T / 0.35))
    out = out * (1.0 + 0.4 * np.exp(-T / 0.05))
    return out * env_slow(rng, 0.06) + noise(rng, 2500, 6000) * 0.01


def voice_choir(m, rng, formants, ens=6, breath=0.02):
    f0 = hz(m)
    out = np.zeros(N)
    for k in range(ens):
        det = rng.uniform(-14, 14)
        f = f0 * 2 ** (det / 1200.0)
        fshift = rng.uniform(0.92, 1.08)
        fm = [(c * fshift, a, bw) for c, a, bw in formants]
        out += additive(f, lambda n, ff: n ** -0.7 * formant_gain(ff, fm), 0.004, rng.uniform(4.3, 5.9), rng.uniform(0.3, 1.2),
                        phase0=rng.uniform(0, 6.28), rng=rng, drift=0.001)
    out = out / ens * env_slow(rng, 0.1, 0.9)
    return out + noise(rng, 1500, 5500) * breath


def voice_low_choir(m, rng):
    return voice_choir(m, rng, [(430, 1.0, 110), (850, 0.5, 160), (2300, 0.15, 300)], 6)


def voice_high_choir(m, rng):
    return voice_choir(m, rng, [(750, 1.0, 140), (1150, 0.7, 180), (2900, 0.3, 300)], 5, breath=0.03)


def voice_orchestra(m, rng):
    lo = voice_strings(max(m - 12, 28), rng) * 0.45
    st = voice_strings(m, rng) * 0.8
    br = voice_brass(m, rng) * 0.35
    ch = voice_cello(m, rng) * 0.4
    return st + lo + br + ch


MAKERS = {"orchestra": voice_orchestra, "cello": voice_cello, "strings": voice_strings, "flute": voice_flute,
          "clarinet": voice_clarinet, "saxophone": voice_sax, "brass": voice_brass,
          "low-choir": voice_low_choir, "high-choir": voice_high_choir}
LEVEL = {"orchestra": 1.0, "cello": 1.0, "strings": 1.0, "flute": 1.0, "clarinet": 0.9, "saxophone": 0.9, "brass": 0.85,
         "low-choir": 1.0, "high-choir": 1.0}


def print_to_tape(x, m, voice, rng):
    """Saturation, wow / flutter (resampling the take), a bandwidth roll-off, hiss, the 8 s fade."""
    wow = 0.0011 * np.sin(2 * np.pi * 0.55 * T + rng.uniform(0, 6)) + 0.0004 * np.sin(2 * np.pi * 6.7 * T + rng.uniform(0, 6))
    pos = np.cumsum(1.0 + wow)
    pos = pos / pos[-1] * (N - 2)
    x = np.interp(pos, np.arange(N), x)
    x = x / (np.sqrt(np.mean(x ** 2)) + 1e-9) * 0.16 * LEVEL[voice]
    x = np.tanh(1.8 * x) / 1.8                       # tape compression
    x = fft_filter(x, lambda f: 1.0 / np.sqrt(1.0 + (f / 6200.0) ** 4))
    x = x + 0.0025 * noise(rng, 100, 6500)           # hiss
    x = x * ramp(0.0, 0.004)
    fade = np.where(T > SECONDS - 1.2, 0.5 + 0.5 * np.cos(np.pi * (T - (SECONDS - 1.2)) / 1.2), 1.0)
    x = x * fade
    # per-key level variation: deterministic, within about +-1.5 dB, plus a mild tilt (tapes were louder in the middle)
    lv = 10 ** ((((m * 37 + len(voice) * 11) % 7) - 3) * 0.5 / 20.0)
    return x * lv


def write_wav(path, x):
    x = np.clip(x, -1.0, 1.0)
    pcm = (x * 32767.0).astype("<i2").tobytes()
    with open(path, "wb") as f:
        f.write(b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVE")
        f.write(b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, SR, SR * 2, 2, 16))
        f.write(b"data" + struct.pack("<I", len(pcm)) + pcm)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(here, "..", "Content", "voices"))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    made = 0
    for vi, v in enumerate(VOICES):
        d = os.path.join(a.out, v)
        os.makedirs(d, exist_ok=True)
        for m in ROOTS:
            p = os.path.join(d, note_name(m) + ".wav")
            if os.path.isfile(p) and not a.force:
                continue
            rng = np.random.default_rng(1000 * vi + m)
            x = MAKERS[v](m, rng)
            write_wav(p, print_to_tape(x, m, v, rng))
            made += 1
    print("make_voices: %d files written (%s)" % (made, os.path.abspath(a.out)))


if __name__ == "__main__":
    main()
