#!/usr/bin/env python3
"""Nine Livez: builds Content/voices from real CC0 recordings ("printed to tape"), numpy only.

    python -I tools/make_voices_cc0.py <source folder> [--out Content/voices]

<source folder> holds VSCO-2-CE\\ (Versilian Studios, CC0 1.0) and VCSL\\ (CC0 1.0); the recordings are only read (24-bit
stereo WAV, Python's wave module) and never copied or shipped as they are. Per voice:

  cello       Cello Section (susvib)             strings    Violin + Viola Sections (susVib), weighted by range
  orchestra   violins + violas + F horn layered  flute      Flute (susvib)
  clarinet    Clarinet (susLong)                 saxophone  VCSL Tenor Saxophone, Non-Vibrato, Main
  brass       Trumpet + Tenor Trombone + F Horn (sus) layered by range
  low-choir, high-choir: no CC0 choir exists, so they stay our synthesised ones (tools/make_voices.py)

One mid velocity layer, first round robin. Every source recording's pitch is measured (autocorrelation at the original
rate) and corrected to A440 equal temperament; the 13 roots per voice (E2, G#2 ... E6, a major third apart) are made
from the nearest recording by FFT resampling, so playback shifts stay within +-2 semitones and the ends are filled by
shifting the nearest recording. Then printed to tape: wow / flutter, tanh saturation, a roll-off near 6 kHz, hiss, the 8 s
fade, per-key level wobble; all voices are normalised to the same loudness. 16 kHz / 16 bit / mono, like make_voices.py.
"""
import argparse
import glob
import math
import os
import re
import sys
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_voices as mv  # noqa: E402  (the synthesised fallback / the choirs)

SR = 16000
MAXSEC = 8.0
ROOTS = mv.ROOTS
NOTE = re.compile(r"_([A-G]#?)(-?\d)_")
SEMI = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def read_wav(path):
    with wave.open(path, "rb") as w:
        ch, sw, sr, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
    if sw == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        v = (b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16))
        v = np.where(v >= 1 << 23, v - (1 << 24), v).astype(np.float64) / (1 << 23)
    elif sw == 2:
        v = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif sw == 4:
        v = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2147483648.0
    else:
        raise ValueError("unsupported sample width %d in %s" % (sw, path))
    v = v.reshape(-1, ch).mean(axis=1)
    return v, sr


def fft_resample(x, newlen):
    """Band-limited resampling to newlen samples (the spectrum is cut or zero-padded)."""
    n = len(x)
    X = np.fft.rfft(x)
    m = newlen // 2 + 1
    Y = np.zeros(m, dtype=complex)
    k = min(m, len(X))
    Y[:k] = X[:k]
    return np.fft.irfft(Y, newlen) * (newlen / n)


def measure_hz(x, sr):
    """Fundamental by autocorrelation with a parabolic peak (window: 1.5 s from the middle of the take)."""
    n = len(x)
    seg = x[max(0, n // 2 - int(0.75 * sr)): n // 2 + int(0.75 * sr)]
    seg = seg - seg.mean()
    seg = seg * np.hanning(len(seg))
    F = np.fft.rfft(seg, 2 * len(seg))
    ac = np.fft.irfft(F * np.conj(F))[: len(seg)]
    ac /= ac[0] + 1e-12
    lmin, lmax = int(sr / 2000.0), int(sr / 45.0)
    sub = ac[lmin:lmax]
    peak = sub.max()
    # the shortest lag whose peak is within 85 % of the best (avoids sub-octave picks)
    cand = [i for i in range(1, len(sub) - 1) if sub[i] >= sub[i - 1] and sub[i] >= sub[i + 1] and sub[i] >= 0.85 * peak]
    i = cand[0] + 0
    l = lmin + i
    y0, y1, y2 = ac[l - 1], ac[l], ac[l + 1]
    d = y0 - 2 * y1 + y2
    off = 0.5 * (y0 - y2) / d if abs(d) > 1e-12 else 0.0
    return sr / (l + off)


class Source:
    """One tuned recording: audio at its own rate, its measured frequency, its nominal MIDI note and correction."""
    def __init__(self, path):
        x, sr = read_wav(path)
        a = np.abs(x)
        thr = max(a.max() * 0.003, 1e-5)
        start = int(np.argmax(a > thr))
        self.x, self.sr = x[max(0, start - 200):], sr
        self.hz = measure_hz(self.x, sr)
        self.midi_f = 69 + 12 * math.log2(self.hz / 440.0)
        self.midi = int(round(self.midi_f))
        self.cents = (self.midi_f - self.midi) * 100.0
        self.path = path


def pick_mid(files):
    """files: list of (note key, layer, path). One mid-velocity layer (the median, lower of two), first round robin per note."""
    by = {}
    for note, layer, rr, path in files:
        by.setdefault(note, {}).setdefault(layer, []).append((rr, path))
    out = []
    for note, layers in by.items():
        ks = sorted(layers)
        k = ks[(len(ks) - 1) // 2]
        out.append(sorted(layers[k])[0][1])
    return out


def collect(folder, pattern):
    files = []
    for p in sorted(glob.glob(os.path.join(folder, "*.wav"))):
        nm = os.path.basename(p)
        m = re.search(pattern, nm)
        if not m:
            continue
        note = m.group(1)
        layer = int(m.group(2))
        rr = int(m.group(3)) if m.lastindex >= 3 and m.group(3) else 1
        files.append((note, layer, rr, p))
    return pick_mid(files)


def load_set(folder, pattern):
    srcs = [Source(p) for p in collect(folder, pattern)]
    srcs.sort(key=lambda s: s.midi_f)
    return srcs


def render_root(srcs, target_midi):
    """Nearest recording, resampled to exactly the target pitch (this includes the A440 correction), at SR."""
    s = min(srcs, key=lambda q: abs(q.midi_f - target_midi))
    f_t = 440.0 * 2 ** ((target_midi - 69) / 12.0)
    rho = f_t / s.hz
    newlen = int(round(len(s.x) * SR / (s.sr * rho)))
    return fft_resample(s.x, newlen), abs(s.midi_f - target_midi)


def smooth(x, a, b):
    return min(1.0, max(0.0, (x - a) / (b - a)))


def mix_layers(parts):
    n = max(len(p) for p, _ in parts)
    out = np.zeros(n)
    for p, w in parts:
        out[: len(p)] += w * p
    return out


def print_to_tape(x, m, voice, rng):
    """Wow / flutter, normalise, tanh saturation, 6.2 kHz roll-off, hiss, the tape's fade-out, per-key level wobble."""
    n = min(len(x), int(MAXSEC * SR))
    x = x[:n]
    T = np.arange(n) / SR
    wow = 0.0011 * np.sin(2 * np.pi * 0.55 * T + rng.uniform(0, 6)) + 0.0004 * np.sin(2 * np.pi * 6.7 * T + rng.uniform(0, 6))
    pos = np.cumsum(1.0 + wow)
    pos = pos / pos[-1] * (n - 2)
    x = np.interp(pos, np.arange(n), x)
    act = x[: min(n, 4 * SR)]                                   # loudness of the played part
    x = x / (np.sqrt(np.mean(act ** 2)) + 1e-9) * 0.16
    x = np.tanh(1.8 * x) / 1.8
    f = np.fft.rfftfreq(n, 1.0 / SR)
    x = np.fft.irfft(np.fft.rfft(x) / np.sqrt(1.0 + (f / 6200.0) ** 4), n)
    nz = rng.standard_normal(n)
    nz = np.fft.irfft(np.fft.rfft(nz) * ((f >= 100) & (f <= 6500)), n)
    x = x + 0.0025 * nz / (np.std(nz) + 1e-12)
    fade_len = min(1.2, 0.3 * n / SR)
    x = x * np.clip(T / 0.004, 0.0, 1.0)
    x = x * np.where(T > n / SR - fade_len, 0.5 + 0.5 * np.cos(np.pi * (T - (n / SR - fade_len)) / fade_len), 1.0)
    lv = 10 ** ((((m * 37 + len(voice) * 11) % 7) - 3) * 0.5 / 20.0)
    return x * lv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "Content", "voices"))
    a = ap.parse_args()
    S = a.source
    vs = os.path.join(S, "VSCO-2-CE")
    sets = {
        "cello": load_set(os.path.join(vs, "Strings", "Cello Section", "susvib"), r"_([A-G]#?\d)_v(\d)_(\d)\.wav$"),
        "violin": load_set(os.path.join(vs, "Strings", "Violin Section", "susVib"), r"_([A-G]#?\d)_v(\d)\.wav$"),
        "viola": load_set(os.path.join(vs, "Strings", "Viola Section", "susvib"), r"_([A-G]#?\d)_v(\d)_(\d)\.wav$"),
        "flute": load_set(os.path.join(vs, "Woodwinds", "Flute", "susvib"), r"_([A-G]#?\d)_v(\d)_(\d)\.wav$"),
        "clarinet": load_set(os.path.join(vs, "Woodwinds", "Clarinet", "susLong"), r"_([A-G]#?\d)_v(\d)_rr(\d)"),
        "trumpet": load_set(os.path.join(vs, "Brass", "Trumpet", "sus"), r"_([A-G]#?\d)_v(\d)_rr(\d)"),
        "trombone": load_set(os.path.join(vs, "Brass", "Tenor Trombone", "sus"), r"_([A-G]#?\d)_v(\d)_(\d)\.wav$"),
        "horn": load_set(os.path.join(vs, "Brass", "F Horn", "sus"), r"_([A-G]#?\d)_v(\d)_(\d)\.wav$"),
        "sax": load_set(os.path.join(S, "VCSL", "Aerophones", "Reed Aerophones", "Tenor Saxophone", "Non-Vibrato"),
                        r"Main_([A-G]#?\d)_vl(\d)_rr(\d)\.wav$"),
    }
    worst = 0.0
    wname = ""
    for k, v in sets.items():
        for s in v:
            if abs(s.cents) > worst:
                worst, wname = abs(s.cents), os.path.basename(s.path)
        print("%-9s %2d recordings, MIDI %d..%d, tuning offsets %+.0f .. %+.0f cents" % (
            k, len(v), v[0].midi, v[-1].midi, min(s.cents for s in v), max(s.cents for s in v)))
    print("worst tuning correction: %.1f cents (%s)" % (worst, wname))

    def single(name):
        def f(m):
            x, d = render_root(sets[name], m)
            return x, d
        return f

    def layered(parts):
        def f(m):
            out, dmax = [], 0.0
            for name, wfn in parts:
                w = wfn(m)
                if w <= 0.01:
                    continue
                x, d = render_root(sets[name], m)
                out.append((x, w)); dmax = max(dmax, d)
            return mix_layers(out), dmax
        return f

    makers = {
        "cello": single("cello"),
        "flute": single("flute"),
        "clarinet": single("clarinet"),
        "saxophone": single("sax"),
        "strings": layered([("violin", lambda m: 0.35 + 0.65 * smooth(m, 52, 72)), ("viola", lambda m: 0.35 + 0.65 * (1 - smooth(m, 52, 72)))]),
        "orchestra": layered([("violin", lambda m: 0.4 + 0.3 * smooth(m, 52, 72)), ("viola", lambda m: 0.4 + 0.3 * (1 - smooth(m, 52, 72))),
                              ("horn", lambda m: 0.5)]),
        "brass": layered([("trumpet", lambda m: 0.25 + 0.75 * smooth(m, 54, 72)), ("trombone", lambda m: 0.25 + 0.75 * (1 - smooth(m, 48, 66))),
                          ("horn", lambda m: 0.6)]),
    }
    maxshift = 0.0
    for vi, v in enumerate(mv.VOICES):
        d = os.path.join(a.out, v)
        os.makedirs(d, exist_ok=True)
        if v not in makers:
            if not glob.glob(os.path.join(d, "*.wav")):
                for m in ROOTS:
                    rng = np.random.default_rng(1000 * vi + m)
                    mv.write_wav(os.path.join(d, mv.note_name(m) + ".wav"), mv.print_to_tape(mv.MAKERS[v](m, rng), m, v, rng))
            continue
        for m in ROOTS:
            x, shift = makers[v](m)
            maxshift = max(maxshift, shift)
            rng = np.random.default_rng(5000 + 1000 * vi + m)
            y = print_to_tape(x, m, v, rng)
            mv.write_wav(os.path.join(d, mv.note_name(m) + ".wav"), y)
    total = sum(os.path.getsize(p) for p in glob.glob(os.path.join(a.out, "*", "*.wav")))
    print("largest pitch shift from a recording to a root: %.1f semitones (ends of the range)" % maxshift)
    print("voices written to %s: %.1f MB of WAV" % (os.path.abspath(a.out), total / 1048576.0))


if __name__ == "__main__":
    main()
