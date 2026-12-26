// nine_engine.h - Nine Livez engine: polyphonic note detection from audio + tape-replay voices (sample playback).
//
// SPDX-License-Identifier: MIT
//
// Signal flow (stereo in, stereo out):
//
//   in L+R --mono--> Detector --notes--> VoiceBank (6 players, 9 voices, tape wow, Attack / Sustain, brass sweep)
//                                            |
//                         Tone (tilt) -> hiss -> BENT ghost / bias / hum -> x Effect --+-> out = Dry*in + effect
//                                                                                      (Engage off: the input, untouched)
//
// Detector: a bank of 49 semitone band-pass resonators (E2 .. E6) fed from a decimation chain (4 octave groups at
// fs/32, fs/16, fs/8, fs/4, so the low bands are cheap), each with an envelope follower. Every ~2.7 ms (128 input
// samples) it picks the local maxima of the 49 envelopes, drops those that are harmonics of a louder note one octave /
// a twelfth / two octaves / ... below, applies hysteresis (8 hops to switch on, 16 below the off threshold to switch off)
// and caps the count at the Poly setting. No allocation, no locks, no I/O in process().
//
// Voices: Content/voices/<voice>/<note>.wav (16 bit, any rate, mono or stereo), 13 roots a major third apart in our
// set (tools/make_voices.py); any set that follows the same names works, with any spacing: the nearest root is pitched
// to the detected note. Loaded once (constructor), stored as int16, about 30 MB with our set. A voice with no files
// falls back to a generated tone so the plugin always makes sound.
//
// Realtime: everything in process() is fixed-size arrays; the only non-trivial maths per block is two exp2 / sin calls.

#pragma once

#include "mpc_plugin.h"
#include "dsp/wav.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace nnl {

constexpr int kLowNote = 40;                 // E2
constexpr int kNumNotes = 49;                // E2 .. E6
constexpr int kNumVoices = 9;                // the panel's list
constexpr int kMaxPlayers = 6;
constexpr int kHop = 128;                    // detector decision interval, in input samples
constexpr int kOnHops = 8;                   // decisions a note must hold before it starts (~21 ms: outlasts pick noise)
constexpr int kOffHops = 16;                 // decisions it must be gone before it stops (~43 ms: fewer flicker restarts)
constexpr float kPi =3.14159265358979f;

static const char* const kVoiceFolders[kNumVoices] = { "orchestra", "cello", "strings", "flute", "clarinet", "saxophone",
                                                       "brass", "low-choir", "high-choir" };
// level trim per voice so that every voice sits at the same loudness at the default knobs (measured, tests/dsp_test.cpp)
static const float kVoiceTrim[9] = { 0.55f, 0.578f, 0.564f, 0.542f, 0.49f, 0.671f, 0.52f, 0.596f, 0.52f };
static const char* const kNoteNames[12] = { "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B" };

inline float clampf(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }
inline float midiHz(float m) { return 440.0f * std::exp2((m - 69.0f) / 12.0f); }

// ---------------------------------------------------------------------------------------------------------------
struct Biq
{
    float b0 = 0, b1 = 0, b2 = 0, a1 = 0, a2 = 0, z1 = 0, z2 = 0;
    void bandpass(float w0, float q)   // constant 0 dB peak gain
    {
        const float al = std::sin(w0) / (2.0f * q), a0 = 1.0f + al;
        b0 = al / a0; b1 = 0.0f; b2 = -al / a0; a1 = -2.0f * std::cos(w0) / a0; a2 = (1.0f - al) / a0;
    }
    void lowpass(float w0, float q)
    {
        const float cs = std::cos(w0), al = std::sin(w0) / (2.0f * q), a0 = 1.0f + al;
        b0 = (1.0f - cs) * 0.5f / a0; b1 = (1.0f - cs) / a0; b2 = b0; a1 = -2.0f * cs / a0; a2 = (1.0f - al) / a0;
    }
    void clear() { z1 = z2 = 0.0f; }
    inline float run(float x)
    {
        const float y = b0 * x + z1;
        z1 = b1 * x - a1 * y + z2;
        z2 = b2 * x - a2 * y;
        return y;
    }
};

// ---------------------------------------------------------------------------------------------------------------
class Detector
{
public:
    void prepare(float fs)
    {
        fs_ = fs;
        for (int s = 0; s < 5; ++s)
        {
            stage_[s].a.lowpass(2.0f * kPi * 0.2f, 0.7071f);   // 0.2 x the stage's input rate
            stage_[s].b = stage_[s].a;
        }
        static const int kFirst[4] = { 40, 52, 64, 76 }, kDiv[4] = { 32, 16, 8, 4 };
        for (int g = 0; g < 4; ++g)
        {
            const float fg = fs / (float)kDiv[g];
            for (int i = 0; i < kNumNotes; ++i)
            {
                const int m = kLowNote + i;
                if (m < kFirst[g] || (g < 3 && m >= kFirst[g] + 12)) continue;
                group_[i] = g;
                const float f = midiHz((float)m);
                res_[i].bandpass(2.0f * kPi * f / fg, 18.0f);
                const float tau = std::max(0.010f, 3.0f / f);
                coef_[i] = 1.0f - std::exp(-1.0f / (tau * fg));
            }
        }
        reset();
    }

    void reset()
    {
        for (auto& s : stage_) { s.a.clear(); s.b.clear(); s.phase = false; }
        for (int i = 0; i < kNumNotes; ++i) { res_[i].clear(); env_[i] = 0.0f; on_[i] = false; up_[i] = down_[i] = 0; }
        count_ = 0;
    }

    // threshold: the smallest input amplitude (peak) that counts, e.g. 0.006
    void setThreshold(float t) { thr_ = std::max(1e-5f, t); }
    void setMaxPoly(int n) { maxPoly_ = std::clamp(n, 1, kMaxPlayers); }
    bool active(int i) const { return on_[i]; }
    float envelope(int i) const { return env_[i]; }

    void process(const float* x, int n)
    {
        for (int k = 0; k < n; ++k)
        {
            float v = x[k], y;
            if (stage_[0].push(v, y)) {                          // fs / 2
                if (stage_[1].push(y, y)) {                       // fs / 4
                    feed(3, y);
                    if (stage_[2].push(y, y)) {                   // fs / 8
                        feed(2, y);
                        if (stage_[3].push(y, y)) {               // fs / 16
                            feed(1, y);
                            if (stage_[4].push(y, y)) feed(0, y); // fs / 32
                        }
                    }
                }
            }
            if (++count_ >= kHop) { count_ = 0; decide(); }
        }
    }

private:
    struct Stage
    {
        Biq a, b;
        bool phase = false;
        inline bool push(float x, float& y)
        {
            const float f = b.run(a.run(x));
            phase = !phase;
            y = f;
            return phase;
        }
    };

    void feed(int g, float y)
    {
        // one decimated sample into group g's resonators
        static const int kFirst[4] = { 40, 52, 64, 76 };
        const int i0 = kFirst[g] - kLowNote;
        const int i1 = g < 3 ? i0 + 12 : kNumNotes;
        for (int i = i0; i < i1; ++i)
        {
            const float r = std::fabs(res_[i].run(y));
            env_[i] += coef_[i] * (r - env_[i]);
        }
    }

    void decide()
    {
        float mx = 0.0f;
        for (int i = 0; i < kNumNotes; ++i) mx = std::max(mx, env_[i]);
        const float on = std::max(thr_ * 0.64f, 0.16f * mx);      // envelope of a sine of amplitude A is 0.64 A
        static const int kHarm[5] = { 12, 19, 24, 28, 31 };
        static const float kMargin[5] = { 1.1f, 1.15f, 1.3f, 1.5f, 1.6f };
        bool cand[kNumNotes];
        float score[kNumNotes];
        for (int i = 0; i < kNumNotes; ++i)
        {
            const float e = env_[i];
            const float lo = i > 0 ? env_[i - 1] : 0.0f, hi = i + 1 < kNumNotes ? env_[i + 1] : 0.0f;
            const bool wasOn = on_[i];
            const float t = wasOn ? 0.55f * on : on;
            bool c = e > t && e >= lo * (wasOn ? 0.9f : 1.0f) && e >= hi * (wasOn ? 0.9f : 1.0f);
            if (c)
                for (int h = 0; h < 5 && c; ++h)
                    if (i - kHarm[h] >= 0 && env_[i - kHarm[h]] > e * kMargin[h]) c = false;
            cand[i] = c;
            score[i] = c ? e : 0.0f;
        }
        // keep the strongest maxPoly_ candidates
        int kept = 0;
        for (int i = 0; i < kNumNotes; ++i) kept += cand[i] ? 1 : 0;
        while (kept > maxPoly_)
        {
            int w = -1; float wv = 1e30f;
            for (int i = 0; i < kNumNotes; ++i) if (cand[i] && score[i] < wv) { wv = score[i]; w = i; }
            if (w < 0) break;
            cand[w] = false; --kept;
        }
        for (int i = 0; i < kNumNotes; ++i)
        {
            if (cand[i])
            {
                down_[i] = 0;
                if (!on_[i] && ++up_[i] >= kOnHops) { on_[i] = true; up_[i] = 0; }
            }
            else
            {
                up_[i] = 0;
                if (on_[i] && ++down_[i] >= kOffHops) { on_[i] = false; down_[i] = 0; }
            }
        }
    }

    float fs_ = 48000.0f, thr_ = 0.006f;
    int maxPoly_ = kMaxPlayers, count_ = 0;
    Stage stage_[5];
    Biq res_[kNumNotes];
    float env_[kNumNotes] = {}, coef_[kNumNotes] = {};
    int group_[kNumNotes] = {};
    bool on_[kNumNotes] = {};
    int up_[kNumNotes] = {}, down_[kNumNotes] = {};
};

// ---------------------------------------------------------------------------------------------------------------
struct Sample
{
    std::vector<int16_t> d;
    float rate = 16000.0f;
    int root = 60;
};

class VoiceBank
{
public:
    // Loads Content/voices/<voice>/<note>.wav for every voice (constructor / prepare only). Returns the files found.
    int load()
    {
        int found = 0;
        for (int v = 0; v < kNumVoices; ++v)
        {
            samples_[v].clear();
            for (int m = 28; m <= 100; ++m)
            {
                char nm[32];
                std::snprintf(nm, sizeof nm, "%s%d", kNoteNames[m % 12], m / 12 - 1);
                Sample s;
                if (loadOne(std::string("voices/") + kVoiceFolders[v] + "/" + nm + ".wav", s, m) ||
                    loadOne(std::string("voices/") + kVoiceFolders[v] + "/" + numName(m) + ".wav", s, m))
                {
                    samples_[v].push_back(std::move(s));
                    ++found;
                }
            }
            if (samples_[v].empty()) samples_[v].push_back(fallback(v));
        }
        return found;
    }

    const Sample& pick(int voice, int midi) const
    {
        const auto& s = samples_[std::clamp(voice, 0, kNumVoices - 1)];
        size_t best = 0;
        int bd = 1000;
        for (size_t i = 0; i < s.size(); ++i)
        {
            const int dist = std::abs(s[i].root - midi);
            if (dist < bd) { bd = dist; best = i; }
        }
        return s[best];
    }

    size_t bytes() const
    {
        size_t b = 0;
        for (const auto& v : samples_) for (const auto& s : v) b += s.d.size() * 2;
        return b;
    }
    int count(int voice) const { return (int)samples_[voice].size(); }

private:
    static std::string numName(int m)
    {
        char b[8];
        std::snprintf(b, sizeof b, "%03d", m);
        return b;
    }

    static bool loadOne(const std::string& rel, Sample& out, int midi)
    {
        const std::string path = mpc::contentPath(rel);
        std::vector<uint8_t> bytes;
        if (!mpc::readFile(path, bytes)) return false;
        dsp::WavData w;
        if (!dsp::parseWav(bytes, w) || w.numFrames() < 64) return false;
        const size_t cap = (size_t)(w.sampleRate * 8.6);
        const size_t n = std::min(w.numFrames(), cap);
        out.d.resize(n);
        const int nc = w.numChannels();
        for (size_t i = 0; i < n; ++i)
        {
            float s = 0.0f;
            for (int c = 0; c < nc; ++c) s += w.channels[(size_t)c][i];
            s /= (float)nc;
            out.d[i] = (int16_t)std::lround(clampf(s, -1.0f, 1.0f) * 32767.0f);
        }
        out.rate = (float)w.sampleRate;
        out.root = midi;
        return true;
    }

    // a plain generated tone per voice when no files are installed
    static Sample fallback(int v)
    {
        Sample s;
        s.rate = 16000.0f; s.root = 57;
        const int n = 16000 * 3;
        s.d.resize((size_t)n);
        const float f0 = 220.0f;
        for (int i = 0; i < n; ++i)
        {
            const float t = (float)i / 16000.0f;
            float x = 0.0f;
            for (int h = 1; h <= 12; ++h)
            {
                const float a = (v == 3 || v == 8) ? 1.0f / (float)(h * h) : 1.0f / (float)h;
                x += a * std::sin(2.0f * kPi * f0 * (float)h * t);
            }
            const float fade = t > 2.5f ? (3.0f - t) / 0.5f : 1.0f;
            s.d[(size_t)i] = (int16_t)(x * 0.16f * fade * 32767.0f);
        }
        return s;
    }

    std::vector<Sample> samples_[kNumVoices];
};

// ---------------------------------------------------------------------------------------------------------------
struct Settings
{
    float level = 1.0f, dry = 0.5f, effect = 0.8f, attack = 0.0f, sustain = 0.4f;   // 0..1 (level: gain)
    int voice = 0;
    bool engage = true;
    float tone = 0.5f, wow = 0.2f, spread = 0.5f, hiss = 0.2f, track = 0.5f;
    int poly = 6;
    bool bend = false;
    float bCapstan = 0, bDropout = 0, bPinch = 0, bBias = 0, bHum = 0, bGhost = 0;
    int bTape = 0;
};

class Engine
{
public:
    Engine() { bank_.load(); prepare(48000.0f); }

    void prepare(float fs)
    {
        fs_ = fs > 8000.0f ? fs : 48000.0f;
        det_.prepare(fs_);
        reset();
    }

    void reset()
    {
        det_.reset();
        for (auto& p : pl_) p = Player();
        for (int i = 0; i < kNumNotes; ++i) prevOn_[i] = false;
        toneL_ = toneR_ = 0.0f; hissLp_ = 0.0f;
        std::memset(gl_, 0, sizeof gl_); std::memset(gr_, 0, sizeof gr_);
        gpos_ = 0; wowPh_ = flutPh_ = pinchPh_ = humPh_ = 0.0f;
        curMult_ = 1.0f; engMix_ = 1.0f; rng_ = 0x1234567u; dropEnv_ = 1.0f; dropT_ = 0;
        wornL_ = wornR_ = rawL_ = rawR_ = 0.0f;
    }

    void set(const Settings& s) { s_ = s; }
    VoiceBank& bank() { return bank_; }
    Detector& detector() { return det_; }
    int activePlayers() const { int n = 0; for (const auto& p : pl_) n += p.state != 0; return n; }

    void process(const float* inL, const float* inR, float* outL, float* outR, int n)
    {
        if (engMix_ <= 0.0f && !s_.engage)
        {
            // bypass: the input, untouched; nothing runs, nothing can be left hanging
            for (auto& p : pl_) p = Player();
            if (inL != outL) std::memcpy(outL, inL, sizeof(float) * (size_t)n);
            if (inR != outR) std::memcpy(outR, inR, sizeof(float) * (size_t)n);
            return;
        }
        // ---- detection (mono sum), block by block into a small scratch ----
        det_.setThreshold(0.02f * std::pow(0.1f, clampf(s_.track, 0.0f, 1.0f)));   // 0.02 (low) .. 0.002 (high)
        det_.setMaxPoly(s_.poly);
        for (int pos = 0; pos < n; pos += 256)
        {
            const int m = std::min(256, n - pos);
            float mono[256];
            for (int k = 0; k < m; ++k) mono[k] = 0.5f * (inL[pos + k] + inR[pos + k]);
            det_.process(mono, m);
            updatePlayers();
        }

        // ---- per-block parameters ----
        const bool bend = s_.bend;
        const float wowCents = (0.5f + 22.0f * s_.wow * s_.wow) * (bend && s_.bTape == 1 ? 2.0f : 1.0f);
        const float pinch = bend ? s_.bPinch : 0.0f;
        const float blockSec = (float)n / fs_;
        wowPh_ += 2.0f * kPi * 0.55f * blockSec; if (wowPh_ > 2.0f * kPi) wowPh_ -= 2.0f * kPi;
        flutPh_ += 2.0f * kPi * 6.3f * blockSec; if (flutPh_ > 2.0f * kPi) flutPh_ -= 2.0f * kPi;
        pinchPh_ += 2.0f * kPi * 10.5f * blockSec; if (pinchPh_ > 2.0f * kPi) pinchPh_ -= 2.0f * kPi;
        float cents = wowCents * std::sin(wowPh_) + 0.25f * wowCents * std::sin(flutPh_) + pinch * 45.0f * std::sin(pinchPh_);
        float capMul = 1.0f;
        if (bend && s_.bCapstan > 0.0f)      // the motor sags: slows by up to 5 semitones, with a slow weave
            capMul = std::exp2((-5.0f * s_.bCapstan * (0.85f + 0.15f * std::sin(wowPh_ * 0.37f))) / 12.0f);
        const float tgtMult = std::exp2(cents / 1200.0f) * capMul;

        const bool brass = s_.voice == 6;
        const float trim = 1.5f * kVoiceTrim[std::clamp(s_.voice, 0, 8)];
        const float attSec = brass ? 0.004f : 0.003f + 1.2f * s_.attack * s_.attack;
        const float attInc = 1.0f / (attSec * fs_);
        const float relSec = brass ? 0.25f : 0.04f + 3.0f * s_.sustain * s_.sustain;
        const float relCoef = std::exp(-6.9f / (relSec * fs_));       // -60 dB over relSec
        const float sweepSec = 0.04f + 1.4f * s_.attack * s_.attack;   // brass: how fast the filter opens
        const float buzz = brass ? s_.sustain : 0.0f;

        // tone: 0.5 flat; below: low-pass down to ~700 Hz; above: a shelf lift
        const float t = clampf(s_.tone, 0.0f, 1.0f);
        const bool toneOn = std::fabs(t - 0.5f) > 0.01f;
        float lpA = 0.0f, shelf = 0.0f;
        if (toneOn)
        {
            if (t < 0.5f) { const float fc = 700.0f * std::pow(22.0f, t * 2.0f); lpA = 1.0f - std::exp(-2.0f * kPi * fc / fs_); shelf = 0.0f; }
            else { lpA = 1.0f - std::exp(-2.0f * kPi * 2500.0f / fs_); shelf = (t - 0.5f) * 2.0f * 1.6f; }
        }
        const float hissAmt = s_.hiss * s_.hiss * 0.02f * (bend ? 1.0f + s_.bHum : 1.0f);
        const float humAmt = bend ? s_.bHum * 0.04f : 0.0f;
        const float drive = bend ? 1.0f + 14.0f * s_.bBias * s_.bBias : 1.0f;
        const float ghostFb = bend ? 0.55f * s_.bGhost : 0.0f;
        const float ghostMix = bend ? 0.9f * s_.bGhost : 0.0f;
        const int ghostLen = std::min(kGhostMax - 1, (int)(0.17f * fs_));
        const bool dropout = bend && s_.bDropout > 0.0f;
        const bool wornTone = bend && s_.bTape == 1;
        const bool rawTone = bend && s_.bTape == 2;
        const float wornA = 1.0f - std::exp(-2.0f * kPi * 2400.0f / fs_);
        const float rawA = 1.0f - std::exp(-2.0f * kPi * 1000.0f / fs_);
        const float dryG = s_.dry, effG = s_.effect * s_.level;
        const float pan = clampf(s_.spread, 0.0f, 1.0f);
        const float multStep = (tgtMult - curMult_) / (float)std::max(1, n);
        const float engTarget = s_.engage ? 1.0f : 0.0f;
        const bool anyPlayer = activePlayers() > 0;
        const float sqDrive = std::sqrt(drive);
        const float engStep = 1.0f / (0.02f * fs_);

        for (int k = 0; k < n; ++k)
        {
            curMult_ += multStep;
            float bl = 0.0f, br = 0.0f;
            for (int pi = 0; pi < kMaxPlayers; ++pi)
            {
                Player& p = pl_[pi];
                if (p.state == 0) continue;
                // envelope
                if (p.state == 1) { p.g += attInc; if (p.g >= 1.0f) { p.g = 1.0f; p.state = 2; } }
                else if (p.state == 3) { p.g *= relCoef; if (p.g < 1.0e-4f) { p.state = 0; continue; } }
                else if (p.state == 4) { p.g *= 0.996f; if (p.g < 1.0e-4f) { p.state = 0; continue; } }   // stolen: fast fade
                // read (cubic hermite on int16)
                const int ip = (int)p.pos;
                if (ip + 3 >= (int)p.smp->d.size()) { p.state = 0; continue; }
                const float fr = p.pos - (float)ip;
                const int16_t* d = p.smp->d.data() + ip;
                const float y0 = d[0] * (1.0f / 32768.0f), y1 = d[1] * (1.0f / 32768.0f), y2 = d[2] * (1.0f / 32768.0f),
                            y3 = d[3] * (1.0f / 32768.0f);
                const float c1 = 0.5f * (y2 - y0), c2 = y0 - 2.5f * y1 + 2.0f * y2 - 0.5f * y3, c3 = 0.5f * (y3 - y0) + 1.5f * (y1 - y2);
                float x = ((c3 * fr + c2) * fr + c1) * fr + y1;
                p.pos += p.inc * curMult_;
                if (brass)
                {
                    // filter sweep: opens from ~450 Hz to ~7 kHz over sweepSec
                    p.age += 1.0f / fs_;
                    if ((k & 31) == 0)
                    {
                        const float open = clampf(p.age / sweepSec, 0.0f, 1.0f);
                        p.lpA = 1.0f - std::exp(-2.0f * kPi * 450.0f * std::pow(15.5f, open) / fs_);
                    }
                    p.lp += p.lpA * (x - p.lp);
                    x = p.lp;
                    if (buzz > 0.0f && p.age < 0.14f)
                    {
                        const float e = 1.0f - p.age / 0.14f;
                        const float ph = p.age * 31.0f; const float tri = std::fabs(ph - std::floor(ph) - 0.5f) * 4.0f - 1.0f;
                        x = x * (1.0f + 0.5f * buzz * e * tri) + buzz * 0.05f * e * e * white();
                    }
                }
                x *= p.g * p.lvl * trim;
                bl += x * p.panL; br += x * p.panR;
            }
            if (dropout)
            {
                if (--dropT_ <= 0)
                {
                    dropT_ = 800 + (int)(white01() * 0.35f * fs_ * (1.1f - s_.bDropout));
                    dropTarget_ = white01() < 0.6f * s_.bDropout ? 0.0f : 1.0f;
                }
                dropEnv_ += (dropTarget_ - dropEnv_) * 0.0015f;
                bl *= dropEnv_; br *= dropEnv_;
            }
            (void)pan;
            if (toneOn)
            {
                toneL_ += lpA * (bl - toneL_); toneR_ += lpA * (br - toneR_);
                if (t < 0.5f) { bl = toneL_; br = toneR_; }
                else { bl += shelf * (bl - toneL_); br += shelf * (br - toneR_); }
            }
            if (wornTone) { wornL_ += wornA * (bl - wornL_); wornR_ += wornA * (br - wornR_); bl = wornL_; br = wornR_; }
            if (rawTone)
            {
                // Raw = bare head, no playback EQ: the opposite of Worn. A +9 dB high shelf from ~1 kHz (open, glassy,
                // hissy-bright), trimmed 0.8 so the level stays near Stock.
                rawL_ += rawA * (bl - rawL_); rawR_ += rawA * (br - rawR_);
                bl = 0.8f * (bl + 1.8f * (bl - rawL_)); br = 0.8f * (br + 1.8f * (br - rawR_));
            }
            if (hissAmt > 0.0f && (anyPlayer || bend))
            {
                hissLp_ += 0.35f * (white() - hissLp_);
                bl += hissAmt * hissLp_; br += hissAmt * hissLp_;
            }
            if (humAmt > 0.0f)
            {
                humPh_ += 2.0f * kPi * 60.0f / fs_; if (humPh_ > 2.0f * kPi) humPh_ -= 2.0f * kPi;
                const float h = humAmt * (fastSin(humPh_) + 0.4f * fastSin(humPh_ * 2.0f));
                bl += h; br += h;
            }
            if (bend && s_.bBias > 0.0f)
            {
                bl = softclip(bl * drive) / sqDrive; br = softclip(br * drive) / sqDrive;
            }
            if (ghostMix > 0.0f)
            {
                const int rp = (gpos_ - ghostLen + kGhostMax) % kGhostMax;
                const float dl = gl_[rp], dr = gr_[rp];
                gl_[gpos_] = bl + dl * ghostFb; gr_[gpos_] = br + dr * ghostFb;
                bl += dl * ghostMix; br += dr * ghostMix;
                gpos_ = (gpos_ + 1) % kGhostMax;
            }
            engMix_ += (engTarget > engMix_ ? engStep : -engStep);
            engMix_ = clampf(engMix_, 0.0f, 1.0f);
            const float il = inL[k], ir = inR[k];
            const float el = il * dryG + bl * effG, er = ir * dryG + br * effG;
            if (engMix_ >= 1.0f) { outL[k] = el; outR[k] = er; }
            else { outL[k] = il + (el - il) * engMix_; outR[k] = ir + (er - ir) * engMix_; }
        }
    }

private:
    static constexpr int kGhostMax = 24000;      // 0.25 s at 96 kHz is plenty for the 170 ms ghost (we cap the length)

    struct Player
    {
        int state = 0;               // 0 free, 1 attack, 2 sustain, 3 release, 4 stolen
        int midi = 0;
        const Sample* smp = nullptr;
        float pos = 0.0f, inc = 1.0f, g = 0.0f, lvl = 1.0f, panL = 0.7f, panR = 0.7f, age = 0.0f, lp = 0.0f, lpA = 1.0f;
        uint32_t order = 0;
    };

    static float fastSin(float x)      // x in any range, parabolic approximation (hum only)
    {
        x = x - 6.2831853f * std::floor(x * 0.15915494f + 0.5f);
        const float y = 1.2732395f * x - 0.4052847f * x * std::fabs(x);
        return 0.225f * (y * std::fabs(y) - y) + y;
    }
    static float softclip(float x) { x = x < -3.0f ? -3.0f : (x > 3.0f ? 3.0f : x); return x * (27.0f + x * x) / (27.0f + 9.0f * x * x); }
    float white() { rng_ ^= rng_ << 13; rng_ ^= rng_ >> 17; rng_ ^= rng_ << 5; return (float)(int32_t)rng_ * (1.0f / 2147483648.0f); }
    float white01() { return 0.5f + 0.5f * white(); }

    void updatePlayers()
    {
        for (int i = 0; i < kNumNotes; ++i)
        {
            const bool on = det_.active(i);
            if (on == prevOn_[i]) continue;
            prevOn_[i] = on;
            const int midi = kLowNote + i;
            if (on) startPlayer(midi);
            else for (auto& p : pl_) if (p.midi == midi && (p.state == 1 || p.state == 2)) p.state = 3;
        }
    }

    void startPlayer(int midi)
    {
        int slot = -1;
        for (int i = 0; i < kMaxPlayers; ++i) if (pl_[i].state == 0) { slot = i; break; }
        if (slot < 0)                                   // steal the oldest releasing one, else the oldest
        {
            uint32_t best = 0xFFFFFFFFu;
            for (int i = 0; i < kMaxPlayers; ++i)
                if (pl_[i].state == 3 && pl_[i].order < best) { best = pl_[i].order; slot = i; }
            if (slot < 0) for (int i = 0; i < kMaxPlayers; ++i) if (pl_[i].order < best) { best = pl_[i].order; slot = i; }
        }
        Player& p = pl_[slot];
        const Sample& s = bank_.pick(s_.voice, midi);
        p.state = 1; p.midi = midi; p.smp = &s; p.pos = 0.0f; p.g = 0.0f; p.age = 0.0f; p.lp = 0.0f; p.lpA = 0.05f;
        p.inc = s.rate / fs_ * std::exp2(((float)(midi - s.root)) / 12.0f);
        p.order = ++orderCtr_;
        // per-note level variation (tape frames were never even), and a stereo spread by note
        p.lvl = 0.8f + 0.2f * (float)((midi * 7) % 5) / 4.0f;
        const float side = ((midi * 5) % 7) / 3.0f - 1.0f;          // -1 .. 1
        const float a = (0.5f + 0.5f * side * s_.spread) * 0.5f * kPi;
        p.panL = std::cos(a) * 1.2f; p.panR = std::sin(a) * 1.2f;
    }

    Settings s_;
    float fs_ = 48000.0f;
    Detector det_;
    VoiceBank bank_;
    Player pl_[kMaxPlayers];
    bool prevOn_[kNumNotes] = {};
    uint32_t orderCtr_ = 0;
    float toneL_ = 0, toneR_ = 0, hissLp_ = 0, wornL_ = 0, wornR_ = 0, rawL_ = 0, rawR_ = 0;
    float gl_[kGhostMax] = {}, gr_[kGhostMax] = {};
    int gpos_ = 0;
    float wowPh_ = 0, flutPh_ = 0, pinchPh_ = 0, humPh_ = 0, curMult_ = 1.0f, engMix_ = 1.0f;
    uint32_t rng_ = 0x1234567u;
    float dropEnv_ = 1.0f, dropTarget_ = 1.0f;
    int dropT_ = 0;
};

}  // namespace nnl
