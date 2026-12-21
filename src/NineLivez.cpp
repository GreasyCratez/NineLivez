// NineLivez.cpp - Nine Livez: a tape-replay voice pedal for standalone MPCs.
//
// SPDX-License-Identifier: MIT
//
// Play a guitar, bass or keys through it and it follows the notes you play (polyphonically) and plays nine
// tape-replay voices instead: orchestra, cello, strings, flute, clarinet, saxophone, brass, low choir, high
// choir. DRY VOL and EFFECT VOL mix the untouched input and the voices; ATTACK is the swell speed (brass: the speed of
// its filter sweep), SUSTAIN the fade-out time after you stop (brass: the amount of lip buzz); the footswitch engages
// the effect (off = buffered bypass, the input untouched). Ours: Tone, Wow, Track (detection sensitivity), Spread, Hiss,
// Poly and the BENT page of circuit bends.
//
// The engine is src/nine_engine.h (shared with tests/dsp_test.cpp), the parameters src/nine_params.h. The voices are the
// WAV files in Content/voices (tools/make_voices.py makes ours; a CC0 set with the same names replaces it).
//
// Threads: built the MoodRing 0.1.3 way. No worker threads, no host calls from anywhere but the host's own threads,
// prepare() / reset() only raise a flag (the engine is prepared / reset at the start of the next block, on the audio
// thread). Nothing is allocated, locked, read from disk or logged in process(); the voice files are read in the
// constructor.

#include "mpc_plugin.h"
#include "gc_preset_report.h"   // the MPC's knobs follow a preset pick
#include "nine_engine.h"
#include "nine_params.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

using namespace nnp;

class NineLivez : public mpc::Plugin
{
public:
    NineLivez() : mpc::Plugin(makeInfo())
    {
        using namespace mpc;
        auto knob = [&](const char* id, const char* name, float def) { addParam(floatParam(id, name, 0.0f, 100.0f, def, "", 0)); };
        addParam(floatParam("level", "Level", -24.0f, 12.0f, 0.0f, "dB", 1));       // ours: output trim
        knob("dry", "Dry", 60);                                                    // DRY VOL: the untouched input
        knob("effect", "Effect", 70);                                              // EFFECT VOL: the voices
        knob("attack", "Attack", 12);                                              // swell speed (brass: filter sweep)
        knob("sustain", "Sustain", 40);                                            // fade-out time (brass: lip buzz)
        addParam(choiceParam("voice", "Voice", { "Orchestra", "Cello", "Strings", "Flute", "Clarinet", "Sax", "Brass",
                                                 "Low Choir", "High Choir" }, 0));
        addParam(boolParam("engage", "Engage", true));                             // the BYPASS footswitch
        knob("tone", "Tone", 50);                                                  // ours: tilt, 50 = flat
        knob("wow", "Wow", 20);                                                    // ours: extra tape wow / flutter
        knob("track", "Track", 50);                                                // ours: detection sensitivity
        knob("spread", "Spread", 50);                                              // ours: notes spread L .. R
        knob("hiss", "Hiss", 20);                                                  // ours: tape hiss while notes play
        addParam(intParam("poly", "Poly", 1, 6, 6));                               // ours: most notes at once
        // BENT: circuit bends on the replay machine, all inert while Bend is down
        knob("b_capstan", "Capstan", 0);     // a pot in the motor supply: the tape slows and weaves
        knob("b_dropout", "Dropout", 0);     // oxide shedding: the sound drops out at random
        knob("b_pinch", "Pinch", 0);         // a worn pinch roller: fast flutter
        knob("b_bias", "Bias", 0);           // head bias run hot: the voices saturate to fuzz
        knob("b_hum", "Hum", 0);             // body contacts on the input: mains hum and hiss
        knob("b_ghost", "Ghost", 0);         // print-through: a pre-echo and its feedback
        addParam(choiceParam("b_tape", "Tape", { "Stock", "Worn", "Raw" }, 0));
        addParam(boolParam("b_bend", "Bend", false));
        if (numParams() != kNumParams) mpc::log("NineLivez: parameter count mismatch");
        engine_.reset(new nnl::Engine());
        addPrograms();
    }

    void prepare(double sampleRate, int /*maxBlockSize*/) override
    {
        pendingFs_.store(sampleRate > 1000.0 ? sampleRate : 48000.0, std::memory_order_release);
        resetPending_.store(true, std::memory_order_release);
    }

    void reset() override { resetPending_.store(true, std::memory_order_release); }

    void process(mpc::ProcessContext& ctx) override
    {
        const double newFs = pendingFs_.exchange(0.0, std::memory_order_acq_rel);
        if (newFs > 0.0) { engine_->prepare((float)newFs); resetPending_.store(false); }
        else if (resetPending_.exchange(false, std::memory_order_acq_rel)) engine_->reset();

        nnl::Settings s;
        s.level = std::pow(10.0f, get(kLevel) / 20.0f);
        s.dry = get(kDry) * 0.01f;
        s.effect = get(kEffect) * 0.01f;
        s.attack = get(kAttack) * 0.01f;
        s.sustain = get(kSustain) * 0.01f;
        s.voice = std::clamp(getInt(kVoice), 0, 8);
        s.engage = getBool(kEngage);
        s.tone = get(kTone) * 0.01f;
        s.wow = get(kWow) * 0.01f;
        s.track = get(kTrack) * 0.01f;
        s.spread = get(kSpread) * 0.01f;
        s.hiss = get(kHiss) * 0.01f;
        s.poly = std::clamp(getInt(kPoly), 1, 6);
        s.bend = getBool(kBend);
        s.bCapstan = get(kBCapstan) * 0.01f; s.bDropout = get(kBDropout) * 0.01f; s.bPinch = get(kBPinch) * 0.01f;
        s.bBias = get(kBBias) * 0.01f; s.bHum = get(kBHum) * 0.01f; s.bGhost = get(kBGhost) * 0.01f;
        s.bTape = std::clamp(getInt(kBTape), 0, 2);
        engine_->set(s);

        const int n = ctx.numFrames;
        const float* inL = ctx.inputs[0];
        const float* inR = ctx.numInputs > 1 ? ctx.inputs[1] : ctx.inputs[0];
        float* outL = ctx.outputs[0];
        float* outR = ctx.numOutputs > 1 ? ctx.outputs[1] : ctx.outputs[0];
        engine_->process(inL, inR, outL, outR, n);
    }

    bool formatValue(int index, float v, std::string& out) override
    {
        char buf[40];
        const int iv = (int)std::lround(v);
        auto pct = [&](float x) { std::snprintf(buf, sizeof buf, "%d %%", (int)std::lround(x)); return std::string(buf); };
        switch (index)
        {
            case kLevel: std::snprintf(buf, sizeof buf, "%+.1f dB", (double)v); out = buf; return true;
            case kDry: out = iv <= 0 ? "Off" : pct(v); return true;
            case kEffect: out = iv <= 0 ? "Off" : pct(v); return true;
            case kAttack:
            {
                const double ms = (0.003 + 1.2 * (v * 0.01) * (v * 0.01)) * 1000.0;
                if (ms < 1000.0) std::snprintf(buf, sizeof buf, "%.0f ms", ms); else std::snprintf(buf, sizeof buf, "%.2f s", ms * 0.001);
                out = buf; return true;
            }
            case kSustain:
            {
                const double s = 0.04 + 3.0 * (v * 0.01) * (v * 0.01);
                if (s < 1.0) std::snprintf(buf, sizeof buf, "%.0f ms", s * 1000.0); else std::snprintf(buf, sizeof buf, "%.1f s", s);
                out = buf; return true;
            }
            case kTone:
                if (std::fabs(v - 50.0f) < 1.0f) { out = "Flat"; return true; }
                out = v < 50.0f ? "Dark" : "Bright"; return true;
            case kWow: std::snprintf(buf, sizeof buf, "%.1f ct", (double)(0.5 + 22.0 * (v * 0.01) * (v * 0.01))); out = buf; return true;
            case kTrack: std::snprintf(buf, sizeof buf, "%.0f dB", 20.0 * std::log10(0.02 * std::pow(0.1, (double)v * 0.01))); out = buf; return true;
            case kSpread: out = iv <= 0 ? "Mono" : pct(v); return true;
            case kHiss: out = iv <= 0 ? "Off" : pct(v); return true;
            case kPoly: out = std::to_string(iv); return true;
            case kBCapstan: case kBDropout: case kBPinch: case kBBias: case kBHum: case kBGhost:
                out = iv <= 0 ? "Off" : pct(v); return true;
            default: break;
        }
        return false;
    }

private:
    static mpc::PluginInfo makeInfo()
    {
        mpc::PluginInfo i;
        i.name = "Nine Livez";
        i.vendor = "GreasyCratez";
        i.uniqueId = MPC_FOURCC('N', 'n', 'l', 'z');   // == "uid" in plugin.json
        i.version = 2000;                               // 0.2.0
        i.isInstrument = false;
        i.numInputs = 2;
        i.numOutputs = 2;
        i.sendsMidi = false;
        i.wantsMidi = false;
        i.tailSamples = 0;
        return i;
    }

    void addPrograms()
    {
        std::vector<float> def((size_t)numParams());
        for (int i = 0; i < numParams(); ++i) def[(size_t)i] = param(i).def;
        struct KV { int p; float v; };
        auto prog = [&](const char* name, std::initializer_list<KV> kv) {
            std::vector<float> v = def;
            for (const KV& x : kv) v[(size_t)x.p] = x.v;
            addProgram(name, v);
        };
        prog("Init", {});
        prog("Full Orchestra", { { kVoice, 0 }, { kDry, 35 }, { kEffect, 80 }, { kAttack, 35 }, { kSustain, 55 }, { kSpread, 80 } });
        prog("Lonely Cello", { { kVoice, 1 }, { kDry, 30 }, { kEffect, 100 }, { kAttack, 25 }, { kSustain, 45 }, { kTone, 40 } });
        prog("Small Strings", { { kVoice, 2 }, { kDry, 40 }, { kEffect, 85 }, { kAttack, 45 }, { kSustain, 50 }, { kSpread, 70 } });
        prog("Flute Line", { { kVoice, 3 }, { kDry, 30 }, { kEffect, 90 }, { kAttack, 8 }, { kSustain, 30 }, { kWow, 35 } });
        prog("Clarinet Chords", { { kVoice, 4 }, { kDry, 35 }, { kEffect, 85 }, { kAttack, 10 }, { kSustain, 35 } });
        prog("Vintage Sax", { { kVoice, 5 }, { kDry, 45 }, { kEffect, 70 }, { kAttack, 5 }, { kSustain, 25 }, { kTone, 58 } });
        prog("Brass Section", { { kVoice, 6 }, { kDry, 40 }, { kEffect, 70 }, { kAttack, 30 }, { kSustain, 45 } });
        prog("Low Choir", { { kVoice, 7 }, { kDry, 20 }, { kEffect, 80 }, { kAttack, 55 }, { kSustain, 70 }, { kTone, 42 } });
        prog("High Choir", { { kVoice, 8 }, { kDry, 25 }, { kEffect, 85 }, { kAttack, 50 }, { kSustain, 65 }, { kSpread, 85 } });
        prog("Slow Swell Strings", { { kVoice, 2 }, { kDry, 45 }, { kEffect, 75 }, { kAttack, 85 }, { kSustain, 80 }, { kSpread, 90 } });
        prog("Seasick Tape", { { kVoice, 7 }, { kDry, 30 }, { kEffect, 80 }, { kWow, 85 }, { kAttack, 40 }, { kSustain, 60 }, { kHiss, 45 } });
        prog("Tight Pluck", { { kVoice, 3 }, { kDry, 50 }, { kEffect, 80 }, { kAttack, 0 }, { kSustain, 5 }, { kPoly, 4 } });
        prog("Bent: Dying Motor", { { kVoice, 1 }, { kDry, 42 }, { kEffect, 85 }, { kSustain, 60 }, { kBend, 1 }, { kBCapstan, 55 }, { kBTape, 1 } });
        prog("Bent: Shedding Oxide", { { kVoice, 8 }, { kDry, 40 }, { kEffect, 90 }, { kAttack, 40 }, { kSustain, 65 },
                                       { kBend, 1 }, { kBDropout, 70 }, { kBPinch, 30 }, { kBTape, 1 } });
        prog("Bent: Hot Bias", { { kVoice, 6 }, { kDry, 30 }, { kEffect, 70 }, { kBend, 1 }, { kBBias, 75 }, { kBHum, 15 } });
        prog("Bent: Ghost Tape", { { kVoice, 2 }, { kDry, 45 }, { kEffect, 80 }, { kAttack, 30 }, { kSustain, 55 }, { kBend, 1 },
                                   { kBGhost, 70 }, { kBTape, 2 } });
    }


    std::unique_ptr<nnl::Engine> engine_;
    std::atomic<double> pendingFs_{ 0.0 };
    std::atomic<bool> resetPending_{ true };
};

GC_PLUGIN_ENTRY(NineLivez)
