// nine_params.h - Nine Livez parameter list (PARAMETER ORDER IS FROZEN once released: only ever append).
//
// SPDX-License-Identifier: MIT
//
// Order: Level (param 0: the host nudges it on every load, so it is only an output trim), the pedal's face in panel
// order (DRY VOL, EFFECT VOL, ATTACK, SUSTAIN, the voice selector, the BYPASS footswitch), our own extras (TONE, WOW,
// TRACK, SPREAD, HISS, POLY), then the 8 BENT parameters.

#pragma once

namespace nnp {

enum P
{
    kLevel,                                    // output trim, dB (ours)
    kDry, kEffect, kAttack, kSustain,          // the pedal's four knobs, left to right
    kVoice, kEngage,                           // the white voice selector (9 positions), the footswitch
    kTone, kWow, kTrack, kSpread, kHiss, kPoly,   // ours: the outboard columns
    // --- BENT page ---
    kBCapstan, kBDropout, kBPinch, kBBias, kBHum, kBGhost, kBTape, kBend,
    kNumParams
};

}  // namespace nnp
