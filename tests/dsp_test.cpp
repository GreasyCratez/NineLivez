// dsp_test.cpp - Nine Livez: measures the note detector, the voices' pitch, levels, every program, bypass, Bend Off,
// stress and CPU. Built by tools/run_tests.py against src/ and the SDK framework. Needs Content/voices
// (python tools/make_voices.py); build_all.py makes sure it exists.
//
// SPDX-License-Identifier: MIT
#include "../src/NineLivez.cpp"

#include <chrono>
#include <cstdio>
#include <random>

using namespace nnl;

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { ++fails; std::printf("FAIL line %d: ", __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

static const double kFs = 48000.0;
static const double kTwoPi = 6.283185307179586;

// ---- test signals ------------------------------------------------------------------------------------------
// plucked saw: harmonics 1/n, the high ones die faster (a guitar string through a pickup)
static void addPluck(std::vector<float>& x, int midi, double t0, double dur, double amp)
{
    const double f = 440.0 * std::pow(2.0, (midi - 69) / 12.0);
    const size_t i0 = (size_t)(t0 * kFs), i1 = std::min(x.size(), (size_t)((t0 + dur) * kFs));
    for (int h = 1; h * f < 9000.0; ++h)
    {
        const double a = amp / h, tau = 1.6 / (1.0 + 0.25 * h);
        for (size_t i = i0; i < i1; ++i)
        {
            const double t = (double)(i - i0) / kFs;
            x[i] += (float)(a * std::exp(-t / tau) * std::sin(kTwoPi * f * h * t));
        }
    }
}

// piano-like: inharmonic partials, a weak fundamental on the low strings, a two-stage decay
static void addPiano(std::vector<float>& x, int midi, double t0, double dur, double amp)
{
    const double f = 440.0 * std::pow(2.0, (midi - 69) / 12.0), B = 0.0004;
    const size_t i0 = (size_t)(t0 * kFs), i1 = std::min(x.size(), (size_t)((t0 + dur) * kFs));
    const double w1 = midi < 52 ? 0.6 : 1.0;
    for (int h = 1; h * f < 9000.0; ++h)
    {
        const double fh = f * h * std::sqrt(1.0 + B * h * h);
        const double a = amp * (h == 1 ? w1 : std::pow((double)h, -1.05)) * (h % 7 == 0 ? 0.3 : 1.0);
        for (size_t i = i0; i < i1; ++i)
        {
            const double t = (double)(i - i0) / kFs;
            x[i] += (float)(a * (0.6 * std::exp(-t / 0.35) + 0.4 * std::exp(-t / 3.0)) * std::sin(kTwoPi * fh * t));
        }
    }
}

static double rmsOf(const std::vector<float>& x, size_t a, size_t b)
{
    double s = 0.0;
    for (size_t i = a; i < b && i < x.size(); ++i) s += (double)x[i] * x[i];
    return std::sqrt(s / (double)std::max<size_t>(1, b - a));
}

// ---- detection -----------------------------------------------------------------------------------------------
struct DetResult { double latencyMs; int wrongHops, missHops, hops; };

static DetResult runDetect(Detector& det, const std::vector<float>& x, const std::vector<int>& target, double onset, double winA, double winB)
{
    det.reset();
    DetResult r{ -1.0, 0, 0, 0 };
    const int blk = 128;
    bool firstSeen = false;
    for (size_t pos = 0; pos + blk <= x.size(); pos += blk)
    {
        det.process(x.data() + pos, blk);
        const double t = (double)(pos + blk) / kFs;
        bool all = true;
        for (int m : target) if (!det.active(m - kLowNote)) all = false;
        if (!firstSeen && t >= onset && all) { firstSeen = true; r.latencyMs = (t - onset) * 1000.0; }
        if (t >= winA && t < winB)
        {
            ++r.hops;
            int wrong = 0, miss = 0;
            for (int i = 0; i < kNumNotes; ++i)
            {
                const bool want = std::find(target.begin(), target.end(), kLowNote + i) != target.end();
                if (det.active(i) && !want) ++wrong;
                if (!det.active(i) && want) ++miss;
            }
            r.wrongHops += wrong > 0;
            r.missHops += miss > 0;
        }
    }
    return r;
}

static double percentile(std::vector<double> v, double p)
{
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, (size_t)(p * (double)v.size()))];
}

static void detectionTests(Detector& det)
{
    det.prepare((float)kFs);
    det.setThreshold(0.006f);
    det.setMaxPoly(6);
    for (int kind = 0; kind < 2; ++kind)
    {
        const char* nm = kind == 0 ? "plucked saw" : "piano-like";
        auto add = kind == 0 ? addPluck : addPiano;
        // single notes, every semitone E2..E6
        std::vector<double> lat;
        int okNotes = 0, hopsWrong = 0, hopsMiss = 0, hopsAll = 0;
        std::vector<int> wrongNotes;
        for (int m = kLowNote; m < kLowNote + kNumNotes; ++m)
        {
            std::vector<float> x((size_t)(2.0 * kFs), 0.0f);
            add(x, m, 0.1, 1.4, 0.2);
            DetResult r = runDetect(det, x, { m }, 0.1, 0.6, 1.4);
            if (r.latencyMs >= 0) lat.push_back(r.latencyMs);
            hopsWrong += r.wrongHops; hopsMiss += r.missHops; hopsAll += r.hops;
            if (r.wrongHops == 0 && r.missHops == 0) ++okNotes; else wrongNotes.push_back(m);
        }
        std::printf("detect %-11s single notes: %d / %d clean, latency median %.0f ms, p90 %.0f ms, wrong-note hops %.1f %%, missed hops %.1f %%\n",
                    nm, okNotes, kNumNotes, percentile(lat, 0.5), percentile(lat, 0.9), 100.0 * hopsWrong / hopsAll, 100.0 * hopsMiss / hopsAll);
        if (!wrongNotes.empty()) { std::printf("   not clean:"); for (int m : wrongNotes) std::printf(" %d", m); std::printf("\n"); }
        CHECK(okNotes >= kNumNotes * 85 / 100, "%s single notes: only %d clean", nm, okNotes);
        CHECK(lat.size() >= (size_t)(kNumNotes * 95 / 100), "%s: notes never detected", nm);

        // dyads and triads from a spread of roots
        struct Chord { const char* name; std::vector<int> iv; };
        const Chord chords[] = { { "dyad fifth", { 0, 7 } }, { "dyad third", { 0, 4 } }, { "dyad fourth", { 0, 5 } }, { "dyad octave", { 0, 12 } },
                                 { "triad major", { 0, 4, 7 } }, { "triad minor", { 0, 3, 7 } } };
        for (const Chord& c : chords)
        {
            int exact = 0, total = 0, extra = 0, missing = 0;
            std::vector<double> clat;
            for (int root = 43; root <= 72; root += 3)
            {
                std::vector<float> x((size_t)(2.0 * kFs), 0.0f);
                std::vector<int> tgt;
                for (int iv : c.iv) { add(x, root + iv, 0.1, 1.4, 0.15); tgt.push_back(root + iv); }
                DetResult r = runDetect(det, x, tgt, 0.1, 0.7, 1.3);
                ++total;
                if (r.wrongHops == 0 && r.missHops == 0) ++exact;
                extra += r.wrongHops > 0; missing += r.missHops > 0;
                if (r.latencyMs >= 0) clat.push_back(r.latencyMs);
            }
            std::printf("detect %-11s %-12s: %d / %d exact, %d with extra notes, %d with missing notes, latency median %.0f ms\n", nm, c.name, exact,
                        total, extra, missing, percentile(clat, 0.5));
            if (c.iv.size() == 3) CHECK(exact * 100 >= total * 60, "%s %s: only %d / %d exact", nm, c.name, exact, total);
        }
    }
}

// ---- engine helpers --------------------------------------------------------------------------------------------
static void renderEngine(Engine& e, const std::vector<float>& in, std::vector<float>& outL, std::vector<float>& outR, int blk = 128)
{
    outL.assign(in.size(), 0.0f); outR.assign(in.size(), 0.0f);
    std::vector<float> a(in.begin(), in.end());
    for (size_t pos = 0; pos < in.size(); pos += (size_t)blk)
    {
        const int n = (int)std::min<size_t>((size_t)blk, in.size() - pos);
        e.process(a.data() + pos, a.data() + pos, outL.data() + pos, outR.data() + pos, n);
    }
}

// period by autocorrelation (parabolic peak), Hz
static double estimateHz(const std::vector<float>& x, size_t a, size_t b, double f0)
{
    const int lmin = (int)(kFs / (f0 * 1.15)), lmax = (int)(kFs / (f0 / 1.15));
    double best = -1e30; int bl = lmin;
    std::vector<double> r((size_t)lmax + 2, 0.0);
    for (int l = lmin - 1; l <= lmax + 1; ++l)
    {
        double s = 0.0;
        for (size_t i = a; i + (size_t)l < b; ++i) s += (double)x[i] * x[i + (size_t)l];
        r[(size_t)l] = s;
        if (l >= lmin && l <= lmax && s > best) { best = s; bl = l; }
    }
    const double y0 = r[(size_t)bl - 1], y1 = r[(size_t)bl], y2 = r[(size_t)bl + 1];
    const double d = (y0 - 2 * y1 + y2);
    const double off = std::fabs(d) > 1e-12 ? 0.5 * (y0 - y2) / d : 0.0;
    return kFs / ((double)bl + off);
}

static void voiceTests(Engine& e)
{
    e.prepare((float)kFs);
    static const char* names[kNumVoices] = { "Orchestra", "Cello", "Strings", "Flute", "Clarinet", "Sax", "Brass", "Low Choir", "High Choir" };
    const int notes[] = { 47, 55, 64, 76 };
    std::printf("voice pitch (cents, played saw E-ish notes 47 55 64 76 -> detected + replayed):\n");
    for (int v = 0; v < kNumVoices; ++v)
    {
        std::printf("   %-10s", names[v]);
        double worst = 0.0;
        for (int m : notes)
        {
            std::vector<float> x((size_t)(2.6 * kFs), 0.0f), L, R;
            addPluck(x, m, 0.1, 2.4, 0.25);
            Settings s; s.voice = v; s.dry = 0.0f; s.effect = 1.0f; s.spread = 0.0f; s.wow = 0.0f; s.hiss = 0.0f; s.tone = 0.5f; s.attack = 0.0f; s.sustain = 0.5f;
            e.reset(); e.set(s);
            renderEngine(e, x, L, R);
            std::vector<float> mono(L.size());
            for (size_t i = 0; i < L.size(); ++i) mono[i] = L[i] + R[i];
            const double f0 = 440.0 * std::pow(2.0, (m - 69) / 12.0);
            const double hz = estimateHz(mono, (size_t)(1.0 * kFs), (size_t)(1.5 * kFs), f0);
            const double cents = 1200.0 * std::log2(hz / f0);
            worst = std::max(worst, std::fabs(cents));
            std::printf(" %+6.1f", cents);
        }
        std::printf("   worst %.1f\n", worst);
        CHECK(worst < 25.0, "%s pitch error %.1f cents", names[v], worst);
    }
}

static void levelTests(Engine& e)
{
    static const char* names[kNumVoices] = { "Orchestra", "Cello", "Strings", "Flute", "Clarinet", "Sax", "Brass", "Low Choir", "High Choir" };
    std::printf("level at the default knobs vs bypass (plucked saw chord, 0.4 .. 1.4 s):\n");
    std::vector<float> x((size_t)(2.0 * kFs), 0.0f);
    addPluck(x, 52, 0.1, 1.8, 0.15); addPluck(x, 56, 0.1, 1.8, 0.15); addPluck(x, 59, 0.1, 1.8, 0.15);
    const double rin = rmsOf(x, (size_t)(0.4 * kFs), (size_t)(1.4 * kFs));
    for (int v = 0; v < kNumVoices; ++v)
    {
        Settings s; s.voice = v; s.dry = 0.6f; s.effect = 0.7f;
        e.reset(); e.set(s);
        std::vector<float> L, R;
        renderEngine(e, x, L, R);
        const double ro = rmsOf(L, (size_t)(0.4 * kFs), (size_t)(1.4 * kFs));
        std::printf("   %-10s %+5.1f dB\n", names[v], 20.0 * std::log10(ro / rin));
    }
}

// ---- the plugin: programs, bypass, Bend Off, stress ---------------------------------------------------------------
struct Host
{
    std::vector<float> L, R;
    void run(NineLivez& p, const std::vector<float>& in, int blk, std::vector<float>& oL, std::vector<float>& oR)
    {
        oL.assign(in.size(), 0.0f); oR.assign(in.size(), 0.0f);
        for (size_t pos = 0; pos < in.size(); pos += (size_t)blk)
        {
            const int n = (int)std::min<size_t>((size_t)blk, in.size() - pos);
            std::vector<float> a(in.begin() + (long)pos, in.begin() + (long)pos + n), b = a, ol((size_t)n), orr((size_t)n);
            const float* ins[2] = { a.data(), b.data() };
            float* outs[2] = { ol.data(), orr.data() };
            mpc::ProcessContext ctx;
            ctx.inputs = ins; ctx.outputs = outs; ctx.numInputs = 2; ctx.numOutputs = 2; ctx.numFrames = n; ctx.sampleRate = kFs;
            p.process(ctx);
            std::copy(ol.begin(), ol.end(), oL.begin() + (long)pos);
            std::copy(orr.begin(), orr.end(), oR.begin() + (long)pos);
        }
    }
};

static void pluginTests()
{
    NineLivez p;
    p.prepare(kFs, 512);
    Host h;
    std::vector<float> x((size_t)(3.0 * kFs), 0.0f);
    addPluck(x, 52, 0.1, 2.0, 0.15); addPluck(x, 56, 0.1, 2.0, 0.15); addPluck(x, 59, 0.1, 2.0, 0.15);
    addPluck(x, 64, 1.5, 1.3, 0.2);
    std::printf("programs (%d): peak / rms (dBFS) / state\n", p.numPrograms());
    for (int i = 0; i < p.numPrograms(); ++i)
    {
        p.setProgram(i);
        p.reset();
        std::vector<float> L, R;
        h.run(p, x, 128, L, R);
        double peak = 0.0; bool finite = true;
        for (size_t k = 0; k < L.size(); ++k) { peak = std::max({ peak, (double)std::fabs(L[k]), (double)std::fabs(R[k]) }); finite = finite && std::isfinite(L[k]) && std::isfinite(R[k]); }
        const double r = rmsOf(L, (size_t)(0.5 * kFs), (size_t)(2.0 * kFs));
        std::printf("   %-22s %5.2f  %6.1f\n", p.programName(i), peak, 20.0 * std::log10(r + 1e-12));
        CHECK(finite, "program %d not finite", i);
        CHECK(peak < 1.0, "program %d peaks at %.2f", i, peak);
        CHECK(r > 1e-3, "program %d is silent", i);
    }

    // bypass: the input, bit for bit
    p.setProgram(0);
    p.set(kEngage, 0.0f);
    p.reset();
    std::vector<float> L, R;
    h.run(p, x, 100, L, R);
    int diff = 0;
    for (size_t k = 0; k < x.size(); ++k) diff += (L[k] != x[k]) || (R[k] != x[k]);
    CHECK(diff == 0, "bypass is not bit-exact (%d samples differ)", diff);
    std::printf("bypass bit-exact: %s\n", diff == 0 ? "yes" : "NO");

    // Bend Off bit-identical: bend knobs wide open but the Bend toggle down == all bend knobs at zero
    p.setProgram(0); p.set(kEngage, 1.0f);
    NineLivez q;
    q.prepare(kFs, 512);
    q.setProgram(0);
    for (int i = kBCapstan; i <= kBGhost; ++i) p.set(i, 80.0f);
    p.set(kBTape, 2.0f); p.set(kBend, 0.0f);
    p.reset(); q.reset();
    std::vector<float> L2, R2;
    h.run(p, x, 128, L, R);
    h.run(q, x, 128, L2, R2);
    int d2 = 0;
    for (size_t k = 0; k < L.size(); ++k) d2 += (L[k] != L2[k]) || (R[k] != R2[k]);
    CHECK(d2 == 0, "Bend Off not bit-identical (%d samples)", d2);
    std::printf("Bend Off bit-identical: %s\n", d2 == 0 ? "yes" : "NO");
    // and Bend On is audibly different
    p.set(kBend, 1.0f); p.reset();
    h.run(p, x, 128, L, R);
    double dif = 0.0; for (size_t k = 0; k < L.size(); ++k) dif += std::fabs(L[k] - L2[k]);
    CHECK(dif > 1.0, "Bend On changes nothing");

    // stress: random parameter changes every block, 25 s, every voice, odd block sizes
    std::mt19937 rng(7);
    std::vector<float> long_((size_t)(25.0 * kFs), 0.0f);
    for (int k = 0; k < 40; ++k)
        addPluck(long_, 40 + (int)(rng() % 49), 0.3 * k, 1.2 + (rng() % 10) * 0.1, 0.05 + (rng() % 20) * 0.01);
    NineLivez s2;
    s2.prepare(kFs, 512);
    bool ok = true; double peak = 0.0;
    size_t pos = 0;
    while (pos < long_.size())
    {
        const int n = (int)std::min<size_t>(32 + rng() % 481, long_.size() - pos);
        for (int j = 0; j < 4; ++j)
        {
            const int idx = (int)(rng() % (unsigned)kNumParams);
            s2.setNormalised(idx, (float)(rng() % 1001) / 1000.0f);
        }
        std::vector<float> a(long_.begin() + (long)pos, long_.begin() + (long)pos + n), ol((size_t)n), orr((size_t)n);
        const float* ins[2] = { a.data(), a.data() };
        float* outs[2] = { ol.data(), orr.data() };
        mpc::ProcessContext ctx;
        ctx.inputs = ins; ctx.outputs = outs; ctx.numInputs = 2; ctx.numOutputs = 2; ctx.numFrames = n; ctx.sampleRate = kFs;
        s2.process(ctx);
        for (int k = 0; k < n; ++k) { ok = ok && std::isfinite(ol[(size_t)k]) && std::isfinite(orr[(size_t)k]); peak = std::max({ peak, (double)std::fabs(ol[(size_t)k]), (double)std::fabs(orr[(size_t)k]) }); }
        pos += (size_t)n;
    }
    CHECK(ok, "stress: non-finite output");
    CHECK(peak < 8.0, "stress: peak %.1f", peak);
    std::printf("stress 25 s random parameters: finite=%s, peak %.2f\n", ok ? "yes" : "NO", peak);
}

static void cpuTest(Engine& e)
{
    e.prepare((float)kFs);
    std::vector<float> x((size_t)(10.0 * kFs), 0.0f);
    for (int k = 0; k < 20; ++k) { addPluck(x, 45 + 2 * k, 0.4 * k, 1.5, 0.12); addPluck(x, 52 + 2 * k % 12, 0.4 * k, 1.5, 0.12); }
    Settings s; s.dry = 0.5f; s.effect = 0.8f; s.sustain = 0.8f;
    e.reset(); e.set(s);
    std::vector<float> L, R;
    const auto t0 = std::chrono::steady_clock::now();
    renderEngine(e, x, L, R);
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    Detector d; d.prepare((float)kFs);
    const auto t1 = std::chrono::steady_clock::now();
    for (size_t pos = 0; pos + 128 <= x.size(); pos += 128) d.process(x.data() + pos, 128);
    const double dsec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    std::printf("CPU (this PC): engine %.2f %% of one core for 10 s of busy chords (detector alone %.2f %%)\n", 100.0 * sec / 10.0, 100.0 * dsec / 10.0);
}

int main()
{
    Engine* eng = new Engine();
    std::printf("voices loaded: %.1f MB of samples (%d / %d / %d files in voices 0 / 1 / 8)\n", (double)eng->bank().bytes() / 1048576.0,
                eng->bank().count(0), eng->bank().count(1), eng->bank().count(8));
    CHECK(eng->bank().bytes() < 40u * 1024u * 1024u, "voices use too much memory");
    CHECK(eng->bank().count(0) >= 10, "Content/voices missing: run tools/make_voices.py");
    detectionTests(eng->detector());
    voiceTests(*eng);
    levelTests(*eng);
    cpuTest(*eng);
    pluginTests();
    delete eng;
    std::printf(fails ? "\n%d FAILURES\n" : "\nALL PASSED\n", fails);
    return fails ? 1 : 0;
}
