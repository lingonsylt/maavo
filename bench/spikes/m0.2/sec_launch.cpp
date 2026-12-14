// Task 1: launch overhead.
#include "common.h"

void section_launch(Ctx& c) {
    const int W = c.opt.warmup, R = c.opt.runs;
    hipFunction_t fEmpty = c.fn("k_empty");
    hipFunction_t fTiny = c.fn("k_tiny");
    hipStream_t s;
    HC(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    EvPair ev;

    // (a) empty kernel back to back, N launches, hipModuleLaunchKernel.
    {
        const int N = c.opt.quick ? 2000 : 10000;
        std::vector<double> us_chrono, us_event, us_hostonly;
        auto one = [&]() {
            double t0 = now_us();
            ev.start(s);
            for (int i = 0; i < N; ++i) launch(fEmpty, 1, 64, s, nullptr);
            double t_issued = now_us();
            ev.stop(s);
            HC(hipStreamSynchronize(s));
            double t1 = now_us();
            us_chrono.push_back((t1 - t0) / N);
            us_hostonly.push_back((t_issued - t0) / N);
            us_event.push_back(ev.ms() * 1000.0 / N);
            return 0.0;
        };
        for (int i = 0; i < W; ++i) one();
        us_chrono.clear(); us_event.clear(); us_hostonly.clear();
        for (int i = 0; i < R; ++i) one();
        std::string note = "N=" + std::to_string(N) + " empty kernels (1 WG x 64 thr) back to back on one stream; value = total/N";
        c.add(make_rec("1a", "empty kernel sustained, host issue+drain", "us/launch", "chrono (steady_clock, issue start to sync return)", us_chrono, W, note));
        c.add(make_rec("1a", "empty kernel sustained, host issue only", "us/launch", "chrono (steady_clock, issue loop only; GPU may still be running)", us_hostonly, W, note));
        c.add(make_rec("1a", "empty kernel sustained, GPU stream span", "us/launch", "hipEvent (record before first, after last launch)", us_event, W, note));
    }

    // (b) single launch + hipStreamSynchronize round trip.
    {
        const int N = c.opt.quick ? 200 : 2000;
        // each run reports the median of N single-launch round trips -> n = R runs
        std::vector<double> med_chrono, p99_chrono;
        auto one = [&]() {
            std::vector<double> v;
            v.reserve(N);
            for (int i = 0; i < N; ++i) {
                double t0 = now_us();
                launch(fEmpty, 1, 64, s, nullptr);
                HC(hipStreamSynchronize(s));
                v.push_back(now_us() - t0);
            }
            med_chrono.push_back(percentile(v, 0.5));
            p99_chrono.push_back(percentile(v, 0.99));
            return 0.0;
        };
        for (int i = 0; i < W; ++i) one();
        med_chrono.clear(); p99_chrono.clear();
        for (int i = 0; i < R; ++i) one();
        std::string note = "each run: median (resp. p99) over N=" + std::to_string(N) + " sequences of {launch empty kernel; hipStreamSynchronize}; n counts runs";
        c.add(make_rec("1b", "launch + hipStreamSynchronize round trip (per-run median)", "us", "chrono (steady_clock)", med_chrono, W, note));
        c.add(make_rec("1b", "launch + hipStreamSynchronize round trip (per-run p99)", "us", "chrono (steady_clock)", p99_chrono, W, note));
    }

    // (c) dependent chain of 400 tiny kernels, 2048-float vectors.
    const int CH = 400;
    float *d0 = nullptr, *d1 = nullptr;
    HC(hipMalloc(&d0, 2048 * 4));
    HC(hipMalloc(&d1, 2048 * 4));
    std::vector<float> init(2048), outv(2048);
    for (int i = 0; i < 2048; ++i) init[i] = (float)i;
    auto reset = [&]() { HC(hipMemcpy(d0, init.data(), 2048 * 4, hipMemcpyHostToDevice)); dsync(); };
    auto check = [&](float* final_ptr, const char* what) {
        HC(hipMemcpy(outv.data(), final_ptr, 2048 * 4, hipMemcpyDeviceToHost));
        for (int i = 0; i < 2048; ++i) {
            if (outv[i] != (float)(i + CH)) {
                std::fprintf(stderr, "FAIL %s: element %d = %f expected %f\n", what, i, outv[i], (float)(i + CH));
                std::exit(3);
            }
        }
    };
    auto enqueue_chain = [&](hipStream_t st) {
        float* a = d0;
        float* b = d1;
        for (int i = 0; i < CH; ++i) {
            void* args[] = {&a, &b};
            launch(fTiny, 8, 256, st, args);
            std::swap(a, b);
        }
        return a;  // buffer holding the result (after CH swaps a==d0 for even CH)
    };
    {
        std::vector<double> us_chrono, us_event, us_issue;
        float* res = nullptr;
        // No buffer reset between timed runs (a pageable hipMemcpy + device sync before every run leaves
        // the GPU idle and perturbs the first launch). The values just keep growing by +400 per run
        // (exact in float); correctness is verified separately below on a freshly reset buffer.
        reset();
        auto one = [&]() {
            double t0 = now_us();
            ev.start(s);
            res = enqueue_chain(s);
            double ti = now_us();
            ev.stop(s);
            HC(hipStreamSynchronize(s));
            double t1 = now_us();
            us_chrono.push_back(t1 - t0);
            us_issue.push_back(ti - t0);
            us_event.push_back(ev.ms() * 1000.0);
        };
        for (int i = 0; i < W; ++i) one();
        us_chrono.clear(); us_event.clear(); us_issue.clear();
        for (int i = 0; i < R; ++i) one();
        reset();
        res = enqueue_chain(s);
        HC(hipStreamSynchronize(s));
        check(res, "chain stream");
        std::string note = "400 dependent k_tiny launches (8 WG x 256 thr, out=in+1 on 2048 floats, ping-pong buffers); result verified = init+400 on a freshly reset buffer in a separate run; timed runs do not reset between runs";
        c.add(make_rec("1c", "chain of 400 tiny kernels, host issue+drain", "us/chain", "chrono (steady_clock, issue start to sync return)", us_chrono, W, note));
        c.add(make_rec("1c", "chain of 400 tiny kernels, host issue only", "us/chain", "chrono (steady_clock, issue loop only)", us_issue, W, note));
        c.add(make_rec("1c", "chain of 400 tiny kernels, GPU stream span", "us/chain", "hipEvent", us_event, W, note));
        std::vector<double> per;
        for (double v : us_event) per.push_back(v / CH);
        c.add(make_rec("1c", "chain of 400 tiny kernels, GPU stream span per kernel", "us/kernel", "hipEvent (span/400)", per, W, note));
    }

    // (d) the same chain captured in a hipGraph and replayed.
    {
        hipStream_t cs;
        HC(hipStreamCreateWithFlags(&cs, hipStreamNonBlocking));
        hipGraph_t g = nullptr;
        hipGraphExec_t ge = nullptr;
        HC(hipStreamBeginCapture(cs, hipStreamCaptureModeGlobal));
        float* res = enqueue_chain(cs);
        HC(hipStreamEndCapture(cs, &g));
        size_t nn = 0;
        HC(hipGraphGetNodes(g, nullptr, &nn));
        double ti0 = now_us();
        HC(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0));
        double inst_us = now_us() - ti0;
        std::vector<double> us_chrono, us_event, us_issue;
        reset();
        auto one = [&]() {
            double t0 = now_us();
            ev.start(cs);
            HC(hipGraphLaunch(ge, cs));
            double ti = now_us();
            ev.stop(cs);
            HC(hipStreamSynchronize(cs));
            double t1 = now_us();
            us_chrono.push_back(t1 - t0);
            us_issue.push_back(ti - t0);
            us_event.push_back(ev.ms() * 1000.0);
        };
        for (int i = 0; i < W; ++i) one();
        us_chrono.clear(); us_event.clear(); us_issue.clear();
        for (int i = 0; i < R; ++i) one();
        reset();
        HC(hipGraphLaunch(ge, cs));
        HC(hipStreamSynchronize(cs));
        check(res, "graph replay");
        std::string note = "graph of " + std::to_string(nn) + " kernel nodes captured from the 400-kernel chain; instantiate took " +
                           std::to_string((int)inst_us) + " us (one-off); replay result verified";
        c.add(make_rec("1d", "graph replay of the 400-kernel chain, launch+sync", "us/replay", "chrono (steady_clock, hipGraphLaunch to sync return)", us_chrono, W, note));
        c.add(make_rec("1d", "graph replay, host hipGraphLaunch call only", "us/replay", "chrono (steady_clock)", us_issue, W, note));
        c.add(make_rec("1d", "graph replay, GPU stream span", "us/replay", "hipEvent", us_event, W, note));

        // Back-to-back replays (no reset between: values keep growing; not verified, timing only).
        const int B = 50;
        std::vector<double> sus_chrono, sus_event;
        auto burst = [&]() {
            double t0 = now_us();
            ev.start(cs);
            for (int i = 0; i < B; ++i) HC(hipGraphLaunch(ge, cs));
            ev.stop(cs);
            HC(hipStreamSynchronize(cs));
            double t1 = now_us();
            sus_chrono.push_back((t1 - t0) / B);
            sus_event.push_back(ev.ms() * 1000.0 / B);
        };
        for (int i = 0; i < W; ++i) burst();
        sus_chrono.clear(); sus_event.clear();
        for (int i = 0; i < R; ++i) burst();
        std::string note2 = std::to_string(B) + " graph replays queued back to back, value = total/" + std::to_string(B);
        c.add(make_rec("1d", "graph replay sustained (back to back)", "us/replay", "chrono (steady_clock)", sus_chrono, W, note2));
        c.add(make_rec("1d", "graph replay sustained (back to back)", "us/replay", "hipEvent", sus_event, W, note2));
        hipGraphExecDestroy(ge);
        hipGraphDestroy(g);
        hipStreamDestroy(cs);
    }
    hipFree(d0);
    hipFree(d1);
    hipStreamDestroy(s);
}
