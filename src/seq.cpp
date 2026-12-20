#include "common.hpp"
#include <chrono>

using Clock = std::chrono::steady_clock;

static double now_sec() {
    return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}

void equalize(Byte* a, std::size_t n, int levels) {
    const Hist hist = count_pixels(a, n);
    const Table lut = make_table(hist, n, levels);
    remap(a, n, lut);
}

int main(int argc, char** argv) try {
    const Options opt = parse(argc, argv);
    // Repeat mode includes one unreported warm-up.
    for (int r = opt.repeat > 1 ? 0 : 1; r <= opt.repeat; ++r) {
        Timings t;
        double start = now_sec();
        auto im = load(opt);
        double ready = now_sec();
        equalize(im.data.get(), im.size(), opt.levels);
        double done = now_sec();
        save(opt, im);
        double end = now_sec();
        t.read = ready - start;
        t.local = t.kernel = done - ready;
        t.write = end - done;
        t.total = end - start;
        if (r && !opt.test) log_run("seq", 1, r, im, t);
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
