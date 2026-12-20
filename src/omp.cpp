#include "common.hpp"
#include <omp.h>
#include <vector>

// Adjacent thread histograms begin on separate cache lines.
struct alignas(64) PrivateBins { Hist h; };

int equalize(Byte* a, std::size_t n, int levels) {
    std::vector<PrivateBins> part(omp_get_max_threads());
    Hist global{};
    Table lut{};
    int team = 0;
    #pragma omp parallel default(none) shared(part, a, n, levels, global, lut, team)
    {
        auto& mine = part[omp_get_thread_num()].h;
        #pragma omp for schedule(runtime)
        for (std::size_t i = 0; i < n; ++i) ++mine[a[i]];

        // Each iteration owns one output bin. The first loop's barrier
        // makes every thread's completed counts visible here.
        #pragma omp for schedule(static)
        for (int k = 0; k < bins; ++k) {
            Count sum = 0;
            for (int t = 0; t < omp_get_num_threads(); ++t)
                sum += part[t].h[k];
            global[k] = sum;
        }
        #pragma omp single
        {
            team = omp_get_num_threads();
            lut = make_table(global, n, levels);
        }
        // The single region's implicit barrier publishes the full table.
        #pragma omp for schedule(runtime)
        for (std::size_t i = 0; i < n; ++i) a[i] = lut[a[i]];
    }
    return team;
}

int main(int argc, char** argv) try {
    const Options opt = parse(argc, argv);
#if !defined(_MSC_VER)
    if (!std::getenv("OMP_SCHEDULE")) omp_set_schedule(omp_sched_static, 0);
#endif
    // Repeat mode includes one unreported warm-up.
    for (int r = opt.repeat > 1 ? 0 : 1; r <= opt.repeat; ++r) {
        Timings t;
        double start = omp_get_wtime();
        auto im = load(opt);
        double ready = omp_get_wtime();
        int workers = equalize(im.data.get(), im.size(), opt.levels);
        double done = omp_get_wtime();
        save(opt, im);
        double end = omp_get_wtime();
        t.read = ready - start;
        t.local = t.kernel = done - ready;
        t.write = end - done;
        t.total = end - start;
        if (r && !opt.test) log_run("omp", workers, r, im, t);
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
