#include "common.hpp"
#include <mpi.h>
#include <vector>

void run(const Options& opt, int rank, int p, int trial) {
    const auto comm = MPI_COMM_WORLD;
    Image im;
    Timings t;
    MPI_Barrier(comm);  // outside the timed region
    double start = MPI_Wtime();
    if (rank == 0) im = load(opt);
    double ready = MPI_Wtime();
    int dims[] = {im.w, im.h};
    MPI_Bcast(dims, 2, MPI_INT, 0, comm);
    double received = MPI_Wtime();
    const int w = dims[0], h = dims[1];

    // stb returns a single 8-bit channel with at most INT_MAX bytes.
    std::vector<int> counts(p), offsets(p);
    int pos = 0;
    for (int r = 0; r < p; ++r) {
        int rows = h / p + (r < h % p);
        counts[r] = rows * w;
        offsets[r] = pos;
        pos += counts[r];
    }
    int n = counts[rank];
    std::unique_ptr<Byte[]> storage;
    if (rank != 0) storage.reset(new Byte[n ? n : 1]);
    // Rank zero already holds its first rows at the start of the image.
    Byte* chunk = rank == 0 ? im.data.get() : storage.get();
    double before = MPI_Wtime();
    MPI_Scatterv(im.data.get(), counts.data(), offsets.data(), MPI_UNSIGNED_CHAR,
                 rank == 0 ? MPI_IN_PLACE : chunk, n, MPI_UNSIGNED_CHAR, 0, comm);
    double scattered = MPI_Wtime();
    Hist local = count_pixels(chunk, n), global{};
    double counted = MPI_Wtime();
    MPI_Allreduce(local.data(), global.data(), bins, MPI_UINT64_T, MPI_SUM, comm);
    double reduced = MPI_Wtime();
    auto lut = make_table(global, Count(w) * h, opt.levels);
    remap(chunk, n, lut);
    double mapped = MPI_Wtime();
    MPI_Gatherv(rank == 0 ? MPI_IN_PLACE : chunk, n, MPI_UNSIGNED_CHAR, im.data.get(),
                counts.data(), offsets.data(), MPI_UNSIGNED_CHAR, 0, comm);
    double done = MPI_Wtime();

    if (rank == 0) {
        save(opt, im);
        double end = MPI_Wtime();
        t.read = ready - start;
        t.write = end - done;
        t.total = end - start;
        t.kernel = done - ready;  // includes layout and all four collectives
        t.local = (counted - scattered) + (mapped - reduced);
        t.broadcast = received - ready;
        t.scatter = scattered - before;
        t.reduce = reduced - counted;
        t.gather = done - mapped;
        if (trial && !opt.test) log_run("mpi", p, trial, im, t);
    }
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, p;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);
    try {
        auto opt = parse(argc, argv);
        for (int r = opt.repeat > 1 ? 0 : 1; r <= opt.repeat; ++r)
            run(opt, rank, p, r);
    } catch (const std::exception& e) {
        std::cerr << "rank " << rank << ": " << e.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
    MPI_Finalize();
    return 0;
}
