#pragma once
#include <array>
#include <cstdlib>
#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

using Byte = unsigned char;
using Count = std::uint64_t;
constexpr int bins = 256;  // input is always decoded to eight bits
using Hist = std::array<Count, bins>;
using Table = std::array<Byte, bins>;

struct Image {
    int w = 0, h = 0;
    std::unique_ptr<Byte[], void(*)(void*)> data{nullptr, std::free};
    std::size_t size() const { return std::size_t(w) * h; }
};
struct Options {
    std::string input, output;
    int levels = 256, repeat = 1;
    bool test = false;
};
struct Timings {
    double read = 0, write = 0, kernel = 0, total = 0;
    double scatter = 0, reduce = 0, gather = 0, broadcast = 0;
    double local = 0;
};
Options parse(int argc, char** argv);
Image load(const Options& opt);
void save(const Options& opt, const Image& im);
void log_run(const char* mode, int workers, int run, const Image& im, const Timings& t);

inline Table make_table(const Hist& hist, Count n, int levels) {
    Table lut{};
    Count prefix = 0;
    for (int k = 0; k < bins; ++k) {
        prefix += hist[k];
        // CDF = prefix / n. Delay division to floor the exact rational.
        lut[k] = Byte((prefix * (levels - 1)) / n);
    }
    return lut;
}
inline Hist count_pixels(const Byte* a, std::size_t n) {
    Hist h{};
    for (std::size_t i = 0; i < n; ++i) ++h[a[i]];
    return h;
}
inline void remap(Byte* a, std::size_t n, const Table& lut) {
    for (std::size_t i = 0; i < n; ++i) a[i] = lut[a[i]];
}
