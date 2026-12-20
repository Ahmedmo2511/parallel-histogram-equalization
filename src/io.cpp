#include "common.hpp"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <iomanip>
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

static constexpr Byte sample[] = {3,2,4,5, 7,7,8,2, 3,1,2,3, 5,4,6,7};
static constexpr Byte expected[] = {8,5,11,13, 18,18,20,5, 8,1,5,8, 13,11,15,18};

Options parse(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--test")
        return {"", "", 21, 1, true}; // maximum 20
    const char* usage = "usage: program --test | INPUT OUTPUT.{pgm,png} [levels=256] [repeat=1]";
    if (argc < 3 || argc > 5) throw std::invalid_argument(usage);
    Options o{argv[1],argv[2]};
    auto number = [](const std::string& s) {
        std::size_t end;
        int v = std::stoi(s, &end);
        if (end != s.size()) throw std::invalid_argument("expected integer");
        return v;
    };
    if (argc >= 4) o.levels = number(argv[3]);
    if (argc >= 5) o.repeat = number(argv[4]);
    if (o.levels < 2 || o.levels > 256 || o.repeat < 1)
        throw std::invalid_argument("levels must be 2..256 and repeat positive");
    if (o.input == o.output) throw std::invalid_argument("use a different output path");
    return o;
}

Image load(const Options& opt) {
    Image im;
    if (opt.test) {
        im.w = im.h = 4;
        im.data.reset(static_cast<Byte*>(std::malloc(sizeof sample)));
        if (!im.data) throw std::bad_alloc();
        std::memcpy(im.data.get(), sample, sizeof sample);
    } else {
        int channels;
        // One requested channel converts RGB to intensity during decoding.
        im.data.reset(stbi_load(opt.input.c_str(), &im.w, &im.h, &channels, 1));
        if (!im.data) throw std::runtime_error("cannot read " + opt.input);
    }
    return im;
}

void save(const Options& opt, const Image& im) {
    auto a = im.data.get();
    if (opt.test) {
        for (int i = 0; i < 16; ++i)
            std::cout << int(a[i]) << (i % 4 == 3 ? '\n' : ' ');
        if (!std::equal(a, a + 16, expected)) throw std::runtime_error("matrix mismatch");
        std::cout << "PASS\n";
        return;
    }
    auto ext = opt.output.substr(opt.output.find_last_of('.') + 1);
    if (ext == "png") {
        if (!stbi_write_png(opt.output.c_str(), im.w, im.h, 1, a, im.w))
            throw std::runtime_error("PNG write failed");
    } else if (ext == "pgm") {
        std::ofstream out(opt.output, std::ios::binary);
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out << "P5\n" << im.w << ' ' << im.h << "\n255\n";
        out.write(reinterpret_cast<const char*>(a), im.size());
        out.close();
    } else throw std::invalid_argument("output extension must be .pgm or .png");
}

void log_run(const char* mode, int workers, int run, const Image& im, const Timings& t) {
    if (run == 1)
        std::cout << "mode,workers,width,height,trial,read_ms,write_ms,kernel_ms,total_ms,"
                     "local_ms,bcast_ms,scatter_ms,allreduce_ms,gather_ms\n";
    std::cout << mode << ',' << workers << ',' << im.w << ',' << im.h << ',' << run
              << std::fixed << std::setprecision(6);
    for (double x : {t.read,t.write,t.kernel,t.total,t.local,t.broadcast,t.scatter,t.reduce,t.gather})
        std::cout << ',' << x * 1000.0;
    std::cout << '\n';
}
