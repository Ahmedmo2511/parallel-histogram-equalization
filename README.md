# HPC Project #4 — Parallel Histogram Equalization of Grayscale Images

Sequential, OpenMP, and MPI implementations of grayscale histogram equalization in C++17.

## Project Structure

- [Project report](report/HPC_Project4_Report.pdf) — LaTeX source and figures in `report/`.
- `src/` — C++17 source files (`common.hpp`, `io.cpp`, `seq.cpp`, `omp.cpp`, `mpi.cpp`).
- `vendor/` — Bundled single-header image libraries (`stb_image.h`, `stb_image_write.h`).
- `images/` — Sample input images (`.pgm` and `.png`).
- `results/` — Saved equalized images, correctness logs (`matrix.txt`, `checks.csv`), and benchmark timings (`trials.csv`, `medians.csv`).
- `scripts/` — Helper scripts for generating test inputs (`inputs.py`), running benchmarks (`bench.py`), and regenerating plots (`figures.py`).
- `build.cmd` / `Makefile` — Build scripts for Windows (MSVC + MS-MPI) and Linux (GCC + MPI).

## Building and Running

### Windows (Visual Studio x64 Native Tools Command Prompt + MS-MPI)

Ensure MS-MPI is installed (or set `MPIROOT` to the directory containing `include`, `lib`, and `bin` and add `bin` to `PATH`):

```bat
build.cmd
```

Verify the 4x4 handout example across all three implementations:

```bat
set OMP_NUM_THREADS=4
set OMP_SCHEDULE=static
seq.exe --test
omp.exe --test
mpiexec -n 3 .\mpi.exe --test
```

Run on an image and verify byte-for-byte equivalence:

```bat
seq.exe images\moon.pgm out_seq.png
omp.exe images\moon.pgm out_omp.png
mpiexec -n 3 .\mpi.exe images\moon.pgm out_mpi.png
fc /b out_seq.png out_omp.png
fc /b out_seq.png out_mpi.png
```

### Linux (GCC + OpenMP + MPI)

```sh
make -j
make check
./seq images/astronaut.png out_seq.png
OMP_NUM_THREADS=4 OMP_SCHEDULE=static ./omp images/astronaut.png out_omp.png
mpiexec -n 3 ./mpi images/astronaut.png out_mpi.png
cmp out_seq.png out_omp.png && cmp out_seq.png out_mpi.png
```

## Command-Line Interface

```
<program> --test
<program> INPUT OUTPUT.{pgm,png} [levels=256] [repeat=1]
```

- Any PNG, JPEG, or binary PGM input is decoded to a single 8-bit grayscale channel.
- Output path must differ from input path and end with `.pgm` or `.png`.
- `levels` sets the number of output intensity levels (range `2..256`, default `256`).
- Setting `repeat > 1` runs 1 warm-up pass followed by `repeat` timed runs printed in CSV format.
- Thread count and scheduling for OpenMP are controlled via `OMP_NUM_THREADS` and `OMP_SCHEDULE`; MPI process count is set via `mpiexec -n <P>`.

## Regenerating Large Benchmark Images and Report

The repository includes the small demo images. Before running the full benchmark, generate the three larger inputs (`coffee_4096.pgm`, `camera_4096.pgm`, and `camera_8000.pgm`) from the project root:

```sh
python -m pip install numpy Pillow scikit-image matplotlib
python scripts/inputs.py
```

To re-run benchmarks, regenerate plots, and rebuild the PDF report:

```sh
python scripts/bench.py
python scripts/figures.py
cd report
pdflatex HPC_Project4_Report.tex
pdflatex HPC_Project4_Report.tex
```
