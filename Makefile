CXX ?= g++
MPICXX ?= mpicxx
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra
STB ?= vendor

.PHONY: all check clean
all: seq omp mpi

io.o: src/io.cpp src/common.hpp $(STB)/stb_image.h $(STB)/stb_image_write.h
	$(CXX) $(CXXFLAGS) -isystem $(STB) -c $< -o $@
seq: src/seq.cpp src/common.hpp io.o
	$(CXX) $(CXXFLAGS) $< io.o -o $@
omp: src/omp.cpp src/common.hpp io.o
	$(CXX) $(CXXFLAGS) -fopenmp $< io.o -o $@
mpi: src/mpi.cpp src/common.hpp io.o
	$(MPICXX) $(CXXFLAGS) $< io.o -o $@
check: all
	./seq --test
	OMP_NUM_THREADS=4 ./omp --test
	mpiexec -n 3 ./mpi --test
clean:
	rm -f seq omp mpi io.o
