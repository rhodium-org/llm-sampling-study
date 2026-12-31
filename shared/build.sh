#!/bin/sh
cd "$(dirname "$0")" && L=../../llama.cpp && c++ -O3 -march=native -fopenmp -ffp-contract=fast -Wall -Wno-psabi -I$L/ggml/include bench.cpp -o bench -L$L/build/bin -lggml-cpu -lggml-base -Wl,-rpath,"$(realpath $L/build/bin)"
