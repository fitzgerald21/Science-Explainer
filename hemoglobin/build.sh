#!/bin/sh
g++ -O3 -march=native -mprefer-vector-width=512 -ffast-math -fopenmp-simd -shared -fPIC -std=c++17 engine.cpp -o libengine.so
