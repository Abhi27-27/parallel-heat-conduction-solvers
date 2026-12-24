CXX = g++
CXXFLAGS = -O3 -fopenmp -Wall

all: matvec_omp fem_solvers_omp

matvec_omp: matvec_omp.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

fem_solvers_omp: fem_solvers_omp.cpp fem_system.hpp
	$(CXX) $(CXXFLAGS) -o $@ $<

clean:
	rm -f matvec_omp fem_solvers_omp
