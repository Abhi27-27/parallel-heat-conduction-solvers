// Reads the FEM system (Kmat.txt, Fvec.txt) built in fem_solvers/mesh/ and stores A in CSR format.
// Kmat.txt may hold the full N x N matrix or (row, column, value) triplets, with or without a
// size line and with 0- or 1-based indices; the layout is detected from the number of values.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

struct CSR {
    int n = 0;
    std::vector<int> row_start, col;   // row i occupies [row_start[i], row_start[i+1])
    std::vector<double> val;
    std::vector<double> diag;          // diagonal, kept separately for Jacobi
};

inline std::vector<double> read_numbers(const std::string& file) {
    FILE* f = fopen(file.c_str(), "r");
    if (!f) throw std::runtime_error("cannot open " + file);
    std::vector<double> v;
    double x;
    while (fscanf(f, "%lf", &x) == 1) v.push_back(x);
    fclose(f);
    return v;
}

// Build CSR from a map of (row, col) -> value; duplicate entries are summed.
inline CSR to_csr(int n, const std::map<std::pair<int, int>, double>& entries) {
    CSR a;
    a.n = n;
    a.row_start.assign(n + 1, 0);
    a.diag.assign(n, 0.0);
    for (const auto& e : entries) a.row_start[e.first.first + 1]++;
    for (int i = 0; i < n; i++) a.row_start[i + 1] += a.row_start[i];
    for (const auto& e : entries) {           // std::map is ordered, so columns come out sorted
        a.col.push_back(e.first.second);
        a.val.push_back(e.second);
        if (e.first.first == e.first.second) a.diag[e.first.first] = e.second;
    }
    return a;
}

// Load A and b. If symmetrise is true, A is replaced by (A + A^T) / 2 so that CG can be used.
inline CSR load_fem_system(const std::string& folder, std::vector<double>& b, bool symmetrise) {
    b = read_numbers(folder + "/Fvec.txt");
    if (b.size() > 1 && b[0] == std::round(b[0]) && (size_t)b[0] == b.size() - 1) b.erase(b.begin());
    const size_t n = b.size();

    std::vector<double> v = read_numbers(folder + "/Kmat.txt");
    std::map<std::pair<int, int>, double> entries;
    auto add = [&](int i, int j, double x) {
        if (x == 0) return;
        if (symmetrise) {
            entries[{i, j}] += 0.5 * x;
            entries[{j, i}] += 0.5 * x;
        } else {
            entries[{i, j}] += x;
        }
    };
    size_t extra = v.size() >= n * n ? v.size() - n * n : 99;
    if (extra <= 2) {                                         // full matrix, row by row
        for (size_t i = 0; i < n; i++)
            for (size_t j = 0; j < n; j++) add(i, j, v[extra + i * n + j]);
    } else {                                                  // triplets
        size_t h = 0;
        while ((v.size() - h) % 3 != 0) h++;
        int base = 1;
        for (size_t k = h; k < v.size(); k += 3) base = std::min(base, (int)std::min(v[k], v[k + 1]));
        for (size_t k = h; k < v.size(); k += 3) add((int)v[k] - base, (int)v[k + 1] - base, v[k + 2]);
    }
    return to_csr((int)n, entries);
}
