// Experiment E2: preconditioner scaling for the edge-element magnetostatic system.
// Usage: magneto_bench [mu_r_iron=1000] [n ...]    (default n: 16 32 48 64)
// Environment: BENCH_PC=jacobi|symmetric-gauss-seidel|hiptmair-xu runs one preconditioner only.
// Peak memory is the process peak, so run one size per process for a clean figure.
// Model: iron cube (half the box) inside air, driven by a square current loop.
#include "magneto.h"
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#pragma comment(lib, "psapi.lib")
#else
#include <sys/resource.h>
#endif

using namespace omfdm::d3;
static double peakMemoryGB() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS c{};
    GetProcessMemoryInfo(GetCurrentProcess(), &c, sizeof c);
    return c.PeakWorkingSetSize / 1073741824.0;
#else
    rusage u{};
    getrusage(RUSAGE_SELF, &u);
#ifdef __APPLE__
    return u.ru_maxrss / 1073741824.0;
#else
    return u.ru_maxrss / 1048576.0;
#endif
#endif
}
int main(int argc, char** argv) {
    try {
        const double pi = 3.14159265358979323846, mu0 = 4e-7 * pi;
        const double muR = argc > 1 ? std::atof(argv[1]) : 1000;
        std::vector<int> sizes;
        for (int i = 2; i < argc; ++i) sizes.push_back(std::atoi(argv[i]));
        if (sizes.empty()) sizes = {16, 32, 48, 64};
        std::cout << "iron mu_r = " << muR << "\n";
        std::cout << std::setw(5) << "n" << std::setw(10) << "unknowns" << std::setw(12) << "nnz" << std::setw(24) << "preconditioner" << std::setw(8) << "iters"
                  << std::setw(11) << "setup[s]" << std::setw(11) << "solve[s]" << std::setw(12) << "residual" << std::setw(10) << "peak[GB]" << '\n';
        for (int n : sizes) {
            MagnetoModel m;
            m.cells = {n, n, n};
            m.spacing = {1e-3, 1e-3, 1e-3};
            m.nu.assign(CubicalComplex::count(m.cells), 1 / mu0);
            const int lo = n / 4, hi = n - n / 4;
            CubicalComplex::each(m.cells, [&](Index p) {
                if (p[0] >= lo && p[0] < hi && p[1] >= lo && p[1] < hi && p[2] >= lo && p[2] < hi) m.nu[CubicalComplex::index(p, m.cells)] = 1 / (mu0 * muR);
            });
            CubicalComplex cx;
            cx.cells = m.cells;
            for (int a = 0; a < 3; ++a) m.current[a].assign(CubicalComplex::count(cx.edges(a)), 0.0);
            const int i1 = n / 8, i2 = n - n / 8, k0 = n / 2; // loop around the iron cube
            for (int i = i1; i < i2; ++i) {
                m.current[0][CubicalComplex::index({i, i1, k0}, cx.edges(0))] += 100;
                m.current[0][CubicalComplex::index({i, i2, k0}, cx.edges(0))] -= 100;
                m.current[1][CubicalComplex::index({i2, i, k0}, cx.edges(1))] += 100;
                m.current[1][CubicalComplex::index({i1, i, k0}, cx.edges(1))] -= 100;
            }
            for (auto pc : {Preconditioner::Jacobi, Preconditioner::SymmetricGaussSeidel, Preconditioner::HiptmairXu}) {
                if (const char* only = std::getenv("BENCH_PC"); only && std::string(only) != name(pc)) continue;
                MagnetoOptions o;
                o.preconditioner = pc;
                o.tolerance = 1e-8;
                o.maxIterations = 6000;
                auto r = solveMagnetostatic(m, o);
                std::cout << std::setw(5) << n << std::setw(10) << r.unknowns << std::setw(12) << r.nonzeros << std::setw(24) << name(pc) << std::setw(8)
                          << r.iterations << (r.converged ? " " : "!") << std::fixed << std::setprecision(2) << std::setw(10) << r.setupSeconds << std::setw(11) << r.solveSeconds
                          << std::scientific << std::setprecision(1) << std::setw(12) << r.relativeResidual << std::defaultfloat << std::fixed << std::setprecision(2) << std::setw(10) << peakMemoryGB() << std::defaultfloat << '\n';
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
