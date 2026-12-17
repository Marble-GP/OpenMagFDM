// Bench for the tetrahedral solver: a Gmsh mesh, materials by physical volume name, a uniform applied field through
// the Dirichlet boundary (A = B0 x r / 2), optional uniform magnetisation and current density per group.
//
//   tet_bench MESH.msh [scale=1] [B0=bx,by,bz] [mur.NAME=1000] [M.NAME=mx,my,mz] [J.NAME=jx,jy,jz]
//             [natural=NAME,NAME] [tol=1e-8] [vtu=FILE] [report=NAME,NAME]
//
// Prints per physical volume group its volume and mean B (and mean B over `report` groups).
#include "tet.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <map>
#include <sstream>

using namespace omfdm::d3;
namespace {
Vec vec3(const std::string& s) {
    Vec v{0, 0, 0};
    std::stringstream in(s);
    std::string part;
    for (int i = 0; i < 3 && std::getline(in, part, ','); ++i) v[size_t(i)] = std::stod(part);
    return v;
}
std::vector<std::string> list(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream in(s);
    std::string part;
    while (std::getline(in, part, ',')) out.push_back(part);
    return out;
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: tet_bench MESH.msh [scale=1] [B0=bx,by,bz] [mur.NAME=..] [M.NAME=..] [J.NAME=..] [natural=..] [tol=..] [vtu=..]\n";
        return 2;
    }
    try {
        std::map<std::string, std::string> kv;
        for (int i = 2; i < argc; ++i) {
            const std::string a = argv[i];
            const size_t eq = a.find('=');
            if (eq == std::string::npos) throw std::runtime_error("expected key=value: " + a);
            kv[a.substr(0, eq)] = a.substr(eq + 1);
        }
        const double mu0 = 4e-7 * 3.14159265358979323846;
        const double scale = kv.count("scale") ? std::stod(kv["scale"]) : 1.0;
        const auto t0 = std::chrono::steady_clock::now();
        const TetMesh m = readGmsh(argv[1], scale);
        const double readSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "mesh: " << m.nodes.size() << " nodes, " << m.tets.size() << " tetrahedra, " << m.edges.size() << " edges, "
                  << m.boundaryFaces.size() << " exterior faces (" << readSeconds << " s)\n";
        const size_t T = m.tets.size();
        TetModel model;
        model.mesh = &m;
        model.nu.assign(T, 1 / mu0);
        std::vector<Vec> M(T, Vec{0, 0, 0}), J(T, Vec{0, 0, 0});
        bool anyM = false, anyJ = false;
        for (const auto& [key, value] : kv) {
            const size_t dot = key.find('.');
            if (dot == std::string::npos) continue;
            const std::string what = key.substr(0, dot), name = key.substr(dot + 1);
            const int g = m.volumeGroup(name);
            if (g < 0) throw std::runtime_error("no physical volume named " + name);
            for (size_t t = 0; t < T; ++t) {
                const auto& gs = m.groupsOfTet(t);
                if (std::find(gs.begin(), gs.end(), g) == gs.end()) continue;
                if (what == "mur") model.nu[t] = 1 / (mu0 * std::stod(value));
                else if (what == "M") { M[t] = vec3(value); anyM = true; }
                else if (what == "J") { J[t] = vec3(value); anyJ = true; }
                else throw std::runtime_error("unknown key " + key);
            }
        }
        if (anyM) model.magnetization = M;
        if (anyJ) model.current = J;
        if (kv.count("natural"))
            for (const auto& name : list(kv["natural"])) {
                const int g = m.surfaceGroup(name);
                if (g < 0) throw std::runtime_error("no physical surface named " + name);
                model.naturalSurfaces.insert(g);
            }
        const Vec B0 = kv.count("B0") ? vec3(kv["B0"]) : Vec{0, 0, 0};
        model.boundaryPotential = [B0](const Vec& x) {
            return Vec{.5 * (B0[1] * x[2] - B0[2] * x[1]), .5 * (B0[2] * x[0] - B0[0] * x[2]), .5 * (B0[0] * x[1] - B0[1] * x[0])};
        };
        MagnetoOptions o;
        if (kv.count("tol")) o.tolerance = std::stod(kv["tol"]);
        const TetResult r = solveTet(model, o);
        std::cout << "solve: " << r.unknowns << " unknowns, " << r.nonzeros << " nonzeros, cg " << r.iterations << " (residual "
                  << r.relativeResidual << (r.converged ? "" : ", NOT CONVERGED") << "), setup " << r.setupSeconds << " s, solve "
                  << r.solveSeconds << " s, source divergence " << r.sourceDivergence << "\n";
        std::cout.precision(8);
        std::cout << "energy " << r.energy << " J, coenergy " << r.coenergy << " J\n";
        for (const auto& [g, name] : m.volumeNames) {
            double V = 0;
            Vec mean{0, 0, 0};
            for (size_t t = 0; t < T; ++t) {
                const auto& gs = m.groupsOfTet(t);
                if (std::find(gs.begin(), gs.end(), g) == gs.end()) continue;
                const double v = m.volume(t);
                V += v;
                for (int c = 0; c < 3; ++c) mean[size_t(c)] += v * r.B[t][size_t(c)];
            }
            if (V > 0)
                for (double& c : mean) c /= V;
            std::cout << "group " << name << ": volume " << V << " m^3, mean B (" << mean[0] << ", " << mean[1] << ", " << mean[2] << ") T\n";
        }
        if (kv.count("vtu")) writeTetVtu(kv["vtu"], m, {{"B", &r.B}});
        return r.converged ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 2;
    }
}
