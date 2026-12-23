// Rotating machines on whole 3D tetrahedral meshes (tet_machine.h): the prism test machine (test_machine_model.h)
// split into tetrahedra, its extruded sliding circle the sliding surface. Structure checks and refusals, turns by whole
// steps (a full turn is the start), and the torque by virtual work against the prism path's Arkkio torque, against the
// co-energy's derivative on the tetrahedra, and the cogging symmetry.
#include "tet_machine.h"
#include "test_machine_model.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <set>

using namespace omfdm::d3;
using namespace omfdm::d3::testmodel;
namespace {
int failures = 0;
void check(bool ok, const std::string& what, double value = NAN, double limit = NAN) {
    std::cout << (ok ? "  ok   " : "  FAIL ") << what;
    if (!std::isnan(value)) std::cout << "  value=" << value;
    if (!std::isnan(limit)) std::cout << "  limit=" << limit;
    std::cout << '\n';
    if (!ok) ++failures;
}
template <class F>
void refuses(const std::string& what, const std::string& expect, F&& f) {
    try {
        f();
    } catch (const std::exception& e) {
        const bool ok = std::string(e.what()).find(expect) != std::string::npos;
        check(ok, what + (ok ? "" : std::string(" (message: ") + e.what() + ")"));
        return;
    }
    check(false, what + " (accepted)");
}

constexpr double kMu0 = 4e-7 * pi;
constexpr int kSliding = 900;

struct TetStep {
    double torque = 0, coenergy = 0;
    int iterations = 0;
    bool converged = false;
};

// The tetrahedral model of the test machine at a state: materials by the tetrahedron's region (entity - 1).
TetStep solveAt(const MachineMesh& mm, const std::vector<MachineMaterial>& mats, const MachineState& s, const MagnetoOptions& opt,
                double r1, double r2) {
    const TetMesh mesh = rotatedMesh(mm, s.steps);
    const double angle = s.steps * mm.sliding.step();
    TetModel model;
    model.mesh = &mesh;
    const size_t T = mesh.tetrahedra();
    model.nu.assign(T, 1 / kMu0);
    model.magnetization.assign(T, Vec{0, 0, 0});
    model.current.assign(T, Vec{0, 0, 0});
    for (size_t t = 0; t < T; ++t) {
        const MachineMaterial& m = mats[size_t(mesh.tetEntity[t] - 1)];
        model.nu[t] = 1 / (kMu0 * m.mur);
        if (m.br != 0) {
            const double m0 = m.br / (kMu0 * m.mur), dir = m.magnetAngle + (mm.rotorTet[t] ? angle : 0);
            model.magnetization[t] = {m0 * std::cos(dir), m0 * std::sin(dir), 0};
        }
        if (m.phase >= 0) model.current[t] = {0, 0, m.phaseSign * s.phaseCurrentDensity[size_t(m.phase)]};
    }
    const TetResult r = solveTet(model, opt);
    TetStep out;
    out.torque = virtualWorkTorque(model, r.B, radialWeight(mesh, r1, r2));
    out.coenergy = r.coenergy;
    out.iterations = r.iterations;
    out.converged = r.converged;
    return out;
}
} // namespace

int main() {
    try {
        BandSpec band;
        band.rInner = 10e-3;
        band.rOuter = 10.5e-3;
        band.layers = 4;
        band.sectors = 360;
        SectionMeshOptions so;
        so.maxSize = 2e-3;
        const SectionMesh sm = buildSectionMesh(machineSection(), band, so);
        const int S = band.sectors;
        const std::vector<double> levels{0, .005, .01};

        // the section with the sliding circle merged (rotor at 0), its sliding nodes by angular step
        std::vector<int> base;
        TriMesh2D section = rotatedSection(sm, 0, &base);
        std::vector<int> slideAngle(section.nodes.size(), -1);
        std::vector<int> stepOf(sm.mesh.nodes.size(), -1);
        for (int j = 0; j < S; ++j) stepOf[size_t(sm.slideStator[size_t(j)])] = (sm.firstStep + j) % S;
        for (size_t n = 0; n < section.nodes.size(); ++n) slideAngle[n] = stepOf[size_t(base[n])];
        const PrismMesh prisms(section, levels);
        const TetMesh tets = tetsFromPrisms(prisms, slideAngle, S, kSliding);
        std::cout << "test machine: " << tets.nodes.size() << " nodes, " << tets.tetrahedra() << " tetrahedra, " << tets.edges.size() << " edges\n";

        // rotor groups: the rotor iron, magnets and the air between them (entity = region + 1)
        const std::vector<int> rotorGroups{1, 11, 12, 13, 14};
        const MachineMesh mm = machineMesh(tets, kSliding, rotorGroups);
        const SlidingSurface& sl = mm.sliding;
        check(sl.sectors == S && sl.rings == int(levels.size()), "sliding surface: 360 sectors on 3 rings", sl.sectors * 10 + sl.rings);
        check(sl.faces.size() == size_t(2 * S * (levels.size() - 1)), "sliding surface: two triangles per step and layer", double(sl.faces.size()));
        {
            size_t rotor = 0, rotorNodes = 0;
            for (auto x : mm.rotorTet) rotor += x;
            for (auto x : mm.rotorNode) rotorNodes += x;
            // the rotor side: the rotor-side triangles of the merged section, three tetrahedra per layer
            size_t expect = 0;
            for (const auto& tri : section.triangles) {
                bool rotorSide = false;
                for (int v : tri) rotorSide = rotorSide || (sm.rotorSide[size_t(base[size_t(v)])] && slideAngle[size_t(v)] < 0);
                expect += rotorSide ? 3 * (levels.size() - 1) : 0;
            }
            check(rotor == expect, "rotor side: the rotor-side prisms' tetrahedra", double(rotor), double(expect));
            check(rotorNodes > 0 && rotorNodes < tets.nodes.size(), "rotor nodes off the sliding surface", double(rotorNodes));
        }

        // turns: by 0 the mesh itself, by a full turn the same, by k the tetrahedra take the nodes k steps on
        {
            const TetMesh m0 = rotatedMesh(mm, 0), full = rotatedMesh(mm, S), back = rotatedMesh(mm, -S);
            check(m0.tets == mm.mesh.tets && m0.nodes == mm.mesh.nodes, "a turn by 0 steps keeps the mesh");
            double dx = 0;
            for (size_t i = 0; i < full.nodes.size(); ++i)
                for (size_t a = 0; a < 3; ++a) dx = std::max({dx, std::abs(full.nodes[i][a] - m0.nodes[i][a]), std::abs(back.nodes[i][a] - m0.nodes[i][a])});
            check(full.tets == m0.tets && back.tets == m0.tets && dx < 1e-15, "a full turn either way is the start", dx, 1e-15);
            const TetMesh m5 = rotatedMesh(mm, 5);
            double vol0 = 0, vol5 = 0, dist = 0;
            for (size_t t = 0; t < m0.tetrahedra(); ++t) {
                vol0 += m0.volume(t);
                vol5 += m5.volume(t);
            }
            for (size_t i = 0; i < m5.nodes.size(); ++i) {
                const double r0 = std::hypot(m0.nodes[i][0], m0.nodes[i][1]), r5 = std::hypot(m5.nodes[i][0], m5.nodes[i][1]);
                dist = std::max(dist, std::abs(r0 - r5));
            }
            check(std::abs(vol5 - vol0) < 1e-12 * vol0, "a turn by 5 steps keeps the volume (conforming, no overlap)", std::abs(vol5 - vol0) / vol0, 1e-12);
            check(dist < 1e-15 && m5.edges.size() == m0.edges.size(), "a turn keeps radii and the edge count", dist, 1e-15);
        }

        // refusals
        refuses("no rotor tetrahedra", "No tetrahedron belongs to the rotor", [&] { machineMesh(tets, kSliding, {99}); });
        refuses("everything on the rotor side", "does not separate", [&] {
            std::vector<int> all;
            for (const auto& g : tets.volumeGroups) all.push_back(g.first);
            machineMesh(tets, kSliding, all);
        });
        refuses("no sliding triangles", "no sliding surface", [&] { machineMesh(tets, kSliding + 1, rotorGroups); });
        refuses("a ring not equally spaced", "not equally spaced", [&] {
            TetMesh m = tets;
            const int v = mm.sliding.node[size_t(S + 7)];
            const double c = std::cos(1e-4), s = std::sin(1e-4);
            const Vec x = m.nodes[size_t(v)];
            m.nodes[size_t(v)] = {c * x[0] - s * x[1], s * x[0] + c * x[1], x[2]};
            machineMesh(m, kSliding, rotorGroups);
        });
        refuses("a triangulation that does not repeat with every step", "does not repeat", [&] {
            TetMesh m = tets;
            // the other diagonal of one sliding quad
            const int f0 = mm.sliding.faces[0];
            std::array<int, 3> a = m.faces[size_t(f0)];
            int f1 = -1;
            for (int f : mm.sliding.faces) {
                if (f == f0) continue;
                int shared = 0;
                for (int v : m.faces[size_t(f)]) shared += std::count(a.begin(), a.end(), v) ? 1 : 0;
                if (shared == 2) {
                    // the quad's other half: its four nodes on two rings and two steps
                    std::array<int, 4> q{};
                    int n = 0;
                    for (int v : a) q[size_t(n++)] = v;
                    for (int v : m.faces[size_t(f)])
                        if (!std::count(a.begin(), a.end(), v)) q[3] = v;
                    std::set<int> rings, steps;
                    for (int v : q) {
                        rings.insert(mm.slidingIndex[size_t(v)] / S);
                        steps.insert(mm.slidingIndex[size_t(v)] % S);
                    }
                    if (rings.size() == 2 && steps.size() == 2) { f1 = f; break; }
                }
            }
            require(f1 >= 0, "test: no quad");
            std::array<int, 3> b = m.faces[size_t(f1)];
            int onlyA = -1, onlyB = -1;
            std::vector<int> common;
            for (int v : a)
                if (std::count(b.begin(), b.end(), v)) common.push_back(v); else onlyA = v;
            for (int v : b)
                if (!std::count(a.begin(), a.end(), v)) onlyB = v;
            m.faces[size_t(f0)] = {onlyA, onlyB, common[0]};
            m.faces[size_t(f1)] = {onlyA, onlyB, common[1]};
            machineMesh(m, kSliding, rotorGroups);
        });

        // cogging: tetrahedra (virtual work with the radial weight over the band) against the prism path (Arkkio)
        MagnetoOptions opt;
        opt.tolerance = 1e-10;
        const std::vector<MachineMaterial> mats = materials(1);
        MachineModel model{&sm, mats, levels};
        QuasiStaticMachine cog(model, opt);
        std::cout << "cogging torque over one period (60 deg), every 10 deg: tetrahedra | prisms [N*m]\n";
        double scale = 0, diff = 0;
        std::vector<double> Ttet;
        int its = 0;
        bool converged = true;
        for (int st = 0; st <= 60; st += 10) {
            const MachineState s = state(st, S, 0, 0, 1);
            const TetStep t = solveAt(mm, mats, s, opt, band.rInner, band.rOuter);
            const double p = cog.solve(s).torque.total;
            Ttet.push_back(t.torque);
            scale = std::max(scale, std::abs(p));
            diff = std::max(diff, std::abs(t.torque - p));
            its = std::max(its, t.iterations);
            converged = converged && t.converged;
            std::cout << "    " << st << " deg: " << t.torque << " | " << p << ", " << t.iterations << " iterations\n";
        }
        check(converged, "every tetrahedral solve converged", its);
        check(scale > 1e-4, "cogging torque is not trivial [N*m]", scale, 1e-4);
        check(diff < 5e-2 * scale, "tetrahedra against the prisms (/ peak)", diff / scale, 5e-2);
        // the split of the prisms is not mirror-symmetric (a quad's diagonal follows the node order): 0.2 to 0.5 % of the peak
        // at the symmetric position with layers 0.2 to 5 mm thick (the prisms: 1e-8)
        check(std::abs(Ttet.front()) < 1e-2 * scale, "little torque at the symmetric position (/ peak)", std::abs(Ttet.front()) / scale, 1e-2);
        check(std::abs(Ttet.back() - Ttet.front()) < 2e-2 * scale, "period of 60 deg (/ peak)", std::abs(Ttet.back() - Ttet.front()) / scale, 2e-2);
        {
            const TetStep a = solveAt(mm, mats, state(-20, S, 0, 0, 1), opt, band.rInner, band.rOuter);
            const TetStep b = solveAt(mm, mats, state(20, S, 0, 0, 1), opt, band.rInner, band.rOuter);
            check(std::abs(a.torque + b.torque) < 2e-2 * scale, "odd symmetry T(-20) = -T(20) (/ peak)", std::abs(a.torque + b.torque) / scale, 2e-2);
            // the co-energy over +-1 step
            const TetStep m = solveAt(mm, mats, state(19, S, 0, 0, 1), opt, band.rInner, band.rOuter);
            const TetStep p = solveAt(mm, mats, state(21, S, 0, 0, 1), opt, band.rInner, band.rOuter);
            const double vw = (p.coenergy - m.coenergy) / (2 * sl.step());
            std::cout << "    20 deg: co-energy virtual work " << vw << ", weighted " << b.torque << '\n';
            check(std::abs(vw - b.torque) < 2e-2 * scale, "against the co-energy's derivative (/ peak)", std::abs(vw - b.torque) / scale, 2e-2);
            // the weight falling over the band's inner half only: the same torque
            const TetStep half = solveAt(mm, mats, state(20, S, 0, 0, 1), opt, band.rInner, band.rInner + .25e-3);
            check(std::abs(half.torque - b.torque) < 2e-2 * scale, "half the band as the weight's span (/ peak)", std::abs(half.torque - b.torque) / scale, 2e-2);
        }

        // loaded, synchronous currents: tetrahedra against the prisms
        std::cout << "three-phase currents, synchronous, every 30 deg: tetrahedra | prisms [N*m]\n";
        const double je = 5e6;
        QuasiStaticMachine load(model, opt);
        double loadScale = 0, loadDiff = 0;
        for (int st = 0; st < 180; st += 30) {
            const MachineState s = state(st, S, je, pi / 2, 1);
            const TetStep t = solveAt(mm, mats, s, opt, band.rInner, band.rOuter);
            const double p = load.solve(s).torque.total;
            loadScale = std::max(loadScale, std::abs(p));
            loadDiff = std::max(loadDiff, std::abs(t.torque - p));
            std::cout << "    " << st << " deg: " << t.torque << " | " << p << ", " << t.iterations << " iterations\n";
        }
        check(loadDiff < 3e-2 * loadScale, "loaded: tetrahedra against the prisms (/ peak)", loadDiff / loadScale, 3e-2);
    } catch (const std::exception& e) {
        std::cout << "  FAIL exception: " << e.what() << '\n';
        ++failures;
    }
    std::cout << (failures ? "FAILED: " : "all passed: ") << failures << " failure(s)\n";
    return failures ? 1 : 0;
}
