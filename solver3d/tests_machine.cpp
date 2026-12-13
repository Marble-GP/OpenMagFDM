// Gates for the quasi-static machine driver (R1): a 2-pole surface-magnet rotor (iron core, two 120 deg
// magnet arcs) in a 6-slot stator with a three-phase winding. Arkkio torque against the virtual work of the co-energy, cogging symmetry and
// period, warm against cold starts, synchronous against counter-rotating currents, and an extruded
// model with air ends.
#include "machine.h"
#include <cmath>
#include <iostream>

using namespace omfdm::d3;
namespace {
const double pi = 3.14159265358979323846;
int failures = 0;
void check(bool ok, const std::string& what, double value = NAN, double limit = NAN) {
    std::cout << (ok ? "  ok   " : "  FAIL ") << what;
    if (!std::isnan(value)) std::cout << "  value=" << value;
    if (!std::isnan(limit)) std::cout << "  limit=" << limit;
    std::cout << '\n';
    if (!ok) ++failures;
}

// Faces: 0 rotor iron r < 8 mm | 1 band 10..10.5 | 2 stator iron 10.5..20 | 3..8 slots (r 10.5..14,
// +-10 deg around 30 + 60 k deg) | 9 air in a 60 mm box | 10, 11 magnet arcs (r 8..10, +-60 deg around
// 0 and 180 deg, both magnetised along +x: north pole at 0) | 12, 13 air between the magnets.
constexpr int kSlots = 6;
constexpr double kSlotHalf = 10 * pi / 180, kSlotDepth = 14;
Arrangement machineSection() {
    const double mm = 1e-3;
    Arrangement a;
    auto vertex = [&](double r, double t) { a.vertices.push_back({r * std::cos(t) * mm, r * std::sin(t) * mm}); return int(a.vertices.size() - 1); };
    auto line = [&](int va, int vb) { a.edges.push_back({va, vb, {a.vertices[size_t(va)], a.vertices[size_t(vb)]}}); };
    auto arc = [&](int va, int vb, double r, double t0, double t1) {
        Arrangement::Edge e;
        e.a = va;
        e.b = vb;
        const int n = std::max(8, int(std::ceil((t1 - t0) * r / 0.005)));
        for (int k = 0; k <= n; ++k) {
            const double t = t0 + (t1 - t0) * k / n;
            e.points.push_back({r * std::cos(t) * mm, r * std::sin(t) * mm});
        }
        e.points.front() = a.vertices[size_t(va)];
        e.points.back() = a.vertices[size_t(vb)];
        a.edges.push_back(e);
    };
    a.vertices = {{-.03, -.03}, {.03, -.03}, {.03, .03}, {-.03, .03}};
    for (int k = 0; k < 4; ++k) line(k, (k + 1) % 4);
    const int vOuter = vertex(20, 0);
    arc(vOuter, vOuter, 20, 0, 2 * pi);
    const double pole[4] = {-60 * pi / 180, 60 * pi / 180, 120 * pi / 180, 240 * pi / 180};
    int vCore[4], vSurface[4];
    for (int k = 0; k < 4; ++k) {
        vCore[k] = vertex(8, pole[k]);
        vSurface[k] = vertex(10, pole[k]);
        line(vCore[k], vSurface[k]);
    }
    for (int k = 0; k < 4; ++k) {
        const double t1 = k < 3 ? pole[k + 1] : pole[0] + 2 * pi;
        arc(vCore[k], vCore[(k + 1) % 4], 8, pole[k], t1);
        arc(vSurface[k], vSurface[(k + 1) % 4], 10, pole[k], t1);
    }
    std::vector<double> corner;
    std::vector<int> vIn, vBottom;
    for (int k = 0; k < kSlots; ++k) {
        const double c = (30 + 60 * k) * pi / 180;
        for (double t : {c - kSlotHalf, c + kSlotHalf}) {
            corner.push_back(t);
            vIn.push_back(vertex(10.5, t));
            vBottom.push_back(vertex(kSlotDepth, t));
        }
    }
    const size_t nc = corner.size();
    for (size_t k = 0; k < nc; ++k) {
        const double t0 = corner[k], t1 = k + 1 < nc ? corner[k + 1] : corner[0] + 2 * pi;
        arc(vIn[k], vIn[(k + 1) % nc], 10.5, t0, t1);
        line(vIn[k], vBottom[k]);
    }
    for (int k = 0; k < kSlots; ++k) arc(vBottom[size_t(2 * k)], vBottom[size_t(2 * k + 1)], kSlotDepth, corner[size_t(2 * k)], corner[size_t(2 * k + 1)]);
    const double slotArea = kSlotHalf * (kSlotDepth * kSlotDepth - 10.5 * 10.5);
    auto face = [&](const std::string& role, double r, double t, double area) {
        a.faces.push_back({role, -1, {r * std::cos(t) * mm, r * std::sin(t) * mm}, area * mm * mm});
    };
    face("rotor", 4, .1, pi * 64);
    face("band", 10.25, .1, pi * (10.5 * 10.5 - 100));
    face("stator", 17, 0, pi * (400 - 10.5 * 10.5) - kSlots * slotArea);
    for (int k = 0; k < kSlots; ++k) face("slot", 12.25, (30 + 60 * k) * pi / 180, slotArea);
    face("air", 25 * std::sqrt(2.), pi / 4, 3600 - pi * 400);
    const double arcArea = pi / 3 * (100 - 64);
    face("magnet", 9, 0, 2 * arcArea);
    face("magnet", 9, pi, 2 * arcArea);
    face("air", 9, pi / 2, arcArea);
    face("air", 9, -pi / 2, arcArea);
    return a;
}

// Single-layer winding, 2 poles: A+ 30, C- 90, B+ 150, A- 210, C+ 270, B- 330 deg (field turns
// counter-clockwise for J_k = je cos(theta_e - 2 pi k / 3)).
std::vector<MachineMaterial> materials(double stackEnd) {
    std::vector<MachineMaterial> m(14);
    m[0].mur = 1000;
    m[2].mur = 1000;
    for (size_t k : {10, 11}) {
        m[k].mur = 1.05;
        m[k].br = 1.0;
    }
    const int phase[kSlots] = {0, 2, 1, 0, 2, 1};
    const double sign[kSlots] = {1, -1, 1, -1, 1, -1};
    for (int k = 0; k < kSlots; ++k) {
        m[size_t(3 + k)].phase = phase[k];
        m[size_t(3 + k)].phaseSign = sign[k];
    }
    for (auto& x : m) { x.z0 = -stackEnd; x.z1 = stackEnd; }
    return m;
}

MachineState state(int steps, int sectors, double je, double thetaE0, double sync) {
    const double te = thetaE0 + sync * 2 * pi / sectors * steps;
    return {steps, {je * std::cos(te), je * std::cos(te - 2 * pi / 3), je * std::cos(te + 2 * pi / 3)}};
}

// Virtual work: central difference of the co-energy over +-1 band step at the currents of `s`.
double virtualWork(QuasiStaticMachine& m, const MachineState& s, int sectors) {
    MachineState plus = s, minus = s;
    plus.steps = s.steps + 1;
    minus.steps = s.steps - 1;
    const double wp = m.solve(plus).coenergy, wm = m.solve(minus).coenergy;
    return (wp - wm) / (2 * 2 * pi / sectors);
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
        std::cout << "machine section: " << sm.mesh.nodes.size() << " nodes, " << sm.mesh.triangles.size() << " triangles\n";
        MagnetoOptions opt;
        opt.tolerance = 1e-11;
        const int S = band.sectors;

        // Cogging (no current), extruded 10 mm with Dirichlet ends.
        MachineModel model{&sm, materials(1), {0, .005, .01}, true};
        QuasiStaticMachine cog(model, opt);
        std::cout << "cogging torque over one period (60 deg), every 5 deg\n";
        std::vector<double> T;
        double scale = 0, vwErr = 0, layerErr = 0, zSum = 0;
        for (int st = 0; st <= 60; st += 5) {
            const MachineState s = state(st, S, 0, 0, 1);
            const MachineSolution r = cog.solve(s);
            T.push_back(r.torque.total);
            scale = std::max(scale, std::abs(r.torque.total));
            const double vw = virtualWork(cog, s, S);
            vwErr = std::max(vwErr, std::abs(vw - r.torque.total));
            double z = 0;
            for (double v : r.torque.perZLayer) z += v;
            zSum = std::max(zSum, std::abs(z - r.torque.total));
            for (double v : r.torque.perBandLayer) layerErr = std::max(layerErr, std::abs(v - r.torque.total));
            std::cout << "    " << st << " deg: Arkkio " << r.torque.total << " N*m, virtual work " << vw << ", " << r.iterations << " iterations\n";
        }
        check(scale > 1e-4, "cogging torque is not trivial [N*m]", scale, 1e-4);
        check(vwErr < 2e-2 * scale, "Arkkio against the co-energy virtual work (/ peak)", vwErr / scale, 2e-2);
        check(std::abs(T.front()) < 1e-3 * scale, "no torque at the symmetric position (/ peak)", std::abs(T.front()) / scale, 1e-3);
        check(std::abs(T.back() - T.front()) < 2e-2 * scale, "period of 60 deg (/ peak)", std::abs(T.back() - T.front()) / scale, 2e-2);
        check(zSum < 1e-12 * scale + 1e-15, "z layers add up to the total", zSum / scale, 1e-12);
        check(layerErr < 5e-2 * scale, "every band layer gives the same torque (/ peak)", layerErr / scale, 5e-2);
        {
            const MachineSolution a = cog.solve(state(-25, S, 0, 0, 1)), b = cog.solve(state(25, S, 0, 0, 1));
            check(std::abs(a.torque.total + b.torque.total) < 2e-2 * scale, "odd symmetry T(-25) = -T(25) (/ peak)",
                  std::abs(a.torque.total + b.torque.total) / scale, 2e-2);
        }

        // Loaded: synchronous against counter-rotating currents over one electrical period (2 poles).
        std::cout << "three-phase currents, one electrical period every 30 deg\n";
        const double je = 5e6;
        QuasiStaticMachine load(model, opt);
        double meanSync = 0, meanAnti = 0, loadScale = 0, warmErr = 0, loadVw = 0;
        int n = 0, warmIts = 0, coldIts = 0;
        for (int st = 0; st < S; st += 30, ++n) {
            const MachineSolution sync = load.solve(state(st, S, je, pi / 2, 1));
            const MachineSolution cold = load.solve(state(st, S, je, pi / 2, 1), false);
            warmIts += sync.iterations;
            coldIts += cold.iterations;
            warmErr = std::max(warmErr, std::abs(sync.torque.total - cold.torque.total));
            meanSync += sync.torque.total;
            loadScale = std::max(loadScale, std::abs(sync.torque.total));
            meanAnti += load.solve(state(st, S, je, pi / 2, -1)).torque.total;
            if (st % 90 == 0) {
                const double vw = virtualWork(load, state(st, S, je, pi / 2, 1), S);
                loadVw = std::max(loadVw, std::abs(vw - sync.torque.total));
                std::cout << "    " << st << " deg: Arkkio " << sync.torque.total << " N*m, virtual work " << vw << "\n";
            }
        }
        meanSync /= n;
        meanAnti /= n;
        std::cout << "    mean torque: synchronous " << meanSync << " N*m, counter-rotating " << meanAnti << " N*m; iterations warm "
                  << warmIts << ", cold " << coldIts << "\n";
        check(meanSync > 1e-3, "synchronous currents: a steady positive mean torque [N*m]", meanSync, 1e-3);
        check(std::abs(meanAnti) < 5e-2 * std::abs(meanSync), "counter-rotating field: no mean torque (/ synchronous)",
              std::abs(meanAnti / meanSync), 5e-2);
        check(warmErr < 1e-6 * loadScale, "warm start gives the cold-start torque (/ peak)", warmErr / loadScale, 1e-6);
        {
            const MachineState s = state(45, S, je, pi / 2, 1);
            load.solve(s, false);
            const MachineSolution again = load.solve(s);
            const MachineSolution next = load.solve(state(46, S, je, pi / 2, 1));
            const MachineSolution nextCold = load.solve(state(46, S, je, pi / 2, 1), false);
            std::cout << "    warm start: same position " << again.iterations << " iterations, next step " << next.iterations << " (cold "
                      << nextCold.iterations << ")\n";
            check(again.iterations <= 1, "warm start from the solution of the same position", again.iterations, 1);
        }
        check(loadVw < 2e-2 * loadScale, "loaded: Arkkio against the virtual work (/ peak)", loadVw / loadScale, 2e-2);

        // Air ends: the stack (z 0..10 mm) between 10 mm air layers, coils extended to the end planes.
        std::cout << "extruded stack with air ends\n";
        MachineModel ends{&sm, materials(1), {-.01, -.004, -.001, 0, .001, .005, .009, .01, .011, .014, .02}, true};
        for (auto& m : ends.materials) { m.z0 = 0; m.z1 = .01; }
        QuasiStaticMachine endMachine(ends, opt);
        const MachineState s = state(30, S, je, pi / 2, 1);
        const MachineSolution e = endMachine.solve(s);
        const MachineSolution x = load.solve(s);
        const double vw = virtualWork(endMachine, s, S);
        std::cout << "    torque " << e.torque.total << " N*m (extruded " << x.torque.total << "), virtual work " << vw << ", "
                  << e.iterations << " iterations\n";
        check(e.converged && std::abs(vw - e.torque.total) < 2e-2 * std::abs(e.torque.total), "air ends: Arkkio against the virtual work",
              std::abs(vw / e.torque.total - 1), 2e-2);
        check(std::abs(e.torque.total / x.torque.total - 1) < .3, "air ends change the torque by less than 30 %",
              std::abs(e.torque.total / x.torque.total - 1), .3);
    } catch (const std::exception& e) {
        std::cout << "  FAIL exception: " << e.what() << '\n';
        ++failures;
    }
    std::cout << (failures ? "FAILED " : "all passed ") << failures << '\n';
    return failures ? 1 : 0;
}
