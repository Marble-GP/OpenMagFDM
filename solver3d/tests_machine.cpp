// Gates for the quasi-static machine driver (R1): a 2-pole surface-magnet rotor (iron core, two 120 deg
// magnet arcs) in a 6-slot stator with a three-phase winding. Arkkio torque against the virtual work of the co-energy, cogging symmetry and
// period, warm against cold starts, synchronous against counter-rotating currents, and an extruded
// model with air ends.
#include "test_machine_model.h"
#include <cmath>
#include <iostream>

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
