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
        MachineModel model{&sm, materials(1), {0, .005, .01}};
        {
            MachineModel bad = model;
            bad.materials[0].z0 = .01;
            bad.materials[0].z1 = 0;
            bool refused = false;
            try {
                QuasiStaticMachine reversed(bad, opt);
            } catch (const std::exception&) {
                refused = true;
            }
            check(refused, "a material with z0 > z1 is refused");
        }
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
        {
            // the output fields (QuasiStaticMachine::fields) of a loaded step: the model is z-invariant, so B is uniform in
            // every prism and the energy densities add up to the solver's energy; H = nu B - M0 with |M0| = Br / (mu0 mu_r)
            // in the magnets; J the coil currents; A = (0, 0, A_z)
            const MachineState s = state(30, S, je, pi / 2, 1);
            load.solve(s, false);
            const QuasiStaticMachine::Fields f = load.fields();
            const PrismMesh& m = load.mesh();
            const PrismResult& fr = load.field();
            const size_t T = m.sectionTriangles();
            double W = 0, worstH = 0, scaleH = 0, worstM = 0, worstJ = 0, worstA = 0, scaleA = 0;
            for (size_t p = 0; p < m.prisms(); ++p) {
                const auto& tri = m.section.triangles[p % T];
                const auto& a = m.section.nodes[size_t(tri[0])];
                const auto& b = m.section.nodes[size_t(tri[1])];
                const auto& c = m.section.nodes[size_t(tri[2])];
                const double area = .5 * std::abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]));
                W += f.energyDensity[p] * area * (m.z[p / T + 1] - m.z[p / T]);
                const int face = m.section.region[p % T];
                const MachineMaterial* mm = face == sm.bandFace ? nullptr : &model.materials[size_t(face)];
                const double nu = 1 / (4e-7 * pi * (mm ? mm->mur : 1.0)), m0 = mm ? mm->br / (4e-7 * pi * mm->mur) : 0.0;
                const Vec& B = fr.B[p];
                const Vec& M = f.M[p];
                worstM = std::max(worstM, std::abs(std::sqrt(M[0] * M[0] + M[1] * M[1] + M[2] * M[2]) - m0) / 1e6);
                for (size_t k = 0; k < 3; ++k) {
                    worstH = std::max(worstH, std::abs(f.H[p][k] - (nu * B[k] - M[k])));
                    scaleH = std::max(scaleH, std::abs(f.H[p][k]));
                }
                const double jz = mm && mm->phase >= 0 ? mm->phaseSign * s.phaseCurrentDensity[size_t(mm->phase)] : 0.0;
                worstJ = std::max({worstJ, std::abs(f.J[p][0]), std::abs(f.J[p][1]), std::abs(f.J[p][2] - jz)});
                worstA = std::max({worstA, std::abs(f.A[p][0]), std::abs(f.A[p][1])});
                scaleA = std::max(scaleA, std::abs(f.A[p][2]));
            }
            check(std::abs(W / fr.energy - 1) < 1e-10, "fields: the energy densities add up to the solver's energy", std::abs(W / fr.energy - 1), 1e-10);
            check(worstH < 1e-9 * scaleH && worstM < 1e-12, "fields: H = nu B - M0, |M0| = Br / (mu0 mu_r) in the magnets", worstH / scaleH, 1e-9);
            check(worstJ == 0, "fields: J is the coil current density", worstJ);
            check(scaleA > 0 && worstA < 1e-9 * scaleA, "fields: A along z (z-invariant)", worstA / scaleA, 1e-9);
        }

        // Air ends: the stack (z 0..10 mm) between 10 mm air layers, coils extended to the end planes.
        std::cout << "extruded stack with air ends\n";
        MachineModel ends{&sm, materials(1), {-.01, -.004, -.001, 0, .001, .005, .009, .01, .011, .014, .02}};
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

        // Coil ends: a 60 mm stack between 20 mm of air. Straight coil sides to the end planes (the 2D-like
        // reference), open ends at the stack (closed only by the source projection) and end rings 5 mm long.
        // Phase A alone (no magnets) for the flux linkages, then the loaded torque with the magnets.
        std::cout << "coil ends on a 60 mm stack: extended, confined (open), end rings\n";
        const std::vector<double> longStack{-.02, -.01, -.005, -.002, 0, .002, .005, .01, .02, .03, .04, .05, .055, .058, .06, .062, .065, .07, .08};
        const size_t mid = 9; // z layer .03 .. .04
        struct Ends { double midBr2, Laa, torque; };
        const auto coilEnds = [&](MachineModel::CoilEnds mode, double overhang) {
            MachineModel cm{&sm, materials(1), longStack};
            for (auto& m : cm.materials) { m.z0 = 0; m.z1 = .06; }
            cm.coilEnds = mode;
            cm.coilOverhang = overhang;
            cm.ringLength = .005;
            cm.virtualWork = true;
            MachineModel air = cm;
            for (auto& m : air.materials) m.br = 0;
            // the open coil's projected source leaves the singular CG a floor near 1e-10: a looser tolerance
            const bool open = mode == MachineModel::CoilEnds::Confined;
            MagnetoOptions o = opt;
            if (open) o.tolerance = 1e-8;
            QuasiStaticMachine mc(air, o);
            const MachineSolution a = mc.solve({15, {je, 0, 0}}, false);
            const double Laa = a.phaseLinkage[0] / je;
            if (open) {
                std::cout << "    confined: mid-stack gap Br^2 " << a.torque.gapBrSquared[mid] << " T^2, " << a.iterations << " iterations\n";
                return Ends{a.torque.gapBrSquared[mid], Laa, 0};
            }
            const MachineSolution b = mc.solve({15, {0, je, 0}}, false);
            const double Lab = a.phaseLinkage[1] / je, Lba = b.phaseLinkage[0] / je;
            QuasiStaticMachine loaded(cm, o);
            const MachineSolution l = loaded.solve(state(30, S, je, pi / 2, 1), false);
            std::cout << "    " << (mode == MachineModel::CoilEnds::Extended ? "extended" : "rings")
                      << " overhang " << overhang * 1e3 << " mm: mid-stack gap Br^2 " << a.torque.gapBrSquared[mid] << " T^2, L_AA " << Laa
                      << ", loaded torque " << l.torque.total << " N*m (virtual work " << l.virtualWork[0].torque[2] << "), " << a.iterations
                      << " iterations\n";
            check(std::abs(Lab - Lba) < 1e-8 * Laa, "  reciprocity L_AB = L_BA (/ L_AA)", std::abs(Lab - Lba) / Laa, 1e-8);
            check(std::abs(2 * a.coenergy / (je * je) / Laa - 1) < 1e-10, "  L_AA equals 2 W' / J^2 (the rings' linkage matches their source)",
                  std::abs(2 * a.coenergy / (je * je) / Laa - 1), 1e-10);
            check(std::abs(l.virtualWork[0].torque[2] / l.torque.total - 1) < 1e-2, "  loaded: Arkkio against the virtual work",
                  std::abs(l.virtualWork[0].torque[2] / l.torque.total - 1), 1e-2);
            if (mode == MachineModel::CoilEnds::Ring && overhang == 0) {
                // magnet flux linkage without load and with a vanishing load: the same gauge (each side's own ring
                // current has a divergence, so a gauge change between no-load and loaded steps would show here)
                const MachineSolution n0 = loaded.solve(state(30, S, 0, pi / 2, 1), false), n1 = loaded.solve(state(30, S, 1e-6 * je, pi / 2, 1), false);
                double worst = 0, scale = 0;
                for (size_t k = 0; k < n0.sideLinkage.size(); ++k) {
                    worst = std::max(worst, std::abs(n1.sideLinkage[k] - n0.sideLinkage[k]));
                    scale = std::max(scale, std::abs(n0.sideLinkage[k]));
                }
                check(worst < 1e-6 * scale, "  side flux linkages: no load = vanishing load (one gauge)", worst / scale, 1e-6);
            }
            return Ends{a.torque.gapBrSquared[mid], Laa, l.torque.total};
        };
        const Ends ext = coilEnds(MachineModel::CoilEnds::Extended, 0), open = coilEnds(MachineModel::CoilEnds::Confined, 0),
                   ring = coilEnds(MachineModel::CoilEnds::Ring, 0), ring5 = coilEnds(MachineModel::CoilEnds::Ring, .005);
        // Ampere in the mid plane: with the side currents intact, the mid-stack gap field is the extended coil's. The
        // junction divergence closed through the whole volume cost 2 % here (19 % with unit weights), through the
        // sides and rings 5 %; inside the rings alone 0.06 %. The open coil loses 6 % (58 % with unit weights).
        check(std::abs(ring.midBr2 / ext.midBr2 - 1) < 5e-3, "end rings: mid-stack gap Br^2 within 0.5 % of the extended coil",
              std::abs(ring.midBr2 / ext.midBr2 - 1), 5e-3);
        check(std::abs(open.midBr2 / ext.midBr2 - 1) > 2 * std::abs(ring.midBr2 / ext.midBr2 - 1),
              "open ends lose more than twice as much (the projection closes them through the stack)", std::abs(open.midBr2 / ext.midBr2 - 1));
        check(ring.torque < ext.torque && ring.torque > .9 * ext.torque, "end rings: torque a little below the extended coil's (end effect)",
              ring.torque / ext.torque);
        check(ring5.Laa > ring.Laa, "a coil overhang adds inductance", ring5.Laa / ring.Laa);

        // Outer rotor: the same section with everything outside the band turning (the stator with its coils; the outer
        // boundary is a circle about the axis). The outside turned by k steps is the inner-rotor model at -k turned by k
        // as a whole: the same co-energy and linkages, and the outside's torque is minus the inner rotor's. Warm-started
        // steps (the new band edges on the outer side) and the virtual work of the outer side check the rotor side.
        std::cout << "outer rotor: the outside turns\n";
        {
            BandSpec ob = band;
            ob.outerRotor = true;
            const SectionMesh osm = buildSectionMesh(machineSection(), ob, so);
            MachineModel om{&osm, materials(1), {0, .005, .01}}, im = model;
            om.virtualWork = im.virtualWork = true;
            QuasiStaticMachine outerRotor(om, opt), innerRotor(im, opt);
            double worst = 0, torqueScale = 0, energy = 0, linkage = 0, outerVw = 0;
            for (int k = 0; k < 4; ++k) {
                const MachineState atOuter{3 * k, {je, -je / 2, -je / 2}}, atInner{-3 * k, {je, -je / 2, -je / 2}};
                const MachineSolution o = outerRotor.solve(atOuter), i = innerRotor.solve(atInner);
                worst = std::max(worst, std::abs(o.torque.total + i.torque.total));
                torqueScale = std::max(torqueScale, std::abs(i.torque.total));
                energy = std::max(energy, std::abs(o.coenergy / i.coenergy - 1));
                for (size_t p = 0; p < 3; ++p) linkage = std::max(linkage, std::abs(o.phaseLinkage[p] - i.phaseLinkage[p]) / std::abs(i.phaseLinkage[0]));
                outerVw = std::max(outerVw, std::abs(o.virtualWork[0].torque[2] - o.torque.total));
                std::cout << "    outside at " << 3 * k << " steps: " << o.torque.total << " N*m (inner rotor at " << -3 * k << ": " << i.torque.total
                          << "), virtual work of the outside " << o.virtualWork[0].torque[2] << ", " << o.iterations << " iterations\n";
            }
            check(worst < 1e-7 * torqueScale, "outer rotor: minus the inner rotor's torque (/ largest)", worst / torqueScale, 1e-7);
            check(energy < 1e-9, "outer rotor: the inner rotor's co-energy", energy, 1e-9);
            check(linkage < 1e-8, "outer rotor: the inner rotor's phase linkages (/ psi_A)", linkage, 1e-8);
            check(outerVw < 2e-2 * torqueScale, "outer rotor: Arkkio against the virtual work of the outside (/ largest)", outerVw / torqueScale, 2e-2);
        }
    } catch (const std::exception& e) {
        std::cout << "  FAIL exception: " << e.what() << '\n';
        ++failures;
    }
    std::cout << (failures ? "FAILED " : "all passed ") << failures << '\n';
    return failures ? 1 : 0;
}
