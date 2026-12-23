// Bench for the tetrahedral solver: a Gmsh mesh, materials by physical volume name, a uniform applied field through
// the Dirichlet boundary (A = B0 x r / 2), optional uniform magnetisation and current density per group.
//
//   tet_bench MESH.msh [scale=1] [B0=bx,by,bz] [mur.NAME=1000] [M.NAME=mx,my,mz] [J.NAME=jx,jy,jz]
//             [bh.NAME=pure_iron] [kf.NAME=0.95] [natural=NAME,NAME] [tol=1e-8] [newton_tol=1e-6] [newton_max=30] [newton_log=1] [vtu=FILE]
//             [sliding=SURFACE rotor=NAME,NAME [steps=k,k,..] [torque=r1,r2]]
//             [coil.NAME=A+|A-|B+|..  turns.NAME=1 je=A/m^2 theta_e=deg pole_pairs=p stranded=1 coil_axis=x,y,z]
//
// Coils (tet_coil.h): every connected conductor of the physical volume NAME carries phase current density
// j_k = je cos(theta_e + p * rotor angle - 2 pi k / 3) (k = 0, 1, 2 for A, B, C) times the sign, over its section: the
// current j_k * area along the conductor's own direction (open bars with ends, terminals or loops). The flux linkage of
// phase k: sum over its conductors of sign * turns * int A . J dV per ampere.
// Prints per physical volume group its volume and mean B. A rotating machine (tet_machine.h): the sliding surface
// (physical surface) and the rotor's physical volumes; every step of `steps` turns the rotor by that many sliding
// steps (its magnetisation and current turn with it) and prints the torque by virtual work with the weight falling over r1..r2 [m]
// and the co-energy.
#include "machine.h"
#include "tet.h"
#include "tet_coil.h"
#include "tet_machine.h"
#include <algorithm>
#include <tuple>
#include <chrono>
#include <cmath>
#include <iostream>
#include <map>
#include <sstream>

using namespace omfdm::d3;
namespace {
constexpr double kPi = 3.14159265358979323846;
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
        std::cerr << "usage: tet_bench MESH.msh [scale=1] [B0=bx,by,bz] [mur.NAME=..] [M.NAME=..] [J.NAME=..] [bh.NAME=pure_iron] [kf.NAME=..]\n"
                     "       [natural=..] [tol=..] [newton_tol=..] [newton_max=..] [newton_log=1] [vtu=..]\n"
                     "       [sliding=SURFACE rotor=NAME,.. steps=k,.. torque=r1,r2]\n"
                     "       [coil.NAME=A+|A-|.. turns.NAME=.. je=.. theta_e=.. pole_pairs=.. stranded=1 coil_axis=x,y,z]\n";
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
        const TetMesh base = readGmsh(argv[1], scale);
        const double readSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "mesh: " << base.nodes.size() << " nodes, " << base.tets.size() << " tetrahedra, " << base.edges.size() << " edges, "
                  << base.boundaryFaces.size() << " exterior faces (" << readSeconds << " s)\n";
        const size_t T = base.tets.size();
        MachineMesh machine;
        std::vector<int> steps{0};
        const bool rotating = kv.count("sliding") > 0;
        if (rotating) {
            const int sg = base.surfaceGroup(kv["sliding"]);
            if (sg < 0) throw std::runtime_error("no physical surface named " + kv["sliding"]);
            std::vector<int> rotor;
            for (const auto& name : list(kv["rotor"])) {
                const int g = base.volumeGroup(name);
                if (g < 0) throw std::runtime_error("no physical volume named " + name);
                rotor.push_back(g);
            }
            const auto t1 = std::chrono::steady_clock::now();
            machine = machineMesh(base, sg, rotor);
            size_t rt = 0;
            for (auto x : machine.rotorTet) rt += x;
            std::cout << "sliding surface: " << machine.sliding.sectors << " sectors, " << machine.sliding.rings << " rings, "
                      << machine.sliding.faces.size() << " triangles; rotor side " << rt << " tetrahedra ("
                      << std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count() << " s)\n";
            if (kv.count("steps")) {
                steps.clear();
                for (const auto& s : list(kv["steps"])) steps.push_back(std::stoi(s));
            }
        }
        const TetMesh& m = rotating ? machine.mesh : base;
        TetModel model;
        model.mesh = &m;
        model.nu.assign(T, 1 / mu0);
        std::vector<Vec> M(T, Vec{0, 0, 0}), J(T, Vec{0, 0, 0});
        bool anyM = false, anyJ = false;
        const auto iron = std::make_shared<const BHCurve>(BHCurve::fromFunction(pureIronB));
        std::vector<double> kf(T, 1.0);
        for (const auto& [key, value] : kv) {
            const size_t dot = key.find('.');
            if (dot == std::string::npos) continue;
            const std::string what = key.substr(0, dot), name = key.substr(dot + 1);
            if (what == "coil" || what == "turns") continue; // below
            const int g = m.volumeGroup(name);
            if (g < 0) throw std::runtime_error("no physical volume named " + name);
            for (size_t t = 0; t < T; ++t) {
                const auto& gs = m.groupsOfTet(t);
                if (std::find(gs.begin(), gs.end(), g) == gs.end()) continue;
                if (what == "mur") model.nu[t] = 1 / (mu0 * std::stod(value));
                else if (what == "M") { M[t] = vec3(value); anyM = true; }
                else if (what == "J") { J[t] = vec3(value); anyJ = true; }
                else if (what == "bh") {
                    if (value != "pure_iron") throw std::runtime_error("bh." + name + ": only pure_iron");
                    if (model.curve.empty()) model.curve.assign(T, nullptr);
                    model.curve[t] = iron.get();
                } else if (what == "kf") kf[t] = std::stod(value);
                else throw std::runtime_error("unknown key " + key);
            }
        }
        // laminated iron (kf < 1): sheets normal to z, the laws of laminatedLaw (cached per material)
        std::map<std::tuple<bool, double, double>, LaminatedLaw> laws;
        for (size_t t = 0; t < T; ++t) {
            if (kf[t] == 1) continue;
            if (M[t] != Vec{0, 0, 0} || J[t] != Vec{0, 0, 0}) throw std::runtime_error("kf: only soft iron can be laminated");
            MachineMaterial mat;
            const bool curve = !model.curve.empty() && model.curve[t];
            mat.mur = 1 / (mu0 * model.nu[t]);
            if (curve) mat.bh = iron;
            mat.stackingFactor = kf[t];
            const auto key = std::make_tuple(curve, mat.mur, kf[t]);
            if (!laws.count(key)) laws[key] = laminatedLaw(mat);
            const LaminatedLaw& law = laws[key];
            if (model.laminationNormal.empty()) {
                model.laminationNormal.assign(T, Vec{0, 0, 0});
                model.nuNormal.assign(T, 0.0);
                model.curveNormal.assign(T, nullptr);
            }
            model.laminationNormal[t] = {0, 0, 1};
            if (curve) {
                model.curve[t] = law.inPlane.get();
                model.curveNormal[t] = law.normal.get();
            } else {
                model.nu[t] = law.nuInPlane;
                model.nuNormal[t] = law.nuNormal;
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
        // coils: conductors of the named volumes (on the unturned mesh), phase, sign and turns
        struct BenchCoil {
            Conductor conductor;
            int phase = 0;
            double sign = 1, turns = 1;
            bool rotor = false;
        };
        std::vector<BenchCoil> coils;
        CoilOptions co;
        if (kv.count("stranded")) co.stranded = std::stoi(kv["stranded"]) != 0;
        if (kv.count("coil_axis")) co.reference = vec3(kv["coil_axis"]);
        const auto coilStart = std::chrono::steady_clock::now();
        for (const auto& [key, value] : kv) {
            if (key.rfind("coil.", 0) != 0) continue;
            const std::string name = key.substr(5);
            const int g = m.volumeGroup(name);
            if (g < 0) throw std::runtime_error("no physical volume named " + name);
            if (value.size() != 2 || value[0] < 'A' || value[0] > 'C' || (value[1] != '+' && value[1] != '-'))
                throw std::runtime_error(key + ": expected A+, A-, B+, B-, C+ or C-");
            std::vector<uint8_t> inside(T, 0);
            for (size_t t = 0; t < T; ++t) {
                const auto& gs = m.groupsOfTet(t);
                inside[t] = std::find(gs.begin(), gs.end(), g) != gs.end();
            }
            const double turns = kv.count("turns." + name) ? std::stod(kv["turns." + name]) : 1.0;
            for (Conductor& c : findConductors(m, inside, model.naturalSurfaces, co)) {
                BenchCoil b;
                b.phase = value[0] - 'A';
                b.sign = value[1] == '+' ? 1 : -1;
                b.turns = turns;
                b.rotor = rotating && machine.rotorTet[c.tets.front()];
                std::cout << "coil " << name << ": " << (c.kind == Conductor::Kind::Loop ? "loop" : c.kind == Conductor::Kind::Ends ? "open bar" : "terminals")
                          << ", " << c.tets.size() << " tetrahedra, section " << c.area * 1e6 << " mm^2, length " << c.length * 1e3 << " mm\n";
                b.conductor = std::move(c);
                coils.push_back(std::move(b));
            }
        }
        if (!coils.empty())
            std::cout << "coils: " << coils.size() << " conductors ("
                      << std::chrono::duration<double>(std::chrono::steady_clock::now() - coilStart).count() << " s)\n";
        const double je = kv.count("je") ? std::stod(kv["je"]) : 0.0, thetaE = kv.count("theta_e") ? std::stod(kv["theta_e"]) * kPi / 180 : 0.0;
        const double polePairs = kv.count("pole_pairs") ? std::stod(kv["pole_pairs"]) : 1.0;
        // the coils' currents and phase windings at a rotor angle (rotor coils turned with the rotor)
        const auto applyCoils = [&](TetModel& mk, double angle) {
            if (coils.empty()) return;
            if (mk.current.empty()) mk.current.assign(T, Vec{0, 0, 0});
            mk.windings.assign(3, {});
            const double c = std::cos(angle), s = std::sin(angle);
            for (const BenchCoil& b : coils) {
                const double j = je * std::cos(thetaE + polePairs * angle - 2 * kPi * b.phase / 3);
                TetWinding& w = mk.windings[size_t(b.phase)];
                for (size_t i = 0; i < b.conductor.tets.size(); ++i) {
                    const size_t t = b.conductor.tets[i];
                    Vec d = b.conductor.density[i];
                    if (b.rotor) d = {c * d[0] - s * d[1], s * d[0] + c * d[1], d[2]};
                    for (size_t x = 0; x < 3; ++x) mk.current[t][x] += b.sign * j * b.conductor.area * d[x];
                    w.tets.push_back(t);
                    w.current.push_back({b.sign * b.turns * d[0], b.sign * b.turns * d[1], b.sign * b.turns * d[2]});
                }
                if (b.conductor.kind == Conductor::Kind::Ends) {
                    mk.divergentWindings = true;
                } else {
                    if (mk.conductor.empty()) mk.conductor.assign(T, 0);
                    for (size_t t : b.conductor.tets) mk.conductor[t] = 1;
                }
            }
        };
        const auto printLinkage = [&](const TetResult& r) {
            if (r.linkage.size() == 3) std::cout << ", flux linkage A " << r.linkage[0] << " B " << r.linkage[1] << " C " << r.linkage[2] << " Wb";
        };
        const Vec B0 = kv.count("B0") ? vec3(kv["B0"]) : Vec{0, 0, 0};
        model.boundaryPotential = [B0](const Vec& x) {
            return Vec{.5 * (B0[1] * x[2] - B0[2] * x[1]), .5 * (B0[2] * x[0] - B0[0] * x[2]), .5 * (B0[0] * x[1] - B0[1] * x[0])};
        };
        MagnetoOptions o;
        if (kv.count("tol")) o.tolerance = std::stod(kv["tol"]);
        NewtonOptions nw;
        if (kv.count("newton_tol")) nw.tolerance = std::stod(kv["newton_tol"]);
        if (kv.count("newton_max")) nw.maxIterations = std::stoi(kv["newton_max"]);
        const bool newtonLog = kv.count("newton_log") && kv["newton_log"] != "0";
        const auto printHistory = [&](const TetResult& r) {
            if (!newtonLog || r.residualHistory.empty()) return;
            std::cout << "  Newton residuals:";
            for (double h : r.residualHistory) std::cout << " " << h;
            std::cout << "\n";
        };
        if (rotating) {
            const Vec span = kv.count("torque") ? vec3(kv["torque"]) : Vec{0, 0, 0};
            std::cout.precision(10);
            bool allConverged = true;
            for (int k : steps) {
                const TetMesh turned = rotatedMesh(machine, k);
                TetModel mk = model;
                mk.mesh = &turned;
                const double angle = k * machine.sliding.step(), c = std::cos(angle), s = std::sin(angle);
                for (size_t t = 0; t < T; ++t)
                    if (machine.rotorTet[t]) {
                        if (!mk.magnetization.empty()) {
                            const Vec x = M[t];
                            mk.magnetization[t] = {c * x[0] - s * x[1], s * x[0] + c * x[1], x[2]};
                        }
                        if (!mk.current.empty()) {
                            const Vec x = J[t];
                            mk.current[t] = {c * x[0] - s * x[1], s * x[0] + c * x[1], x[2]};
                        }
                    }
                applyCoils(mk, angle);
                const TetResult r = solveTet(mk, o, nw);
                allConverged = allConverged && r.converged;
                double torque = NAN;
                if (span[1] > span[0]) {
                    // psi must be 1 on the rotor (it may vary in air on either side): a rotor mostly outside r2 (outer
                    // rotor) takes 1 - psi
                    std::vector<double> psi = radialWeight(turned, span[0], span[1]);
                    size_t ones = 0, zeros = 0;
                    for (size_t i = 0; i < psi.size(); ++i)
                        if (machine.rotorNode[i]) {
                            ones += psi[i] == 1 ? 1 : 0;
                            zeros += psi[i] == 0 ? 1 : 0;
                        }
                    if (zeros > ones)
                        for (double& p : psi) p = 1 - p;
                    torque = virtualWorkTorque(mk, r.B, psi);
                }
                std::cout << "step " << k << " (" << angle * 180 / 3.14159265358979323846 << " deg): torque " << torque << " N m, coenergy "
                          << r.coenergy << " J, cg " << r.iterations;
                if (r.newtonIterations > 0)
                    std::cout << " in " << r.newtonIterations << " Newton (" << r.preconditionerBuilds << " preconditioners, " << r.lineSearchEvaluations
                              << " line-search residuals)";
                printLinkage(r);
                std::cout << (r.converged ? "" : " NOT CONVERGED") << ", setup " << r.setupSeconds
                          << " s, solve " << r.solveSeconds << " s\n";
                printHistory(r);
            }
            return allConverged ? 0 : 1;
        }
        applyCoils(model, 0);
        const TetResult r = solveTet(model, o, nw);
        std::cout << "solve: " << r.unknowns << " unknowns, " << r.nonzeros << " nonzeros, cg " << r.iterations << " (residual "
                  << r.relativeResidual << (r.converged ? "" : ", NOT CONVERGED") << "), setup " << r.setupSeconds << " s, solve "
                  << r.solveSeconds << " s, source divergence " << r.sourceDivergence << "\n";
        std::cout.precision(8);
        std::cout << "energy " << r.energy << " J, coenergy " << r.coenergy << " J";
        printLinkage(r);
        std::cout << "\n";
        printHistory(r);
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
