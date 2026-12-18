// Nonlinear and laminated materials on tetrahedra (tet.h): patch tests (a uniform field is exact for any law, with a
// tilted lamination, and across an interface normal to it) and the prism test machine split into tetrahedra with
// pure-iron rotor and stator against the prism path's Newton: z-invariant under overload, and with air ends and
// laminated iron.
#include "tet_machine.h"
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
constexpr double kMu0 = 4e-7 * pi;
double dot(const Vec& a, const Vec& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

// The unit cube in n^3 cells of six tetrahedra, inner nodes jittered except across the plane x = 1/2; entity 1 for
// x < 1/2, 2 beyond.
TetMesh cube(int n, double jitter) {
    TetMesh m;
    const double h = 1.0 / n;
    auto id = [&](int i, int j, int k) { return (k * (n + 1) + j) * (n + 1) + i; };
    for (int k = 0; k <= n; ++k)
        for (int j = 0; j <= n; ++j)
            for (int i = 0; i <= n; ++i) {
                Vec x{i * h, j * h, k * h};
                if (i > 0 && i < n && j > 0 && j < n && k > 0 && k < n) {
                    if (2 * i != n) x[0] += jitter * h * std::sin(12.9898 * i + 78.233 * j + 37.719 * k);
                    x[1] += jitter * h * std::sin(39.3468 * i + 11.135 * j + 83.155 * k);
                    x[2] += jitter * h * std::sin(73.156 * i + 52.235 * j + 9.151 * k);
                }
                m.nodes.push_back(x);
            }
    const int perms[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
    for (int k = 0; k < n; ++k)
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i)
                for (const auto& p : perms) {
                    int c[3] = {i, j, k};
                    std::array<int, 4> t{};
                    t[0] = id(c[0], c[1], c[2]);
                    for (int s = 0; s < 3; ++s) {
                        ++c[p[s]];
                        t[size_t(s) + 1] = id(c[0], c[1], c[2]);
                    }
                    m.tets.push_back(t);
                    m.tetEntity.push_back(2 * i < n ? 1 : 2);
                }
    m.finish();
    return m;
}

// A uniform field B0 through the boundary (A = B0 x r / 2): the largest |B - B0| / |B0| and the energy's error.
struct Patch {
    double error = 0, energyError = 0;
    int newton = 0;
    bool converged = false;
};
Patch uniform(TetModel& model, const Vec& B0, const std::function<double(size_t)>& energyDensity) {
    model.boundaryPotential = [B0](const Vec& x) {
        return Vec{.5 * (B0[1] * x[2] - B0[2] * x[1]), .5 * (B0[2] * x[0] - B0[0] * x[2]), .5 * (B0[0] * x[1] - B0[1] * x[0])};
    };
    MagnetoOptions opt;
    opt.tolerance = 1e-12;
    NewtonOptions nw;
    nw.tolerance = 1e-11;
    const TetResult r = solveTet(model, opt, nw);
    Patch p;
    p.converged = r.converged;
    p.newton = r.newtonIterations;
    const double b0 = std::sqrt(dot(B0, B0));
    double W = 0;
    for (size_t t = 0; t < r.B.size(); ++t) {
        const Vec d{r.B[t][0] - B0[0], r.B[t][1] - B0[1], r.B[t][2] - B0[2]};
        p.error = std::max(p.error, std::sqrt(dot(d, d)) / b0);
        W += energyDensity(t) * model.mesh->volume(t);
    }
    p.energyError = std::abs(r.energy / W - 1);
    return p;
}

// The test machine split into tetrahedra (as tests_tet_machine), materials by region and z (MachineModel's rules:
// solid inside [z0, z1], coils extended through every layer), magnets turned with the rotor.
struct TetMachine {
    std::vector<int> region;
    MachineMesh mm;
};
TetMachine tetMachine(const SectionMesh& sm, const std::vector<double>& levels) {
    const int S = sm.band.sectors;
    std::vector<int> base;
    const TriMesh2D section = rotatedSection(sm, 0, &base);
    std::vector<int> stepOf(sm.mesh.nodes.size(), -1), slideAngle(section.nodes.size(), -1);
    for (int j = 0; j < S; ++j) stepOf[size_t(sm.slideStator[size_t(j)])] = (sm.firstStep + j) % S;
    for (size_t n = 0; n < section.nodes.size(); ++n) slideAngle[n] = stepOf[size_t(base[n])];
    const PrismMesh prisms(section, levels);
    TetMachine out;
    out.mm = machineMesh(tetsFromPrisms(prisms, slideAngle, S, 900), 900, {1, 11, 12, 13, 14});
    for (int e : out.mm.mesh.tetEntity) out.region.push_back(e - 1);
    return out;
}

struct Solved {
    double torque = 0, coenergy = 0;
    int newton = 0, cg = 0;
    bool converged = false;
};
Solved solveMachine(const TetMachine& tm, const std::vector<MachineMaterial>& mats, const MachineState& s, const MagnetoOptions& opt,
                    const NewtonOptions& nw) {
    const TetMesh mesh = rotatedMesh(tm.mm, s.steps);
    const double angle = s.steps * tm.mm.sliding.step();
    std::vector<LaminatedLaw> laws;
    for (const auto& m : mats) laws.push_back(laminatedLaw(m));
    TetModel model;
    model.mesh = &mesh;
    const size_t T = mesh.tetrahedra();
    model.nu.assign(T, 1 / kMu0);
    model.magnetization.assign(T, Vec{0, 0, 0});
    model.current.assign(T, Vec{0, 0, 0});
    model.curve.assign(T, nullptr);
    model.curveNormal.assign(T, nullptr);
    model.laminationNormal.assign(T, Vec{0, 0, 0});
    model.nuNormal.assign(T, 0.0);
    for (size_t t = 0; t < T; ++t) {
        const size_t f = size_t(tm.region[t]);
        const MachineMaterial& m = mats[f];
        if (m.phase >= 0) model.current[t] = {0, 0, m.phaseSign * s.phaseCurrentDensity[size_t(m.phase)]};
        const double zc = mesh.centroid(t)[2];
        if (!(zc > m.z0 && zc < m.z1)) continue;
        model.nu[t] = 1 / (kMu0 * m.mur);
        if (m.bh) model.curve[t] = m.bh.get();
        if (laws[f].normal || laws[f].nuNormal > 0) {
            model.laminationNormal[t] = {0, 0, 1};
            if (laws[f].normal) {
                model.curve[t] = laws[f].inPlane.get();
                model.curveNormal[t] = laws[f].normal.get();
            } else {
                model.nu[t] = laws[f].nuInPlane;
                model.nuNormal[t] = laws[f].nuNormal;
            }
        }
        if (m.br != 0) {
            const double m0 = m.br / (kMu0 * m.mur), dir = m.magnetAngle + (tm.mm.rotorTet[t] ? angle : 0);
            model.magnetization[t] = {m0 * std::cos(dir), m0 * std::sin(dir), 0};
        }
    }
    const TetResult r = solveTet(model, opt, nw);
    Solved out;
    out.torque = virtualWorkTorque(model, r.B, radialWeight(mesh, 10e-3, 10.5e-3));
    out.coenergy = r.coenergy;
    out.newton = r.newtonIterations;
    out.cg = r.iterations;
    out.converged = r.converged;
    return out;
}
} // namespace

int main() {
    try {
        const auto iron = std::make_shared<const BHCurve>(BHCurve::fromFunction(pureIronB));
        std::cout << "patch tests: a uniform field is exact\n";
        {
            const TetMesh m = cube(4, .2);
            const size_t T = m.tetrahedra();
            TetModel model;
            model.mesh = &m;
            model.nu.assign(T, 1 / kMu0);
            model.curve.assign(T, iron.get());
            const Vec B0{.6, -1.1, 1.4}; // 1.88 T: saturated
            const Patch p = uniform(model, B0, [&](size_t) { return iron->energy(std::sqrt(dot(B0, B0))); });
            std::cout << "    pure iron at 1.88 T: " << p.newton << " Newton iterations\n";
            check(p.converged && p.error < 1e-7, "B-H curve: B uniform", p.error, 1e-7);
            check(p.energyError < 1e-10, "B-H curve: energy int w(B)", p.energyError, 1e-10);

            // across the interface x = 1/2 (iron | air) with B normal to it
            for (size_t t = 0; t < T; ++t)
                if (m.tetEntity[t] == 2) model.curve[t] = nullptr;
            const Vec Bx{1.6, 0, 0};
            const Patch q = uniform(model, Bx, [&](size_t t) { return m.tetEntity[t] == 1 ? iron->energy(1.6) : .5 / kMu0 * 1.6 * 1.6; });
            check(q.converged && q.error < 1e-7, "iron | air interface, B normal to it: uniform", q.error, 1e-7);
            check(q.energyError < 1e-10, "iron | air interface: energy", q.energyError, 1e-10);

            // laminated, linear, tilted sheets
            TetModel lam;
            lam.mesh = &m;
            const Vec n{1. / 3, 2. / 3, 2. / 3};
            lam.nu.assign(T, 1 / (kMu0 * 500));
            lam.laminationNormal.assign(T, n);
            lam.nuNormal.assign(T, 1 / (kMu0 * 20));
            const Vec B1{.3, -.8, .5};
            const double bn = dot(B1, n), bp2 = dot(B1, B1) - bn * bn;
            const Patch r = uniform(lam, B1, [&](size_t) { return .5 / kMu0 * (bp2 / 500 + bn * bn / 20); });
            check(r.converged && r.error < 1e-7 && r.energyError < 1e-10, "laminated (tilted), linear: uniform, energy", std::max(r.error, r.energyError), 1e-7);

            // laminated pure iron, stacking factor 0.95 (laminatedLaw), sheets normal to z
            MachineMaterial sheet;
            sheet.bh = iron;
            sheet.stackingFactor = .95;
            const LaminatedLaw ll = laminatedLaw(sheet);
            TetModel lamNl;
            lamNl.mesh = &m;
            lamNl.nu.assign(T, 1 / kMu0);
            lamNl.curve.assign(T, ll.inPlane.get());
            lamNl.curveNormal.assign(T, ll.normal.get());
            lamNl.laminationNormal.assign(T, Vec{0, 0, 1});
            const Vec B2{1.2, .5, .8};
            const Patch s = uniform(lamNl, B2, [&](size_t) { return ll.inPlane->energy(1.3) + ll.normal->energy(.8); });
            std::cout << "    laminated pure iron: " << s.newton << " Newton iterations\n";
            check(s.converged && s.error < 1e-7 && s.energyError < 1e-10, "laminated pure iron: uniform, energy", std::max(s.error, s.energyError), 1e-7);
            // from zero through the B-H knee (the prism path takes 11 on the test machine under overload)
            check(p.newton <= 16 && s.newton <= 16, "at most 16 Newton iterations", std::max(p.newton, s.newton), 16);
            // H of the law: tangential to the sheets the in-plane law, along the normal the stack's
            const Vec H = tetH(lamNl, 0, B2);
            check(std::abs(H[0] / (ll.inPlane->nu(1.3) * 1.2) - 1) < 1e-12 && std::abs(H[2] / (ll.normal->nu(.8) * .8) - 1) < 1e-12,
                  "tetH: in-plane and normal laws");
        }

        BandSpec band;
        band.rInner = 10e-3;
        band.rOuter = 10.5e-3;
        band.layers = 4;
        band.sectors = 360;
        SectionMeshOptions so;
        so.maxSize = 2e-3;
        const SectionMesh sm = buildSectionMesh(machineSection(), band, so);
        const int S = band.sectors;
        MagnetoOptions opt;
        opt.tolerance = 1e-10;
        NewtonOptions nw;
        nw.tolerance = 1e-6;
        // (These meshes are prisms split into tetrahedra, layers 0.5 to 5 mm over 0.1 mm cells at the gap: the
        // Hiptmair-Xu point smoother needs 80 (2 layers) to 900 (3D) CG iterations per Newton step, the prisms' layer
        // blocks a few. Meshes from Gmsh take about 50.)

        std::cout << "test machine, pure-iron rotor and stator, overload (6e7 A/m^2), z-invariant: tetrahedra | prisms\n";
        {
            const std::vector<double> levels{0, .005, .01};
            const TetMachine tm = tetMachine(sm, levels);
            MachineModel model{&sm, materials(1), levels};
            model.materials[0].bh = iron;
            model.materials[2].bh = iron;
            QuasiStaticMachine prisms(model, opt, nw);
            double worst = 0, scale = 0;
            for (int st : {30, 45}) {
                const MachineState s = state(st, S, 6e7, pi / 2, 1);
                const Solved t = solveMachine(tm, model.materials, s, opt, nw);
                const MachineSolution p = prisms.solve(s, false);
                std::cout << "    " << st << " deg: " << t.torque << " | " << p.torque.total << " N*m; Newton " << t.newton << " (" << t.cg << " CG) | "
                          << p.newtonIterations << " (" << p.iterations << " CG)\n";
                check(t.converged && p.converged, "converged");
                worst = std::max(worst, std::abs(t.torque - p.torque.total));
                scale = std::max(scale, std::abs(p.torque.total));
                check(t.newton <= 15, "at most 15 Newton iterations from a cold start", t.newton, 15);
            }
            check(worst < 2e-2 * scale, "torque against the prisms (/ largest)", worst / scale, 2e-2);
        }

        std::cout << "stack 2 mm with 1 mm air ends, laminated pure iron (0.95), rated current (5e6 A/m^2): tetrahedra | prisms\n";
        {
            const std::vector<double> levels{-.002, -.0015, -.001, -.0005, 0, .0005, .001, .0015, .002};
            const TetMachine tm = tetMachine(sm, levels);
            MachineModel model{&sm, materials(.001), levels};
            for (int f : {0, 2}) {
                model.materials[size_t(f)].bh = iron;
                model.materials[size_t(f)].stackingFactor = .95;
            }
            QuasiStaticMachine prisms(model, opt, nw);
            const MachineState s = state(20, S, 5e6, pi / 2, 1);
            const Solved t = solveMachine(tm, model.materials, s, opt, nw);
            const MachineSolution p = prisms.solve(s, false);
            std::cout << "    20 deg: " << t.torque << " | " << p.torque.total << " N*m; Newton " << t.newton << " (" << t.cg << " CG) | "
                      << p.newtonIterations << " (" << p.iterations << " CG)\n";
            check(t.converged, "converged");
            check(std::abs(t.torque / p.torque.total - 1) < 2e-2, "torque against the prisms", t.torque / p.torque.total - 1, 2e-2);
        }
    } catch (const std::exception& e) {
        std::cout << "  FAIL exception: " << e.what() << '\n';
        ++failures;
    }
    std::cout << (failures ? "FAILED: " : "all passed: ") << failures << " failure(s)\n";
    return failures ? 1 : 0;
}
