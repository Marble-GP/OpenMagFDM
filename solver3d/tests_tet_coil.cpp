// Coils from conductor volumes (tet_coil.h): the current of a ring (a loop: the harmonic field, against 1 / r), bars
// with flat ends and with terminals (exactly uniform), a hairpin (both leg ends in one plane), a square frame, the
// refusals; the prism test machine split into
// tetrahedra with its coil sides confined to the stack against the prisms' confined coils (torque, flux linkage), and
// with end windings (each phase a loop: the energy equals 1/2 sum lambda i, mutual linkages are reciprocal). With
// gmsh (findGmsh) a torus coil from an OpenCASCADE solid: its inductance against mu0 R (ln(8 R / a) - 7/4).
#include "gmsh_machine.h"
#include "tet_coil.h"
#include "tet_machine.h"
#include "test_gmsh.h"
#include "test_machine_model.h"
#include <cmath>
#include <fstream>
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
template <class F>
void expectThrow(F f, const std::string& what, const std::string& needle) {
    try {
        f();
        check(false, what + " (no error)");
    } catch (const std::exception& e) {
        const bool ok = std::string(e.what()).find(needle) != std::string::npos;
        check(ok, what);
        if (!ok) std::cout << "        got: " << e.what() << '\n';
    }
}
constexpr double kMu0 = 4e-7 * pi;
double dot(const Vec& a, const Vec& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
double norm(const Vec& a) { return std::sqrt(dot(a, a)); }

// Hexahedral cells (i, j, k) at the points x(i, j, k), each split into six tetrahedra (as tests_tet_nonlinear's cube);
// the entity of a cell from `entity` (0: no cell). `wrap`: the j index is periodic with nj cells (a ring).
template <class X, class Entity>
TetMesh cells(int ni, int nj, int nk, bool wrap, X x, Entity entity) {
    TetMesh m;
    const int pj = wrap ? nj : nj + 1;
    auto id = [&](int i, int j, int k) { return (k * pj + (wrap ? j % nj : j)) * (ni + 1) + i; };
    for (int k = 0; k <= nk; ++k)
        for (int j = 0; j < pj; ++j)
            for (int i = 0; i <= ni; ++i) m.nodes.push_back(x(i, j, k));
    const int perms[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
    for (int k = 0; k < nk; ++k)
        for (int j = 0; j < nj; ++j)
            for (int i = 0; i < ni; ++i) {
                const int e = entity(i, j, k);
                if (e == 0) continue;
                for (const auto& p : perms) {
                    int c[3] = {i, j, k};
                    std::array<int, 4> t{};
                    t[0] = id(c[0], c[1], c[2]);
                    for (int s = 0; s < 3; ++s) {
                        ++c[p[s]];
                        t[size_t(s) + 1] = id(c[0], c[1], c[2]);
                    }
                    m.tets.push_back(t);
                    m.tetEntity.push_back(e);
                }
            }
    m.finish();
    return m;
}
// The exterior faces as file triangles of surface group 7 (to be made natural: no terminals on them).
void wall(TetMesh& m) {
    m.faces = m.boundaryFaces;
    m.faceEntity.assign(m.faces.size(), 1);
    m.surfaceGroups[1] = {7};
    m.surfaceNames[7] = "wall";
    m.finish();
}
TetMesh grid(int n, const std::function<int(int, int, int)>& entity) {
    const double h = 1.0 / n;
    return cells(n, n, n, false, [&](int i, int j, int k) { return Vec{i * h, j * h, k * h}; }, entity);
}
std::vector<uint8_t> marks(const TetMesh& m, int entity) {
    std::vector<uint8_t> in(m.tetrahedra());
    for (size_t t = 0; t < in.size(); ++t) in[t] = m.tetEntity[t] == entity;
    return in;
}

// The test machine split into tetrahedra (as tests_tet_nonlinear): regions are the section's faces.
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

// One coil per conductor: its phase, its sign, and its current per unit of the phase quantity (1: the phase current
// in amperes; a section area: the phase current density).
struct TestCoil {
    Conductor conductor;
    int phase = -1;
    double sign = 1;
    double perUnit = 1;
};
struct MachineRun {
    double torque = 0, energy = 0;
    std::vector<double> linkage; // per phase: sum of sign int A . J dV per ampere of each conductor [Wb]
    int cg = 0;
    bool converged = false;
};
// Linear test machine at `steps` with the phase quantities `phase` through the coils; magnets on or off.
MachineRun runMachine(const TetMachine& tm, const std::vector<MachineMaterial>& mats, int steps, const std::vector<TestCoil>& coils,
                      const std::array<double, 3>& phase, bool magnets, const MagnetoOptions& opt) {
    const TetMesh mesh = rotatedMesh(tm.mm, steps);
    const double angle = steps * tm.mm.sliding.step();
    TetModel model;
    model.mesh = &mesh;
    const size_t T = mesh.tetrahedra();
    model.nu.assign(T, 1 / kMu0);
    model.magnetization.assign(T, Vec{0, 0, 0});
    model.current.assign(T, Vec{0, 0, 0});
    for (size_t t = 0; t < T; ++t) {
        const MachineMaterial& m = mats[size_t(tm.region[t])];
        const double zc = mesh.centroid(t)[2];
        if (!(zc > m.z0 && zc < m.z1)) continue;
        model.nu[t] = 1 / (kMu0 * m.mur);
        if (m.br != 0 && magnets) {
            const double m0 = m.br / (kMu0 * m.mur), dir = m.magnetAngle + (tm.mm.rotorTet[t] ? angle : 0);
            model.magnetization[t] = {m0 * std::cos(dir), m0 * std::sin(dir), 0};
        }
    }
    model.windings.resize(3);
    for (const TestCoil& c : coils) {
        const TetWinding w = conductorWinding(c.conductor, c.sign);
        auto& pw = model.windings[size_t(c.phase)];
        pw.tets.insert(pw.tets.end(), w.tets.begin(), w.tets.end());
        pw.current.insert(pw.current.end(), w.current.begin(), w.current.end());
        for (size_t k = 0; k < w.tets.size(); ++k)
            for (size_t d = 0; d < 3; ++d) model.current[w.tets[k]][d] += phase[size_t(c.phase)] * c.perUnit * w.current[k][d];
        if (c.conductor.kind == Conductor::Kind::Ends) model.divergentWindings = true;
        else {
            if (model.conductor.empty()) model.conductor.assign(T, 0);
            for (size_t t : c.conductor.tets) model.conductor[t] = 1;
        }
    }
    const TetResult r = solveTet(model, opt);
    MachineRun out;
    out.torque = virtualWorkTorque(model, r.B, radialWeight(mesh, 10e-3, 10.5e-3));
    out.energy = r.energy;
    out.linkage = r.linkage;
    out.cg = r.iterations;
    out.converged = r.converged;
    return out;
}
} // namespace

int main(int argc, char** argv) {
    std::cout << std::unitbuf;
    try {
        std::cout << "a ring (r 1..1.5, height 0.4): a loop, its current against the harmonic field 1 / r\n";
        {
            const double r1 = 1, r2 = 1.5, hz = .4;
            double l2[2][2] = {};
            for (int res = 1; res <= 2; ++res) {
            const int nr = 4 * res, nt = 64 * res, nz = 3 * res;
            std::cout << "  " << nr << " x " << nt << " x " << nz << " cells\n";
            TetMesh m = cells(nr, nt, nz, true, [&](int i, int j, int k) {
                const double r = r1 + (r2 - r1) * i / nr, t = 2 * pi * j / nt;
                return Vec{r * std::cos(t), r * std::sin(t), hz * k / nz - hz / 2};
            }, [](int, int, int) { return 1; });
            wall(m); // the ring alone: its whole surface natural (a Dirichlet one would be terminals)
            const std::set<int> natural{7};
            const std::vector<uint8_t> all(m.tetrahedra(), 1);
            for (bool stranded : {true, false}) {
                CoilOptions o;
                o.stranded = stranded;
                const std::vector<Conductor> cs = findConductors(m, all, natural, o);
                check(cs.size() == 1 && cs[0].kind == Conductor::Kind::Loop, std::string(stranded ? "stranded" : "solid") + ": one loop");
                const Conductor& c = cs[0];
                // the net current through a cross-section, averaged over the turn: (1 / 2 pi) int J . e_theta / r dV
                double current = 0, worst = 0, err2 = 0, ref2 = 0;
                for (size_t k = 0; k < c.tets.size(); ++k) {
                    const Vec x = m.centroid(c.tets[k]);
                    const double r = std::hypot(x[0], x[1]), V = m.volume(c.tets[k]);
                    const Vec et{-x[1] / r, x[0] / r, 0};
                    current += V * dot(c.density[k], et) / (2 * pi * r);
                    const double exact = stranded ? 1 / (hz * (r2 - r1)) : 1 / (r * hz * std::log(r2 / r1));
                    const Vec d{c.density[k][0] - exact * et[0], c.density[k][1] - exact * et[1], c.density[k][2]};
                    worst = std::max(worst, norm(d) / exact);
                    err2 += V * dot(d, d);
                    ref2 += V * exact * exact;
                }
                std::cout << "    " << (stranded ? "stranded" : "solid") << ": area " << c.area << " (section " << hz * (r2 - r1) << "), net current "
                          << current << " A, largest error " << worst << ", L2 " << std::sqrt(err2 / ref2) << '\n';
                l2[res - 1][stranded ? 0 : 1] = std::sqrt(err2 / ref2);
                check(std::abs(current - 1) < 4e-3 / res, "net current 1 A", current - 1, 4e-3 / res);
                check(std::abs(c.area / (hz * (r2 - r1)) - 1) < 2e-3, "area: the section", c.area / (hz * (r2 - r1)) - 1, 2e-3);
                check(c.sense[2] > 0 && std::abs(c.sense[2]) > 1e3 * std::hypot(c.sense[0], c.sense[1]), "automatic sense: moment along +z");
            }
            CoilOptions down;
            down.reference = {0, 0, -1};
            const Conductor c = findConductors(m, all, natural, down)[0];
            expectThrow([&] { findConductors(m, all); }, "the ring alone with a Dirichlet surface: terminals and a hole", "has a hole");
            check(c.sense[2] < 0, "reference -z turns the current");
            }
            // a constant per tetrahedron: first order in the cell size
            for (int s = 0; s < 2; ++s)
                check(l2[0][s] < 6e-2 && l2[0][s] / l2[1][s] > 1.7, std::string(s ? "solid" : "stranded") + ": density error (L2) halves with the cells",
                      l2[0][s] / l2[1][s], 1.7);
        }

        std::cout << "bars in a box of 6^3 cells\n";
        {
            const double A = 4.0 / 36; // 2 x 2 cells
            const TetMesh m = grid(6, [](int i, int j, int k) { return 1 + (i >= 2 && i < 4 && j >= 2 && j < 4 && k >= 1 && k < 5); });
            for (bool stranded : {true, false}) {
                CoilOptions o;
                o.stranded = stranded;
                const std::vector<Conductor> cs = findConductors(m, marks(m, 2), {}, o);
                check(cs.size() == 1 && cs[0].kind == Conductor::Kind::Ends, "floating bar: open with ends");
                double worst = 0;
                for (const Vec& d : cs[0].density) worst = std::max(worst, norm(Vec{d[0], d[1], d[2] - 1 / A}) * A);
                check(worst < 1e-10 && std::abs(cs[0].area / A - 1) < 1e-10 && std::abs(cs[0].length / (4. / 6) - 1) < 1e-10,
                      std::string(stranded ? "stranded" : "solid") + ": J = z / A, area, length", worst, 1e-10);
            }
            const TetMesh through = grid(6, [](int i, int j, int) { return 1 + (i >= 2 && i < 4 && j >= 2 && j < 4); });
            const std::vector<Conductor> ct = findConductors(through, marks(through, 2));
            double worst = 0;
            for (const Vec& d : ct[0].density) worst = std::max(worst, norm(Vec{d[0], d[1], d[2] - 1 / A}) * A);
            check(ct.size() == 1 && ct[0].kind == Conductor::Kind::Terminals && worst < 1e-10, "bar through the box: terminals, J = z / A", worst, 1e-10);
            // two bars: two conductors
            const TetMesh two = grid(6, [](int i, int j, int k) { return 1 + ((i == 1 || i == 4) && j >= 2 && j < 4 && k >= 1 && k < 5); });
            check(findConductors(two, marks(two, 2)).size() == 2, "two bars: two conductors");
        }

        std::cout << "a hairpin in a box of 10^3 cells (legs 2 x 2 cells, 8 cells long, ends at the top, a flat crown)\n";
        {
            const double h = .1, A = 4 * h * h;
            const auto shape = [](std::initializer_list<int> legs) {
                return [legs](int i, int j, int k) {
                    bool leg = false;
                    for (int l : legs) leg = leg || (i >= l && i < l + 2);
                    const bool crown = i >= *legs.begin() && i < *(legs.end() - 1) + 2 && k < 3;
                    return 1 + (j >= 1 && j < 3 && k >= 1 && k < 9 && (leg || crown));
                };
            };
            const TetMesh m = grid(10, shape({1, 5}));
            for (const Vec& reference : {Vec{0, 0, 0}, Vec{0, 0, 1}}) {
                CoilOptions o;
                o.reference = reference;
                const std::vector<Conductor> cs = findConductors(m, marks(m, 2), {}, o);
                check(cs.size() == 1 && cs[0].kind == Conductor::Kind::Ends, "hairpin: one open conductor");
                // automatic sense: the net current along the outward radius at the centroid (0.4, 0.2), i.e. +x: down the leg
                // at x < 0.3, up the leg at x > 0.5; 1 / A in the straight legs away from the crown (k 6..8)
                double worst = 0;
                for (size_t k = 0; k < cs[0].tets.size(); ++k) {
                    const Vec x = m.centroid(cs[0].tets[k]);
                    if (x[2] < .6) continue;
                    const double up = x[0] > .5 ? 1 : -1;
                    worst = std::max(worst, norm(Vec{cs[0].density[k][0], cs[0].density[k][1], cs[0].density[k][2] - up / A}) * A);
                }
                check(cs[0].sense[0] > 0 && worst < .02, std::string("hairpin legs: J = -+z / A") + (norm(reference) > 0 ? " (reference z)" : ""), worst, .02);
            }
            const TetMesh trident = grid(10, shape({1, 4, 7}));
            CoilOptions alongZ; // the trident is about as wide as long: its principal axis would be x
            alongZ.reference = {0, 0, 1};
            expectThrow([&] { findConductors(trident, marks(trident, 2), {}, alongZ); }, "three prongs", "3 separate faces");
        }

        std::cout << "a square frame (12^3 cells, side 2 x 2 cells, hole 6 x 6): a loop\n";
        {
            const int n = 12;
            const double h = 1.0 / n;
            const TetMesh m = grid(n, [](int i, int j, int k) {
                const bool frame = i >= 1 && i < 11 && j >= 1 && j < 11 && !(i >= 3 && i < 9 && j >= 3 && j < 9);
                return 1 + (frame && k >= 5 && k < 7);
            });
            const std::vector<Conductor> cs = findConductors(m, marks(m, 2));
            check(cs.size() == 1 && cs[0].kind == Conductor::Kind::Loop, "frame: one loop");
            // middle of the side x in [1, 3) h, y in [5, 7) h: current along -y or +y, magnitude 1 / area
            double along = 0, across = 0;
            for (size_t k = 0; k < cs[0].tets.size(); ++k) {
                const Vec x = m.centroid(cs[0].tets[k]);
                if (x[0] < 3 * h && x[1] > 5 * h && x[1] < 7 * h) {
                    along = std::max(along, std::abs(cs[0].density[k][1]) * cs[0].area);
                    across = std::max(across, std::hypot(cs[0].density[k][0], cs[0].density[k][2]) * cs[0].area);
                }
            }
            // stranded: the side's own section (4 h^2) carries 1 A; the corners have a larger one (area is the mean)
            check(std::abs(along * 4 * h * h / cs[0].area - 1) < 2e-2 && across < .1, "frame side: J along the side, 1 A through its section",
                  along * 4 * h * h / cs[0].area - 1, 2e-2);
            check(cs[0].sense[2] > 0, "frame: moment along +z");
            std::cout << "    area " << cs[0].area << " (section " << 4 * h * h << ")\n";
        }

        std::cout << "refusals\n";
        {
            const TetMesh two = grid(8, [](int i, int j, int k) {
                const bool block = i >= 1 && i < 7 && j >= 1 && j < 7 && k >= 3 && k < 5;
                const bool hole = (i == 2 && j == 2) || (i == 5 && j == 5);
                return 1 + (block && !hole);
            });
            expectThrow([&] { findConductors(two, marks(two, 2)); }, "two holes", "2 holes");
            const TetMesh tall = grid(8, [](int i, int j, int) { return 1 + (i >= 1 && i < 7 && j >= 1 && j < 7 && !(i >= 3 && i < 5 && j >= 3 && j < 5)); });
            expectThrow([&] { findConductors(tall, marks(tall, 2)); }, "a loop through the box (terminals and a hole)", "has a hole");
            const TetMesh tee = grid(6, [](int i, int j, int k) { return 1 + ((i >= 2 && i < 4 && j >= 2 && j < 4) || (i >= 4 && j >= 2 && j < 4 && k >= 2 && k < 4)); });
            expectThrow([&] { findConductors(tee, marks(tee, 2)); }, "three terminals", "3 patches");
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
        const double stack = .002, je = 5e6;
        const std::vector<double> levels{-.004, -.003, -.002, 0, .002, .003, .004};
        const TetMachine tm = tetMachine(sm, levels);
        const TetMesh& base = tm.mm.mesh;
        const std::vector<MachineMaterial> mats = materials(stack);
        const auto slotOf = [&](const Conductor& c) {
            for (size_t t : c.tets)
                if (tm.region[t] >= 3 && tm.region[t] <= 8 && std::abs(base.centroid(t)[2]) < stack) return tm.region[t];
            return -1;
        };

        std::cout << "test machine, stack 4 mm in 8 mm, coil sides confined to the stack (open ends): tetrahedra | prisms\n";
        {
            std::vector<uint8_t> in(base.tetrahedra(), 0);
            for (size_t t = 0; t < in.size(); ++t) in[t] = tm.region[t] >= 3 && tm.region[t] <= 8 && std::abs(base.centroid(t)[2]) < stack;
            std::vector<TestCoil> coils;
            CoilOptions alongZ; // the sides are about as long (4 mm) as they are wide: give their axis
            alongZ.reference = {0, 0, 1};
            for (const Conductor& c : findConductors(base, in, {}, alongZ)) {
                const MachineMaterial& mat = mats[size_t(slotOf(c))];
                coils.push_back({c, mat.phase, mat.phaseSign, c.area});
            }
            check(coils.size() == 6, "six coil sides");
            bool ends = true, along = true;
            for (const TestCoil& c : coils) {
                ends = ends && c.conductor.kind == Conductor::Kind::Ends;
                for (const Vec& d : c.conductor.density) along = along && std::abs(d[2] * c.conductor.area - 1) < 1e-9;
            }
            check(ends && along, "open bars, J = +z / area");
            MachineModel model{&sm, mats, levels};
            model.coilEnds = MachineModel::CoilEnds::Confined;
            QuasiStaticMachine prisms(model, opt);
            double worstT = 0, scaleT = 0, worstL = 0, scaleL = 0;
            for (int st : {20, 40}) {
                const MachineState s = state(st, S, je, pi / 2, 1);
                const MachineRun t = runMachine(tm, mats, st, coils, {s.phaseCurrentDensity[0], s.phaseCurrentDensity[1], s.phaseCurrentDensity[2]}, true, opt);
                const MachineSolution p = prisms.solve(s, false);
                std::cout << "    " << st << " deg: torque " << t.torque << " | " << p.torque.total << " N*m; flux linkage A " << t.linkage[0] << " | "
                          << p.fluxLinkage[0] << " Wb (CG " << t.cg << ")\n";
                check(t.converged && p.converged, "converged");
                worstT = std::max(worstT, std::abs(t.torque - p.torque.total));
                scaleT = std::max(scaleT, std::abs(p.torque.total));
                for (int k = 0; k < 3; ++k) {
                    worstL = std::max(worstL, std::abs(t.linkage[size_t(k)] - p.fluxLinkage[size_t(k)]));
                    scaleL = std::max(scaleL, std::abs(p.fluxLinkage[size_t(k)]));
                }
            }
            check(worstT < 1.5e-2 * scaleT, "torque against the prisms (/ largest)", worstT / scaleT, 1.5e-2);
            check(worstL < 1e-2 * scaleL, "flux linkage against the prisms (/ largest)", worstL / scaleL, 1e-2);
        }

        std::cout << "test machine with end windings: each phase a loop (sides and end arcs 2..3 mm beyond the stack)\n";
        {
            // phase k: its + and - slot (180 deg apart) and the arcs between them counter-clockwise, over the slots' radii
            const double plus[3] = {30, 150, 270};
            std::vector<TestCoil> coils;
            for (int k = 0; k < 3; ++k) {
                std::vector<uint8_t> in(base.tetrahedra(), 0);
                const int slotPlus = 3 + int(plus[k] - 30) / 60, slotMinus = 3 + (int(plus[k] + 180 - 30) / 60) % 6;
                for (size_t t = 0; t < in.size(); ++t) {
                    const Vec x = base.centroid(t);
                    const double z = std::abs(x[2]), r = std::hypot(x[0], x[1]) * 1e3;
                    double a = std::atan2(x[1], x[0]) * 180 / pi - (plus[k] - 10);
                    a -= 360 * std::floor(a / 360);
                    const bool side = (tm.region[t] == slotPlus || tm.region[t] == slotMinus) && z < .003;
                    const bool arc = z > stack && z < .003 && r > 10.5 && r < 14 && a < 200;
                    in[t] = side || arc;
                }
                const std::vector<Conductor> cs = findConductors(base, in);
                check(cs.size() == 1 && cs[0].kind == Conductor::Kind::Loop, "phase " + std::to_string(k) + ": one loop");
                // the sign that makes the current in the + slot run along +z
                double jz = 0;
                for (size_t i = 0; i < cs[0].tets.size(); ++i)
                    if (tm.region[cs[0].tets[i]] == slotPlus && std::abs(base.centroid(cs[0].tets[i])[2]) < stack) jz += cs[0].density[i][2];
                coils.push_back({cs[0], k, jz > 0 ? 1.0 : -1.0});
            }
            const double I = je * coils[0].conductor.area;
            // energy against the linkages (linear, no magnets): W = 1/2 sum lambda_k i_k
            const std::array<double, 3> amps{I, -.5 * I, -.5 * I};
            const MachineRun r = runMachine(tm, mats, 20, coils, amps, false, opt);
            double half = 0;
            for (int k = 0; k < 3; ++k) half += .5 * r.linkage[size_t(k)] * amps[size_t(k)];
            std::cout << "    energy " << r.energy << " J, 1/2 sum lambda i " << half << " J (CG " << r.cg << ")\n";
            check(r.converged && std::abs(half / r.energy - 1) < 1e-6, "energy = 1/2 sum lambda i", half / r.energy - 1, 1e-6);
            // mutual linkages: lambda_B with only A driven equals lambda_A with only B driven
            const MachineRun a = runMachine(tm, mats, 20, coils, {1, 0, 0}, false, opt), b = runMachine(tm, mats, 20, coils, {0, 1, 0}, false, opt);
            std::cout << "    L_AA " << a.linkage[0] << ", M_BA " << a.linkage[1] << ", M_AB " << b.linkage[0] << " H\n";
            check(std::abs(a.linkage[1] / b.linkage[0] - 1) < 1e-6, "reciprocal mutual inductance", a.linkage[1] / b.linkage[0] - 1, 1e-6);
            check(a.linkage[0] > 0 && a.linkage[1] < 0, "self inductance positive, mutual negative");
            const MachineRun load = runMachine(tm, mats, 20, coils, {I * std::cos(pi / 2 + 2 * pi * 20 / S), I * std::cos(pi / 2 + 2 * pi * 20 / S - 2 * pi / 3),
                                                                     I * std::cos(pi / 2 + 2 * pi * 20 / S + 2 * pi / 3)}, true, opt);
            std::cout << "    20 deg at rated current: torque " << load.torque << " N*m\n";
            check(load.converged, "loaded machine with end windings converged");
            // no load and a small load: the same linkages (one gauge; a stranded loop's winding has a divergence in its bends)
            const MachineRun idle = runMachine(tm, mats, 20, coils, {0, 0, 0}, true, opt),
                             small = runMachine(tm, mats, 20, coils, {1e-6 * I, -.5e-6 * I, -.5e-6 * I}, true, opt);
            double shift = 0, size = 0;
            for (size_t k = 0; k < 3; ++k) {
                shift = std::max(shift, std::abs(small.linkage[k] - idle.linkage[k]));
                size = std::max(size, std::abs(idle.linkage[k]));
            }
            std::cout << "    no-load flux linkage A " << idle.linkage[0] << " Wb\n";
            check(shift < 1e-4 * size, "no-load and small-load flux linkages agree", shift / size, 1e-4);
        }

        const fs::path gmsh = testGmsh();
        if (gmsh.empty()) {
            std::cout << "gmsh not found: the torus coil is skipped\n";
        } else {
            std::cout << "torus coil from an OpenCASCADE solid (R 50 mm, a 5 mm) in a 0.8 m box: inductance\n";
            const fs::path dir = fs::path(argc > 1 ? argv[1] : "test-artifacts") / "tet_coil";
            fs::create_directories(dir);
            const double R = .05, a = .005, D = .4;
            {
                std::ofstream geo(dir / "torus.geo");
                geo << "SetFactory(\"OpenCASCADE\");\n"
                    << "Torus(1) = {0, 0, 0, " << R << ", " << a << "};\n"
                    << "Box(2) = {" << -D << ", " << -D << ", " << -D << ", " << 2 * D << ", " << 2 * D << ", " << 2 * D << "};\n"
                    << "BooleanFragments{ Volume{2}; Delete; }{ Volume{1}; Delete; }\n"
                    // OpenCASCADE boxes of curved solids are loose: a box twice the torus' tube still excludes the air
                    << "coil() = Volume In BoundingBox{" << -R - 2 * a << ", " << -R - 2 * a << ", " << -2 * a << ", " << R + 2 * a << ", " << R + 2 * a << ", " << 2 * a << "};\n"
                    << "If (#coil() != 1)\n  Error(\"torus not found\");\n  Exit;\nEndIf\n"
                    << "air() = Volume{:};\n"
                    << "air() -= coil();\n"
                    << "Physical Volume(\"coil\") = coil();\n"
                    << "Physical Volume(\"air\") = air();\n"
                    << "bnd() = Abs(Boundary{ Volume{coil()}; });\n"
                    << "Field[1] = Distance;\n"
                    << "Field[1].SurfacesList = {bnd()};\n"
                    << "Field[1].Sampling = 200;\n"
                    << "Field[2] = MathEval;\n"
                    << "Field[2].F = \"Min(0.04, 0.0015 + 0.25 * F1)\";\n"
                    << "Background Field = 2;\n"
                    << "Mesh.MeshSizeExtendFromBoundary = 0;\n"
                    << "Mesh.MeshSizeFromPoints = 0;\n"
                    << "Mesh.MeshSizeFromCurvature = 0;\n";
            }
            runGmsh(gmsh, dir, {"torus.geo", "-3", "-format", "msh41", "-o", "torus.msh"}, "torus.log");
            const TetMesh m = readGmsh(dir / "torus.msh");
            const int coilGroup = m.volumeGroup("coil");
            std::vector<uint8_t> in(m.tetrahedra(), 0);
            for (size_t t = 0; t < in.size(); ++t)
                for (int g : m.groupsOfTet(t)) in[t] = in[t] || g == coilGroup;
            const std::vector<Conductor> cs = findConductors(m, in);
            std::cout << "    coil group " << coilGroup << ", " << cs.size() << " conductor(s)\n";
            check(cs.size() == 1 && cs[0].kind == Conductor::Kind::Loop, "torus: one loop");
            std::cout << "    " << m.tetrahedra() << " tetrahedra; area " << cs[0].area << " (pi a^2 " << pi * a * a << "), length " << cs[0].length
                      << " (2 pi R " << 2 * pi * R << ")\n";
            // the polygonal section (about 21 chords) is 1.5 % short of the circle
            check(std::abs(cs[0].area / (pi * a * a) - 1) < 2e-2, "torus area: pi a^2", cs[0].area / (pi * a * a) - 1, 2e-2);
            TetModel model;
            model.mesh = &m;
            model.nu.assign(m.tetrahedra(), 1 / kMu0);
            model.current.assign(m.tetrahedra(), Vec{0, 0, 0});
            for (size_t k = 0; k < cs[0].tets.size(); ++k) model.current[cs[0].tets[k]] = cs[0].density[k];
            model.windings.push_back(conductorWinding(cs[0]));
            model.conductor = in;
            const TetResult r = solveTet(model, opt);
            const double exact = kMu0 * R * (std::log(8 * R / a) - 1.75);
            std::cout << "    L " << r.linkage[0] << " H (2W " << 2 * r.energy << "), mu0 R (ln(8R/a) - 7/4) " << exact << ", CG " << r.iterations << '\n';
            check(r.converged && std::abs(r.linkage[0] / exact - 1) < 2e-2, "inductance against the thin-ring formula", r.linkage[0] / exact - 1, 2e-2);
            check(std::abs(2 * r.energy / r.linkage[0] - 1) < 1e-6, "L = 2 W / I^2", 2 * r.energy / r.linkage[0] - 1, 1e-6);
        }
    } catch (const std::exception& e) {
        std::cout << "  FAIL exception: " << e.what() << '\n';
        ++failures;
    }
    std::cout << (failures ? "FAILED: " : "all passed: ") << failures << " failure(s)\n";
    return failures ? 1 : 0;
}
