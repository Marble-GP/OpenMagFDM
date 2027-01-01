// Sectors of machines on tetrahedra (TetMesh::sector, machineMesh): a periodic or anti-periodic sector against the whole
// machine made of its copies, turned about the z axis with their sources (of the other sign in every second one when
// anti-periodic). The two have the same discrete solution, so everything agrees to the solver's tolerance: edge values,
// flux densities, energies, linkages, and with a rotor that has turned by any number of steps, also past whole sectors, the
// torque and the forces. Also the pairing of the sides of a mesh and its refusals, the start of the next step, and coils that
// go on through the sides.
#include "bh.h"
#include "tet_coil.h"
#include "tet_force.h"
#include "test_sector.h"
#include "tet_machine.h"
#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <numeric>

using namespace omfdm::d3;
namespace {
const double pi = 3.14159265358979323846, mu0 = 4e-7 * pi;
int failures = 0;
void check(bool ok, const std::string& what, double value = NAN, double limit = NAN) {
    std::cout << (ok ? "  ok   " : "  FAIL ") << what;
    if (!std::isnan(value)) std::cout << "  value=" << value;
    if (!std::isnan(limit)) std::cout << "  limit=" << limit;
    std::cout << '\n';
    if (!ok) ++failures;
}
void below(double value, double limit, const std::string& what) { check(value <= limit, what, value, limit); }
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
double length(const Vec& v) { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); }
Vec minus(const Vec& a, const Vec& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }

enum Region { kAir, kCore, kMagnetPart, kCoil, kYoke };
constexpr int kSliding = 77, kRings = 9, kSlidingRing = 5;

// The section of a sector: polar cells in kRings rings from r0 to r1, `steps` cells between the sides. From the inside: a
// core (rings 0 to 2), a magnet (ring 3), the air gap with the circle kSlidingRing in it, a coil (ring 6) and a yoke.
// The magnet reaches the second side, the coil lies between them. `slide`: per node its step on that circle, else -1.
TriMesh2D section(int count, bool anti, double start, double r0, double r1, int steps, std::vector<int>& slide) {
    TriMesh2D m;
    const double angle = 2 * pi / count, dr = (r1 - r0) / kRings, dt = angle / steps;
    std::vector<std::vector<int>> id(kRings + 1, std::vector<int>(size_t(steps) + 1, -1));
    if (r0 == 0) {
        m.nodes.push_back({0, 0});
        slide.push_back(-1);
        for (int& v : id[0]) v = 0;
    }
    for (int i = r0 == 0 ? 1 : 0; i <= kRings; ++i)
        for (int j = 0; j <= steps; ++j) {
            double r = r0 + i * dr, t = start + j * dt;
            if (i > 0 && i < kRings && i != kSlidingRing && j > 0 && j < steps) {
                r += .15 * dr * std::sin(12.9898 * i + 78.233 * j);
                t += .15 * dt * std::sin(39.3468 * i + 11.135 * j);
            }
            id[size_t(i)][size_t(j)] = int(m.nodes.size());
            m.nodes.push_back({r * std::cos(t), r * std::sin(t)});
            slide.push_back(i == kSlidingRing ? j : -1);
        }
    const auto region = [&](int i, int j) {
        if (i < 3) return kCore;
        if (i == 3) return j >= 1 ? kMagnetPart : kAir;
        if (i == 6) return j >= steps / 2 - 1 && j <= steps / 2 ? kCoil : kAir;
        return i > 6 ? kYoke : kAir;
    };
    for (int i = 0; i < kRings; ++i)
        for (int j = 0; j < steps; ++j) {
            const int a = id[size_t(i)][size_t(j)], b = id[size_t(i) + 1][size_t(j)], c = id[size_t(i) + 1][size_t(j) + 1], d = id[size_t(i)][size_t(j) + 1];
            m.triangles.push_back({a, b, c});
            m.region.push_back(region(i, j));
            if (r0 == 0 && i == 0) continue;
            m.triangles.push_back({a, c, d});
            m.region.push_back(region(i, j));
        }
    m.periodic.count = count;
    m.periodic.anti = anti;
    for (int i = 0; i <= kRings; ++i) m.periodic.pairs.push_back({id[size_t(i)][0], id[size_t(i)][r0 == 0 && i == 0 ? 0 : size_t(steps)]});
    return m;
}

// The whole machine: copy k of tetrahedron t is k T + t, node[k][n] that of the sector's node n.
WholeOfSector wholeOf(const TetMesh& sector) {
    WholeOfSector w = replicate(sector);
    w.mesh.finish();
    return w;
}
template <class T>
std::vector<T> repeated(const std::vector<T>& v, int count) {
    std::vector<T> out;
    for (int k = 0; k < count; ++k) out.insert(out.end(), v.begin(), v.end());
    return out;
}
std::vector<Vec> turnedCopies(const std::vector<Vec>& v, const TetSector& s) {
    std::vector<Vec> out;
    for (int k = 0; k < s.count; ++k)
        for (Vec x : v) {
            x = turnedAboutZ(x, std::cos(k * s.angle()), std::sin(k * s.angle()));
            for (double& c : x) c *= s.sign(k);
            out.push_back(x);
        }
    return out;
}
// The model on the whole machine
TetModel wholeModel(const TetModel& s, const TetMesh& mesh) {
    const TetSector& sector = s.mesh->sector;
    const size_t T = s.mesh->tets.size();
    TetModel w;
    w.mesh = &mesh;
    w.nu = repeated(s.nu, sector.count);
    w.curve = repeated(s.curve, sector.count);
    w.conductor = repeated(s.conductor, sector.count);
    if (!s.magnetization.empty()) w.magnetization = turnedCopies(s.magnetization, sector);
    if (!s.current.empty()) w.current = turnedCopies(s.current, sector);
    w.divergentWindings = s.divergentWindings;
    for (const TetWinding& x : s.windings) {
        TetWinding y;
        y.current = turnedCopies(x.current, sector);
        for (int k = 0; k < sector.count; ++k)
            for (size_t t : x.tets) y.tets.push_back(size_t(k) * T + t);
        w.windings.push_back(y);
    }
    return w;
}

struct Case {
    std::string name;
    int count, steps;
    bool anti;
    double r0;
    bool nonlinear, open; // open: a coil whose current has a divergence at its ends
    bool mass;
    // the projection with unit weights takes an edge on the axis once per sector, the whole machine's once: another gauge
    bool sameGauge() const { return anti || r0 > 0 || (mass && open); }
};
// A sector's materials and sources, the rotor's turned by `angle`; the coil's current along z, 1 at mid-height when open
TetModel sourcesOf(const Case& c, const TetMesh& mesh, const std::vector<uint8_t>& rotor, double angle, const BHCurve& steel) {
    TetModel m;
    m.mesh = &mesh;
    const size_t T = mesh.tetrahedra();
    m.nu.assign(T, 1 / mu0);
    m.magnetization.assign(T, Vec{0, 0, 0});
    m.current.assign(T, Vec{0, 0, 0});
    if (c.nonlinear) m.curve.assign(T, nullptr);
    m.windings.resize(1);
    for (size_t t = 0; t < T; ++t) {
        const int region = mesh.tetEntity[t] - 1;
        if (region == kCore || region == kYoke) {
            m.nu[t] = 1 / (800 * mu0);
            if (c.nonlinear) m.curve[t] = &steel;
        }
        if (region == kMagnetPart) {
            m.nu[t] = 1 / (1.05 * mu0);
            const Vec M{.9 / mu0, .25 / mu0, .1 / mu0}; // at the start of the rotor
            m.magnetization[t] = rotor.empty() || rotor[t] ? turnedAboutZ(M, std::cos(angle), std::sin(angle)) : M;
        }
        if (region == kCoil) {
            const double z = mesh.centroid(t)[2];
            if (c.open && (z < .003 || z > .012)) continue;
            m.current[t] = {0, 0, 4e6};
            m.windings[0].tets.push_back(t);
            m.windings[0].current.push_back({0, 0, 1});
        }
    }
    m.divergentWindings = c.open;
    return m;
}

struct Difference {
    double B = 0, energy = 0, coenergy = 0, linkage = 0;
    int sectorIterations = 0, wholeIterations = 0;
    bool converged = false;
};
Difference compare(const TetModel& s, const TetResult& a, const TetResult& b) {
    const TetSector& sector = s.mesh->sector;
    const std::vector<Vec> B = turnedCopies(a.B, sector);
    Difference d;
    double most = 0;
    for (size_t t = 0; t < B.size(); ++t) {
        d.B = std::max(d.B, length(minus(B[t], b.B[t])));
        most = std::max(most, length(b.B[t]));
    }
    d.B /= most;
    d.energy = std::abs(sector.count * a.energy / b.energy - 1);
    d.coenergy = std::abs(sector.count * a.coenergy / b.coenergy - 1);
    d.linkage = std::abs(sector.count * a.linkage[0] / b.linkage[0] - 1);
    d.sectorIterations = a.iterations;
    d.wholeIterations = b.iterations;
    d.converged = a.converged && b.converged;
    return d;
}

MagnetoOptions options(const Case& c) {
    MagnetoOptions o;
    o.tolerance = 1e-10;
    o.maxIterations = 3000;
    o.gaugeSolution = true;
    o.massProjection = c.mass;
    return o;
}

// The conductors of a sector against those of the whole machine
void conductors() {
    std::cout << "conductors\n";
    std::vector<int> slide;
    const int steps = 10;
    const std::vector<double> levels{0, .003, .0075, .012, .016};
    const auto sectorOf = [&](int count, bool anti) {
        slide.clear();
        return tetsFromPrisms(PrismMesh(section(count, anti, .2, .006, .03, steps, slide), levels), slide, count * steps, kSliding);
    };
    // the tetrahedra of the rings 6 and 7 within some of the angular cells and between two heights
    const auto marked = [&](const TetMesh& m, double z0, double z1, const std::function<bool(double cell)>& cells) {
        std::vector<uint8_t> inside(m.tetrahedra(), 0);
        for (size_t t = 0; t < inside.size(); ++t) {
            const Vec x = m.centroid(t);
            double angle = std::atan2(x[1], x[0]) - .2;
            angle -= 2 * pi * std::floor(angle / (2 * pi));
            const double ring = (std::hypot(x[0], x[1]) - .006) / (.03 - .006) * kRings;
            inside[t] = ring > 6 && ring < 8 && x[2] > z0 && x[2] < z1 && cells(angle / m.sector.angle() * steps);
        }
        return inside;
    };
    // per tetrahedron the current density of all the conductors at 1 A/m^2
    const auto unit = [](const TetMesh& m, const std::vector<Conductor>& list) {
        std::vector<Vec> J(m.tetrahedra(), Vec{0, 0, 0});
        for (const Conductor& c : list)
            for (size_t i = 0; i < c.tets.size(); ++i)
                for (size_t d = 0; d < 3; ++d) J[c.tets[i]][d] += c.area * c.density[i][d];
        return J;
    };
    const auto agrees = [&](const TetMesh& m, const std::vector<uint8_t>& inside, const CoilOptions& o, int pieces, int wholes, const std::string& what) {
        const WholeOfSector whole = wholeOf(m);
        const std::vector<Conductor> a = findConductors(m, inside, {}, o), b = findConductors(whole.mesh, repeated(inside, m.sector.count), {}, o);
        check(int(a.size()) == pieces && int(b.size()) == wholes, what + ": conductors of the sector, whole machine " + std::to_string(b.size()), double(a.size()));
        const std::vector<Vec> ja = turnedCopies(unit(m, a), m.sector), jb = unit(whole.mesh, b);
        double worst = 0, most = 0;
        for (size_t t = 0; t < ja.size(); ++t) {
            worst = std::max(worst, length(minus(ja[t], jb[t])));
            most = std::max(most, length(jb[t]));
        }
        below(worst / most, 1e-7, what + ": current density in every copy");
        return a;
    };
    const TetMesh periodic = sectorOf(3, false);
    for (bool stranded : {true, false}) {
        CoilOptions o;
        o.stranded = stranded;
        o.reference = {0, 0, 1}; // the bars are about as wide as they are long
        const std::string kind = stranded ? ", stranded" : ", solid";
        const auto ring = agrees(periodic, marked(periodic, .003, .012, [](double) { return true; }), o, 1, 1, "a ring round the axis" + kind);
        check(ring[0].kind == Conductor::Kind::Loop && ring[0].sense[2] > 0, "a loop with its moment along +z", ring[0].area * 1e6);
        below(std::abs(ring[0].area / (.009 * (.03 - .006) / kRings * 2) - 1), .05, "its section");
        const auto open = agrees(periodic, marked(periodic, .003, .012, [&](double k) { return k < 1 || k > steps - 1; }), o, 2, 3, "bars the sides cut lengthwise" + kind);
        check(open[0].kind == Conductor::Kind::Ends, "open bars");
        const auto through = agrees(periodic, marked(periodic, 0, .016, [&](double k) { return k < 2 || k > steps - 1; }), o, 2, 3, "bars through the model, cut lengthwise" + kind);
        check(through[0].kind == Conductor::Kind::Terminals, "bars with terminals");
    }
    refuses("a ring in an anti-periodic sector", "needs a periodic sector", [&] {
        const TetMesh m = sectorOf(4, true);
        findConductors(m, marked(m, .003, .012, [](double) { return true; }));
    });
    refuses("an arc through the sides", "through the sector's side", [&] { findConductors(periodic, marked(periodic, .003, .0075, [&](double k) { return k < 4 || k > steps - 4; })); });
    // a coil round the first side: its bars on both of it, joined above and below
    refuses("a coil whose end windings go through the sides", "through the sector's side", [&] {
        std::vector<uint8_t> inside = marked(periodic, 0, .016, [&](double k) { return k < 3 || k > steps - 3; });
        const std::vector<uint8_t> hole = marked(periodic, .003, .012, [&](double k) { return k < 1 || k > steps - 1; });
        for (size_t t = 0; t < inside.size(); ++t) inside[t] = inside[t] && !hole[t];
        std::set<int> natural;
        findConductors(periodic, inside, natural);
    });
}

// Coils that go on through the sides, of materials 0 and 1: 1 is the copies' in every second sector of an anti-periodic
// machine, with the opposite current.
struct CoilMesh {
    TetMesh mesh;
    ConductorParts parts;
};
// The material of a cell: ring, cell from side to side and level of its centre (0 to 3; below and above is air)
using CellMaterial = std::function<int(int ring, int cell, int level)>;
CoilMesh coilMesh(int count, bool anti, const CellMaterial& material) {
    const std::vector<double> levels{-.004, 0, .003, .0075, .012, .016, .02};
    const int steps = 10;
    std::vector<int> slide;
    CoilMesh c;
    c.mesh = tetsFromPrisms(PrismMesh(section(count, anti, .2, .006, .03, steps, slide), levels), slide, count * steps, kSliding);
    for (size_t t = 0; t < c.mesh.tetrahedra(); ++t) {
        const Vec x = c.mesh.centroid(t);
        double angle = std::atan2(x[1], x[0]) - .2;
        angle -= 2 * pi * std::floor(angle / (2 * pi));
        const int level = int(std::upper_bound(levels.begin(), levels.end(), x[2]) - levels.begin()) - 2;
        const int m = level < 0 || level > 3 ? -1 : material(int((std::hypot(x[0], x[1]) - .006) / (.03 - .006) * kRings), int(angle / c.mesh.sector.angle() * steps), level);
        c.parts.material.push_back(m);
        c.parts.next.push_back(m < 0 ? -1 : anti ? 1 - m : m);
    }
    return c;
}
ConductorParts wholeParts(const CoilMesh& c) {
    ConductorParts p;
    for (int k = 0; k < c.mesh.sector.count; ++k)
        for (int m : c.parts.material) p.material.push_back(m >= 0 && c.mesh.sector.sign(k) < 0 ? 1 - m : m);
    return p;
}
// per tetrahedron the current density with 1 A/m^2 in material 0 and its opposite in 1
std::vector<Vec> densities(const TetMesh& m, const std::vector<Conductor>& list) {
    std::vector<Vec> J(m.tetrahedra(), Vec{0, 0, 0});
    for (const Conductor& c : list)
        for (size_t i = 0; i < c.tets.size(); ++i)
            for (size_t d = 0; d < 3; ++d) J[c.tets[i]][d] += (c.material == 0 ? 1 : -1) * c.area * c.density[i][d];
    return J;
}
void coilsThroughSides() {
    std::cout << "coils through the sides\n";
    // stranded loops: the sections are found in steps of the potential, which begins at another node of every coil
    const auto agrees = [&](const CoilMesh& c, const CoilOptions& o, const WholeOfSector& whole, int conductors, const std::string& what) {
        const std::vector<Conductor> a = findConductors(c.mesh, c.parts, {}, o), b = findConductors(whole.mesh, wholeParts(c), {}, o);
        const int count = c.mesh.sector.count;
        check(int(a.size()) == conductors && int(b.size()) == count * conductors, what + ": conductors, in the whole machine " + std::to_string(b.size()), double(a.size()));
        const std::vector<Vec> ja = turnedCopies(densities(c.mesh, a), c.mesh.sector), jb = densities(whole.mesh, b);
        double worst = 0, most = 0;
        for (size_t t = 0; t < ja.size(); ++t) {
            worst = std::max(worst, length(minus(ja[t], jb[t])));
            most = std::max(most, length(jb[t]));
        }
        below(worst / most, o.stranded && a[0].kind == Conductor::Kind::Loop ? 1e-2 : 1e-7, what + ": current density in every copy");
        below(std::max(std::abs(a[0].area / b[0].area - 1), std::abs(a[0].length / b[0].length - 1)), 1e-9, what + ": the whole coil's section and length");
        check(a[0].material == 0 && std::is_sorted(a[0].tets.begin(), a[0].tets.end()), what + ": at home in the first material");
        return a;
    };
    // a full pitch: one side in the cells 2 and 3, the other in 10 and 11 (0 and 1 of the next sector), joined above and below;
    // there it touches its copies
    const CellMaterial pitch = [](int ring, int cell, int level) {
        if (ring < 6 || ring > 7) return -1;
        const bool end = level == 0 || level == 3;
        return cell < 2 ? 1 : end || cell < 4 ? 0 : -1;
    };
    // a tooth's coil that fills the slots up to the sides, where it touches its copies
    const CellMaterial tooth = [](int ring, int cell, int level) { return ring == 6 || ring == 7 ? (level == 0 || level == 3 || cell < 2 || cell > 7 ? 0 : -1) : -1; };
    for (bool stranded : {true, false}) {
        const std::string kind = stranded ? ", stranded" : ", solid";
        CoilOptions o;
        o.stranded = stranded;
        // in a periodic sector all the copies are of one material: the coils keep apart (cell 2)
        const CoilMesh c3 = coilMesh(3, false, [](int ring, int cell, int level) {
            const bool end = level == 0 || level == 3;
            return (ring == 6 || ring == 7) && (end ? cell != 2 : cell == 1 || cell == 3) ? 0 : -1;
        });
        const auto a = agrees(c3, o, wholeOf(c3.mesh), 1, "a pitch of a third" + kind);
        check(a[0].kind == Conductor::Kind::Loop && !a[0].around && a[0].turn.size() == a[0].tets.size(), "a loop, its pieces in two sectors");
        const CoilMesh c4 = coilMesh(4, true, pitch);
        const WholeOfSector w4 = wholeOf(c4.mesh);
        const auto b = agrees(c4, o, w4, 1, "a pole pitch" + kind);
        check(b[0].kind == Conductor::Kind::Loop, "a loop");
        agrees(coilMesh(2, true, pitch), o, wholeOf(coilMesh(2, true, pitch).mesh), 1, "half a turn" + kind);
        const CoilMesh teeth = coilMesh(4, true, tooth);
        const auto d = agrees(teeth, o, wholeOf(teeth.mesh), 1, "a coil that touches its copies" + kind);
        check(d[0].kind == Conductor::Kind::Loop && d[0].turn.empty(), "a loop in the sector");
        // bars that the sides cut lengthwise are whole again
        o.reference = {0, 0, 1};
        const CoilMesh bars = coilMesh(4, true, [](int ring, int cell, int level) { return ring < 6 || ring > 7 || level == 0 || level == 3 ? -1 : cell == 0 ? 1 : cell == 9 ? 0 : -1; });
        check(agrees(bars, o, wholeOf(bars.mesh), 1, "bars the sides cut" + kind)[0].kind == Conductor::Kind::Ends, "open bars");

        // the field of the pole pitch's coils (the winding's current is not divergence-free: the conductors close it)
        TetModel s;
        s.mesh = &c4.mesh;
        for (size_t t = 0; t < c4.mesh.tetrahedra(); ++t) s.nu.push_back(1 / (c4.mesh.tetEntity[t] - 1 == kCore ? 800 * mu0 : mu0));
        const std::vector<Vec> J = densities(c4.mesh, b);
        s.windings.resize(1);
        for (size_t t = 0; t < J.size(); ++t) {
            s.conductor.push_back(c4.parts.material[t] >= 0);
            if (c4.parts.material[t] < 0) continue;
            s.windings[0].tets.push_back(t);
            s.windings[0].current.push_back(J[t]);
        }
        s.current = J;
        for (Vec& j : s.current)
            for (double& x : j) x *= 4e6;
        MagnetoOptions m;
        m.tolerance = 1e-10;
        m.maxIterations = 3000;
        m.gaugeSolution = true;
        const TetModel w = wholeModel(s, w4.mesh);
        const TetResult rs = solveTet(s, m), rw = solveTet(w, m);
        const Difference x = compare(s, rs, rw);
        check(x.converged, "its field converged, CG iterations (whole " + std::to_string(x.wholeIterations) + ")", x.sectorIterations);
        below(x.B, 2e-7, "flux density in every copy");
        below(x.energy, 1e-8, "energy");
        below(x.linkage, 1e-7, "linkage");
        // the forces on the coils, one body with all their copies, and on a block of iron beside them
        std::vector<int> body(c4.mesh.tetrahedra(), -1);
        std::vector<uint8_t> is(body.size(), kNonMagnetic);
        for (size_t t = 0; t < body.size(); ++t) {
            const Vec at = c4.mesh.centroid(t);
            if (c4.parts.material[t] >= 0) body[t] = 0;
            else if (c4.mesh.tetEntity[t] - 1 == kCore && at[2] > 0 && at[2] < .012 && std::atan2(at[1], at[0]) < .9) body[t] = 1, is[t] = kSoft;
        }
        for (size_t t = 0; t < body.size(); ++t)
            if (body[t] != 1) s.nu[t] = 1 / mu0;
        const TetModel w1 = wholeModel(s, w4.mesh);
        const auto fs = tetBodyForces(s, solveTet(s, m).B, body, is, 2), fw = tetBodyForces(w1, solveTet(w1, m).B, repeated(body, 4), repeated(is, 4), 2);
        for (size_t k : {0, 1}) {
            const std::string of = k ? "the iron's" : "the coils'";
            below(std::abs(4 * fs[k].torque[2] - fw[k].torque[2]) / std::abs(fw[1].torque[2]), 1e-6, of + " torque");
            below(std::abs(4 * fs[k].force[2] - fw[k].force[2]) / std::abs(fw[1].force[2]), 1e-6, of + " axial force");
        }
    }
    refuses("an anti-periodic sector that does not tell its copies' materials", "through the sector's side", [&] {
        CoilMesh c = coilMesh(4, true, pitch);
        for (int& m : c.parts.next) m = -1;
        findConductors(c.mesh, c.parts);
    });
    refuses("a ring of one material in an anti-periodic sector", "needs a periodic sector", [&] {
        CoilMesh c = coilMesh(4, true, [](int ring, int, int level) { return (ring == 6 || ring == 7) && (level == 1 || level == 2) ? 0 : -1; });
        c.parts.next = c.parts.material;
        findConductors(c.mesh, c.parts);
    });
    // two strips that change their places from side to side
    refuses("a coil that goes on round the axis into itself", "into a copy of itself", [&] {
        const CoilMesh c = coilMesh(3, false, [](int ring, int cell, int level) {
            const bool first = ring == 6 && ((level == 0 && cell <= 4) || cell == 4 || (level == 3 && cell >= 4));
            const bool second = (ring >= 6 && ring <= 8 && ((level == 3 && cell == 0) || (level == 0 && cell == 9))) || (ring == 8 && (level == 3 || cell == 9));
            return first || second ? 0 : -1;
        });
        findConductors(c.mesh, c.parts);
    });
}

const std::vector<double> kLevels{0, .003, .0075, .012, .016};
const double kR1 = .03;
} // namespace

int main() {
    try {
        const BHCurve steel({0, 100, 300, 1000, 5000, 30000, 300000}, {0, .7, 1.2, 1.5, 1.75, 2.05, 2.6});
        NewtonOptions newton;
        newton.tolerance = 1e-11; // the saturated fields are compared to 1e-6: two runs stopped at 1e-9 may differ by as much
        const std::vector<Case> cases = {
            {"4 anti-periodic, annular", 4, 10, true, .006, false, false, false},
            {"4 anti-periodic, about the axis", 4, 10, true, 0, false, true, true},
            {"2 anti-periodic, about the axis", 2, 20, true, 0, false, true, true},
            {"3 periodic, about the axis", 3, 12, false, 0, false, true, true},
            {"2 periodic, about the axis", 2, 20, false, 0, false, true, true},
            {"2 periodic, about the axis, saturated", 2, 20, false, 0, true, false, true},
            {"6 anti-periodic, about the axis, saturated", 6, 8, true, 0, true, true, true},
        };
        for (const Case& c : cases) {
            std::cout << c.name << '\n';
            std::vector<int> slide;
            const double start = .3 + .7 * c.count; // any
            const TriMesh2D flat = section(c.count, c.anti, start, c.r0, kR1, c.steps, slide);
            const int S = c.steps * c.count;
            const TetMesh sector = tetsFromPrisms(PrismMesh(flat, kLevels), slide, S, kSliding);
            check(sector.joinedFaces.size() == size_t(2 * kRings * 4), "the sides' triangles joined", double(sector.joinedFaces.size()));

            // the same pairs from the places of the nodes alone
            {
                TetMesh found = sector;
                found.sector = TetSector();
                found.finish();
                found.setSector(c.count, c.anti, start);
                check(found.sector.master == sector.sector.master && found.sector.turn == sector.sector.turn && found.sector.axis == sector.sector.axis &&
                          found.boundaryFaces.size() == sector.boundaryFaces.size() && found.edgeSign == sector.edgeSign,
                      "sides found and paired by their places");
            }
            // standing still
            const WholeOfSector whole = wholeOf(sector);
            {
                const TetModel s = sourcesOf(c, sector, {}, 0, steel), w = wholeModel(s, whole.mesh);
                const TetResult a = solveTet(s, options(c), newton), b = solveTet(w, options(c), newton);
                const Difference d = compare(s, a, b);
                check(d.converged, "converged, CG iterations of the sector (whole " + std::to_string(d.wholeIterations) + ")", d.sectorIterations);
                if (c.nonlinear) {
                    // Newton's steps with solves that are not cut short: the same residuals. (Otherwise the two take different
                    // ways to the solution, and their CG iterations say nothing about the sector.)
                    NewtonOptions full = newton;
                    full.inexact = false;
                    full.tolerance = 1e-5;
                    const std::vector<double> rs = solveTet(s, options(c), full).residualHistory, rw = solveTet(w, options(c), full).residualHistory;
                    double worst = 0;
                    int steps = 0;
                    for (size_t k = 0; k < std::min(rs.size(), rw.size()) && std::min(rs[k], rw[k]) > full.tolerance; ++k, ++steps)
                        worst = std::max(worst, std::abs(rs[k] / rw[k] - 1));
                    check(steps >= 4, "Newton's steps compared", steps);
                    below(worst, 1e-6, "residuals of Newton's steps");
                } else {
                    below(d.sectorIterations, 1.3 * d.wholeIterations + 5, "the sector's CG about as fast as the whole machine's");
                }
                below(d.B, c.nonlinear ? 1e-6 : 2e-7, "flux density in every copy");
                below(d.energy, 1e-8, "energy");
                below(d.coenergy, 1e-8, "co-energy");
                below(d.linkage, 1e-7, "linkage");
                // the gauged edge values on the first copy
                double worst = 0, most = 0;
                for (size_t e = 0; e < sector.edges.size(); ++e) {
                    int p = whole.node[0][size_t(sector.edges[e][0])], q = whole.node[0][size_t(sector.edges[e][1])];
                    const double sign = p < q ? 1 : -1;
                    const auto it = std::lower_bound(whole.mesh.edges.begin(), whole.mesh.edges.end(), std::array<int, 2>{std::min(p, q), std::max(p, q)});
                    const double v = sign * b.a[size_t(it - whole.mesh.edges.begin())];
                    worst = std::max(worst, std::abs(v - a.a[e]));
                    most = std::max(most, std::abs(v));
                }
                if (c.sameGauge()) below(worst / most, 1e-6, "edge values of the gauged solution");
            }

            // with a rotor
            std::vector<int> rotorGroups;
            // the rotor's side: the core and the magnet with the air beside it
            rotorGroups = {kCore + 1, kMagnetPart + 1};
            const MachineMesh part = machineMesh(sector, kSliding, rotorGroups);
            check(part.sliding.sectors == S && part.sliding.window == c.steps && part.sliding.rings == int(kLevels.size()), "sliding surface of the sector", part.sliding.sectors);
            TetMesh wholeMesh = whole.mesh;
            wholeMesh.volumeGroups = sector.volumeGroups;
            wholeMesh.surfaceGroups = sector.surfaceGroups;
            wholeMesh.finish();
            const MachineMesh full = machineMesh(wholeMesh, kSliding, rotorGroups);
            check(full.sliding.sectors == S, "sliding surface of the whole machine", full.sliding.sectors);
            const size_t T = sector.tetrahedra();
            bool sameSides = true;
            for (size_t t = 0; t < full.rotorTet.size(); ++t) sameSides = sameSides && full.rotorTet[t] == part.rotorTet[t % T];
            check(sameSides, "the same tetrahedra on the rotor's side");
            const std::vector<double> dSector = slidingDistance(part), dWhole = slidingDistance(full);
            const double gap = (kR1 - c.r0) / kRings;

            // the bodies: the core in two halves, which touch in the sector and across its sides, the magnet, the coil, the yoke
            std::vector<int> body(T, -1);
            std::vector<uint8_t> kind(T, kNonMagnetic);
            for (size_t t = 0; t < T; ++t) {
                const int region = sector.tetEntity[t] - 1;
                if (region == kAir) continue;
                const Vec x = sector.centroid(t);
                double angle = std::atan2(x[1], x[0]) - start;
                angle -= 2 * pi * std::floor(angle / (2 * pi));
                body[t] = region == kCore ? (angle < pi / c.count ? 0 : 1) : region;
                kind[t] = region == kMagnetPart ? kMagnet : region == kCoil ? kNonMagnetic : kSoft;
            }
            const std::vector<int> wholeBody = repeated(body, c.count);
            const std::vector<uint8_t> wholeKind = repeated(kind, c.count);

            std::vector<double> last;
            int lastTurn = 0;
            const int W = c.steps;
            const std::vector<int> turns = c.nonlinear ? std::vector<int>{3, W + 2} : std::vector<int>{0, 1, W - 1, W, 2 * W + 3, 2 * W + 2, -5};
            for (int k : turns) {
                const std::string at = "rotor " + std::to_string(k) + " steps on: ";
                const TetMesh ms = rotatedMesh(part, k), mw = rotatedMesh(full, k);
                check(ms.edges == part.mesh.edges, at + "the edges keep their numbers");
                const double angle = k * part.sliding.step();
                TetModel s = sourcesOf(c, ms, part.rotorTet, angle, steel);
                TetModel w = wholeModel(s, mw);
                // the whole machine's copies: of the rotor as it has turned
                const TetResult b = solveTet(w, options(c), newton);
                const TetResult cold = solveTet(s, options(c), newton);
                const Difference d = compare(s, cold, b);
                check(d.converged, at + "converged, CG iterations of the sector (whole " + std::to_string(d.wholeIterations) + ")", d.sectorIterations);
                below(d.B, c.nonlinear ? 1e-6 : 2e-7, at + "flux density in every copy");
                below(d.energy, 1e-8, at + "energy");
                below(d.linkage, 1e-7, at + "linkage");
                const double ts = c.count * virtualWorkTorque(s, cold.B, gapWeight(dSector, -gap, gap)), tw = virtualWorkTorque(w, b.B, gapWeight(dWhole, -gap, gap));
                below(std::abs(ts - tw) / std::max(std::abs(tw), 1e-3), 1e-6, at + "torque");
                {
                    const std::vector<BodyForce> fs = tetBodyForces(s, cold.B, body, kind, 5), fw = tetBodyForces(w, b.B, wholeBody, wholeKind, 5);
                    double largest = 0, worst = 0, lever = 0, twist = 0, side = 0;
                    for (size_t i = 0; i < fw.size(); ++i) {
                        largest = std::max(largest, fw[i].scale);
                        lever = std::max(lever, std::abs(fw[i].torque[2]));
                        side = std::max(side, std::hypot(fw[i].force[0], fw[i].force[1]));
                    }
                    for (size_t i = 0; i < fw.size(); ++i) {
                        worst = std::max(worst, std::abs(c.count * fs[i].force[2] - fw[i].force[2]));
                        twist = std::max(twist, std::abs(c.count * fs[i].torque[2] - fw[i].torque[2]));
                    }
                    check(fs.size() == 6 && lever > 1e-3, at + "torques on the bodies, the largest", lever);
                    below(twist / lever, 1e-6, at + "torque on every body");
                    below(worst / largest, 1e-7, at + "force along z on every body");
                    below(side / largest, 1e-7, at + "force across z on the whole machine's bodies: none");
                }
                if (!last.empty() && !c.nonlinear) {
                    // the start from the step before: the largest flux density. Copies take their masters' values, as in the solver
                    const auto startsWith = [&](const std::vector<double>& before) {
                        const std::vector<double> from = turnedStart(part, before, k - lastTurn, k);
                        std::vector<double> values(from.size());
                        for (size_t e = 0; e < values.size(); ++e) values[e] = ms.edgeSign[e] * from[size_t(ms.edgeMaster[e])];
                        double most = 0;
                        for (size_t t = 0; t < T; ++t) most = std::max(most, length(tetB(ms, values, t)));
                        return most;
                    };
                    double solution = 0;
                    for (const Vec& v : cold.B) solution = std::max(solution, length(v));
                    if (std::abs(k - lastTurn) == 1) below(startsWith(last), 3 * solution, at + "flux density of the start from the step before");
                    // a gradient, the gauge of that step, stays one: no flux density, of values as large as the solution's
                    const TetMesh before = rotatedMesh(part, lastTurn);
                    std::vector<double> gradient(last.size());
                    double largest = 0;
                    for (double v : last) largest = std::max(largest, std::abs(v));
                    const auto potential = [&](int n) {
                        const size_t of = size_t(before.sector.master[size_t(n)]);
                        return before.sector.anti && before.sector.axis[of] ? 0 : before.sector.sign(before.sector.turn[size_t(n)]) * largest * std::sin(12.9898 * double(of));
                    };
                    for (size_t e = 0; e < gradient.size(); ++e) gradient[e] = potential(before.edges[e][1]) - potential(before.edges[e][0]);
                    below(startsWith(gradient), 1e-9 * solution, at + "flux density of a gradient carried on");
                }
                last = cold.a;
                lastTurn = k;
            }
        }

        conductors();
        coilsThroughSides();

        std::cout << "refusals\n";
        std::vector<int> slide;
        const TetMesh good = tetsFromPrisms(PrismMesh(section(4, true, 0, 0, kR1, 10, slide), kLevels), slide, 40, kSliding);
        const auto plain = [&] {
            TetMesh m = good;
            m.sector = TetSector();
            m.finish();
            return m;
        };
        refuses("an odd anti-periodic count", "even count", [&] { plain().setSector(3, true, 0); });
        refuses("a wrong count", "reaches beyond the sector from 0 to 60 deg", [&] { plain().setSector(6, true, 0); });
        refuses("a wrong start", "reaches beyond", [&] { plain().setSector(4, true, .1); });
        refuses("a count too small", "no flat sides", [&] { plain().setSector(3, false, 0); });
        refuses("sides that differ", "not meshed alike", [&] {
            TetMesh m = plain();
            for (size_t n = 0; n < m.nodes.size(); ++n)
                if (std::abs(m.nodes[n][0]) < 1e-9 && m.nodes[n][1] > .009 && m.nodes[n][1] < .011 && m.nodes[n][2] > .001 && m.nodes[n][2] < .01) m.nodes[n][2] += 1e-4;
            m.finish();
            m.setSector(4, true, 0);
        });
    } catch (const std::exception& e) {
        std::cout << "ERROR: " << e.what() << '\n';
        return 1;
    }
    std::cout << (failures ? std::to_string(failures) + " FAILED\n" : std::string("all passed\n"));
    return failures ? 1 : 0;
}
