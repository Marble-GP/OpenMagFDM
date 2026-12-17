// Gates for periodic and anti-periodic sectors (TriMesh2D::periodic): a sector model against the full model made of
// its copies turned about the axis (sources turned with them and, anti-periodic, of alternating sign). The full
// model's solution has the symmetry, so on the first copy it equals the sector's: edge values of the gauged solution,
// flux densities, energy and co-energy (n times the sector's), winding linkages. Annular sectors and sectors around
// the axis, z-invariant and 3D (natural ends, a source with a divergence, a magnet magnetised along z), linear and
// with a B-H curve. Also the checks of the side pairs, sector meshes of a machine section (sectorOutline,
// buildSectionMesh with a sector, rotatedSection) against their full models and against the full section meshed whole,
// and the quasi-static machine on a sector against the machine on its full model (torque, energies, linkages, forces,
// rotor steps past whole sectors, warm-started sweeps).
#include "prism.h"
#include "bh.h"
#include "machine.h"
#include "section_geometry.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <map>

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

enum Region { kAir, kIron, kMagnet, kCoil };

// The sector r in [r0, r1], theta in [0, 2 pi / count] in nr x nt polar cells (a fan around the axis when r0 = 0),
// split along alternating diagonals; nodes moved by up to `jitter` cells (the sides only along their rays, alike).
// Regions by cell: iron rings i < 3, a magnet (ring 3, cells 1..nt-2), a coil (ring nr-2, the middle cells).
TriMesh2D sector(int count, bool anti, double r0, double r1, int nr, int nt, double jitter) {
    TriMesh2D m;
    const double angle = 2 * pi / count, dr = (r1 - r0) / nr, dt = angle / nt;
    const bool axis = r0 == 0;
    std::vector<std::vector<int>> id(size_t(nr + 1), std::vector<int>(size_t(nt + 1), -1));
    if (axis) {
        m.nodes.push_back({0, 0});
        for (auto& v : id[0]) v = 0;
    }
    for (int i = axis ? 1 : 0; i <= nr; ++i) {
        const double ri = r0 + i * dr + (i > 0 && i < nr ? jitter * dr * std::sin(3.1 * i) : 0);
        for (int j = 0; j <= nt; ++j) {
            double r = ri, t = j * dt;
            if (i > 0 && i < nr && j > 0 && j < nt) {
                r += jitter * dr * std::sin(12.9898 * i + 78.233 * j);
                t += jitter * dt * std::sin(39.3468 * i + 11.135 * j);
            }
            id[size_t(i)][size_t(j)] = int(m.nodes.size());
            m.nodes.push_back({r * std::cos(t), r * std::sin(t)});
        }
    }
    // the copy side exactly the master side turned
    const double c = std::cos(angle), s = std::sin(angle);
    for (int i = axis ? 1 : 0; i <= nr; ++i) {
        const auto& x = m.nodes[size_t(id[size_t(i)][0])];
        m.nodes[size_t(id[size_t(i)][size_t(nt)])] = {c * x[0] - s * x[1], s * x[0] + c * x[1]};
    }
    auto region = [&](int i, int j) {
        if (i < 3) return kIron;
        if (i == 3 && j >= 1 && j <= nt - 2) return kMagnet;
        if (i == nr - 2 && j >= nt / 2 - 1 && j <= nt / 2) return kCoil;
        return kAir;
    };
    for (int i = 0; i < nr; ++i)
        for (int j = 0; j < nt; ++j) {
            const int a = id[size_t(i)][size_t(j)], b = id[size_t(i + 1)][size_t(j)], cc = id[size_t(i + 1)][size_t(j + 1)],
                      d = id[size_t(i)][size_t(j + 1)];
            if (axis && i == 0) {
                m.triangles.push_back({a, b, cc});
                m.region.push_back(region(i, j));
                continue;
            }
            if ((i + j) % 2 == 0) {
                m.triangles.push_back({a, b, cc});
                m.triangles.push_back({a, cc, d});
            } else {
                m.triangles.push_back({a, b, d});
                m.triangles.push_back({b, cc, d});
            }
            m.region.push_back(region(i, j));
            m.region.push_back(region(i, j));
        }
    m.periodic.count = count;
    m.periodic.anti = anti;
    for (int i = 0; i <= nr; ++i) {
        if (axis && i == 0) {
            m.periodic.pairs.push_back({0, 0});
            continue;
        }
        m.periodic.pairs.push_back({id[size_t(i)][0], id[size_t(i)][size_t(nt)]});
    }
    return m;
}

// The full section: `count` copies of the sector turned by 2 pi / count each, a copy node merged with the master of the
// next copy, a node on the axis once. Triangle t of copy k is k T + t; node[k][q] is the node of sector node q in copy k.
struct Full {
    TriMesh2D mesh;
    std::vector<std::vector<int>> node;
};
Full replicate(const TriMesh2D& s) {
    const int n = s.periodic.count;
    const size_t N = s.nodes.size();
    std::vector<int> master(N, -1);
    for (const auto& p : s.periodic.pairs) master[size_t(p[1])] = p[0];
    Full f;
    f.node.assign(size_t(n), std::vector<int>(N, -1));
    for (int k = 0; k < n; ++k) {
        const double c = std::cos(2 * pi * k / n), sn = std::sin(2 * pi * k / n);
        for (size_t q = 0; q < N; ++q) {
            if (master[q] >= 0 && master[q] != int(q)) continue; // a copy: the next sector's master
            if (master[q] == int(q) && k > 0) {
                f.node[size_t(k)][q] = f.node[0][q]; // the axis
                continue;
            }
            f.node[size_t(k)][q] = int(f.mesh.nodes.size());
            const auto& x = s.nodes[q];
            f.mesh.nodes.push_back({c * x[0] - sn * x[1], sn * x[0] + c * x[1]});
        }
    }
    for (int k = 0; k < n; ++k)
        for (size_t q = 0; q < N; ++q)
            if (master[q] >= 0 && master[q] != int(q)) f.node[size_t(k)][q] = f.node[size_t((k + 1) % n)][size_t(master[q])];
    for (int k = 0; k < n; ++k)
        for (size_t t = 0; t < s.triangles.size(); ++t) {
            const auto& v = s.triangles[t];
            f.mesh.triangles.push_back({f.node[size_t(k)][size_t(v[0])], f.node[size_t(k)][size_t(v[1])], f.node[size_t(k)][size_t(v[2])]});
            f.mesh.region.push_back(s.region[t]);
        }
    return f;
}

struct Case {
    std::string name;
    int count = 4;
    bool anti = false;
    double r0 = 0.01;
    int layers = 1;
    bool dirichletEnds = true;
    bool nonlinear = false;
    bool threeD = false; // the magnet magnetised along z and the coil current in the middle layer only
};

// The model of a mesh made of `copies` sectors (1: the sector itself): per prism of copy k the sector's sources turned
// by k sectors, times (-1)^k when anti-periodic.
PrismModel model(const PrismMesh& pm, const Case& c, int copies, const BHCurve* iron, std::vector<Winding>& windings) {
    const size_t T = pm.sectionTriangles(), T0 = T / size_t(copies), L = pm.layers();
    PrismModel md;
    md.mesh = &pm;
    md.dirichletEnds = c.dirichletEnds;
    md.nu.assign(pm.prisms(), 1 / mu0);
    md.magnetization.assign(pm.prisms(), Vec{0, 0, 0});
    md.current.assign(pm.prisms(), Vec{0, 0, 0});
    if (iron) md.curve.assign(pm.prisms(), nullptr);
    Winding w;
    for (size_t l = 0; l < L; ++l)
        for (size_t t = 0; t < T; ++t) {
            const size_t p = l * T + t, k = t / T0;
            const double turn = 2 * pi * double(k) / c.count, sign = c.anti && k % 2 ? -1 : 1;
            const double ct = std::cos(turn), st = std::sin(turn);
            const auto& v = pm.section.triangles[t];
            // the sector triangle's centroid angle (copy 0)
            double x = 0, y = 0;
            for (int i : v) {
                x += pm.section.nodes[size_t(i)][0] / 3;
                y += pm.section.nodes[size_t(i)][1] / 3;
            }
            const double phi = std::atan2(y, x) - turn;
            const bool middle = l == L / 2;
            switch (pm.section.region[t]) {
            case kIron:
                md.nu[p] = 1 / (500 * mu0);
                if (iron) md.curve[p] = iron;
                break;
            case kMagnet: {
                md.nu[p] = 1 / (1.05 * mu0);
                if (c.threeD && !middle) break;
                const double m0 = 1.2 / (1.05 * mu0);
                const Vec m{m0 * std::cos(phi + .3), m0 * std::sin(phi + .3), c.threeD ? .5 * m0 : 0.0};
                md.magnetization[p] = {sign * (ct * m[0] - st * m[1]), sign * (st * m[0] + ct * m[1]), sign * m[2]};
                break;
            }
            case kCoil:
                if (c.threeD && !middle) break;
                md.current[p] = {0, 0, sign * 4e6};
                if (k == 0) {
                    w.prisms.push_back(p);
                    w.current.push_back({0, 0, 1});
                }
                break;
            default:
                break;
            }
        }
    windings = {w};
    md.windings = windings;
    return md;
}

std::vector<double> levels(int layers) {
    std::vector<double> z;
    for (int l = 0; l <= layers; ++l) z.push_back(.01 * l / layers * (layers == 1 ? 1 : 1 + .3 * std::sin(2.0 * l)));
    return z;
}

void compare(const Case& c) {
    std::cout << c.name << '\n';
    const TriMesh2D s = sector(c.count, c.anti, c.r0, .05, 8, 6, .2);
    const Full f = replicate(s);
    const PrismMesh ms(s, levels(c.layers)), mf(f.mesh, levels(c.layers));
    const BHCurve curve = BHCurve::fromFunction(pureIronB);
    std::vector<Winding> ws, wf;
    const PrismModel ps = model(ms, c, 1, c.nonlinear ? &curve : nullptr, ws), pf = model(mf, c, c.count, c.nonlinear ? &curve : nullptr, wf);
    MagnetoOptions opt;
    opt.tolerance = 1e-11;
    opt.maxIterations = 5000;
    opt.gaugeSolution = true;
    NewtonOptions nw;
    nw.tolerance = 1e-10;
    const PrismResult rs = solvePrism(ps, opt, nw), rf = solvePrism(pf, opt, nw);
    std::cout << "    sector " << rs.unknowns << " unknowns, " << rs.iterations << " CG" << (c.nonlinear ? ", Newton " + std::to_string(rs.newtonIterations) : "")
              << "; full " << rf.unknowns << " unknowns, " << rf.iterations << " CG" << (c.nonlinear ? ", Newton " + std::to_string(rf.newtonIterations) : "")
              << "; energy " << rs.energy * c.count << " (full " << rf.energy << "), divergence " << rs.sourceDivergence << '\n';
    check(rs.converged && rf.converged, "both converged");
    check(std::abs(rs.energy * c.count / rf.energy - 1) < 1e-9, "energy: count x the sector's", std::abs(rs.energy * c.count / rf.energy - 1), 1e-9);
    check(std::abs(rs.coenergy * c.count / rf.coenergy - 1) < 1e-9, "co-energy: count x the sector's", std::abs(rs.coenergy * c.count / rf.coenergy - 1), 1e-9);
    // flux densities on the first two copies (the second turned and signed)
    const size_t T0 = ms.sectionTriangles(), Tf = mf.sectionTriangles();
    const double turn = 2 * pi / c.count, ct = std::cos(turn), st = std::sin(turn), sg = c.anti ? -1 : 1;
    double bmax = 0, berr = 0;
    for (const Vec& b : rf.B) bmax = std::max(bmax, std::sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]));
    for (size_t l = 0; l < ms.layers(); ++l)
        for (size_t t = 0; t < T0; ++t) {
            const Vec& b = rs.B[l * T0 + t];
            const Vec& b0 = rf.B[l * Tf + t];
            const Vec& b1 = rf.B[l * Tf + T0 + t];
            const Vec turned{sg * (ct * b[0] - st * b[1]), sg * (st * b[0] + ct * b[1]), sg * b[2]};
            for (int i = 0; i < 3; ++i)
                berr = std::max({berr, std::abs(b[size_t(i)] - b0[size_t(i)]), std::abs(turned[size_t(i)] - b1[size_t(i)])});
        }
    // a linear model is solved to rounding; two Newton iterations stop apart by about their tolerance times the
    // conditioning (tighter, the singular CG stalls near 1e-12 and the gauge cannot clean what it leaves)
    const double limit = c.nonlinear && c.threeD ? 1e-6 : 1e-8;
    check(berr < limit * bmax, "flux density on the first two copies (/ max |B|)", berr / bmax, limit);
    // gauged edge values of every sector edge (the copy side's on the next copy's master side), against the mean of the
    // full model's copies with their sign. An annulus with natural ends also holds a curl-free field that is no gradient
    // of the free nodes (phi 1 on the outer circle, 0 on the inner one), the same in every copy: the full model's CG
    // leaves some of it (as much as the preconditioner's lack of symmetry puts in), an anti-periodic sector cannot hold
    // it, and the signed mean removes it.
    std::map<std::pair<int, int>, size_t> fullEdge;
    for (size_t e = 0; e < mf.topology.edges.size(); ++e) fullEdge[{mf.topology.edges[e][0], mf.topology.edges[e][1]}] = e;
    const size_t Es = ms.topology.edges.size(), Ef = mf.topology.edges.size(), Ns = ms.sectionNodes(), Nf = mf.sectionNodes();
    double amax = 0, aerr = 0;
    for (double v : rf.a) amax = std::max(amax, std::abs(v));
    for (size_t lev = 0; lev < ms.z.size(); ++lev)
        for (size_t e = 0; e < Es; ++e) {
            double mean = 0, sk = 1;
            for (size_t k = 0; k < size_t(c.count); ++k, sk *= sg) {
                const int a = f.node[k][size_t(ms.topology.edges[e][0])], b = f.node[k][size_t(ms.topology.edges[e][1])];
                mean += sk * (a < b ? 1 : -1) * rf.a[lev * Ef + fullEdge.at({std::min(a, b), std::max(a, b)})];
            }
            aerr = std::max(aerr, std::abs(rs.a[lev * Es + e] - mean / c.count));
        }
    for (size_t l = 0; l < ms.layers(); ++l)
        for (size_t n = 0; n < Ns; ++n) {
            double mean = 0, sk = 1;
            for (size_t k = 0; k < size_t(c.count); ++k, sk *= sg) mean += sk * rf.a[mf.horizontalEdges() + l * Nf + size_t(f.node[k][n])];
            aerr = std::max(aerr, std::abs(rs.a[ms.horizontalEdges() + l * Ns + n] - mean / c.count));
        }
    check(aerr < limit * amax, "gauged edge values of the sector (/ max |a|)", aerr / amax, limit);
    const double lerr = std::abs(rs.linkage[0] - rf.linkage[0]) / std::abs(rf.linkage[0]);
    check(lerr < limit, "linkage of a coil side", lerr, limit);
}

void pairChecks() {
    std::cout << "side pairs\n";
    auto throws = [](TriMesh2D m, const std::string& what) {
        try {
            triangleEdges(m);
        } catch (const std::exception& e) {
            check(true, what + " (" + e.what() + ")");
            return;
        }
        check(false, what);
    };
    const TriMesh2D s = sector(4, false, .01, .05, 4, 4, .1);
    TriMesh2D bad = s;
    bad.periodic.count = 5;
    throws(bad, "a count that does not match the pairs' turn");
    bad = s;
    bad.periodic.anti = true;
    bad.periodic.count = 3;
    throws(bad, "an anti-periodic sector with an odd count");
    bad = s;
    std::swap(bad.periodic.pairs[1][1], bad.periodic.pairs[2][1]);
    throws(bad, "pairs that are not the turn");
    const TriEdges e = triangleEdges(s);
    size_t sides = 0, boundary = 0;
    for (size_t k = 0; k < e.edges.size(); ++k) {
        sides += e.edgeMaster[k] != int(k);
        boundary += e.boundaryEdge[k];
    }
    check(sides == 4 && boundary == 8, "4 copy edges; the boundary is the two arcs (8 edges)", double(sides));
}

// ---- sector meshes of a machine section
const double mm = 1e-3;
using P2 = std::array<double, 2>;
P2 polar(double r, double deg) { return {r * mm * std::cos(deg * pi / 180), r * mm * std::sin(deg * pi / 180)}; }
std::vector<Curve> annular(double r0, double r1, double a, double b) {
    return {Curve::line(polar(r0, a), polar(r1, a)), Curve::arcAbout({0, 0}, r1 * mm, a * pi / 180, (b - a) * pi / 180),
            Curve::line(polar(r1, b), polar(r0, b)), Curve::arcAbout({0, 0}, r0 * mm, b * pi / 180, (a - b) * pi / 180)};
}
// A 4-pole 12-slot section in a box of +-40 mm: stator iron 21..32 mm with open slots (9..21 deg + 30 k, to 28 mm),
// rotor iron within 18 mm, surface magnets 18..19.5 mm over +-half deg about centre + 90 k (+-35 about 90 k unless
// given); the band 20..20.5 mm in 1.25 deg steps.
SectionOutline machine(double half = 35, double centre = 0) {
    SectionOutline o;
    const P2 c[4] = {{-.04, -.04}, {.04, -.04}, {.04, .04}, {-.04, .04}};
    for (int i = 0; i < 4; ++i) o.domain.push_back(Curve::line(c[i], c[(i + 1) % 4]));
    auto part = [&](const std::string& role, std::vector<std::vector<Curve>> loops) {
        SectionPart q;
        q.role = role;
        q.loops = std::move(loops);
        o.parts.push_back(std::move(q));
    };
    part("stator", {{Curve::circle({0, 0}, 32 * mm)}, {Curve::circle({0, 0}, 21 * mm)}});
    for (int k = 0; k < 12; ++k) part("slot", {annular(21, 28, 9 + 30 * k, 21 + 30 * k)});
    part("rotor", {{Curve::circle({0, 0}, 18 * mm)}});
    for (int k = 0; k < 4; ++k) part("magnet", {annular(18, 19.5, centre + 90 * k - half, centre + 90 * k + half)});
    return o;
}
BandSpec machineBand() {
    BandSpec b;
    b.rInner = 20 * mm;
    b.rOuter = 20.5 * mm;
    b.layers = 2;
    b.sectors = 288;
    return b;
}

// Linear iron, radial magnets alternating by pole on the rotor turned by `rotation`, the slot currents of a three-phase
// winding (A, -C, B, -A, C, -B per 6 slots): the sources are anti-periodic over a quarter turn, periodic over a half.
PrismModel machineModel(const PrismMesh& pm, const Arrangement& arr, double rotation) {
    PrismModel md;
    md.mesh = &pm;
    md.dirichletEnds = true;
    md.nu.assign(pm.prisms(), 1 / mu0);
    md.magnetization.assign(pm.prisms(), Vec{0, 0, 0});
    md.current.assign(pm.prisms(), Vec{0, 0, 0});
    const double alpha = .4, phase[3] = {std::cos(alpha), std::cos(alpha - 2 * pi / 3), std::cos(alpha + 2 * pi / 3)};
    const double pattern[6] = {phase[0], -phase[2], phase[1], -phase[0], phase[2], -phase[1]};
    const size_t T = pm.sectionTriangles();
    for (size_t l = 0; l < pm.layers(); ++l)
        for (size_t t = 0; t < T; ++t) {
            const size_t p = l * T + t;
            double x = 0, y = 0;
            for (int i : pm.section.triangles[t]) {
                x += pm.section.nodes[size_t(i)][0] / 3;
                y += pm.section.nodes[size_t(i)][1] / 3;
            }
            const double theta = std::atan2(y, x);
            const std::string& role = arr.faces[size_t(pm.section.region[t])].role;
            if (role == "stator" || role == "rotor") {
                md.nu[p] = 1 / (1000 * mu0);
            } else if (role == "magnet") {
                md.nu[p] = 1 / (1.05 * mu0);
                const long pole = std::lround((theta - rotation) / (pi / 2));
                const double m0 = (pole % 2 ? -1 : 1) * 1.2 / (1.05 * mu0);
                md.magnetization[p] = {m0 * std::cos(theta), m0 * std::sin(theta), 0};
            } else if (role == "slot") {
                const int k = int(std::floor((theta < 0 ? theta + 2 * pi : theta) / (pi / 6))) % 12;
                md.current[p] = {0, 0, 5e6 * pattern[k % 6]};
            }
        }
    return md;
}

std::map<std::string, double> roleAreas(const Arrangement& a) {
    std::map<std::string, double> m;
    for (const auto& f : a.faces) m[f.role] += f.area;
    return m;
}
std::map<std::string, double> meshAreas(const TriMesh2D& mesh, const Arrangement& a) {
    std::map<std::string, double> m;
    for (size_t t = 0; t < mesh.triangles.size(); ++t) {
        const auto &p = mesh.nodes[size_t(mesh.triangles[t][0])], &q = mesh.nodes[size_t(mesh.triangles[t][1])], &r = mesh.nodes[size_t(mesh.triangles[t][2])];
        m[a.faces[size_t(mesh.region[t])].role] += .5 * ((q[0] - p[0]) * (r[1] - p[1]) - (r[0] - p[0]) * (q[1] - p[1]));
    }
    return m;
}

// The sector's arrangement and mesh against the full section's; at each rotor position the sector model against its
// full model (exact) and against the full section meshed whole (the meshes differ).
void sectorMesh(int count, bool anti, double startDeg, const std::vector<int>& positions) {
    std::cout << "sector mesh: " << (anti ? "anti-periodic" : "periodic") << " 1/" << count << " of a 4-pole 12-slot section from " << startDeg << " deg\n";
    const SectionOutline full = machine();
    SectorSpec spec;
    spec.count = count;
    spec.anti = anti;
    spec.start = startDeg * pi / 180;
    const BandSpec band = machineBand();
    const Arrangement fa = buildArrangement(full, &band), sa = buildArrangement(sectorOutline(full, spec), &band);
    const auto fr = roleAreas(fa);
    auto sr = roleAreas(sa);
    double aerr = 0;
    for (const auto& [role, area] : fr) aerr = std::max(aerr, std::abs(sr[role] * count / area - 1));
    check(aerr < 1e-9, "arrangement: count x the sector's area per role", aerr, 1e-9);
    SectionMeshOptions opt;
    const SectionMesh fm = buildSectionMesh(fa, band, opt);
    opt.sector = spec;
    const SectionMesh sm = buildSectionMesh(sa, band, opt);
    auto smr = meshAreas(sm.mesh, sa), fmr = meshAreas(fm.mesh, fa);
    double merr = 0, ferr = 0;
    for (const auto& [role, area] : fr) {
        merr = std::max(merr, std::abs(smr[role] * count / area - 1));
        ferr = std::max(ferr, std::abs(fmr[role] / area - 1));
    }
    std::cout << "    sector mesh " << sm.mesh.nodes.size() << " nodes, " << sm.mesh.periodic.pairs.size() << " pairs, min angle " << sm.minAngleDeg
              << " deg; full mesh " << fm.mesh.nodes.size() << " nodes, min angle " << fm.minAngleDeg << " deg\n";
    // the chords of curved boundaries (deflection 1 um) leave the full mesh's areas off by about as much
    check(merr < 2 * ferr + 1e-5, "mesh: count x the sector's area per role (chords: about the full mesh's error)", merr, 2 * ferr + 1e-5);
    check(sm.minAngleDeg > opt.minAngleDeg - .5, "mesh: the refinement's smallest angle (the sides split alike)", sm.minAngleDeg, opt.minAngleDeg - .5);
    check(sm.steps == band.sectors / count && sm.slideRotor.size() == size_t(sm.steps) + 1 && sm.slideStator.size() == size_t(sm.steps) + 1,
          "band: a sector's steps, its nodes at both sides");
    for (int steps : positions) {
        const double rotation = 2 * pi / band.sectors * steps;
        const TriMesh2D rm = rotatedSection(sm, steps);
        const Full f = replicate(rm);
        const PrismMesh ms(rm, levels(1)), mf(f.mesh, levels(1)), mw(rotatedSection(fm, steps), levels(1));
        const PrismModel ps = machineModel(ms, sa, rotation), pf = machineModel(mf, sa, rotation), pw = machineModel(mw, fa, rotation);
        MagnetoOptions mo;
        mo.tolerance = 1e-11;
        mo.maxIterations = 5000;
        mo.gaugeSolution = true;
        const PrismResult rs = solvePrism(ps, mo), rf = solvePrism(pf, mo), rw = solvePrism(pw, mo);
        const double eFull = std::abs(rs.energy * count / rf.energy - 1), eWhole = std::abs(rs.energy * count / rw.energy - 1);
        const double cWhole = std::abs(rs.coenergy * count / rw.coenergy - 1);
        double bmax = 0, berr = 0;
        for (const Vec& b : rf.B) bmax = std::max(bmax, std::sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]));
        for (size_t t = 0; t < ms.sectionTriangles(); ++t)
            for (int i = 0; i < 3; ++i) berr = std::max(berr, std::abs(rs.B[t][size_t(i)] - rf.B[t][size_t(i)]));
        std::cout << "    rotor " << steps << " steps: " << rm.periodic.pairs.size() << " pairs, energy x count " << rs.energy * count << " J/m (full "
                  << rf.energy << ", whole " << rw.energy << ", co-energy " << rs.coenergy * count << " / " << rw.coenergy << ")\n";
        check(rs.converged && rf.converged && rw.converged, "converged");
        check(eFull < 1e-9, "energy: count x the sector's, its full model", eFull, 1e-9);
        check(berr < 1e-8 * bmax, "flux density on the first copy (/ max |B|)", berr / bmax, 1e-8);
        check(eWhole < 2e-3 && cWhole < 2e-3, "energy and co-energy: the section meshed whole", std::max(eWhole, cWhole), 2e-3);
    }
}

// ---- the quasi-static machine on a sector
// The full section of a sector section: its copies joined (the sliding circles of all of them in turn), copy m's faces
// m F + f but the band's.
SectionMesh replicateSection(const SectionMesh& s, int faces) {
    const Full f = replicate(s.mesh);
    SectionMesh o;
    o.mesh = f.mesh;
    o.band = s.band;
    o.bandFace = s.bandFace;
    o.slideLevel = s.slideLevel;
    o.firstStep = s.firstStep;
    o.steps = s.band.sectors;
    const int n = s.sector.count, Sc = s.steps;
    const size_t T0 = s.mesh.triangles.size();
    for (size_t t = 0; t < o.mesh.triangles.size(); ++t)
        if (o.mesh.region[t] != s.bandFace) o.mesh.region[t] += int(t / T0) * faces;
    o.slideRotor.resize(size_t(n * Sc));
    o.slideStator.resize(size_t(n * Sc));
    o.rotorSide.assign(o.mesh.nodes.size(), 0);
    for (int m = 0; m < n; ++m) {
        for (int j = 0; j < Sc; ++j) {
            o.slideRotor[size_t(m * Sc + j)] = f.node[size_t(m)][size_t(s.slideRotor[size_t(j)])];
            o.slideStator[size_t(m * Sc + j)] = f.node[size_t(m)][size_t(s.slideStator[size_t(j)])];
        }
        for (size_t q = 0; q < s.mesh.nodes.size(); ++q) o.rotorSide[size_t(f.node[size_t(m)][q])] = s.rotorSide[q];
    }
    return o;
}

// The materials of the machine section's faces: iron (linear or pure iron), radial magnets alternating by pole (poles
// about centre + 90 k), slots of the winding A, -C, B, -A, C, -B by their angle; the forces of three bodies (magnets,
// rotor iron, stator iron), with poleBodies a fourth: the odd poles' magnets.
struct MachineFaces {
    std::vector<MachineMaterial> materials;
    std::vector<int> body;
};
MachineFaces machineFaces(const Arrangement& arr, const BHCurve* iron, double centre = 0, bool poleBodies = false) {
    MachineFaces out;
    const int phase[6] = {0, 2, 1, 0, 2, 1};
    const double sign[6] = {1, -1, 1, -1, 1, -1};
    for (const auto& f : arr.faces) {
        MachineMaterial m;
        int b = -1;
        if (f.role == "stator" || f.role == "rotor") {
            m.mur = 1000;
            if (iron) m.bh = std::make_shared<const BHCurve>(*iron);
            b = f.role == "rotor" ? 1 : 2;
        } else if (f.role == "magnet") {
            m.mur = 1.05;
            const double c = centre * pi / 180;
            m.magnetization = [c](const std::array<double, 2>& x) -> std::array<double, 2> {
                const double theta = std::atan2(x[1], x[0]);
                const double m0 = (std::lround((theta - c) / (pi / 2)) % 2 ? -1 : 1) * 1.2 / (1.05 * mu0);
                return {m0 * std::cos(theta), m0 * std::sin(theta)};
            };
            b = poleBodies && std::lround((std::atan2(f.sample[1], f.sample[0]) - c) / (pi / 2)) % 2 ? 3 : 0;
        } else if (f.role == "slot") {
            double theta = std::atan2(f.sample[1], f.sample[0]);
            if (theta < 0) theta += 2 * pi;
            const int k = int(std::floor(theta / (pi / 6))) % 12;
            m.phase = phase[k % 6];
            m.phaseSign = sign[k % 6];
            m.turns = 10;
        }
        out.materials.push_back(m);
        out.body.push_back(b);
    }
    return out;
}

// poleBodies: magnets of +-45 deg about 45 + 90 k, touching each other, the odd poles a body of their own: the sector's
// sides run between two magnet bodies (a contact across the sides).
void sectorMachine(int count, bool anti, double startDeg, bool nonlinear, const std::vector<int>& cold, const std::vector<int>& sweep,
                   bool poleBodies = false) {
    std::cout << "machine on a sector: " << (anti ? "anti-periodic" : "periodic") << " 1/" << count << " from " << startDeg << " deg, "
              << (nonlinear ? "pure iron" : "linear") << (poleBodies ? ", touching magnets of two bodies" : "") << '\n';
    const double half = poleBodies ? 45 : 35, centre = poleBodies ? 45 : 0;
    SectorSpec spec;
    spec.count = count;
    spec.anti = anti;
    spec.start = startDeg * pi / 180;
    const BandSpec band = machineBand();
    const Arrangement sa = buildArrangement(sectorOutline(machine(half, centre), spec), &band);
    SectionMeshOptions opt;
    opt.sector = spec;
    const SectionMesh sm = buildSectionMesh(sa, band, opt);
    const int F = int(sa.faces.size());
    const SectionMesh fm = replicateSection(sm, F);
    const BHCurve curve = BHCurve::fromFunction(pureIronB);
    const MachineFaces faces = machineFaces(sa, nonlinear ? &curve : nullptr, centre, poleBodies);
    MachineModel ms, mf;
    ms.section = &sm;
    ms.levels = {0, .01};
    ms.materials = faces.materials;
    ms.faceBody = faces.body;
    ms.bodies = poleBodies ? 4 : 3;
    ms.virtualWork = true;
    mf = ms;
    mf.section = &fm;
    mf.materials.clear();
    mf.faceBody.clear();
    for (int m = 0; m < count; ++m)
        for (int f = 0; f < F; ++f) {
            MachineMaterial mat = faces.materials[size_t(f)];
            if (anti && m % 2) mat.phaseSign = -mat.phaseSign;
            mf.materials.push_back(mat);
            mf.faceBody.push_back(faces.body[size_t(f)]);
        }
    MagnetoOptions mo;
    mo.tolerance = 1e-11;
    mo.maxIterations = 5000;
    NewtonOptions nw;
    nw.tolerance = 1e-10;
    QuasiStaticMachine qs(ms, mo, nw), qf(mf, mo, nw);
    const double alpha = .4;
    MachineState st;
    st.phaseCurrentDensity = {5e6 * std::cos(alpha), 5e6 * std::cos(alpha - 2 * pi / 3), 5e6 * std::cos(alpha + 2 * pi / 3)};
    double terr = 0, eerr = 0, lerr = 0, verr = 0, ferr = 0, plane = 0, tmax = 0;
    int newtonS = 0, newtonF = 0, cgS = 0, cgF = 0;
    auto compare = [&](int steps, bool warm) {
        st.steps = steps;
        const MachineSolution a = qs.solve(st, warm), b = qf.solve(st, warm);
        check(a.converged && b.converged, "converged at step " + std::to_string(steps));
        newtonS += a.newtonIterations;
        newtonF += b.newtonIterations;
        cgS += a.iterations;
        cgF += b.iterations;
        tmax = std::max(tmax, std::abs(b.torque.total));
        terr = std::max(terr, std::abs(a.torque.total - b.torque.total));
        eerr = std::max({eerr, std::abs(a.coenergy / b.coenergy - 1), std::abs(a.energy / b.energy - 1)});
        for (size_t k = 0; k < 3; ++k) {
            lerr = std::max(lerr, std::abs(a.phaseLinkage[k] - b.phaseLinkage[k]) / std::abs(b.phaseLinkage[k]));
            lerr = std::max(lerr, std::abs(a.fluxLinkage[k] - b.fluxLinkage[k]) / std::abs(b.fluxLinkage[k]));
        }
        verr = std::max(verr, std::abs(a.virtualWork[0].torque[2] - b.virtualWork[0].torque[2]));
        for (size_t k = 0; k < a.bodyForces.size(); ++k) {
            ferr = std::max(ferr, std::abs(a.bodyForces[k].torque[2] - b.bodyForces[k].torque[2]) / b.bodyForces[k].scale);
            plane = std::max(plane, std::hypot(b.bodyForces[k].force[0], b.bodyForces[k].force[1]) / b.bodyForces[k].scale);
        }
        std::cout << "    step " << steps << (warm ? " warm" : " cold") << ": torque " << a.torque.total << " (full " << b.torque.total << "), VW "
                  << a.virtualWork[0].torque[2] << ", magnets " << a.bodyForces[0].torque[2] << " N m, psi_A " << a.fluxLinkage[0] << " Wb"
                  << (nonlinear ? ", Newton " + std::to_string(a.newtonIterations) + " / " + std::to_string(b.newtonIterations) : "") << '\n';
    };
    for (int steps : cold) compare(steps, false);
    for (int steps : sweep) compare(steps, true);
    std::cout << "    iterations: sector CG " << cgS << ", Newton " << newtonS << "; full CG " << cgF << ", Newton " << newtonF << '\n';
    const double lim = nonlinear ? 1e-7 : 1e-8;
    check(terr < lim * tmax, "Arkkio torque: the sector's times count (/ max |T|)", terr / tmax, lim);
    check(eerr < lim, "energy and co-energy", eerr, lim);
    check(lerr < lim, "phase linkages and flux linkages", lerr, lim);
    check(verr < lim * tmax, "rigid-rotor virtual work torque (/ max |T|)", verr / tmax, lim);
    check(ferr < lim, "body torques (/ their scale)", ferr, lim);
    check(plane < 1e-9, "full model: the in-plane force on a body with its copies vanishes (/ scale)", plane, 1e-9);
    check(newtonS <= newtonF + int(sweep.size()), "warm starts across whole sectors: Newton iterations as the full model's", double(newtonS), double(newtonF));
}
} // namespace

int main() {
    try {
        pairChecks();
        compare({"periodic quarter, annulus, z-invariant, linear", 4, false, .01, 1, true, false, false});
        compare({"anti-periodic quarter around the axis, z-invariant, linear", 4, true, 0, 1, true, false, false});
        compare({"periodic third around the axis, 3D, natural ends, linear", 3, false, 0, 3, false, false, true});
        compare({"anti-periodic sixth, annulus, 3D, natural ends, B-H curve", 6, true, .01, 3, false, true, true});
        compare({"anti-periodic half around the axis, z-invariant, B-H curve", 2, true, 0, 1, true, true, false});
        sectorMesh(4, true, 7.5, {0, 5, 71, 77});
        sectorMesh(2, false, 0, {0, 13, 157});
        sectorMesh(2, false, 90, {0, 13}); // the copy side at -90 degrees: atan2 near -pi relative to the start
        sectorMachine(4, true, 7.5, false, {0, 5, 71, -3, 149}, {68, 69, 70, 71, 72, 73, 74, 75});
        sectorMachine(4, true, 7.5, true, {77}, {70, 71, 72, 73});
        sectorMachine(2, false, 0, false, {0, 13, 157, -20}, {142, 143, 144, 145});
        sectorMachine(2, false, 0, false, {0, 13, 157}, {}, true);
    } catch (const std::exception& e) {
        std::cout << "  FAIL exception: " << e.what() << '\n';
        ++failures;
    }
    std::cout << (failures ? "FAILED " : "all passed ") << failures << '\n';
    return failures ? 1 : 0;
}
