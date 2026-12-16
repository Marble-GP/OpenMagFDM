// Gates for periodic and anti-periodic sectors (TriMesh2D::periodic): a sector model against the full model made of
// its copies turned about the axis (sources turned with them and, anti-periodic, of alternating sign). The full
// model's solution has the symmetry, so on the first copy it equals the sector's: edge values of the gauged solution,
// flux densities, energy and co-energy (n times the sector's), winding linkages. Annular sectors and sectors around
// the axis, z-invariant and 3D (natural ends, a source with a divergence, a magnet magnetised along z), linear and
// with a B-H curve. Also the checks of the side pairs.
#include "prism.h"
#include "bh.h"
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
    // gauged edge values of every sector edge (the copy side's on the next copy's master side)
    std::map<std::pair<int, int>, size_t> fullEdge;
    for (size_t e = 0; e < mf.topology.edges.size(); ++e) fullEdge[{mf.topology.edges[e][0], mf.topology.edges[e][1]}] = e;
    const size_t Es = ms.topology.edges.size(), Ef = mf.topology.edges.size(), Ns = ms.sectionNodes(), Nf = mf.sectionNodes();
    double amax = 0, aerr = 0;
    for (double v : rf.a) amax = std::max(amax, std::abs(v));
    for (size_t lev = 0; lev < ms.z.size(); ++lev)
        for (size_t e = 0; e < Es; ++e) {
            const int a = f.node[0][size_t(ms.topology.edges[e][0])], b = f.node[0][size_t(ms.topology.edges[e][1])];
            const size_t fe = fullEdge.at({std::min(a, b), std::max(a, b)});
            aerr = std::max(aerr, std::abs(rs.a[lev * Es + e] - (a < b ? 1 : -1) * rf.a[lev * Ef + fe]));
        }
    for (size_t l = 0; l < ms.layers(); ++l)
        for (size_t n = 0; n < Ns; ++n)
            aerr = std::max(aerr, std::abs(rs.a[ms.horizontalEdges() + l * Ns + n] - rf.a[mf.horizontalEdges() + l * Nf + size_t(f.node[0][n])]));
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
} // namespace

int main() {
    try {
        pairChecks();
        compare({"periodic quarter, annulus, z-invariant, linear", 4, false, .01, 1, true, false, false});
        compare({"anti-periodic quarter around the axis, z-invariant, linear", 4, true, 0, 1, true, false, false});
        compare({"periodic third around the axis, 3D, natural ends, linear", 3, false, 0, 3, false, false, true});
        compare({"anti-periodic sixth, annulus, 3D, natural ends, B-H curve", 6, true, .01, 3, false, true, true});
        compare({"anti-periodic half around the axis, z-invariant, B-H curve", 2, true, 0, 1, true, true, false});
    } catch (const std::exception& e) {
        std::cout << "  FAIL exception: " << e.what() << '\n';
        ++failures;
    }
    std::cout << (failures ? "FAILED " : "all passed ") << failures << '\n';
    return failures ? 1 : 0;
}
