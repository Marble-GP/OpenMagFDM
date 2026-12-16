// Gates for the section mesher with the structured air-gap band and its rotation: mesh validity and
// area, the band layout, the analytic torque on a magnet in a uniform field, and rotation invariance.
#include "section_mesh.h"
#include <algorithm>
#include <cmath>
#include <iostream>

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

// Disc (rotor, r < 10 mm) | band 10..10.5 mm | ring 10.5..20 mm | air in a 60 mm box. The band's outer
// circle is cut at off-grid angles (like slot corners) to exercise the snapping.
Arrangement rig(const std::string& ringRole) {
    const double mm = 1e-3;
    Arrangement a;
    auto vertex = [&](double x, double y) { a.vertices.push_back({x * mm, y * mm}); return int(a.vertices.size() - 1); };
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
    const int c0 = vertex(-30, -30), c1 = vertex(30, -30), c2 = vertex(30, 30), c3 = vertex(-30, 30);
    const int corners[5] = {c0, c1, c2, c3, c0};
    for (int k = 0; k < 4; ++k) {
        Arrangement::Edge e;
        e.a = corners[k];
        e.b = corners[k + 1];
        e.points = {a.vertices[size_t(e.a)], a.vertices[size_t(e.b)]};
        a.edges.push_back(e);
    }
    const int vin = vertex(10, 0), vring = vertex(20, 0);
    arc(vin, vin, 10, 0, 2 * pi);
    arc(vring, vring, 20, 0, 2 * pi);
    const double cut[4] = {0, 47.3 * pi / 180, 133.1 * pi / 180, 251.9 * pi / 180};
    int vo[4];
    for (int k = 0; k < 4; ++k) vo[k] = vertex(10.5 * std::cos(cut[k]), 10.5 * std::sin(cut[k]));
    for (int k = 0; k < 4; ++k) arc(vo[k], vo[(k + 1) % 4], 10.5, cut[k], k == 3 ? 2 * pi : cut[k + 1]);
    auto face = [&](const std::string& role, int part, double x, double y, double area) {
        a.faces.push_back({role, part, {x * mm, y * mm}, area * mm * mm});
    };
    face("magnet", 0, 5, 1, pi * 100);
    face("band", -1, 10.25, .1, pi * (10.5 * 10.5 - 100));
    face(ringRole, 1, 15, .5, pi * (400 - 10.5 * 10.5));
    face("air", -1, 25, 25, 3600 - pi * 400);
    return a;
}

struct Solved {
    double torque = 0, torqueScale = 0, energy = 0;
    int iterations = 0;
    bool converged = false;
};
// z-invariant, 2 layers of 10 mm: magnet M (angle phi + rotor turn) in the disc, ring reluctivity nuRing,
// external uniform field B0 along y through the Dirichlet walls.
Solved solve(const SectionMesh& sm, int steps, double M, double nuRing, double B0) {
    const TriMesh2D s = rotatedSection(sm, steps);
    const double phi = 2 * pi / sm.band.sectors * steps;
    PrismMesh mesh(s, {0, .005, .01});
    PrismModel model;
    model.mesh = &mesh;
    const size_t T = mesh.sectionTriangles();
    for (size_t p = 0; p < mesh.prisms(); ++p) {
        const int f = s.region[p % T];
        model.nu.push_back(f == 2 ? nuRing : 1 / mu0);
        model.magnetization.push_back(f == 0 ? Vec{M * std::cos(phi), M * std::sin(phi), 0} : Vec{0, 0, 0});
    }
    if (B0 != 0) model.boundaryPotential = [&](const Vec& x) { return Vec{.5 * B0 * x[2], 0, -.5 * B0 * x[0]}; };
    MagnetoOptions opt;
    opt.tolerance = 1e-10;
    const auto r = solvePrism(model, opt);
    Solved out;
    out.converged = r.converged;
    out.iterations = r.iterations;
    out.energy = r.energy;
    const double w = sm.band.rOuter - sm.band.rInner;
    forEachQuadraturePoint(mesh, r.a, [&](size_t p) { return s.region[p % T] == sm.bandFace; },
                           [&](size_t, const Vec& x, double wt, const Vec& B) {
                               const double rr = std::hypot(x[0], x[1]), c = x[0] / rr, sn = x[1] / rr;
                               const double Br = c * B[0] + sn * B[1], Bt = -sn * B[0] + c * B[1];
                               out.torque += wt * rr * Br * Bt / (mu0 * w);
                               out.torqueScale += wt * rr * std::abs(Br * Bt) / (mu0 * w);
                           });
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
        std::cout << "section mesh with a structured band (360 sectors, 4 layers)\n";
        const Arrangement arr = rig("stator");
        const SectionMesh sm = buildSectionMesh(arr, band, so);
        std::cout << "    " << sm.mesh.nodes.size() << " nodes, " << sm.cdtTriangles << " CDT + " << sm.bandTriangles << " band triangles\n";
        check(sm.bandTriangles == size_t(2 * band.sectors * band.layers), "band has 2 triangles per cell");
        check(sm.minAngleDeg > 20, "smallest angle outside the band [deg]", sm.minAngleDeg, 20);
        std::vector<double> area(arr.faces.size(), 0.0);
        for (size_t t = 0; t < sm.mesh.triangles.size(); ++t) {
            const auto &a = sm.mesh.nodes[size_t(sm.mesh.triangles[t][0])], &b = sm.mesh.nodes[size_t(sm.mesh.triangles[t][1])],
                       &c = sm.mesh.nodes[size_t(sm.mesh.triangles[t][2])];
            area[size_t(sm.mesh.region[t])] += .5 * ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]));
        }
        double worst = 0;
        for (size_t f = 0; f < arr.faces.size(); ++f) worst = std::max(worst, std::abs(area[f] / arr.faces[f].area - 1));
        check(worst < 2e-4, "face areas match the exact areas", worst, 2e-4);
        bool snapped = true;
        for (const auto& v : arr.vertices) {
            if (std::abs(std::hypot(v[0], v[1]) - band.rOuter) > 1e-9) continue;
            bool found = false;
            for (const auto& n : sm.mesh.nodes) found = found || (n[0] == v[0] && n[1] == v[1]);
            snapped = snapped && found;
        }
        check(snapped, "off-grid vertices on the band circle are band nodes");

        for (int steps : {0, 37}) {
            const TriMesh2D r = rotatedSection(sm, steps);
            double minArea = 1e300, total = 0;
            for (const auto& t : r.triangles) {
                const auto &a = r.nodes[size_t(t[0])], &b = r.nodes[size_t(t[1])], &c = r.nodes[size_t(t[2])];
                const double A = .5 * ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]));
                minArea = std::min(minArea, A);
                total += A;
            }
            const TriEdges e = triangleEdges(r); // throws on a non-manifold edge
            size_t boundary = 0;
            for (auto b : e.boundaryEdge) boundary += b;
            size_t boxEdges = 0;
            for (size_t k = 0; k < e.edges.size(); ++k)
                if (e.boundaryEdge[k]) {
                    const auto& p = r.nodes[size_t(e.edges[k][0])];
                    boxEdges += (std::abs(std::abs(p[0]) - .03) < 1e-12 || std::abs(std::abs(p[1]) - .03) < 1e-12);
                }
            check(minArea > 0 && r.nodes.size() == sm.mesh.nodes.size() - size_t(band.sectors) && boundary == boxEdges,
                  "rotated by " + std::to_string(steps) + " steps: conforming, positive, boundary only on the box");
            check(std::abs(total - .06 * .06) < 1e-12, "rotated section covers the box", std::abs(total - .06 * .06), 1e-12);
        }

        // Curved outer boundary: a circle of radius 20 mm (closed curves have a single vertex). The interior
        // is seeded to the size field, and nothing is meshed outside the circle.
        {
            std::cout << "circular outer boundary\n";
            Arrangement c;
            for (double r : {10.0, 10.5, 20.0}) {
                c.vertices.push_back({r * 1e-3, 0});
                Arrangement::Edge e;
                e.a = e.b = int(c.vertices.size() - 1);
                const int n = int(std::ceil(2 * pi * r / 0.005));
                for (int k = 0; k <= n; ++k) e.points.push_back({r * std::cos(2 * pi * k / n) * 1e-3, r * std::sin(2 * pi * k / n) * 1e-3});
                e.points.front() = e.points.back() = c.vertices.back();
                c.edges.push_back(e);
            }
            c.faces.push_back({"air", -1, {5e-3, 1e-4}, pi * 1e-4});
            c.faces.push_back({"band", -1, {10.25e-3, 1e-4}, pi * (10.5 * 10.5 - 100) * 1e-6});
            c.faces.push_back({"air", -1, {15e-3, 1e-4}, pi * (400 - 10.5 * 10.5) * 1e-6});
            const SectionMesh cm = buildSectionMesh(c, band, so);
            std::vector<uint8_t> used(cm.mesh.nodes.size(), 0);
            std::vector<double> carea(c.faces.size(), 0.0);
            double longest = 0;
            for (size_t t = 0; t < cm.mesh.triangles.size(); ++t) {
                const auto& v = cm.mesh.triangles[t];
                for (int k = 0; k < 3; ++k) {
                    used[size_t(v[size_t(k)])] = 1;
                    const auto &p = cm.mesh.nodes[size_t(v[size_t(k)])], &q = cm.mesh.nodes[size_t(v[size_t((k + 1) % 3)])];
                    longest = std::max(longest, std::hypot(q[0] - p[0], q[1] - p[1]));
                }
                const auto &a = cm.mesh.nodes[size_t(v[0])], &b = cm.mesh.nodes[size_t(v[1])], &d = cm.mesh.nodes[size_t(v[2])];
                carea[size_t(cm.mesh.region[t])] += .5 * ((b[0] - a[0]) * (d[1] - a[1]) - (d[0] - a[0]) * (b[1] - a[1]));
            }
            double cworst = 0;
            for (size_t f = 0; f < c.faces.size(); ++f) cworst = std::max(cworst, std::abs(carea[f] / c.faces[f].area - 1));
            const TriEdges ce = triangleEdges(rotatedSection(cm, 0));
            const TriMesh2D cr = rotatedSection(cm, 0);
            double rIn = 1e300;
            for (size_t k = 0; k < ce.edges.size(); ++k)
                if (ce.boundaryEdge[k]) rIn = std::min(rIn, std::hypot(cr.nodes[size_t(ce.edges[k][0])][0], cr.nodes[size_t(ce.edges[k][0])][1]));
            std::cout << "    " << cm.mesh.nodes.size() << " nodes, " << cm.cdtTriangles << " CDT triangles, longest edge " << longest * 1e3 << " mm\n";
            check(std::all_of(used.begin(), used.end(), [](uint8_t u) { return u != 0; }), "every node belongs to a triangle");
            check(cworst < 2e-4, "face areas match the exact areas", cworst, 2e-4);
            check(longest < 1.5 * so.maxSize, "the interior is meshed to the size field (longest edge / max size)", longest / so.maxSize, 1.5);
            check(rIn > 20e-3 * (1 - 1e-6), "the only boundary is the outer circle");
        }

        // Per-face size rules: the disc (face 0) at most 0.4 mm inside, the ring's (face 2) boundary at 0.3 mm growing by
        // (growth - 1) per unit distance; a rule finer than the band step on the band circle must leave the circle whole.
        {
            std::cout << "per-face size rules\n";
            const Arrangement arr = rig("stator");
            const SectionMesh plain = buildSectionMesh(arr, band, so);
            SectionMeshOptions zero = so;
            zero.faceMaxSize.assign(arr.faces.size(), 0.0);
            zero.faceEdgeSize.assign(arr.faces.size(), 0.0);
            const SectionMesh same = buildSectionMesh(arr, band, zero);
            check(same.mesh.nodes == plain.mesh.nodes && same.mesh.triangles == plain.mesh.triangles, "zero rules leave the mesh unchanged");
            SectionMeshOptions ro = so;
            ro.faceMaxSize = {0.4e-3};
            ro.faceEdgeSize = {0, 0, 0.3e-3, 0};
            const SectionMesh rm = buildSectionMesh(arr, band, ro);
            double inside = 0, nearEdge = 0, onCircle = 0;
            std::vector<double> rarea(arr.faces.size(), 0.0);
            for (size_t t = 0; t < rm.cdtTriangles; ++t) {
                const auto& v = rm.mesh.triangles[t];
                double longest = 0, cx = 0, cy = 0;
                for (int k = 0; k < 3; ++k) {
                    const auto &p = rm.mesh.nodes[size_t(v[size_t(k)])], &q = rm.mesh.nodes[size_t(v[size_t((k + 1) % 3)])];
                    const double len = std::hypot(q[0] - p[0], q[1] - p[1]);
                    longest = std::max(longest, len);
                    cx += p[0] / 3;
                    cy += p[1] / 3;
                    if (std::abs(std::hypot(p[0], p[1]) - 20e-3) < 1e-9 && std::abs(std::hypot(q[0], q[1]) - 20e-3) < 1e-9) onCircle = std::max(onCircle, len / 0.3e-3);
                }
                const double d = std::abs(std::hypot(cx, cy) - 20e-3); // to the ring's outer circle
                if (rm.mesh.region[t] == 0) inside = std::max(inside, longest / 0.4e-3);
                if (d < 3e-3) nearEdge = std::max(nearEdge, longest / (0.3e-3 + (ro.growth - 1) * d));
                const auto &a = rm.mesh.nodes[size_t(v[0])], &b = rm.mesh.nodes[size_t(v[1])], &c = rm.mesh.nodes[size_t(v[2])];
                rarea[size_t(rm.mesh.region[t])] += .5 * ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]));
            }
            double rworst = 0;
            for (size_t f = 0; f < arr.faces.size(); ++f)
                if (int(f) != rm.bandFace) rworst = std::max(rworst, std::abs(rarea[f] / arr.faces[f].area - 1));
            std::cout << "    " << plain.mesh.nodes.size() << " nodes without rules, " << rm.mesh.nodes.size() << " with\n";
            check(inside <= 1 + 1e-9, "face max size: longest edge inside the disc / 0.4 mm", inside, 1);
            check(onCircle <= 1 + 1e-6, "face edge size: boundary segments on the ring's outer circle / 0.3 mm", onCircle, 1);
            check(nearEdge <= 1.02, "face edge size: longest edge near the circle / (0.3 mm + (growth - 1) distance)", nearEdge, 1.02);
            check(rworst < 2e-4 && rm.minAngleDeg > 20, "face areas exact and angles above 20 deg with rules", rworst, 2e-4);
            SectionMeshOptions fine = so;
            fine.faceEdgeSize = {0.02e-3}; // the disc's boundary is the band's inner circle (step 0.17 mm)
            bool whole = true;
            try {
                buildSectionMesh(arr, band, fine);
            } catch (const std::exception& e) {
                whole = false;
                std::cout << "    " << e.what() << '\n';
            }
            check(whole, "a rule finer than the band step next to the band leaves the band circles whole");
        }

        // Analytic torque: magnet (mu_r = 1) in a uniform field, everything air: T = M V B0 cos(phi).
        std::cout << "torque on a magnetised disc in a uniform field (all air)\n";
        const SectionMesh air = buildSectionMesh(rig("air"), band, so);
        const double M = 8e5, B0 = .3, V = pi * 1e-4 * .01;
        for (int steps : {0, 30, 75}) {
            const Solved s = solve(air, steps, M, 1 / mu0, B0);
            const double exact = M * V * B0 * std::cos(2 * pi / band.sectors * steps);
            const double err = std::abs(s.torque - exact) / (M * V * B0);
            std::cout << "    rotor " << steps << " steps: torque " << s.torque << " N*m, exact " << exact << ", " << s.iterations << " iterations\n";
            check(s.converged && err < 5e-3, "Arkkio torque at " + std::to_string(steps) + " steps (error / M V B0)", err, 5e-3);
        }

        // Rotation invariance: magnet inside a smooth iron ring, no external field.
        std::cout << "magnet in a smooth iron ring: no torque, energy independent of the rotor angle\n";
        const Solved s0 = solve(sm, 0, M, 1 / (1000 * mu0), 0);
        for (int steps : {0, 13, 61}) {
            const Solved s = solve(sm, steps, M, 1 / (1000 * mu0), 0);
            check(s.converged && std::abs(s.torque) < 2e-3 * s.torqueScale, "torque at " + std::to_string(steps) + " steps (/ scale)",
                  std::abs(s.torque) / s.torqueScale, 2e-3);
            check(std::abs(s.energy / s0.energy - 1) < 1e-3, "energy at " + std::to_string(steps) + " steps (relative change)",
                  std::abs(s.energy / s0.energy - 1), 1e-3);
        }
    } catch (const std::exception& e) {
        std::cout << "  FAIL exception: " << e.what() << '\n';
        ++failures;
    }
    std::cout << (failures ? "FAILED " : "all passed ") << failures << '\n';
    return failures ? 1 : 0;
}
