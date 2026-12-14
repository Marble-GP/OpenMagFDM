#include "section_mesh.h"
#include <CDT.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <unordered_set>

namespace omfdm::d3 {
namespace {
using P2 = std::array<double, 2>;
const double kPi = 3.14159265358979323846;
double norm(const P2& p) { return std::hypot(p[0], p[1]); }
double segmentDistance(const P2& p, const P2& a, const P2& b) {
    const double ux = b[0] - a[0], uy = b[1] - a[1], L2 = ux * ux + uy * uy;
    double t = L2 > 0 ? ((p[0] - a[0]) * ux + (p[1] - a[1]) * uy) / L2 : 0;
    t = std::clamp(t, 0.0, 1.0);
    return std::hypot(p[0] - a[0] - t * ux, p[1] - a[1] - t * uy);
}
double cross(const P2& o, const P2& a, const P2& b) { return (a[0] - o[0]) * (b[1] - o[1]) - (b[0] - o[0]) * (a[1] - o[1]); }
double minAngle(const P2& a, const P2& b, const P2& c) {
    auto ang = [](const P2& o, const P2& p, const P2& q) {
        const double ux = p[0] - o[0], uy = p[1] - o[1], vx = q[0] - o[0], vy = q[1] - o[1];
        return std::atan2(std::abs(ux * vy - uy * vx), ux * vx + uy * vy);
    };
    return std::min({ang(a, b, c), ang(b, c, a), ang(c, a, b)}) * 180 / kPi;
}
uint64_t key(int a, int b) { return (uint64_t(uint32_t(std::min(a, b))) << 32) | uint32_t(std::max(a, b)); }

// Uniform grid of segments for the seed-to-constraint distance test.
struct SegmentGrid {
    double x0 = 0, y0 = 0, cell = 1;
    int nx = 1, ny = 1;
    std::vector<std::vector<int>> bins;
    const std::vector<P2>* pts = nullptr;
    const std::vector<std::pair<int, int>>* segs = nullptr;
    SegmentGrid(const std::vector<P2>& p, const std::vector<std::pair<int, int>>& s, double c) : cell(c), pts(&p), segs(&s) {
        double x1 = -1e300, y1 = -1e300;
        x0 = y0 = 1e300;
        for (const P2& q : p) { x0 = std::min(x0, q[0]); y0 = std::min(y0, q[1]); x1 = std::max(x1, q[0]); y1 = std::max(y1, q[1]); }
        nx = std::max(1, int((x1 - x0) / cell) + 1);
        ny = std::max(1, int((y1 - y0) / cell) + 1);
        bins.resize(size_t(nx) * size_t(ny));
        for (size_t k = 0; k < s.size(); ++k) {
            const P2 &a = p[size_t(s[k].first)], &b = p[size_t(s[k].second)];
            const int i0 = ix(std::min(a[0], b[0])), i1 = ix(std::max(a[0], b[0]));
            const int j0 = iy(std::min(a[1], b[1])), j1 = iy(std::max(a[1], b[1]));
            for (int j = j0; j <= j1; ++j)
                for (int i = i0; i <= i1; ++i) bins[size_t(j) * size_t(nx) + size_t(i)].push_back(int(k));
        }
    }
    int ix(double x) const { return std::clamp(int((x - x0) / cell), 0, nx - 1); }
    int iy(double y) const { return std::clamp(int((y - y0) / cell), 0, ny - 1); }
    bool near(const P2& q, double r) const {
        for (int j = iy(q[1] - r); j <= iy(q[1] + r); ++j)
            for (int i = ix(q[0] - r); i <= ix(q[0] + r); ++i)
                for (int k : bins[size_t(j) * size_t(nx) + size_t(i)]) {
                    const auto& s = (*segs)[size_t(k)];
                    if (segmentDistance(q, (*pts)[size_t(s.first)], (*pts)[size_t(s.second)]) < r) return true;
                }
        return false;
    }
};
} // namespace

Arrangement readArrangement(const fs::path& path, double scale) {
    const Json j = readJson(path);
    require(scale > 0, "Invalid arrangement scale");
    Arrangement a;
    for (const auto& v : j.at("vertices")) a.vertices.push_back({v.at(0).get<double>() * scale, v.at(1).get<double>() * scale});
    for (const auto& e : j.at("edges")) {
        Arrangement::Edge x;
        x.a = e.at("v").at(0).get<int>();
        x.b = e.at("v").at(1).get<int>();
        require(x.a >= 0 && x.b >= 0 && size_t(x.a) < a.vertices.size() && size_t(x.b) < a.vertices.size(), "Arrangement edge with an invalid vertex");
        for (const auto& p : e.at("points")) x.points.push_back({p.at(0).get<double>() * scale, p.at(1).get<double>() * scale});
        require(x.points.size() >= 2, "Arrangement edge with fewer than two points");
        x.points.front() = a.vertices[size_t(x.a)];
        x.points.back() = a.vertices[size_t(x.b)];
        a.edges.push_back(std::move(x));
    }
    for (const auto& f : j.at("faces")) {
        Arrangement::Face x;
        x.role = f.at("role").get<std::string>();
        x.part = f.value("part", -1);
        x.sample = {f.at("sample").at(0).get<double>() * scale, f.at("sample").at(1).get<double>() * scale};
        x.area = f.value("area", 0.0) * scale * scale;
        a.faces.push_back(x);
    }
    if (j.contains("parts")) a.parts = j.at("parts");
    return a;
}

SectionMesh buildSectionMesh(const Arrangement& arr, const BandSpec& band, const SectionMeshOptions& opt) {
    require(band.layers >= 2 && band.sectors >= 12 && band.rInner > 0 && band.rOuter > band.rInner, "Invalid band (layers >= 2, sectors >= 12, 0 < rInner < rOuter)");
    SectionMesh out;
    out.band = band;
    const int S = band.sectors, Lb = band.layers;
    const double step = 2 * kPi / S;
    const double gap = opt.gapSize > 0 ? opt.gapSize : band.rOuter * step;
    const double hmax = opt.maxSize > 0 ? opt.maxSize : 16 * gap;
    require(opt.growth >= 1 && hmax >= gap, "Invalid section mesh sizes");
    const double tolR = 1e-6 * band.rOuter;
    auto size = [&](const P2& p) {
        const double r = norm(p);
        const double d = r < band.rInner ? band.rInner - r : (r > band.rOuter ? r - band.rOuter : 0);
        return std::min(hmax, gap + (opt.growth - 1) * d);
    };
    for (size_t f = 0; f < arr.faces.size(); ++f)
        if (arr.faces[f].role == "band") {
            require(out.bandFace < 0, "Arrangement has two band faces");
            out.bandFace = int(f);
        }
    require(out.bandFace >= 0, "Arrangement has no band face");

    // Band nodes on the two circles; arrangement vertices on them take the nearest node.
    std::vector<P2> pts;
    std::vector<int> innerId(static_cast<size_t>(S)), outerId(static_cast<size_t>(S)), vertexId(arr.vertices.size(), -1);
    for (int j = 0; j < S; ++j) { innerId[size_t(j)] = int(pts.size()); pts.push_back({band.rInner * std::cos(j * step), band.rInner * std::sin(j * step)}); }
    for (int j = 0; j < S; ++j) { outerId[size_t(j)] = int(pts.size()); pts.push_back({band.rOuter * std::cos(j * step), band.rOuter * std::sin(j * step)}); }
    std::vector<int> innerTaken(static_cast<size_t>(S), -1), outerTaken(static_cast<size_t>(S), -1);
    for (size_t v = 0; v < arr.vertices.size(); ++v) {
        const P2& q = arr.vertices[v];
        const double r = norm(q);
        for (int c = 0; c < 2; ++c) {
            const double R = c ? band.rOuter : band.rInner;
            if (std::abs(r - R) > tolR) continue;
            double t = std::atan2(q[1], q[0]) / step;
            int j = int(std::lround(t));
            j = ((j % S) + S) % S;
            auto& taken = c ? outerTaken : innerTaken;
            require(taken[size_t(j)] < 0, "Two arrangement vertices take the same band node: raise the band sectors");
            taken[size_t(j)] = int(v);
            const int id = (c ? outerId : innerId)[size_t(j)];
            pts[size_t(id)] = q;
            vertexId[v] = id;
        }
        if (vertexId[v] < 0) {
            require(r < band.rInner - tolR || r > band.rOuter + tolR, "Arrangement vertex inside the band");
            vertexId[v] = int(pts.size());
            pts.push_back(q);
        }
    }
    for (int c = 0; c < 2; ++c) // snapped nodes keep their order around the circle
        for (int j = 0; j < S; ++j) {
            const auto& ids = c ? outerId : innerId;
            const P2 &a = pts[size_t(ids[size_t(j)])], &b = pts[size_t(ids[size_t((j + 1) % S)])];
            require(a[0] * b[1] - a[1] * b[0] > 0.2 * step * norm(a) * norm(b), "Band circle nodes out of order after snapping: raise the band sectors");
        }

    // Constraints: band circles, and every other arrangement edge resampled to the local size.
    std::vector<std::pair<int, int>> cons;
    for (int j = 0; j < S; ++j) {
        cons.emplace_back(innerId[size_t(j)], innerId[size_t((j + 1) % S)]);
        cons.emplace_back(outerId[size_t(j)], outerId[size_t((j + 1) % S)]);
    }
    for (const auto& e : arr.edges) {
        bool onCircle[2] = {true, true};
        for (const P2& p : e.points) {
            onCircle[0] = onCircle[0] && std::abs(norm(p) - band.rInner) <= tolR;
            onCircle[1] = onCircle[1] && std::abs(norm(p) - band.rOuter) <= tolR;
        }
        if (onCircle[0] || onCircle[1]) continue; // replaced by the band nodes
        const auto& P = e.points;
        // cumulative integral of ds / h; on curved stretches h also keeps the chord within the deflection
        // (chord length sqrt(8 R deflection), curvature 1/R from the turning angle of the fine polyline)
        std::vector<double> c(P.size(), 0.0), len(P.size(), 0.0);
        for (size_t i = 1; i < P.size(); ++i) len[i] = std::hypot(P[i][0] - P[i - 1][0], P[i][1] - P[i - 1][1]);
        auto turning = [&](size_t i) { // curvature at fine vertex i (0 at the ends)
            if (i == 0 || i + 1 >= P.size() || len[i] <= 0 || len[i + 1] <= 0) return 0.0;
            const double ux = P[i][0] - P[i - 1][0], uy = P[i][1] - P[i - 1][1], vx = P[i + 1][0] - P[i][0], vy = P[i + 1][1] - P[i][1];
            return std::abs(std::atan2(ux * vy - uy * vx, ux * vx + uy * vy)) / (.5 * (len[i] + len[i + 1]));
        };
        for (size_t i = 1; i < P.size(); ++i) {
            const P2 m{.5 * (P[i][0] + P[i - 1][0]), .5 * (P[i][1] + P[i - 1][1])};
            double h = size(m);
            const double kappa = std::max(turning(i - 1), turning(i));
            if (kappa > 0 && opt.deflection > 0) h = std::min(h, std::sqrt(8 * opt.deflection / kappa));
            c[i] = c[i - 1] + len[i] / h;
        }
        const int n = std::max(e.a == e.b ? 3 : 1, int(std::ceil(c.back() - 1e-9)));
        int prev = vertexId[size_t(e.a)];
        size_t seg = 1;
        for (int k = 1; k < n; ++k) {
            const double target = c.back() * k / n;
            while (seg + 1 < P.size() && c[seg] < target) ++seg;
            const double t = (target - c[seg - 1]) / std::max(c[seg] - c[seg - 1], 1e-300);
            const int id = int(pts.size());
            pts.push_back({P[seg - 1][0] + t * (P[seg][0] - P[seg - 1][0]), P[seg - 1][1] + t * (P[seg][1] - P[seg - 1][1])});
            cons.emplace_back(prev, id);
            prev = id;
        }
        cons.emplace_back(prev, vertexId[size_t(e.b)]);
    }

    // Interior seeds: rings around the band with the local size, kept away from the constraints.
    {
        // bounding box of the whole arrangement (a closed curve has a single vertex, so the edge points count)
        double x0 = 1e300, y0 = 1e300, x1 = -1e300, y1 = -1e300;
        auto extend = [&](const P2& q) { x0 = std::min(x0, q[0]); y0 = std::min(y0, q[1]); x1 = std::max(x1, q[0]); y1 = std::max(y1, q[1]); };
        for (const P2& q : arr.vertices) extend(q);
        for (const auto& e : arr.edges)
            for (const P2& q : e.points) extend(q);
        const double rMax = std::max({std::hypot(x0, y0), std::hypot(x1, y0), std::hypot(x0, y1), std::hypot(x1, y1)});
        const SegmentGrid grid(pts, cons, 2 * gap);
        auto ring = [&](double r, int k) {
            const double h = size({r, 0});
            const int n = std::max(6, int(std::lround(2 * kPi * r / h)));
            for (int i = 0; i < n; ++i) {
                const double t = (i + .5 * (k % 2)) * 2 * kPi / n;
                const P2 q{r * std::cos(t), r * std::sin(t)};
                if (q[0] < x0 + .5 * h || q[0] > x1 - .5 * h || q[1] < y0 + .5 * h || q[1] > y1 - .5 * h) continue;
                if (grid.near(q, .6 * h)) continue;
                pts.push_back(q);
            }
        };
        int k = 0;
        for (double r = band.rOuter + .866 * size({band.rOuter, 0}); r < rMax; r += .866 * size({r, 0})) ring(r, k++);
        k = 0;
        double r = band.rInner - .866 * size({band.rInner, 0});
        for (; r > .5 * size({r, 0}); r -= .866 * size({r, 0})) ring(r, k++);
        if (!grid.near({0, 0}, .6 * size({0, 0}))) pts.push_back({0, 0});
    }

    // Constrained Delaunay triangulation and refinement outside the band.
    CDT::Triangulation<double> tri(CDT::VertexInsertionOrder::Auto, CDT::IntersectingConstraintEdges::NotAllowed, 1e-9 * gap);
    {
        std::vector<CDT::V2d<double>> verts;
        verts.reserve(pts.size());
        for (const P2& q : pts) verts.push_back(CDT::V2d<double>(q[0], q[1]));
        tri.insertVertices(verts);
        std::vector<CDT::Edge> edges;
        std::unordered_set<uint64_t> seen;
        for (const auto& c : cons)
            if (c.first != c.second && seen.insert(key(c.first, c.second)).second) edges.emplace_back(CDT::VertInd(c.first), CDT::VertInd(c.second));
        tri.insertEdges(edges);
    }
    // Outside the outermost boundary (with a convex outer boundary that holds every point: the triangles at the
    // super-triangle), and the band annulus.
    CDT::TriIndUSet erase = tri.collectOuterTriangles();
    for (CDT::TriInd t = 0; t < CDT::TriInd(tri.triangles.size()); ++t) {
        if (erase.count(t)) continue;
        const auto& v = tri.triangles[t].vertices;
        double cx = 0, cy = 0;
        for (int i = 0; i < 3; ++i) { cx += tri.vertices[v[size_t(i)]].x / 3; cy += tri.vertices[v[size_t(i)]].y / 3; }
        const double r = std::hypot(cx, cy);
        if (r > band.rInner && r < band.rOuter) erase.insert(t);
    }
    // node budget: only vertices of the domain count (seeds beyond a curved outer boundary are dropped)
    int domainVertices = 0;
    {
        std::vector<uint8_t> inside(tri.vertices.size(), 0);
        for (CDT::TriInd t = 0; t < CDT::TriInd(tri.triangles.size()); ++t)
            if (!erase.count(t))
                for (const auto v : tri.triangles[t].vertices) inside[size_t(v)] = 1;
        for (uint8_t u : inside) domainVertices += u;
    }
    const size_t budget = size_t(std::max(0, opt.maxNodes - domainVertices));
    tri.refineTriangles(CDT::VertInd(budget), CDT::RefinementCriterion::SmallestAngle, CDT::degToRad(opt.minAngleDeg), &erase, .05 * gap,
                        CDT::RefinementOrder::WorstFirst);
    tri.finalizeTriangulation(erase);

    // Interior seeds beyond a curved outer boundary belong to no triangle now: drop them (keep maps the CDT
    // vertices to the section nodes; the band circles stay, the band triangles use them).
    std::vector<int> keep(tri.vertices.size(), -1);
    {
        std::vector<uint8_t> used(tri.vertices.size(), 0);
        for (const auto& t : tri.triangles)
            for (const auto v : t.vertices) used[size_t(v)] = 1;
        for (int id : innerId) used[size_t(id)] = 1;
        for (int id : outerId) used[size_t(id)] = 1;
        int n = 0;
        for (size_t i = 0; i < used.size(); ++i)
            if (used[i]) keep[i] = n++;
        for (int& id : innerId) id = keep[size_t(id)];
        for (int& id : outerId) id = keep[size_t(id)];
    }
    std::unordered_set<uint64_t> fixedEdges;
    for (const auto& e : tri.fixedEdges) {
        const int a = keep[size_t(e.v1())], b = keep[size_t(e.v2())];
        if (a >= 0 && b >= 0) fixedEdges.insert(key(a, b));
    }
    for (int j = 0; j < S; ++j) {
        require(fixedEdges.count(key(innerId[size_t(j)], innerId[size_t((j + 1) % S)])) && fixedEdges.count(key(outerId[size_t(j)], outerId[size_t((j + 1) % S)])),
                "The refinement split a band circle segment: lower the band sectors or the minimum angle");
    }

    TriMesh2D& m = out.mesh;
    for (size_t i = 0; i < tri.vertices.size(); ++i)
        if (keep[i] >= 0) m.nodes.push_back({tri.vertices[i].x, tri.vertices[i].y});
    for (const auto& t : tri.triangles) {
        std::array<int, 3> v{keep[size_t(t.vertices[0])], keep[size_t(t.vertices[1])], keep[size_t(t.vertices[2])]};
        const double a = cross(m.nodes[size_t(v[0])], m.nodes[size_t(v[1])], m.nodes[size_t(v[2])]);
        require(a != 0, "Degenerate triangle in the section mesh");
        if (a < 0) std::swap(v[1], v[2]);
        m.triangles.push_back(v);
    }
    out.cdtTriangles = m.triangles.size();

    // Regions: flood fill from each face's sample point, across non-constrained edges.
    {
        const size_t T = m.triangles.size();
        std::vector<std::pair<uint64_t, uint32_t>> half;
        half.reserve(3 * T);
        for (size_t t = 0; t < T; ++t)
            for (int k = 0; k < 3; ++k) half.emplace_back(key(m.triangles[t][size_t(k)], m.triangles[t][size_t((k + 1) % 3)]), uint32_t(t));
        std::sort(half.begin(), half.end());
        std::vector<std::vector<uint32_t>> nbr(T);
        for (size_t i = 0; i + 1 < half.size(); ++i)
            if (half[i].first == half[i + 1].first && !fixedEdges.count(half[i].first)) {
                nbr[half[i].second].push_back(half[i + 1].second);
                nbr[half[i + 1].second].push_back(half[i].second);
            }
        m.region.assign(T, -1);
        for (size_t f = 0; f < arr.faces.size(); ++f) {
            if (int(f) == out.bandFace) continue;
            const P2& s = arr.faces[f].sample;
            size_t seed = T;
            for (size_t t = 0; t < T && seed == T; ++t) {
                const P2 &a = m.nodes[size_t(m.triangles[t][0])], &b = m.nodes[size_t(m.triangles[t][1])], &c = m.nodes[size_t(m.triangles[t][2])];
                const double eps = -1e-12 * cross(a, b, c);
                if (cross(a, b, s) >= eps && cross(b, c, s) >= eps && cross(c, a, s) >= eps) seed = t;
            }
            require(seed < T, "No triangle contains the sample point of arrangement face " + std::to_string(f));
            if (m.region[seed] == int(f)) continue;
            require(m.region[seed] < 0, "Arrangement faces " + std::to_string(f) + " and " + std::to_string(m.region[seed]) + " share a triangle");
            std::vector<uint32_t> stack{uint32_t(seed)};
            m.region[seed] = int(f);
            while (!stack.empty()) {
                const uint32_t t = stack.back();
                stack.pop_back();
                for (uint32_t u : nbr[t]) {
                    if (m.region[u] == int(f)) continue;
                    require(m.region[u] < 0, "Flood fill crossed into another face: the arrangement is not closed");
                    m.region[u] = int(f);
                    stack.push_back(u);
                }
            }
        }
        double worst = 180;
        for (size_t t = 0; t < T; ++t) {
            require(m.region[t] >= 0, "Section triangle outside every arrangement face");
            worst = std::min(worst, minAngle(m.nodes[size_t(m.triangles[t][0])], m.nodes[size_t(m.triangles[t][1])], m.nodes[size_t(m.triangles[t][2])]));
        }
        out.minAngleDeg = worst;
    }

    // Structured band: level 0 = inner circle (rotor side), level Lb = outer circle (stator side),
    // the sliding level s has a rotor copy and a stator copy.
    const int s = Lb / 2;
    out.slideLevel = s;
    std::vector<std::vector<int>> level(size_t(Lb) + 1), slideStator;
    level[0] = innerId;
    level[size_t(Lb)] = outerId;
    out.rotorSide.assign(m.nodes.size(), 0);
    for (size_t i = 0; i < m.nodes.size(); ++i) out.rotorSide[i] = norm(m.nodes[i]) <= band.rInner + tolR;
    for (int i = 1; i < Lb; ++i) {
        const double r = band.rInner + (band.rOuter - band.rInner) * i / Lb;
        for (int copy = 0; copy < (i == s ? 2 : 1); ++copy) {
            std::vector<int> ids(static_cast<size_t>(S));
            for (int j = 0; j < S; ++j) {
                ids[size_t(j)] = int(m.nodes.size());
                m.nodes.push_back({r * std::cos(j * step), r * std::sin(j * step)});
                out.rotorSide.push_back(i < s || (i == s && copy == 0));
            }
            if (i == s && copy == 1) out.slideStator = ids;
            else level[size_t(i)] = ids; // the rotor copy for the sliding level
        }
    }
    out.slideRotor = level[size_t(s)];
    for (int i = 0; i < Lb; ++i) {
        // layer i spans levels i and i + 1; level[s] holds the rotor copy, the stator side starts at layer s
        const auto& lo = i == s ? out.slideStator : level[size_t(i)];
        const auto& hi = level[size_t(i + 1)];
        for (int j = 0; j < S; ++j) {
            const int jn = (j + 1) % S;
            const int A = lo[size_t(j)], B = hi[size_t(j)], C = hi[size_t(jn)], D = lo[size_t(jn)];
            if ((i + j) % 2 == 0) {
                m.triangles.push_back({A, B, C});
                m.triangles.push_back({A, C, D});
            } else {
                m.triangles.push_back({A, B, D});
                m.triangles.push_back({B, C, D});
            }
            m.region.push_back(out.bandFace);
            m.region.push_back(out.bandFace);
        }
    }
    out.bandTriangles = m.triangles.size() - out.cdtTriangles;
    return out;
}

TriMesh2D rotatedSection(const SectionMesh& sm, int steps) {
    const int S = sm.band.sectors;
    const double phi = 2 * kPi / S * steps, c = std::cos(phi), s = std::sin(phi);
    const size_t N = sm.mesh.nodes.size();
    std::vector<int> map(N, -1);
    std::vector<uint8_t> dropped(N, 0);
    const int k = ((steps % S) + S) % S;
    for (int j = 0; j < S; ++j) dropped[size_t(sm.slideRotor[size_t(j)])] = 1;
    TriMesh2D out;
    for (size_t i = 0; i < N; ++i) {
        if (dropped[i]) continue;
        map[i] = int(out.nodes.size());
        const auto& p = sm.mesh.nodes[i];
        out.nodes.push_back(sm.rotorSide[i] ? std::array<double, 2>{c * p[0] - s * p[1], s * p[0] + c * p[1]} : p);
    }
    for (int j = 0; j < S; ++j) map[size_t(sm.slideRotor[size_t(j)])] = map[size_t(sm.slideStator[size_t((j + k) % S)])];
    out.triangles.reserve(sm.mesh.triangles.size());
    for (const auto& t : sm.mesh.triangles) out.triangles.push_back({map[size_t(t[0])], map[size_t(t[1])], map[size_t(t[2])]});
    out.region = sm.mesh.region;
    return out;
}

namespace {
// Raw appended VTU writer: arrays are (name, type, components, bytes).
struct VtuArray {
    std::string name, type;
    int components = 1;
    std::vector<char> bytes;
};
template <class T>
VtuArray vtuArray(const std::string& name, const std::string& type, int components, const std::vector<T>& v) {
    VtuArray a{name, type, components, {}};
    a.bytes.resize(v.size() * sizeof(T));
    if (!v.empty()) std::memcpy(a.bytes.data(), v.data(), a.bytes.size());
    return a;
}
void writeVtu(const fs::path& path, const std::vector<double>& points, size_t cells, const std::vector<int64_t>& connectivity,
              const std::vector<int64_t>& offsets, const std::vector<uint8_t>& types, const std::vector<VtuArray>& cellData) {
    std::ofstream f(path, std::ios::binary);
    require(bool(f), "Cannot write " + path.string());
    std::vector<VtuArray> blocks;
    blocks.push_back(vtuArray("Points", "Float64", 3, points));
    blocks.push_back(vtuArray("connectivity", "Int64", 1, connectivity));
    blocks.push_back(vtuArray("offsets", "Int64", 1, offsets));
    blocks.push_back(vtuArray("types", "UInt8", 1, types));
    for (const auto& a : cellData) blocks.push_back(a);
    uint64_t offset = 0;
    std::vector<uint64_t> at;
    for (const auto& b : blocks) { at.push_back(offset); offset += 8 + b.bytes.size(); }
    auto tag = [&](size_t i) {
        const auto& b = blocks[i];
        return "<DataArray type=\"" + b.type + "\" Name=\"" + b.name + "\" NumberOfComponents=\"" + std::to_string(b.components) +
               "\" format=\"appended\" offset=\"" + std::to_string(at[i]) + "\"/>\n";
    };
    f << "<?xml version=\"1.0\"?>\n<VTKFile type=\"UnstructuredGrid\" version=\"1.0\" byte_order=\"LittleEndian\" header_type=\"UInt64\">\n"
      << "<UnstructuredGrid>\n<Piece NumberOfPoints=\"" << points.size() / 3 << "\" NumberOfCells=\"" << cells << "\">\n"
      << "<Points>\n" << tag(0) << "</Points>\n<Cells>\n" << tag(1) << tag(2) << tag(3) << "</Cells>\n<CellData>\n";
    for (size_t i = 4; i < blocks.size(); ++i) f << tag(i);
    f << "</CellData>\n</Piece>\n</UnstructuredGrid>\n<AppendedData encoding=\"raw\">\n_";
    for (const auto& b : blocks) {
        const uint64_t n = b.bytes.size();
        f.write(reinterpret_cast<const char*>(&n), 8);
        f.write(b.bytes.data(), std::streamsize(n));
    }
    f << "\n</AppendedData>\n</VTKFile>\n";
}
} // namespace

void writeSectionVtu(const fs::path& path, const TriMesh2D& m) {
    std::vector<double> pts;
    for (const auto& p : m.nodes) { pts.push_back(p[0]); pts.push_back(p[1]); pts.push_back(0); }
    std::vector<int64_t> conn, off;
    std::vector<uint8_t> types;
    std::vector<int32_t> region;
    for (size_t t = 0; t < m.triangles.size(); ++t) {
        for (int k = 0; k < 3; ++k) conn.push_back(m.triangles[t][size_t(k)]);
        off.push_back(int64_t(conn.size()));
        types.push_back(5);
        region.push_back(m.region[t]);
    }
    writeVtu(path, pts, m.triangles.size(), conn, off, types, {vtuArray("region", "Int32", 1, region)});
}

void writePrismVtu(const fs::path& path, const PrismMesh& m, const std::vector<std::pair<std::string, const std::vector<Vec>*>>& vectors,
                   const std::vector<std::pair<std::string, const std::vector<double>*>>& scalars) {
    std::vector<double> pts;
    for (size_t i = 0; i < m.nodes(); ++i) { const Vec x = m.node(i); pts.insert(pts.end(), x.begin(), x.end()); }
    const size_t T = m.sectionTriangles(), N = m.sectionNodes();
    std::vector<int64_t> conn, off;
    std::vector<uint8_t> types;
    std::vector<int32_t> region;
    for (size_t p = 0; p < m.prisms(); ++p) {
        const size_t t = p % T, l = p / T;
        const auto& v = m.section.triangles[t];
        // VTK wedge: the first triangle's right-hand normal points away from the second.
        const int order[3] = {0, 2, 1};
        for (int k : order) conn.push_back(int64_t(l * N + size_t(v[size_t(k)])));
        for (int k : order) conn.push_back(int64_t((l + 1) * N + size_t(v[size_t(k)])));
        off.push_back(int64_t(conn.size()));
        types.push_back(13);
        region.push_back(m.section.region[t]);
    }
    std::vector<VtuArray> data{vtuArray("region", "Int32", 1, region)};
    for (const auto& [name, values] : vectors) {
        require(values && values->size() == m.prisms(), "Prism vector size mismatch: " + name);
        data.push_back(vtuArray(name, "Float64", 3, *values));
    }
    for (const auto& [name, values] : scalars) {
        require(values && values->size() == m.prisms(), "Prism scalar size mismatch: " + name);
        data.push_back(vtuArray(name, "Float64", 1, *values));
    }
    writeVtu(path, pts, m.prisms(), conn, off, types, data);
}
} // namespace omfdm::d3
