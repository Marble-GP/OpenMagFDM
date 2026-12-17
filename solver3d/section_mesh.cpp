#include "section_mesh.h"
#include <CDT.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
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
    // min over the segments of size[k] + slope * distance, below `best` (searched ring by ring of cells outwards)
    double smallest(const P2& q, const std::vector<double>& size, double slope, double floor, double best) const {
        const int i0 = ix(q[0]), j0 = iy(q[1]);
        for (int k = 0;; ++k) {
            if (k > 0 && floor + slope * (k - 1) * cell >= best) break;
            if (i0 - k < 0 && j0 - k < 0 && i0 + k >= nx && j0 + k >= ny) break;
            for (int j = j0 - k; j <= j0 + k; ++j) {
                if (j < 0 || j >= ny) continue;
                const bool edgeRow = j == j0 - k || j == j0 + k;
                for (int i = i0 - k; i <= i0 + k; i += edgeRow ? 1 : 2 * k) {
                    if (i >= 0 && i < nx)
                        for (int n : bins[size_t(j) * size_t(nx) + size_t(i)]) {
                            const auto& sg = (*segs)[size_t(n)];
                            best = std::min(best, size[size_t(n)] + slope * segmentDistance(q, (*pts)[size_t(sg.first)], (*pts)[size_t(sg.second)]));
                        }
                    if (!edgeRow && k == 0) break;
                }
            }
        }
        return best;
    }
};

// Flood fill of the arrangement faces over a triangulation, from each face's sample point, across the edges that are
// not constraints; `skipFace` (the band, meshed apart) is left out.
std::vector<int> faceRegions(const TriMesh2D& m, const std::unordered_set<uint64_t>& fixedEdges, const Arrangement& arr, int skipFace) {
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
    std::vector<int> region(T, -1);
    for (size_t f = 0; f < arr.faces.size(); ++f) {
        if (int(f) == skipFace) continue;
        const P2& s = arr.faces[f].sample;
        size_t seed = T;
        for (size_t t = 0; t < T && seed == T; ++t) {
            const P2 &a = m.nodes[size_t(m.triangles[t][0])], &b = m.nodes[size_t(m.triangles[t][1])], &c = m.nodes[size_t(m.triangles[t][2])];
            const double eps = -1e-12 * cross(a, b, c);
            if (cross(a, b, s) >= eps && cross(b, c, s) >= eps && cross(c, a, s) >= eps) seed = t;
        }
        require(seed < T, "No triangle contains the sample point of arrangement face " + std::to_string(f));
        if (region[seed] == int(f)) continue;
        require(region[seed] < 0, "Arrangement faces " + std::to_string(f) + " and " + std::to_string(region[seed]) + " share a triangle");
        std::vector<uint32_t> stack{uint32_t(seed)};
        region[seed] = int(f);
        while (!stack.empty()) {
            const uint32_t t = stack.back();
            stack.pop_back();
            for (uint32_t u : nbr[t]) {
                if (region[u] == int(f)) continue;
                require(region[u] < 0, "Flood fill crossed into another face: the arrangement is not closed");
                region[u] = int(f);
                stack.push_back(u);
            }
        }
    }
    for (size_t t = 0; t < T; ++t) require(region[t] >= 0, "Section triangle outside every arrangement face");
    return region;
}

// The per-face size rules (SectionMeshOptions::faceMaxSize, faceEdgeSize) as a size field. A background
// triangulation of the arrangement's own polylines locates the faces and gives each edge its faces.
class FaceSizes {
public:
    FaceSizes(const Arrangement& arr, const SectionMeshOptions& opt, double tolerance) : slope(opt.growth - 1) {
        const auto rule = [](const std::vector<double>& v, size_t f) { return f < v.size() && v[f] > 0 ? v[f] : 0.0; };
        bool anyMax = false, anyEdge = false;
        faceMax.assign(arr.faces.size(), kNone);
        std::vector<double> faceEdge(arr.faces.size(), 0.0);
        for (size_t f = 0; f < arr.faces.size(); ++f) {
            if (rule(opt.faceMaxSize, f) > 0) { anyMax = true; faceMax[f] = rule(opt.faceMaxSize, f); }
            if (rule(opt.faceEdgeSize, f) > 0) { anyEdge = true; faceEdge[f] = rule(opt.faceEdgeSize, f); }
        }
        if (!anyMax && !anyEdge) return;
        active = true;
        for (double h : faceMax) smallestRule = std::min(smallestRule, h);
        for (double h : faceEdge) if (h > 0) smallestRule = std::min(smallestRule, h);
        // background: the arrangement's vertices and polyline points, the polylines as constraints
        pts.assign(arr.vertices.begin(), arr.vertices.end());
        std::vector<std::vector<int>> chain(arr.edges.size());
        std::vector<std::pair<int, int>> cons;
        for (size_t e = 0; e < arr.edges.size(); ++e) {
            const auto& P = arr.edges[e].points;
            auto& c = chain[e];
            c.push_back(arr.edges[e].a);
            for (size_t k = 1; k + 1 < P.size(); ++k) {
                c.push_back(int(pts.size()));
                pts.push_back(P[k]);
            }
            c.push_back(arr.edges[e].b);
            for (size_t k = 0; k + 1 < c.size(); ++k) cons.emplace_back(c[k], c[k + 1]);
        }
        CDT::Triangulation<double> tri(CDT::VertexInsertionOrder::Auto, CDT::IntersectingConstraintEdges::NotAllowed, tolerance);
        {
            std::vector<CDT::V2d<double>> verts;
            for (const P2& q : pts) verts.push_back(CDT::V2d<double>(q[0], q[1]));
            tri.insertVertices(verts);
            std::vector<CDT::Edge> edges;
            std::unordered_set<uint64_t> seen;
            for (const auto& c : cons)
                if (c.first != c.second && seen.insert(key(c.first, c.second)).second) edges.emplace_back(CDT::VertInd(c.first), CDT::VertInd(c.second));
            tri.insertEdges(edges);
        }
        tri.finalizeTriangulation(tri.collectOuterTriangles());
        require(tri.vertices.size() == pts.size(), "Background triangulation of the section changed its points");
        std::unordered_set<uint64_t> fixed;
        for (const auto& e : tri.fixedEdges) fixed.insert(key(int(e.v1()), int(e.v2())));
        bg.nodes = pts;
        for (const auto& t : tri.triangles) {
            std::array<int, 3> v{int(t.vertices[0]), int(t.vertices[1]), int(t.vertices[2])};
            if (cross(pts[size_t(v[0])], pts[size_t(v[1])], pts[size_t(v[2])]) < 0) std::swap(v[1], v[2]);
            bg.triangles.push_back(v);
        }
        bg.region = faceRegions(bg, fixed, arr, -1);
        // each edge's faces, from the triangles at its first segment
        std::unordered_map<uint64_t, std::vector<int>> at;
        for (size_t t = 0; t < bg.triangles.size(); ++t)
            for (int k = 0; k < 3; ++k) at[key(bg.triangles[t][size_t(k)], bg.triangles[t][size_t((k + 1) % 3)])].push_back(bg.region[t]);
        edgeFaces.resize(arr.edges.size());
        std::vector<double> edgeSize(arr.edges.size(), 0.0);
        for (size_t e = 0; e < arr.edges.size(); ++e) {
            if (chain[e][0] == chain[e][1]) continue;
            const auto it = at.find(key(chain[e][0], chain[e][1]));
            require(it != at.end(), "Background triangulation of the section split arrangement edge " + std::to_string(e) + ": its size rule has no faces");
            edgeFaces[e] = it->second;
            for (int f : edgeFaces[e])
                if (faceEdge[size_t(f)] > 0) edgeSize[e] = edgeSize[e] > 0 ? std::min(edgeSize[e], faceEdge[size_t(f)]) : faceEdge[size_t(f)];
        }
        double x0 = 1e300, y0 = 1e300, x1 = -1e300, y1 = -1e300;
        for (const P2& q : pts) { x0 = std::min(x0, q[0]); y0 = std::min(y0, q[1]); x1 = std::max(x1, q[0]); y1 = std::max(y1, q[1]); }
        const double diag = std::hypot(x1 - x0, y1 - y0);
        if (anyEdge) {
            double smallestEdge = 1e300;
            for (size_t e = 0; e < arr.edges.size(); ++e) {
                if (edgeSize[e] <= 0) continue;
                smallestEdge = std::min(smallestEdge, edgeSize[e]);
                for (size_t k = 0; k + 1 < chain[e].size(); ++k) {
                    ruleSegs.emplace_back(chain[e][k], chain[e][k + 1]);
                    ruleSize.push_back(edgeSize[e]);
                }
            }
            edgeFloor = smallestEdge;
            if (!ruleSegs.empty()) edgeGrid = std::make_unique<SegmentGrid>(pts, ruleSegs, std::max(4 * smallestEdge, diag / 512));
        }
        if (anyMax) { // triangles by bounding box
            cell = diag / 256;
            gx0 = x0;
            gy0 = y0;
            nx = int((x1 - x0) / cell) + 1;
            ny = int((y1 - y0) / cell) + 1;
            bins.resize(size_t(nx) * size_t(ny));
            for (size_t t = 0; t < bg.triangles.size(); ++t) {
                double a0 = 1e300, b0 = 1e300, a1 = -1e300, b1 = -1e300;
                for (int v : bg.triangles[t]) {
                    const P2& q = pts[size_t(v)];
                    a0 = std::min(a0, q[0]); b0 = std::min(b0, q[1]); a1 = std::max(a1, q[0]); b1 = std::max(b1, q[1]);
                }
                for (int j = iy(b0); j <= iy(b1); ++j)
                    for (int i = ix(a0); i <= ix(a1); ++i) bins[size_t(j) * size_t(nx) + size_t(i)].push_back(uint32_t(t));
            }
        }
    }
    static constexpr double kNone = 1e300;
    bool active = false;
    double smallestRule = kNone;
    // The rule size at a point inside a face, at most `cap` (the band's size there): in a face with a largest size
    // always (the size is then met strictly, the band's included), elsewhere when an edge rule is below `cap` (else kNone).
    double at(const P2& p, double cap) const {
        if (!active) return kNone;
        double h = cap;
        bool inRuleFace = false;
        if (!bins.empty()) {
            const int f = locate(p);
            if (f >= 0 && faceMax[size_t(f)] < kNone) {
                h = std::min(h, faceMax[size_t(f)]);
                inRuleFace = true;
            }
        }
        h = edgeAt(p, h);
        return inRuleFace || h < cap ? h : kNone;
    }
    // ... at a point on arrangement edge e (between its faces)
    double onEdge(size_t e, const P2& p, double cap) const {
        if (!active) return kNone;
        double h = cap;
        bool inRuleFace = false;
        for (int f : edgeFaces[e])
            if (faceMax[size_t(f)] < kNone) {
                h = std::min(h, faceMax[size_t(f)]);
                inRuleFace = true;
            }
        h = edgeAt(p, h);
        return inRuleFace || h < cap ? h : kNone;
    }

private:
    double slope;
    std::vector<P2> pts;
    TriMesh2D bg;
    std::vector<double> faceMax;
    std::vector<std::vector<int>> edgeFaces;
    std::vector<std::pair<int, int>> ruleSegs;
    std::vector<double> ruleSize;
    double edgeFloor = kNone;
    std::unique_ptr<SegmentGrid> edgeGrid;
    double cell = 1, gx0 = 0, gy0 = 0;
    int nx = 0, ny = 0;
    std::vector<std::vector<uint32_t>> bins;
    int ix(double x) const { return std::clamp(int((x - gx0) / cell), 0, nx - 1); }
    int iy(double y) const { return std::clamp(int((y - gy0) / cell), 0, ny - 1); }
    double edgeAt(const P2& p, double h) const { return edgeGrid ? edgeGrid->smallest(p, ruleSize, slope, edgeFloor, h) : h; }
    int locate(const P2& p) const {
        for (uint32_t t : bins[size_t(iy(p[1])) * size_t(nx) + size_t(ix(p[0]))]) {
            const auto& v = bg.triangles[t];
            const P2 &a = pts[size_t(v[0])], &b = pts[size_t(v[1])], &c = pts[size_t(v[2])];
            const double eps = -1e-12 * cross(a, b, c);
            if (cross(a, b, p) >= eps && cross(b, c, p) >= eps && cross(c, a, p) >= eps) return bg.region[t];
        }
        return -1;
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
    auto bandDistance = [&](const P2& p) {
        const double r = norm(p);
        return r < band.rInner ? band.rInner - r : (r > band.rOuter ? r - band.rOuter : 0);
    };
    auto size = [&](const P2& p) { return std::min(hmax, gap + (opt.growth - 1) * bandDistance(p)); };
    // per-face rules, kept at least the band step next to the band circles (FaceSizes::kNone: none); the bound fades
    // by at least 0.25 per unit distance, so that growth 1 does not hold every rule at the band step everywhere
    const FaceSizes rules(arr, opt, 1e-9 * gap);
    const double boundFade = std::max(opt.growth - 1, 0.25);
    auto ruleBound = [&](double h, const P2& p) { return h >= FaceSizes::kNone ? h : std::max(h, gap - boundFade * bandDistance(p)); };
    for (size_t f = 0; f < arr.faces.size(); ++f)
        if (arr.faces[f].role == "band") {
            require(out.bandFace < 0, "Arrangement has two band faces");
            out.bandFace = int(f);
        }
    require(out.bandFace >= 0, "Arrangement has no band face");

    // A sector: its band steps from j0, the rays of its sides, the turn from the master side to the copy side.
    const SectorSpec& sec = opt.sector;
    const bool sector = sec.count > 0;
    int j0 = 0, steps = S;
    P2 side[2] = {{1, 0}, {1, 0}};
    double turnC = 1, turnS = 0;
    if (sector) {
        require(sec.count >= 2 && S % sec.count == 0, "The band sectors must be a multiple of the sector count");
        const double js = sec.start / step;
        j0 = int(std::lround(js));
        require(std::abs(js - j0) < 1e-6, "A sector must start at a band step (a multiple of 360 / sectors degrees)");
        steps = S / sec.count;
        turnC = std::cos(2 * kPi / sec.count);
        turnS = std::sin(2 * kPi / sec.count);
        side[0] = {std::cos(j0 * step), std::sin(j0 * step)};
        side[1] = {std::cos((j0 + steps) * step), std::sin((j0 + steps) * step)};
    }
    out.sector = sec;
    out.firstStep = j0;
    out.steps = steps;
    auto turn = [&](const P2& x) { return P2{turnC * x[0] - turnS * x[1], turnS * x[0] + turnC * x[1]}; };
    const int nb = sector ? steps + 1 : S; // band nodes per circle
    auto angle = [&](int j) { return (j0 + j) * step; };

    // Band nodes on the two circles; arrangement vertices on them take the nearest node.
    std::vector<P2> pts;
    std::vector<int> innerId(static_cast<size_t>(nb)), outerId(static_cast<size_t>(nb)), vertexId(arr.vertices.size(), -1);
    for (int j = 0; j < nb; ++j) { innerId[size_t(j)] = int(pts.size()); pts.push_back({band.rInner * std::cos(angle(j)), band.rInner * std::sin(angle(j))}); }
    for (int j = 0; j < nb; ++j) { outerId[size_t(j)] = int(pts.size()); pts.push_back({band.rOuter * std::cos(angle(j)), band.rOuter * std::sin(angle(j))}); }
    std::vector<int> innerTaken(static_cast<size_t>(nb), -1), outerTaken(static_cast<size_t>(nb), -1);
    for (size_t v = 0; v < arr.vertices.size(); ++v) {
        const P2& q = arr.vertices[v];
        const double r = norm(q);
        for (int c = 0; c < 2; ++c) {
            const double R = c ? band.rOuter : band.rInner;
            if (std::abs(r - R) > tolR) continue;
            double t = std::atan2(q[1], q[0]) / step - j0;
            int j;
            if (!sector) {
                j = int(std::lround(t));
                j = ((j % S) + S) % S;
            } else {
                // into [0, S): a half-turn sector's copy side may come out of atan2 at -pi (t = -S/2), which remainder
                // would keep negative
                j = int(std::lround(t));
                j = ((j % S) + S) % S;
                require(j >= 0 && j <= steps, "An arrangement vertex on a band circle lies outside the sector");
            }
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
        for (int j = 0; j < (sector ? nb - 1 : nb); ++j) {
            const auto& ids = c ? outerId : innerId;
            const P2 &a = pts[size_t(ids[size_t(j)])], &b = pts[size_t(ids[size_t((j + 1) % nb)])];
            require(a[0] * b[1] - a[1] * b[0] > 0.2 * step * norm(a) * norm(b), "Band circle nodes out of order after snapping: raise the band sectors");
        }

    // Constraints, interior seeds, triangulation and refinement. A sector's sides (arrangement edges along the ray of
    // side k): the copy side's edges are meshed as the master side's turned (chains: the master edges' node ids, ends
    // included; pairs: (master, copy) point ids). The refinement may split the sides in a pass; the next pass samples
    // both sides at every radius either was split at, until a pass splits none (the last of kSidePasses keeps them).
    auto onSide = [&](const P2& p, int k) { return std::abs(side[k][0] * p[1] - side[k][1] * p[0]) <= tolR && side[k][0] * p[0] + side[k][1] * p[1] >= -tolR; };
    auto sideOf = [&](const Arrangement::Edge& e) {
        for (int k = 0; k < 2; ++k)
            if (std::all_of(e.points.begin(), e.points.end(), [&](const P2& p) { return onSide(p, k); })) return k;
        return -1;
    };
    const size_t basePoints = pts.size();
    const int kSidePasses = 4;
    std::vector<std::pair<int, int>> sidePairs;
    std::vector<double> sideRadii; // radii the refinement split the sides at in earlier passes
    std::unique_ptr<CDT::Triangulation<double>> cdt;
    for (int pass = 0;; ++pass) {
        const bool keepSides = sector && pass + 1 == kSidePasses;
        pts.resize(basePoints);
        sidePairs.clear();
        std::vector<double> sampled; // radii of the side samples
        // band circles, and every other arrangement edge resampled to the local size
        std::vector<std::pair<int, int>> cons;
        for (int j = 0; j < (sector ? nb - 1 : nb); ++j) {
            cons.emplace_back(innerId[size_t(j)], innerId[size_t((j + 1) % nb)]);
            cons.emplace_back(outerId[size_t(j)], outerId[size_t((j + 1) % nb)]);
        }
        std::vector<std::pair<size_t, std::vector<int>>> masterChains;
        std::vector<size_t> copyEdges;
        for (size_t ei = 0; ei < arr.edges.size(); ++ei) {
            const auto& e = arr.edges[ei];
            bool onCircle[2] = {true, true}, inBand = true;
            for (const P2& p : e.points) {
                onCircle[0] = onCircle[0] && std::abs(norm(p) - band.rInner) <= tolR;
                onCircle[1] = onCircle[1] && std::abs(norm(p) - band.rOuter) <= tolR;
                inBand = inBand && norm(p) >= band.rInner - tolR && norm(p) <= band.rOuter + tolR;
            }
            if (onCircle[0] || onCircle[1]) continue; // replaced by the band nodes
            const int sideK = sector ? sideOf(e) : -1;
            if (sector && inBand) continue; // a side across the band: the band's own nodes
            if (sideK == 1) {
                copyEdges.push_back(ei);
                continue;
            }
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
                double h = std::min(size(m), ruleBound(rules.onEdge(ei, m, size(m)), m));
                const double kappa = std::max(turning(i - 1), turning(i));
                if (kappa > 0 && opt.deflection > 0) h = std::min(h, std::sqrt(8 * opt.deflection / kappa));
                c[i] = c[i - 1] + len[i] / h;
            }
            const int n = std::max(e.a == e.b ? 3 : 1, int(std::ceil(c.back() - 1e-9)));
            std::vector<P2> inner;
            size_t seg = 1;
            for (int k = 1; k < n; ++k) {
                const double target = c.back() * k / n;
                while (seg + 1 < P.size() && c[seg] < target) ++seg;
                const double t = (target - c[seg - 1]) / std::max(c[seg] - c[seg - 1], 1e-300);
                inner.push_back({P[seg - 1][0] + t * (P[seg][0] - P[seg - 1][0]), P[seg - 1][1] + t * (P[seg][1] - P[seg - 1][1])});
            }
            if (sideK == 0 && !sideRadii.empty()) { // the radii of earlier splits, in order from e.a
                const double ra = norm(arr.vertices[size_t(e.a)]), rb = norm(arr.vertices[size_t(e.b)]);
                std::vector<double> r;
                for (const P2& q : inner) r.push_back(norm(q));
                for (double x : sideRadii)
                    if (x > std::min(ra, rb) + tolR && x < std::max(ra, rb) - tolR) r.push_back(x);
                std::sort(r.begin(), r.end());
                if (ra > rb) std::reverse(r.begin(), r.end());
                inner.clear();
                for (double x : r)
                    if (inner.empty() || std::abs(x - norm(inner.back())) > tolR) inner.push_back({side[0][0] * x, side[0][1] * x});
            }
            std::vector<int> chain{vertexId[size_t(e.a)]};
            for (const P2& q : inner) {
                cons.emplace_back(chain.back(), int(pts.size()));
                chain.push_back(int(pts.size()));
                pts.push_back(q);
            }
            cons.emplace_back(chain.back(), vertexId[size_t(e.b)]);
            chain.push_back(vertexId[size_t(e.b)]);
            if (sideK == 0) {
                for (int id : chain) sampled.push_back(norm(pts[size_t(id)]));
                masterChains.emplace_back(ei, std::move(chain));
            }
        }
        // The copy side: each edge the turn of a master edge, its points the master's turned.
        if (sector) {
            require(copyEdges.size() == masterChains.size(), "The section is not periodic: its two sector sides are cut differently");
            std::vector<uint8_t> used(masterChains.size(), 0);
            for (size_t ei : copyEdges) {
                const auto& e = arr.edges[ei];
                const P2 &pa = arr.vertices[size_t(e.a)], &pb = arr.vertices[size_t(e.b)];
                int found = -1;
                bool reversed = false;
                for (size_t k = 0; k < masterChains.size() && found < 0; ++k) {
                    if (used[k]) continue;
                    const auto& me = arr.edges[masterChains[k].first];
                    const P2 ma = turn(arr.vertices[size_t(me.a)]), mb = turn(arr.vertices[size_t(me.b)]);
                    const double tol = 100 * tolR;
                    if (norm({ma[0] - pa[0], ma[1] - pa[1]}) <= tol && norm({mb[0] - pb[0], mb[1] - pb[1]}) <= tol) found = int(k);
                    else if (norm({ma[0] - pb[0], ma[1] - pb[1]}) <= tol && norm({mb[0] - pa[0], mb[1] - pa[1]}) <= tol) found = int(k), reversed = true;
                }
                if (found < 0) {
                    std::ostringstream msg;
                    msg << "The section is not periodic: the sector's copy side has an edge from r = " << norm(pa) * 1e3 << " to " << norm(pb) * 1e3
                        << " mm that its master side has not";
                    throw std::runtime_error(msg.str());
                }
                used[size_t(found)] = 1;
                std::vector<int> chain = masterChains[size_t(found)].second;
                if (reversed) std::reverse(chain.begin(), chain.end());
                std::vector<int> ids{vertexId[size_t(e.a)]};
                for (size_t k = 1; k + 1 < chain.size(); ++k) {
                    ids.push_back(int(pts.size()));
                    pts.push_back(turn(pts[size_t(chain[k])]));
                }
                ids.push_back(vertexId[size_t(e.b)]);
                for (size_t k = 0; k < ids.size(); ++k) {
                    if (k + 1 < ids.size()) cons.emplace_back(ids[k], ids[k + 1]);
                    sidePairs.emplace_back(chain[k], ids[k]);
                }
            }
            sidePairs.emplace_back(innerId.front(), innerId.back());
            sidePairs.emplace_back(outerId.front(), outerId.back());
            std::sort(sidePairs.begin(), sidePairs.end());
            sidePairs.erase(std::unique(sidePairs.begin(), sidePairs.end()), sidePairs.end());
            for (const auto& [mi, ci] : sidePairs)
                if (mi != ci) pts[size_t(ci)] = turn(pts[size_t(mi)]); // exactly the turn (arrangement points differ by its tolerance)
        }

        // Interior seeds: rings around the band with the local size, kept away from the constraints (and in the sector).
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
                    if (sector && !(side[0][0] * q[1] - side[0][1] * q[0] > 0 && side[1][0] * q[1] - side[1][1] * q[0] < 0)) continue;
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
        // Outside each side, points half the local size off its samples: the triangles there are erased, but without them
        // the side's samples (collinear only to rounding) lie on the convex hull with slivers outside that no split fits.
        if (sector)
            for (const auto& [mi, ci] : sidePairs)
                for (int k = 0; k < 2; ++k) {
                    const P2 q = pts[size_t(k ? ci : mi)];
                    if (norm(q) <= tolR) continue;
                    const double d = .5 * size(q), sg = k ? 1 : -1;
                    pts.push_back({q[0] - sg * d * side[k][1], q[1] + sg * d * side[k][0]});
                }

        // Constrained Delaunay triangulation and refinement outside the band.
        cdt = std::make_unique<CDT::Triangulation<double>>(CDT::VertexInsertionOrder::Auto, CDT::IntersectingConstraintEdges::NotAllowed, 1e-9 * gap);
        auto& tri = *cdt;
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
        // With rules, the band circles stay whole (their nodes are the band's): a triangle whose circumcenter encroaches on
        // them is kept. Without, the refinement is as before: a split circle is an error (often a misfit near the band).
        if (rules.active || keepSides)
            tri.keepFixedEdge = [&, keepSides](const CDT::V2d<double>& p, const CDT::V2d<double>& q) {
                for (int k = 0; k < 2 && keepSides; ++k)
                    if (onSide({p.x, p.y}, k) && onSide({q.x, q.y}, k)) return true;
                if (!rules.active) return false;
                const double rp = std::hypot(p.x, p.y), rq = std::hypot(q.x, q.y);
                // a band segment spans one step (snapping moves its ends by at most half a step): longer chords are not the band's
                if (std::hypot(p.x - q.x, p.y - q.y) > 2 * step * std::max(rp, rq)) return false;
                return (std::abs(rp - band.rInner) <= tolR && std::abs(rq - band.rInner) <= tolR) || (std::abs(rp - band.rOuter) <= tolR && std::abs(rq - band.rOuter) <= tolR);
            };
        if (rules.active)
            tri.refinementSize = [&](const CDT::V2d<double>& c) {
                const P2 p{c.x, c.y};
                const double h = ruleBound(rules.at(p, size(p)), p);
                return h < FaceSizes::kNone ? h : 0.0;
            };
        tri.refineTriangles(CDT::VertInd(budget), CDT::RefinementCriterion::SmallestAngle, CDT::degToRad(opt.minAngleDeg), &erase,
                            .05 * std::min(gap, rules.smallestRule), CDT::RefinementOrder::WorstFirst);
        tri.finalizeTriangulation(erase);
        if (!sector || keepSides) break;
        // the radii the refinement split either side at (both sides were sampled alike)
        std::sort(sampled.begin(), sampled.end());
        std::vector<double> split;
        for (const auto& e : tri.fixedEdges) {
            const P2 p{tri.vertices[e.v1()].x, tri.vertices[e.v1()].y}, q{tri.vertices[e.v2()].x, tri.vertices[e.v2()].y};
            for (int k = 0; k < 2; ++k)
                if (onSide(p, k) && onSide(q, k))
                    for (double r : {norm(p), norm(q)}) {
                        const auto it = std::lower_bound(sampled.begin(), sampled.end(), r - tolR);
                        if (it == sampled.end() || *it > r + tolR) split.push_back(r);
                    }
        }
        if (split.empty()) break;
        sideRadii.insert(sideRadii.end(), split.begin(), split.end());
    }
    auto& tri = *cdt;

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
    for (auto& [mi, ci] : sidePairs) {
        mi = keep[size_t(mi)];
        ci = keep[size_t(ci)];
        require(mi >= 0 && ci >= 0, "A sector side node left the section mesh");
    }
    std::unordered_set<uint64_t> fixedEdges;
    for (const auto& e : tri.fixedEdges) {
        const int a = keep[size_t(e.v1())], b = keep[size_t(e.v2())];
        if (a >= 0 && b >= 0) fixedEdges.insert(key(a, b));
    }
    for (int j = 0; j < (sector ? nb - 1 : nb); ++j) {
        require(fixedEdges.count(key(innerId[size_t(j)], innerId[size_t((j + 1) % nb)])) && fixedEdges.count(key(outerId[size_t(j)], outerId[size_t((j + 1) % nb)])),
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
        m.region = faceRegions(m, fixedEdges, arr, out.bandFace);
        double worst = 180;
        for (size_t t = 0; t < T; ++t) {
            worst = std::min(worst, minAngle(m.nodes[size_t(m.triangles[t][0])], m.nodes[size_t(m.triangles[t][1])], m.nodes[size_t(m.triangles[t][2])]));
        }
        out.minAngleDeg = worst;
    }

    // Structured band: level 0 = inner circle, level Lb = outer circle; the sliding level s has an inner copy (of the
    // layers below it) and an outer copy. The rotor is inside (the inner copy turns) or, outerRotor, outside.
    const int s = Lb / 2;
    out.slideLevel = s;
    const bool outer = band.outerRotor;
    std::vector<std::vector<int>> level(size_t(Lb) + 1);
    std::vector<int> outerCopy;
    level[0] = innerId;
    level[size_t(Lb)] = outerId;
    out.rotorSide.assign(m.nodes.size(), 0);
    for (size_t i = 0; i < m.nodes.size(); ++i) out.rotorSide[i] = outer ? norm(m.nodes[i]) >= band.rOuter - tolR : norm(m.nodes[i]) <= band.rInner + tolR;
    for (int i = 1; i < Lb; ++i) {
        const double r = band.rInner + (band.rOuter - band.rInner) * i / Lb;
        for (int copy = 0; copy < (i == s ? 2 : 1); ++copy) {
            std::vector<int> ids(static_cast<size_t>(nb));
            const bool inside = i < s || (i == s && copy == 0);
            for (int j = 0; j < nb; ++j) {
                ids[size_t(j)] = int(m.nodes.size());
                m.nodes.push_back({r * std::cos(angle(j)), r * std::sin(angle(j))});
                out.rotorSide.push_back(inside != outer);
            }
            if (sector) sidePairs.emplace_back(ids.front(), ids.back());
            if (i == s && copy == 1) outerCopy = ids;
            else level[size_t(i)] = ids; // the inner copy for the sliding level
        }
    }
    out.slideRotor = outer ? outerCopy : level[size_t(s)];
    out.slideStator = outer ? level[size_t(s)] : outerCopy;
    for (int i = 0; i < Lb; ++i) {
        // layer i spans levels i and i + 1; level[s] holds the inner copy, the outer side starts at layer s
        const auto& lo = i == s ? outerCopy : level[size_t(i)];
        const auto& hi = level[size_t(i + 1)];
        for (int j = 0; j < (sector ? nb - 1 : nb); ++j) {
            const int jn = (j + 1) % nb;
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
    if (sector) {
        m.periodic.count = sec.count;
        m.periodic.anti = sec.anti;
        for (const auto& [mi, ci] : sidePairs) {
            m.periodic.pairs.push_back({mi, ci});
            if (mi != ci) m.nodes[size_t(ci)] = turn(m.nodes[size_t(mi)]);
        }
    }
    return out;
}

TriMesh2D rotatedSection(const SectionMesh& sm, int steps, std::vector<int>* baseNode) {
    const int S = sm.band.sectors;
    const bool sector = sm.sector.count > 0;
    const int period = sector ? sm.steps : S, k = ((steps % period) + period) % period;
    const double phi = 2 * kPi / S * (sector ? k : steps), c = std::cos(phi), s = std::sin(phi);
    const size_t N = sm.mesh.nodes.size();
    std::vector<int> map(N, -1);
    std::vector<uint8_t> dropped(N, 0);
    // rotor sliding node j merges with stator sliding node j + k; in a sector the ones past its end stay
    const int merged = sector ? sm.steps - k + 1 : S;
    for (int j = 0; j < merged; ++j) dropped[size_t(sm.slideRotor[size_t(j)])] = 1;
    TriMesh2D out;
    if (baseNode) baseNode->clear();
    for (size_t i = 0; i < N; ++i) {
        if (dropped[i]) continue;
        map[i] = int(out.nodes.size());
        if (baseNode) baseNode->push_back(int(i));
        const auto& p = sm.mesh.nodes[i];
        out.nodes.push_back(sm.rotorSide[i] ? std::array<double, 2>{c * p[0] - s * p[1], s * p[0] + c * p[1]} : p);
    }
    for (int j = 0; j < merged; ++j) map[size_t(sm.slideRotor[size_t(j)])] = map[size_t(sm.slideStator[size_t((j + k) % S)])];
    out.triangles.reserve(sm.mesh.triangles.size());
    for (const auto& t : sm.mesh.triangles) out.triangles.push_back({map[size_t(t[0])], map[size_t(t[1])], map[size_t(t[2])]});
    out.region = sm.mesh.region;
    if (sector) {
        // the side pairs (both turn with the rotor or neither), and a rotor sliding node past the stator's copy side the
        // copy of the stator sliding node a sector back
        out.periodic = sm.mesh.periodic;
        out.periodic.pairs.clear();
        std::vector<std::array<int, 2>> pairs;
        for (const auto& pr : sm.mesh.periodic.pairs) pairs.push_back({map[size_t(pr[0])], map[size_t(pr[1])]});
        for (int j = merged; j <= sm.steps; ++j)
            pairs.push_back({map[size_t(sm.slideStator[size_t(j + k - sm.steps)])], map[size_t(sm.slideRotor[size_t(j)])]});
        std::sort(pairs.begin(), pairs.end());
        pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
        out.periodic.pairs = std::move(pairs);
    }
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

double bandTorqueErrorBound(const BandSpec& band, double gap, int sectors) {
    require(gap > 0 && sectors > 0, "Band torque error bound: gap > 0 and sectors > 0");
    const double R = .5 * (band.rInner + band.rOuter), x = 2 * kPi * R / sectors / gap;
    return 0.85 * x * x * std::sqrt(gap / R);
}

std::vector<double> bandVertexAngles(const Arrangement& arr, const BandSpec& band) {
    const double tolR = 1e-6 * band.rOuter; // as buildSectionMesh
    std::vector<double> angles;
    for (const P2& q : arr.vertices) {
        const double r = norm(q);
        double a = std::atan2(q[1], q[0]);
        if (a < 0) a += 2 * kPi;
        if (std::abs(r - band.rInner) <= tolR) angles.push_back(std::min(a, std::nextafter(2 * kPi, 0.0)));
        else if (std::abs(r - band.rOuter) <= tolR) angles.push_back(std::min(a + 2 * kPi, std::nextafter(4 * kPi, 0.0)));
    }
    return angles;
}

double bandSnap(const std::vector<double>& vertexAngles, int sectors) {
    double worst = 0;
    std::vector<std::pair<long long, double>> nodes; // circle x sectors + the nearest node, the move onto it [steps]
    nodes.reserve(vertexAngles.size());
    for (double a : vertexAngles) {
        const double turns = a / (2 * kPi), circle = std::floor(turns), t = (turns - circle) * sectors, k = std::round(t);
        worst = std::max(worst, std::abs(t - k));
        nodes.push_back({static_cast<long long>(circle) * sectors + static_cast<long long>(k) % sectors, t - k});
    }
    std::sort(nodes.begin(), nodes.end());
    // two vertices next to one node, or on neighbouring nodes within 0.2 steps of each other (the mesher's order check
    // after snapping): as half a step
    for (size_t i = 0; i < nodes.size(); ++i) {
        const long long circle = nodes[i].first / sectors;
        size_t j = i + 1;
        long long next = j < nodes.size() ? nodes[j].first : -1;
        if (j == nodes.size() || next / sectors != circle) { // wrap to the circle's first node
            j = i;
            while (j > 0 && nodes[j - 1].first / sectors == circle) --j;
            next = nodes[j].first + sectors;
        }
        if (j == i) continue; // the only vertex of its circle
        if (next == nodes[i].first) return .5;
        if (next == nodes[i].first + 1 && 1 + nodes[j].second - nodes[i].second <= .2) return .5;
    }
    return worst;
}

BandSectorEstimate estimateBandSectors(const BandSpec& band, double gap, double tolerance, double deflection, int multiple,
                                       const std::vector<double>& vertexAngles) {
    require(band.rInner > 0 && band.rOuter > band.rInner && gap > 0 && tolerance > 0 && deflection > 0 && multiple >= 1,
            "Band sector estimate: radii 0 < r_inner < r_outer, gap, tolerance and deflection > 0, multiple >= 1");
    const double R = .5 * (band.rInner + band.rOuter);
    // 0.85 x^2 sqrt(g / R) <= tolerance for the step over the gap x = 2 pi R / (N g); r_outer (1 - cos(pi / N)) <= deflection
    const double x = std::sqrt(tolerance / (0.85 * std::sqrt(gap / R)));
    const double forError = std::ceil(2 * kPi * R / (x * gap) - 1e-9);
    const double forDeflection = deflection >= band.rOuter ? 3 : std::ceil(kPi / std::acos(1 - deflection / band.rOuter) - 1e-9);
    const double need = std::max({forError, forDeflection, 12.0});
    double sectors = std::ceil(need / multiple - 1e-9) * multiple;
    if (!(sectors <= 1e7)) {
        std::ostringstream m;
        m << "gap_band.sectors: auto would need " << sectors << " sectors (gap " << gap << " m at radius " << R << " m, tolerance " << tolerance
          << "): give gap_band.sectors or a larger gap_band.torque_tolerance";
        throw std::runtime_error(m.str());
    }
    // the nodes next to the vertices on the band circles: the fewest within a quarter step, else the nearest; none
    // within 0.4 steps (or two vertices of a circle next to one node) would distort the band's cells or fail the mesh
    if (!vertexAngles.empty()) {
        double best = 1, bestSectors = sectors;
        for (double n = sectors; n <= std::max(sectors, std::ceil(2 * need)) && n <= 1e7; n += multiple) {
            const double s = bandSnap(vertexAngles, int(n));
            if (s <= .25) {
                best = s;
                bestSectors = n;
                break;
            }
            if (s < best) {
                best = s;
                bestSectors = n;
            }
        }
        sectors = bestSectors;
        if (best > .4) {
            std::ostringstream m;
            m << "gap_band.sectors: auto found no count from " << static_cast<long long>(need) << " to " << static_cast<long long>(std::ceil(2 * need))
              << " sectors (multiples of " << multiple
              << ") whose nodes lie next to the " << vertexAngles.size() << " vertices on the band circles (at best " << best
              << " steps away, 0.5: two vertices next to one node): give gap_band.sectors";
            throw std::runtime_error(m.str());
        }
    }
    BandSectorEstimate e;
    e.forError = int(forError);
    e.forDeflection = int(forDeflection);
    e.sectors = int(sectors);
    e.bound = bandTorqueErrorBound(band, gap, e.sectors);
    e.snap = bandSnap(vertexAngles, e.sectors);
    return e;
}
} // namespace omfdm::d3
