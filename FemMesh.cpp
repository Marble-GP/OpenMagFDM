#include "FemMesh.h"
#include "FemConstants.h"

#include "picosha2.h"

#include <CDT.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <map>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <sstream>

namespace omfdm {
namespace fem {

namespace {

// Convert a 3-channel RGB value to a key.
// Undirected edge (a, b) as one 64-bit key, smaller vertex first; sorting
// the keys orders edges exactly as std::pair<int,int>(min, max) would.
static uint64_t edgeKey(int a, int b) {
    if (a > b) std::swap(a, b);
    return ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
}
static int edgeFirst(uint64_t k) { return (int)(uint32_t)(k >> 32); }
static int edgeSecond(uint64_t k) { return (int)(uint32_t)k; }
struct TriKeyHash {
    size_t operator()(const std::array<int,3>& k) const {
        uint64_t h = 1469598103934665603ull;
        for (int v : k) { h ^= (uint32_t)v; h *= 1099511628211ull; }
        return (size_t)h;
    }
};

static uint32_t rgbKey(const cv::Vec3b& p) {
    return (uint32_t(p[0]) << 16) | (uint32_t(p[1]) << 8) | uint32_t(p[2]);
}

static double signedPolygonArea(const std::vector<Point2D>& poly) {
    double area = 0.0;
    if (poly.size() < 3) return 0.0;
    for (size_t i = 0; i < poly.size(); ++i) {
        const auto& a = poly[i];
        const auto& b = poly[(i + 1) % poly.size()];
        area += a.x * b.y - b.x * a.y;
    }
    return 0.5 * area;
}

// Douglas-Peucker.
static double perpDist(const Point2D& p, const Point2D& a, const Point2D& b) {
    double dx = b.x - a.x, dy = b.y - a.y;
    double len = std::hypot(dx, dy);
    if (len < kDegenerate) return std::hypot(p.x - a.x, p.y - a.y);
    return std::fabs(dy * (p.x - a.x) - dx * (p.y - a.y)) / len;
}

// Every dropped point i stays within tol[i] of the line of its segment.
static void dpRecurse(const std::vector<Point2D>& pts, size_t first, size_t last,
                      const std::vector<double>& tol, std::vector<char>& keep) {
    std::vector<std::pair<size_t,size_t>> stack;
    stack.push_back({first, last});
    while (!stack.empty()) {
        const auto range = stack.back();
        stack.pop_back();
        double excess = 0.0;
        size_t idx = 0;
        for (size_t i = range.first + 1; i < range.second; ++i) {
            const double d = perpDist(pts[i], pts[range.first], pts[range.second]) - tol[i];
            if (d > excess) { excess = d; idx = i; }
        }
        if (idx != 0) {
            keep[idx] = 1;
            stack.push_back({range.first, idx});
            stack.push_back({idx, range.second});
        }
    }
}

static std::vector<Point2D> douglasPeucker(const std::vector<Point2D>& in, double tol) {
    if (in.size() < 3) return in;
    std::vector<char> keep(in.size(), 0);
    keep.front() = 1; keep.back() = 1;
    dpRecurse(in, 0, in.size() - 1, std::vector<double>(in.size(), tol), keep);
    std::vector<Point2D> out;
    for (size_t i = 0; i < in.size(); ++i) if (keep[i]) out.push_back(in[i]);
    if (out.size() < 3) return in;
    return out;
}

static double arcLen(const std::vector<Point2D>& p) {
    double s = 0;
    for (size_t i = 1; i < p.size(); ++i) s += std::hypot(p[i].x - p[i-1].x, p[i].y - p[i-1].y);
    return s;
}

// Resample a closed polyline to uniform spacing (arc-length parametrised).
static std::vector<Point2D> resampleClosed(const std::vector<Point2D>& in, double spacing) {
    if (in.size() < 3 || spacing <= 0) return in;
    const size_t n = in.size();
    // Resample each edge independently, always keeping the original vertices
    // exactly. Uniform arc-length sampling of the whole loop
    // (ceil(total/spacing) points at k/count*total) silently cuts every
    // polygon corner whenever total/spacing is not an exact integer ratio:
    // the corner's arc position then falls between two samples and the CDT
    // polygon is chamfered, leaving corner pixels outside the mesh (NaN
    // exports) and distorting material interfaces.
    std::vector<Point2D> out;
    for (size_t i = 0; i < n; ++i) {
        const Point2D& a = in[i];
        const Point2D& b = in[(i + 1) % n];
        const double segLen = std::hypot(b.x - a.x, b.y - a.y);
        if (!out.empty() &&
            std::hypot(a.x - out.back().x, a.y - out.back().y) < 1e-12)
            continue; // duplicate/degenerate joint
        out.push_back(a);
        if (segLen < kDegenerate) continue;
        const int sub = std::max(1, (int)std::ceil(segLen / spacing));
        for (int k = 1; k < sub; ++k) {
            const double t = (double)k / (double)sub;
            out.push_back({a.x + t * (b.x - a.x), a.y + t * (b.y - a.y)});
        }
    }
    return out;
}


static double minAngleDeg(const std::vector<Point2D>& tri) {
    // triangle vertices tri[0..2]
    auto ang = [&](int i, int j, int k) {
        double ax = tri[j].x - tri[i].x, ay = tri[j].y - tri[i].y;
        double bx = tri[k].x - tri[i].x, by = tri[k].y - tri[i].y;
        double dot = ax*bx + ay*by;
        double la = std::hypot(ax, ay), lb = std::hypot(bx, by);
        if (la < kDegenerate || lb < kDegenerate) return 0.0;
        double c = dot / (la * lb);
        c = std::max(-1.0, std::min(1.0, c));
        return std::acos(c) * 180.0 / M_PI;
    };
    double a1 = ang(0,1,2);
    double a2 = ang(1,0,2);
    double a3 = ang(2,0,1);
    return std::min({a1, a2, a3});
}

} // anon

// ---------- buildMask ----------
std::vector<int> MeshBuilder::buildMask(const cv::Mat& imageRgb,
                                        const std::vector<MaterialDesc>& materials) {
    CV_Assert(imageRgb.type() == CV_8UC3);
    int nx = imageRgb.cols;
    int ny = imageRgb.rows;
    std::vector<int> mask((size_t)nx * ny, 0);
    // map rgb -> material index
    std::map<uint32_t, int> rgbToMat;
    for (size_t m = 0; m < materials.size(); ++m) {
        const auto& md = materials[m];
        uint32_t k = (uint32_t(md.rgb[0]) << 16) | (uint32_t(md.rgb[1]) << 8) | md.rgb[2];
        rgbToMat[k] = (int)m; // 0-based material index
    }
    // mask value = 0-based material index, or kImplicitAirMaterial when the
    // colour is not configured.
    for (int y = 0; y < ny; ++y) {
        for (int x = 0; x < nx; ++x) {
            cv::Vec3b px = imageRgb.at<cv::Vec3b>(y, x);
            uint32_t k = (uint32_t(px[0]) << 16) | (uint32_t(px[1]) << 8) | px[2];
            auto it = rgbToMat.find(k);
            mask[(size_t)y * nx + x] = (it != rgbToMat.end()) ? it->second : kImplicitAirMaterial;
        }
    }
    return mask;
}

// ---------- pixel-edge geometry ----------
// Pixel (i, j) (y up, after the flip) is the cell [i-0.5, i+0.5] x [j-0.5, j+0.5]
// in pixel units around its centre (i, j), which is the FDM node position.
// Material interfaces therefore run along pixel edges ("cracks"), halfway
// between the nodes of two differently labelled pixels, exactly as the FDM
// face averaging sees them. Corner (ci, cj) of the crack lattice sits at
// (ci - 0.5, cj - 0.5) and is clamped to the domain (domainRect), so in a
// nonperiodic direction the outermost half cells are clipped by the boundary.
namespace {
inline Point2D cornerPosition(int ci, int cj, const DomainRect& d, double dx, double dy) {
    const double x = std::min(std::max((ci - 0.5) * dx, d.x0), d.x1);
    const double y = std::min(std::max((cj - 0.5) * dy, d.y0), d.y1);
    return {x, y};
}

// A pixel that is a region of its own across x or y (a 1 px wire or gap; the
// image edge counts as a wall).
bool thinPixel(const std::vector<int>& mask, int nx, int ny, int i, int j) {
    const int m = mask[(size_t)j * nx + i];
    const bool acrossX = (i == 0 || mask[(size_t)j * nx + i - 1] != m) &&
                         (i == nx - 1 || mask[(size_t)j * nx + i + 1] != m);
    const bool acrossY = (j == 0 || mask[(size_t)(j - 1) * nx + i] != m) &&
                         (j == ny - 1 || mask[(size_t)(j + 1) * nx + i] != m);
    return acrossX || acrossY;
}

double distToSegment(const Point2D& p, const Point2D& a, const Point2D& b) {
    const double vx = b.x - a.x, vy = b.y - a.y, len2 = vx*vx + vy*vy;
    double t = len2 > 0.0 ? ((p.x - a.x)*vx + (p.y - a.y)*vy) / len2 : 0.0;
    t = std::min(1.0, std::max(0.0, t));
    return std::hypot(p.x - (a.x + t*vx), p.y - (a.y + t*vy));
}

// First pixel of a 4-connected pixel region that no triangle of its material
// lies in, or -1.
int lostRegionPixel(const std::vector<int>& mask, const FemMesh& mesh) {
    const int nx = mesh.nx, ny = mesh.ny;
    std::vector<int> region((size_t)nx * ny, -1), first, stack;
    for (int seed = 0; seed < nx * ny; ++seed) {
        if (region[seed] >= 0) continue;
        region[seed] = (int)first.size();
        stack.assign(1, seed);
        while (!stack.empty()) {
            const int p = stack.back(); stack.pop_back();
            const int i = p % nx, j = p / nx;
            const int next[4] = {i > 0 ? p - 1 : -1, i + 1 < nx ? p + 1 : -1,
                                 j > 0 ? p - nx : -1, j + 1 < ny ? p + nx : -1};
            for (int q : next)
                if (q >= 0 && region[q] < 0 && mask[q] == mask[p]) { region[q] = region[p]; stack.push_back(q); }
        }
        first.push_back(seed);
    }
    std::vector<char> found(first.size(), 0);
    for (const auto& t : mesh.triangles) {
        const auto& a = mesh.vertices[t.v[0]].p;
        const auto& b = mesh.vertices[t.v[1]].p;
        const auto& c = mesh.vertices[t.v[2]].p;
        int i, j;
        if (mesh.polar.enabled) {
            const Point2D l = mesh.lattice({(a.x+b.x+c.x) / 3.0, (a.y+b.y+c.y) / 3.0});
            i = std::min(nx - 1, std::max(0, (int)std::lround(l.x)));
            j = std::min(ny - 1, std::max(0, (int)std::lround(l.y)));
        } else {
            i = std::min(nx - 1, std::max(0, (int)std::lround((a.x+b.x+c.x) / (3.0*mesh.dx))));
            j = std::min(ny - 1, std::max(0, (int)std::lround((a.y+b.y+c.y) / (3.0*mesh.dy))));
        }
        if (mask[(size_t)j * nx + i] == t.material) found[region[(size_t)j * nx + i]] = 1;
    }
    for (size_t r = 0; r < found.size(); ++r) if (!found[r]) return first[r];
    return -1;
}

// Remove interior points collinear with their neighbours (integer corners).
std::vector<std::pair<int,int>> dropCollinear(const std::vector<std::pair<int,int>>& in, bool closed) {
    if (in.size() < 3) return in;
    std::vector<std::pair<int,int>> out;
    const size_t n = in.size();
    for (size_t k = 0; k < n; ++k) {
        const bool endpoint = !closed && (k == 0 || k + 1 == n);
        if (!endpoint) {
            const auto& a = in[(k + n - 1) % n];
            const auto& b = in[k];
            const auto& c = in[(k + 1) % n];
            const long long cross = (long long)(b.first - a.first) * (c.second - a.second) -
                                    (long long)(b.second - a.second) * (c.first - a.first);
            if (cross == 0) continue;
        }
        out.push_back(in[k]);
    }
    return out;
}

// One interface polyline between two junctions (or a closed loop) of the
// crack graph. Every crack between two differently labelled pixels belongs to
// exactly one chain, so each interface is simplified once and shared by both
// materials.
struct CrackChain {
    std::vector<std::pair<int,int>> corners;
    bool closed = false;
};

std::vector<CrackChain> interfaceChains(const std::vector<int>& mask, int nx, int ny) {
    const int W = nx + 1;
    auto label = [&](int i, int j) { return mask[(size_t)j * nx + i]; };
    auto key = [&](int ci, int cj) { return cj * W + ci; };
    std::map<int, std::vector<int>> adj;
    auto addCrack = [&](int a, int b) { adj[a].push_back(b); adj[b].push_back(a); };
    for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) {
            if (i + 1 < nx && label(i, j) != label(i + 1, j)) addCrack(key(i + 1, j), key(i + 1, j + 1));
            if (j + 1 < ny && label(i, j) != label(i, j + 1)) addCrack(key(i, j + 1), key(i + 1, j + 1));
        }
    for (auto& kv : adj) std::sort(kv.second.begin(), kv.second.end());
    auto isJunction = [&](int k) {
        const int ci = k % W, cj = k / W;
        // Corners whose clamped position lies on the domain boundary end a chain.
        if (ci == 0 || cj == 0 || ci == nx || cj == ny) return true;
        return adj.at(k).size() != 2;
    };
    std::set<std::pair<int,int>> used;
    auto edgeKey = [](int a, int b) { return std::make_pair(std::min(a, b), std::max(a, b)); };
    auto toCorner = [&](int k) { return std::make_pair(k % W, k / W); };
    std::vector<CrackChain> chains;
    for (const auto& kv : adj) {
        if (!isJunction(kv.first)) continue;
        for (int nb : kv.second) {
            if (used.count(edgeKey(kv.first, nb))) continue;
            CrackChain ch;
            ch.corners.push_back(toCorner(kv.first));
            int prev = kv.first, cur = nb;
            used.insert(edgeKey(prev, cur));
            ch.corners.push_back(toCorner(cur));
            while (!isJunction(cur)) {
                const auto& a = adj.at(cur);
                const int next = (a[0] != prev) ? a[0] : a[1];
                if (used.count(edgeKey(cur, next))) break;
                used.insert(edgeKey(cur, next));
                prev = cur; cur = next;
                ch.corners.push_back(toCorner(cur));
            }
            chains.push_back(std::move(ch));
        }
    }
    // Closed interfaces without a junction (an island boundary).
    for (const auto& kv : adj) {
        for (int nb : kv.second) {
            if (used.count(edgeKey(kv.first, nb))) continue;
            CrackChain ch;
            ch.closed = true;
            const int start = kv.first;
            int prev = start, cur = nb;
            used.insert(edgeKey(prev, cur));
            ch.corners.push_back(toCorner(start));
            while (cur != start) {
                ch.corners.push_back(toCorner(cur));
                const auto& a = adj.at(cur);
                int next = -1;
                for (int c : a) if (c != prev && !used.count(edgeKey(cur, c))) { next = c; break; }
                if (next < 0) break;
                used.insert(edgeKey(cur, next));
                prev = cur; cur = next;
            }
            chains.push_back(std::move(ch));
        }
    }
    return chains;
}

// Douglas-Peucker with both endpoints fixed (open polyline).
std::vector<Point2D> simplifyOpen(const std::vector<Point2D>& in, const std::vector<double>& tol) {
    if (in.size() < 3) return in;
    std::vector<char> keep(in.size(), 0);
    keep.front() = 1; keep.back() = 1;
    dpRecurse(in, 0, in.size() - 1, tol, keep);
    std::vector<Point2D> out;
    for (size_t i = 0; i < in.size(); ++i) if (keep[i]) out.push_back(in[i]);
    return out;
}

// Subdivide every segment to at most `spacing`, keeping the vertices.
std::vector<Point2D> resampleOpen(const std::vector<Point2D>& in, double spacing) {
    if (in.size() < 2 || spacing <= 0) return in;
    std::vector<Point2D> out;
    for (size_t i = 0; i + 1 < in.size(); ++i) {
        const Point2D& a = in[i];
        const Point2D& b = in[i + 1];
        out.push_back(a);
        const double segLen = std::hypot(b.x - a.x, b.y - a.y);
        const int sub = std::max(1, (int)std::ceil(segLen / spacing - 1e-9));
        for (int k = 1; k < sub; ++k) {
            const double t = (double)k / (double)sub;
            out.push_back({a.x + t * (b.x - a.x), a.y + t * (b.y - a.y)});
        }
    }
    out.push_back(in.back());
    return out;
}
} // namespace

// ---------- extractContours ----------
// Per-material boundary loops along pixel edges (outer CCW, holes CW), in
// metres, clamped to the domain. Diagonally touching pixels belong to
// separate loops (4-connectivity, as the FDM stencil couples them).
std::vector<Contour> MeshBuilder::extractContours(const std::vector<int>& mask,
                                                  int nx, int ny,
                                                  double dx, double dy,
                                                  bool periodicX, bool periodicY) {
    const DomainRect domain = domainRect(nx, ny, dx, dy, periodicX, periodicY);
    std::vector<Contour> result;
    if (nx <= 0 || ny <= 0 || (int)mask.size() != nx * ny) return result;
    const int W = nx + 1;
    auto key = [&](int ci, int cj) { return cj * W + ci; };
    std::set<int> mats(mask.begin(), mask.end());
    for (int mid : mats) {
        auto in = [&](int i, int j) { return i >= 0 && j >= 0 && i < nx && j < ny && mask[(size_t)j * nx + i] == mid; };
        // Directed cracks with `mid` on the left.
        std::map<int, std::vector<int>> out;
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                if (!in(i, j)) continue;
                if (!in(i, j - 1)) out[key(i, j)].push_back(key(i + 1, j));
                if (!in(i + 1, j)) out[key(i + 1, j)].push_back(key(i + 1, j + 1));
                if (!in(i, j + 1)) out[key(i + 1, j + 1)].push_back(key(i, j + 1));
                if (!in(i - 1, j)) out[key(i, j + 1)].push_back(key(i, j));
            }
        while (true) {
            auto it = out.begin();
            while (it != out.end() && it->second.empty()) ++it;
            if (it == out.end()) break;
            const int start = it->first;
            std::vector<std::pair<int,int>> loop;
            int cur = start, dirX = 0, dirY = 0;
            bool first = true;
            while (first || cur != start) {
                auto& cand = out[cur];
                if (cand.empty()) break;
                // Prefer the right turn, then straight, then left: keeps
                // diagonally touching regions apart.
                size_t pick = 0;
                if (!first && cand.size() > 1) {
                    int bestRank = 9;
                    for (size_t c = 0; c < cand.size(); ++c) {
                        const int ex = cand[c] % W - cur % W, ey = cand[c] / W - cur / W;
                        const int rank = (ex == dirY && ey == -dirX) ? 0 : (ex == dirX && ey == dirY) ? 1 : 2;
                        if (rank < bestRank) { bestRank = rank; pick = c; }
                    }
                }
                const int next = cand[pick];
                cand.erase(cand.begin() + pick);
                loop.push_back({cur % W, cur / W});
                dirX = next % W - cur % W; dirY = next / W - cur / W;
                cur = next;
                first = false;
            }
            const auto corners = dropCollinear(loop, true);
            if (corners.size() < 3) continue;
            Contour c;
            for (const auto& q : corners) c.points.push_back(cornerPosition(q.first, q.second, domain, dx, dy));
            c.materialInside = mid;
            c.materialOutside = -1;
            c.isHole = signedPolygonArea(c.points) < 0.0;
            result.push_back(std::move(c));
        }
    }
    return result;
}

// ---------- simplifyContour ----------
std::vector<Point2D> MeshBuilder::simplifyContour(const std::vector<Point2D>& in,
                                                  double tolerance,
                                                  double minSpacing,
                                                  double maxSpacing) {
    if (in.size() < 3) return in;
    // Remove consecutive duplicates.
    std::vector<Point2D> dedup;
    for (const auto& p : in) {
        if (dedup.empty() || std::hypot(p.x-dedup.back().x, p.y-dedup.back().y) > 1e-12) dedup.push_back(p);
    }
    if (dedup.size() < 3) return in;
    // Remove collinear middle points.
    std::vector<Point2D> clean;
    clean.push_back(dedup[0]);
    for (size_t i = 1; i + 1 < dedup.size(); ++i) {
        const Point2D& a = clean.back();
        const Point2D& b = dedup[i];
        const Point2D& c = dedup[i+1];
        double cross = (b.x-a.x)*(c.y-a.y) - (b.y-a.y)*(c.x-a.x);
        if (std::fabs(cross) > 1e-12) clean.push_back(b);
    }
    clean.push_back(dedup.back());
    if (clean.size() < 3) clean = dedup;

    double tol = tolerance > 0 ? tolerance : 1e-12;
    auto dp = douglasPeucker(clean, tol);
    double L = arcLen(dp);
    if (L < kDegenerate) return dp;
    double spacing = minSpacing > 0 ? minSpacing : (maxSpacing > 0 ? maxSpacing * 0.5 : L / (double)dp.size());
    if (maxSpacing > 0 && spacing > maxSpacing) spacing = maxSpacing;
    if (minSpacing > 0 && spacing < minSpacing) spacing = minSpacing;
    auto rs = resampleClosed(dp, spacing);
    if (rs.size() < 3) return dp;
    return rs;
}

// ---------- build ----------
namespace {
// Extra interior node of a narrow gap: its lattice position (pixel units, y
// up) and the gap's target node spacing h [m].
// onInterface: on a body's interface (a pixel edge), to subdivide it.
struct GapSeed { Point2D lattice; double h; bool onInterface; };

// Nodes for air gaps between two different bodies (8-connected regions of
// MaterialDesc::body pixels, across periodic seams) that are narrower than
// opts.gapLayers * minS [m]: such a gap would otherwise be crossed by one or
// two elements, and the field (and the force on the bodies, which is read
// from the gap) loses its accuracy there. Each gap pixel gets a regular
// sub-grid of spacing h = width / gapLayers along both lattice directions,
// so that a gap of width w has gapLayers element layers across. The nodes lie
// on the lattice, independent of where a body moves, so a slide of whole
// pixels leaves the gap nodes in place. sizeOf(i, j, sx, sy) gives the
// physical size [m] of pixel (i, j) along the lattice x and y directions.
// The domain sides in walls[] (low x, high x, low y, high y; a nonperiodic
// side, which also holds the reaction of the boundary condition) count as one
// more body, with its face on the side (lattice 0 or n - 1).
template <class SizeFn>
std::vector<GapSeed> gapSeeds(const std::vector<int>& mask, int nx, int ny,
                              const std::vector<MaterialDesc>& materials,
                              const MeshBuildOptions& opts, SizeFn sizeOf, double minS,
                              const bool walls[4]) {
    std::vector<GapSeed> out;
    if (opts.gapLayers <= 0 || nx < 2 || ny < 2 || !(minS > 0.0)) return out;
    const size_t N = (size_t)nx * ny;
    auto isBody = [&](size_t k) {
        const int m = mask[k];
        return m >= 0 && m < (int)materials.size() && materials[m].body;
    };
    // Neighbour (i + di, j + dj), wrapped across a periodic side.
    auto neighbour = [&](int i, int j, int di, int dj, size_t& k) {
        int a = i + di, b = j + dj;
        if (a < 0 || a >= nx) { if (!opts.periodicX) return false; a = (a % nx + nx) % nx; }
        if (b < 0 || b >= ny) { if (!opts.periodicY) return false; b = (b % ny + ny) % ny; }
        k = (size_t)b * nx + a;
        return true;
    };
    // Bodies: union-find over 8-connected body pixels.
    std::vector<size_t> parent(N);
    for (size_t k = 0; k < N; ++k) parent[k] = k;
    auto find = [&](size_t k) {
        while (parent[k] != k) { parent[k] = parent[parent[k]]; k = parent[k]; }
        return k;
    };
    bool anyBody = false;
    for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) {
            const size_t k = (size_t)j * nx + i;
            if (!isBody(k)) continue;
            anyBody = true;
            static const int dirs[4][2] = {{1, 0}, {0, 1}, {1, 1}, {1, -1}};
            for (const auto& d : dirs) {
                size_t q;
                if (neighbour(i, j, d[0], d[1], q) && isBody(q)) parent[find(k)] = find(q);
            }
        }
    if (!anyBody) return out;
    const double gapMax = opts.gapLayers * minS;
    // Window half-widths (pixels) and a chessboard distance to the nearest
    // body, so that pixels far from every body are skipped.
    constexpr int kMaxWindowPx = 64;
    std::vector<int> cheb(N, INT_MAX);
    std::vector<size_t> queue;
    queue.reserve(N);
    for (size_t k = 0; k < N; ++k) if (isBody(k)) { cheb[k] = 0; queue.push_back(k); }
    for (size_t head = 0; head < queue.size(); ++head) {
        const size_t k = queue[head];
        if (cheb[k] >= kMaxWindowPx) continue;
        const int i = (int)(k % nx), j = (int)(k / nx);
        for (int dj = -1; dj <= 1; ++dj)
            for (int di = -1; di <= 1; ++di) {
                size_t q;
                if ((di || dj) && neighbour(i, j, di, dj, q) && cheb[q] == INT_MAX) {
                    cheb[q] = cheb[k] + 1;
                    queue.push_back(q);
                }
            }
    }
    // On a wall (the side through an edge pixel's centre): an interface
    // node; beyond it: none.
    auto place = [&](double u, double v, double h, bool onIface) {
        const double eps = 1e-9;
        if ((walls[0] && u < -eps) || (walls[1] && u > nx - 1 + eps) ||
            (walls[2] && v < -eps) || (walls[3] && v > ny - 1 + eps)) return;
        const bool onWall = (walls[0] && std::fabs(u) <= eps) || (walls[1] && std::fabs(u - (nx - 1)) <= eps) ||
                            (walls[2] && std::fabs(v) <= eps) || (walls[3] && std::fabs(v - (ny - 1)) <= eps);
        out.push_back({{u, v}, h, onIface || onWall});
    };
    for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) {
            const size_t k = (size_t)j * nx + i;
            if (isBody(k)) continue;
            double sx = 0.0, sy = 0.0;
            sizeOf(i, j, sx, sy);
            if (!(sx > 0.0) || !(sy > 0.0)) continue;
            const int rx = std::min(kMaxWindowPx, (int)std::ceil(gapMax / sx) + 1);
            const int ry = std::min(kMaxWindowPx, (int)std::ceil(gapMax / sy) + 1);
            // Distances to the walls' faces (the sides themselves).
            const double wallFace[4] = {i * sx, (nx - 1 - i) * sx, j * sy, (ny - 1 - j) * sy};
            double wallD = 1e300;
            for (int w = 0; w < 4; ++w) if (walls[w]) wallD = std::min(wallD, wallFace[w]);
            if (cheb[k] > std::max(rx, ry) && wallD >= gapMax) continue;
            // The nearest body (face distance d1) and the nearest other body
            // or wall (d2): the gap's width is d1 + d2.
            double d1 = 1e300, d2 = 1e300;
            size_t l1 = SIZE_MAX, l2 = SIZE_MAX;
            auto offer = [&](double d, size_t l) {
                if (l == l1) { d1 = std::min(d1, d); return; }
                if (l == l2) {
                    d2 = std::min(d2, d);
                    if (d2 < d1) { std::swap(d1, d2); std::swap(l1, l2); }
                    return;
                }
                if (d < d1) { d2 = d1; l2 = l1; d1 = d; l1 = l; }
                else if (d < d2) { d2 = d; l2 = l; }
            };
            if (cheb[k] <= std::max(rx, ry))
                for (int dj = -ry; dj <= ry; ++dj)
                    for (int di = -rx; di <= rx; ++di) {
                        size_t q;
                        if (!neighbour(i, j, di, dj, q) || !isBody(q)) continue;
                        // Centre distance less half the pixel along the main direction.
                        const double ax = std::fabs(di * sx), ay = std::fabs(dj * sy);
                        offer(std::max(0.0, std::hypot(ax, ay) - 0.5 * (ax >= ay ? sx : sy)), find(q));
                    }
            const size_t kWall = SIZE_MAX - 1;
            if (wallD < gapMax) offer(wallD, kWall);
            if (l2 == SIZE_MAX || (l1 == kWall && l2 == kWall)) continue;
            const double width = d1 + d2;
            if (!(width > 0.0) || width >= gapMax) continue;
            const double h = width / opts.gapLayers;
            const int kx = std::max(1, (int)std::ceil(sx / h - 1e-9));
            const int ky = std::max(1, (int)std::ceil(sy / h - 1e-9));
            // Interior nodes; a node on a pixel edge that is a body's
            // interface goes onto the interface (subdividing it, so that the
            // elements next to the body are not stretched along it).
            size_t q;
            const bool bodyLowX = neighbour(i, j, -1, 0, q) && isBody(q);
            const bool bodyLowY = neighbour(i, j, 0, -1, q) && isBody(q);
            const bool bodyHighX = neighbour(i, j, 1, 0, q) && isBody(q);
            const bool bodyHighY = neighbour(i, j, 0, 1, q) && isBody(q);
            for (int b = 0; b < ky; ++b)
                for (int a = 0; a < kx; ++a) {
                    const bool onX = a == 0 && bodyLowX, onY = b == 0 && bodyLowY;
                    if (onX && onY) continue; // a body's corner
                    place(i - 0.5 + (double)a / kx, j - 0.5 + (double)b / ky, h, onX || onY);
                }
            for (int b = 1; b < ky && bodyHighX; ++b) place(i + 0.5, j - 0.5 + (double)b / ky, h, true);
            for (int a = 1; a < kx && bodyHighY; ++a) place(i - 0.5 + (double)a / kx, j + 0.5, h, true);
        }
    return out;
}

// Gap nodes kept clear of the constraint segments (an interface simplified
// across a pixel, or a source-free material's interface on a pixel edge).
constexpr double kGapSeedClearance = 0.3; // of the gap's node spacing
// An interface node is moved onto the nearest constraint segment within this
// fraction of the node spacing (a polar arc is meshed as chords), else dropped.
constexpr double kGapSeedSnap = 0.25;

double nearestOnSegment(const Point2D& p, const Point2D& a, const Point2D& b, Point2D& onSeg) {
    const double ex = b.x - a.x, ey = b.y - a.y, l2 = ex * ex + ey * ey;
    double t = l2 > 0.0 ? ((p.x - a.x) * ex + (p.y - a.y) * ey) / l2 : 0.0;
    t = std::max(0.0, std::min(1.0, t));
    onSeg = {a.x + t * ex, a.y + t * ey};
    return std::hypot(p.x - onSeg.x, p.y - onSeg.y);
}

// Position of gap node s (p in metres on input) against the constraint
// segments near it: an interior node must keep clear of them, an interface
// node goes onto the nearest one (not next to its ends, which are nodes
// already). False drops the node.
bool placeGapSeed(const std::vector<std::pair<Point2D,Point2D>>& segs, const GapSeed& s, Point2D& p) {
    if (!s.onInterface) {
        for (const auto& sg : segs)
            if (distToSegment(p, sg.first, sg.second) < kGapSeedClearance * s.h) return false;
        return true;
    }
    double best = 1e300;
    Point2D bestP = p;
    const std::pair<Point2D,Point2D>* bestSeg = nullptr;
    for (const auto& sg : segs) {
        Point2D on;
        const double d = nearestOnSegment(p, sg.first, sg.second, on);
        if (d < best) { best = d; bestP = on; bestSeg = &sg; }
    }
    if (!bestSeg || best > kGapSeedSnap * s.h) return false;
    if (std::hypot(bestP.x - bestSeg->first.x, bestP.y - bestSeg->first.y) < kGapSeedClearance * s.h ||
        std::hypot(bestP.x - bestSeg->second.x, bestP.y - bestSeg->second.y) < kGapSeedClearance * s.h) return false;
    p = bestP;
    return true;
}

// Target element size [m] per pixel: the fem_max_spacing of its material
// (else maxS), never below minS. With opts.maxGrowthRatio g > 1 it is
// graded: the interface pixels and those on a wall (walls[] as gapSeeds)
// get minS, and h(p) <= h(q) + (g - 1) |p - q| between pixels (two chamfer
// sweeps over the 8 neighbours with the metric of sizeOf, repeated until no
// value changes). Neighbours wrap across a periodic side (opts.periodicX/Y,
// also the theta seam of a polar full turn). Empty when the size is maxS
// everywhere.
template <class SizeFn>
std::vector<double> sizeField(const std::vector<int>& mask, int nx, int ny,
                              const std::vector<MaterialDesc>& materials,
                              const MeshBuildOptions& opts, SizeFn sizeOf,
                              double minS, double maxS, const bool walls[4]) {
    const bool graded = opts.maxGrowthRatio > 1.0;
    bool sized = false;
    for (const auto& m : materials) sized = sized || m.maxSpacing > 0.0;
    if ((!graded && !sized) || nx < 1 || ny < 1) return {};
    const size_t N = (size_t)nx * ny;
    std::vector<double> h(N);
    for (size_t k = 0; k < N; ++k) {
        const int m = mask[k];
        const bool own = m >= 0 && m < (int)materials.size() && materials[m].maxSpacing > 0.0;
        h[k] = std::max(own ? materials[m].maxSpacing : maxS, minS);
    }
    if (!graded) return h;
    // Pixel (a, b), wrapped across a periodic side; false outside the image.
    auto at = [&](int a, int b, size_t& k) {
        if (a < 0 || a >= nx) { if (!opts.periodicX) return false; a = (a % nx + nx) % nx; }
        if (b < 0 || b >= ny) { if (!opts.periodicY) return false; b = (b % ny + ny) % ny; }
        k = (size_t)b * nx + a;
        return true;
    };
    for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) {
            const size_t k = (size_t)j * nx + i;
            bool edge = (walls[0] && i == 0) || (walls[1] && i == nx - 1) ||
                        (walls[2] && j == 0) || (walls[3] && j == ny - 1);
            static const int four[4][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};
            for (const auto& o : four) {
                size_t q = 0;
                if (!edge && at(i + o[0], j + o[1], q) && mask[q] != mask[k]) edge = true;
            }
            if (edge) h[k] = minS;
        }
    const double slope = opts.maxGrowthRatio - 1.0;
    static const int back[4][2] = {{-1, 0}, {-1, -1}, {0, -1}, {1, -1}}; // visited before (i, j)
    for (int iter = 0; iter < 64; ++iter) {
        bool changed = false;
        for (int sgn : {1, -1})
            for (int jj = 0; jj < ny; ++jj) {
                const int j = sgn > 0 ? jj : ny - 1 - jj;
                for (int ii = 0; ii < nx; ++ii) {
                    const int i = sgn > 0 ? ii : nx - 1 - ii;
                    double sx = 0.0, sy = 0.0;
                    sizeOf(i, j, sx, sy);
                    double& hk = h[(size_t)j * nx + i];
                    for (const auto& o : back) {
                        size_t q = 0;
                        if (!at(i + sgn * o[0], j + sgn * o[1], q)) continue;
                        const double v = h[q] + slope * std::hypot(o[0] * sx, o[1] * sy);
                        if (v < hk * (1.0 - 1e-12)) { hk = v; changed = true; }
                    }
                }
            }
        if (!changed) break;
    }
    return h;
}

// Interior grid points: the cells of the uniform grid at `step` from (x0, y0)
// (centres up to (x1, y1)), each split while it is larger than the smallest
// target size in it, so that the node spacing never exceeds the target.
// cellTargets(cx, cy, c, lo, hi) gives the smallest and largest target in
// the cell: a cell whose targets differ by less than a factor 2 is split into
// n x n cells of c / n <= lo (n = ceil(c / lo)), any other into 2 x 2 (to
// follow a graded size). emit(x, y) gets the leaf centres in the box, in the
// order of the uniform grid (with a target of `step` everywhere, the points
// of the uniform grid); it returns false to stop the generation.
template <class TargetFn, class EmitFn>
void sizedGrid(double x0, double y0, double x1, double y1, double step, TargetFn cellTargets, EmitFn emit) {
    bool stop = false;
    std::function<void(double, double, double)> cell = [&](double cx, double cy, double c) {
        if (stop) return;
        double lo = 0.0, hi = 0.0;
        cellTargets(cx, cy, c, lo, hi);
        if (c > lo * (1.0 + 1e-9)) {
            const int n = hi < 2.0 * lo ? std::max(2, (int)std::ceil(c / lo - 1e-9)) : 2;
            const double sub = c / n;
            for (int b = 0; b < n; ++b)
                for (int a = 0; a < n; ++a)
                    cell(cx - 0.5 * c + (a + 0.5) * sub, cy - 0.5 * c + (b + 0.5) * sub, sub);
            return;
        }
        if (cx >= x0 - 1e-12 && cy >= y0 - 1e-12 && cx <= x1 + 1e-12 && cy <= y1 + 1e-12 && !emit(cx, cy)) stop = true;
    };
    for (double y = y0 + step * 0.5; y - 0.5 * step < y1 - 1e-12 && !stop; y += step)
        for (double x = x0 + step * 0.5; x - 0.5 * step < x1 - 1e-12 && !stop; x += step) cell(x, y, step);
}

// Smallest and largest value of field h over the pixels i0..i1, j0..j1
// (clamped to the image).
void pixelRange(const std::vector<double>& h, int nx, int ny, int i0, int i1, int j0, int j1, double& lo, double& hi) {
    i0 = std::max(0, i0); j0 = std::max(0, j0); i1 = std::min(nx - 1, i1); j1 = std::min(ny - 1, j1);
    lo = 1e300; hi = 0.0;
    for (int j = j0; j <= j1; ++j)
        for (int i = i0; i <= i1; ++i) {
            lo = std::min(lo, h[(size_t)j * nx + i]);
            hi = std::max(hi, h[(size_t)j * nx + i]);
        }
}

// Smallest and largest value of field h (per pixel; pixel (i, j) holds the
// lattice point (i, j)) over the square cell of side c around (cx, cy) [m]
// of a curved lattice, sampled at most `unit` [m] (the smallest pixel size
// in the cell) apart, up to 257 x 257 samples; toLattice maps metres to the
// lattice, and samples outside the domain (inside(lattice) false) are
// skipped. False when no sample is inside.
template <class LatticeFn, class InsideFn>
bool cellRange(const std::vector<double>& h, int nx, int ny, double cx, double cy, double c,
               double unit, LatticeFn toLattice, InsideFn inside, double& lo, double& hi) {
    const int k = std::min(257, std::max(2, (int)std::ceil(c / unit) + 1));
    lo = 1e300; hi = 0.0;
    bool any = false;
    for (int b = 0; b < k; ++b)
        for (int a = 0; a < k; ++a) {
            const Point2D l = toLattice(Point2D{cx - 0.5 * c + c * a / (k - 1), cy - 0.5 * c + c * b / (k - 1)});
            if (!inside(l)) continue;
            const int i = std::min(nx - 1, std::max(0, (int)std::lround(l.x)));
            const int j = std::min(ny - 1, std::max(0, (int)std::lround(l.y)));
            lo = std::min(lo, h[(size_t)j * nx + i]);
            hi = std::max(hi, h[(size_t)j * nx + i]);
            any = true;
        }
    return any;
}

// Grid points by bucket of side b, to keep gap nodes clear of them.
struct PointBuckets {
    double b = 1.0;
    std::unordered_map<uint64_t, std::vector<Point2D>> cells;
    static uint64_t key(long long i, long long j) { return ((uint64_t)(uint32_t)i << 32) | (uint32_t)j; }
    void add(const Point2D& p) { cells[key((long long)std::floor(p.x / b), (long long)std::floor(p.y / b))].push_back(p); }
    // A point closer than r (<= b) to p.
    bool near(const Point2D& p, double r) const {
        const long long i = (long long)std::floor(p.x / b), j = (long long)std::floor(p.y / b);
        for (long long dj = -1; dj <= 1; ++dj)
            for (long long di = -1; di <= 1; ++di) {
                const auto it = cells.find(key(i + di, j + dj));
                if (it == cells.end()) continue;
                for (const auto& q : it->second)
                    if (std::hypot(q.x - p.x, q.y - p.y) < r) return true;
            }
        return false;
    }
};

// Largest target size: the top grid step.
double largestSpacing(const std::vector<MaterialDesc>& materials, double minS, double maxS) {
    double step = std::max(maxS, minS);
    for (const auto& m : materials) step = std::max(step, m.maxSpacing);
    return step;
}

void failTooManyNodes(FemMesh& mesh, int maxNodes) {
    mesh.quality.passed = false;
    mesh.quality.tooLarge = true;
    mesh.quality.failureReason = "the element sizes need more than solver.fem.mesh.max_nodes (" + std::to_string(maxNodes) +
        ") nodes before the angle refinement; raise max_nodes or coarsen fem_max_spacing / max_growth_ratio";
}

// One meshing pass; forcedBoundary are extra nodes on the domain rectangle.
FemMesh buildOnce(const cv::Mat& imageRgb,
                  const std::vector<MaterialDesc>& materials,
                  double dx, double dy,
                  const MeshBuildOptions& opts,
                  const std::vector<Point2D>& extraInterior,
                  const std::vector<Point2D>& forcedBoundary) {
    FemMesh mesh;
    mesh.dx = dx; mesh.dy = dy;

    // flip + convert if needed: assume input is raw BGR from imread.
    cv::Mat rgb;
    if (imageRgb.channels() == 3) {
        cv::cvtColor(imageRgb, rgb, cv::COLOR_BGR2RGB);
    } else {
        rgb = imageRgb.clone();
    }
    cv::Mat flipped;
    cv::flip(rgb, flipped, 0); // y down -> y up

    mesh.nx = flipped.cols;
    mesh.ny = flipped.rows;
    const int nx = mesh.nx, ny = mesh.ny;
    const bool profile = std::getenv("OMFDM_PROFILE") != nullptr;
    auto clk = std::chrono::steady_clock::now();
    auto mark = [&](const char* phase) {
        if (!profile) return;
        const auto now = std::chrono::steady_clock::now();
        std::fprintf(stderr, "FEM_PROFILE mesh_%s %.3f s\n", phase,
                     std::chrono::duration<double>(now - clk).count());
        clk = now;
    };
    const DomainRect domain = domainRect(nx, ny, dx, dy, opts.periodicX, opts.periodicY);
    const double x0 = domain.x0, x1 = domain.x1, y0 = domain.y0, y1 = domain.y1;
    const double Lx = x1 - x0, Ly = y1 - y0;

    auto mask = MeshBuilder::buildMask(flipped, materials);
    mesh.contours = MeshBuilder::extractContours(mask, nx, ny, dx, dy, opts.periodicX, opts.periodicY);

    // Interface chains along pixel edges, each simplified exactly once so the
    // two materials on either side share the same constrained vertices.
    const double tol = opts.boundaryTolerance > 0 ? opts.boundaryTolerance : kDefaultBoundaryTolerancePx * std::min(dx, dy);
    // Next to 1 px features the interface stays less than half a pixel from the
    // pixel edges, so that it cannot reach the pixel centres and erase them.
    const double thinTol = std::min(tol, kThinFeatureTolerancePx * std::min(dx, dy));
    const double minS = opts.minSpacing > 0 ? opts.minSpacing : kDefaultMinSpacingPx * dx;
    const double maxS = opts.maxSpacing > 0 ? opts.maxSpacing : kDefaultMaxSpacingPx * dx;
    std::vector<std::vector<Point2D>> polylines; // constraint polylines
    std::vector<char> polylineClosed;
    std::vector<Point2D> boundaryStops = forcedBoundary; // plus chain ends on the domain boundary
    for (const auto& ch : interfaceChains(mask, nx, ny)) {
        const auto corners = dropCollinear(ch.corners, ch.closed);
        std::vector<Point2D> pts;
        std::vector<double> ptTol;
        for (const auto& q : corners) {
            pts.push_back(cornerPosition(q.first, q.second, domain, dx, dy));
            bool thin = false;
            for (int j = std::max(0, q.second - 1); j <= std::min(ny - 1, q.second); ++j)
                for (int i = std::max(0, q.first - 1); i <= std::min(nx - 1, q.first); ++i)
                    thin = thin || thinPixel(mask, nx, ny, i, j);
            ptTol.push_back(thin ? thinTol : tol);
        }
        if (pts.size() < 2) continue;
        std::vector<Point2D> simp;
        if (ch.closed) {
            // Anchor the loop at its first corner and at the corner farthest
            // from it, then simplify both halves with fixed ends.
            size_t far = 0; double best = -1.0;
            for (size_t k = 0; k < pts.size(); ++k) {
                const double d = std::hypot(pts[k].x - pts[0].x, pts[k].y - pts[0].y);
                if (d > best) { best = d; far = k; }
            }
            std::vector<Point2D> h1(pts.begin(), pts.begin() + far + 1);
            std::vector<Point2D> h2(pts.begin() + far, pts.end());
            h2.push_back(pts[0]);
            std::vector<double> t1(ptTol.begin(), ptTol.begin() + far + 1);
            std::vector<double> t2(ptTol.begin() + far, ptTol.end());
            t2.push_back(ptTol[0]);
            auto s1 = resampleOpen(simplifyOpen(h1, t1), minS);
            auto s2 = resampleOpen(simplifyOpen(h2, t2), minS);
            simp = s1;
            simp.insert(simp.end(), s2.begin() + 1, s2.end() - 1); // drop shared ends
        } else {
            simp = resampleOpen(simplifyOpen(pts, ptTol), minS);
            boundaryStops.push_back(simp.front());
            boundaryStops.push_back(simp.back());
        }
        polylines.push_back(simp);
        polylineClosed.push_back(ch.closed ? 1 : 0);
    }
    // Domain rectangle, split at every chain end lying on it.
    {
        const double eps = 1e-9 * std::max(dx, dy);
        std::vector<std::pair<double,Point2D>> stops; // perimeter parameter
        auto perim = [&](const Point2D& p) -> double {
            if (std::fabs(p.y - y0) < eps) return p.x - x0;
            if (std::fabs(p.x - x1) < eps) return Lx + (p.y - y0);
            if (std::fabs(p.y - y1) < eps) return Lx + Ly + (x1 - p.x);
            if (std::fabs(p.x - x0) < eps) return 2.0 * Lx + Ly + (y1 - p.y);
            return -1.0;
        };
        // Periodic sides take the same stops, so that they are subdivided alike.
        const size_t nStops = boundaryStops.size();
        for (size_t k = 0; k < nStops; ++k) {
            const Point2D p = boundaryStops[k];
            if (opts.periodicX && std::fabs(p.x - x0) < eps) boundaryStops.push_back({x1, p.y});
            if (opts.periodicX && std::fabs(p.x - x1) < eps) boundaryStops.push_back({x0, p.y});
            if (opts.periodicY && std::fabs(p.y - y0) < eps) boundaryStops.push_back({p.x, y1});
            if (opts.periodicY && std::fabs(p.y - y1) < eps) boundaryStops.push_back({p.x, y0});
        }
        const Point2D corners[4] = {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}};
        for (const auto& c : corners) stops.push_back({perim(c), c});
        for (const auto& p : boundaryStops) {
            const double s = perim(p);
            if (s >= 0.0) stops.push_back({s, p});
        }
        std::sort(stops.begin(), stops.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        std::vector<Point2D> ring;
        for (const auto& s : stops)
            if (ring.empty() || std::hypot(s.second.x - ring.back().x, s.second.y - ring.back().y) > eps)
                ring.push_back(s.second);
        if (ring.size() > 1 && std::hypot(ring.front().x - ring.back().x, ring.front().y - ring.back().y) < eps)
            ring.pop_back();
        ring.push_back(ring.front());
        std::vector<Point2D> closedRing = resampleOpen(ring, minS);
        closedRing.pop_back();
        polylines.push_back(closedRing);
        polylineClosed.push_back(1);
    }

    // Interior points: a grid at the target element size (maxSpacing, the
    // materials' fem_max_spacing, graded by max_growth_ratio).
    std::vector<Point2D> allPts;
    for (const auto& pl : polylines) allPts.insert(allPts.end(), pl.begin(), pl.end());
    // A grid point much closer to a constraint than the constraint vertex
    // spacing (e.g. on a pixel-edge line) only forces Ruppert to grade the mesh
    // down to that distance, so grid points within 0.5*minS of a constraint
    // segment are skipped.
    // Top grid step: the largest target size, at most the domain size.
    const double step = std::max(std::max(maxS, minS), std::min(largestSpacing(materials, minS, maxS), std::max(Lx, Ly)));
    const bool walls[4] = {!opts.periodicX, !opts.periodicX, !opts.periodicY, !opts.periodicY};
    const auto pixelSize = [&](int, int, double& sx, double& sy) { sx = dx; sy = dy; };
    const std::vector<double> sizes = sizeField(mask, nx, ny, materials, opts, pixelSize, minS, maxS, walls);
    {
        const double cell = std::max(maxS, minS); // constraint buckets
        const int gx = std::max(1, (int)std::ceil(Lx / cell) + 1), gy = std::max(1, (int)std::ceil(Ly / cell) + 1);
        std::vector<std::vector<std::pair<Point2D,Point2D>>> segGrid((size_t)gx * gy);
        for (size_t pi = 0; pi < polylines.size(); ++pi) {
            const auto& pl = polylines[pi];
            const size_t n = pl.size();
            const size_t segs = polylineClosed[pi] ? n : n - 1;
            for (size_t i = 0; i < segs; ++i) {
                const Point2D a = pl[i], b = pl[(i + 1) % n];
                const int ix0 = std::max(0, (int)std::floor((std::min(a.x, b.x) - x0) / cell) - 1);
                const int ix1 = std::min(gx - 1, (int)std::floor((std::max(a.x, b.x) - x0) / cell) + 1);
                const int iy0 = std::max(0, (int)std::floor((std::min(a.y, b.y) - y0) / cell) - 1);
                const int iy1 = std::min(gy - 1, (int)std::floor((std::max(a.y, b.y) - y0) / cell) + 1);
                for (int cy = iy0; cy <= iy1; ++cy)
                    for (int cx = ix0; cx <= ix1; ++cx) segGrid[(size_t)cy * gx + cx].push_back({a, b});
            }
        }
        const double clearance = 0.5 * minS;
        // Every pixel the cell covers (pixel i spans lattice [i - 1/2, i + 1/2]).
        const auto target = [&](double x, double y, double c, double& lo, double& hi) {
            if (sizes.empty()) { lo = hi = step; return; } // the uniform grid
            pixelRange(sizes, nx, ny, (int)std::lround((x - 0.5 * c) / dx), (int)std::lround((x + 0.5 * c) / dx),
                       (int)std::lround((y - 0.5 * c) / dy), (int)std::lround((y + 0.5 * c) / dy), lo, hi);
        };
        PointBuckets grid;
        grid.b = minS;
        sizedGrid(x0, y0, x1, y1, step, target, [&](double x, double y) {
            const int cx = std::max(0, std::min(gx - 1, (int)std::floor((x - x0) / cell)));
            const int cy = std::max(0, std::min(gy - 1, (int)std::floor((y - y0) / cell)));
            for (const auto& s : segGrid[(size_t)cy * gx + cx])
                if (distToSegment({x, y}, s.first, s.second) < clearance) return true;
            allPts.push_back({x, y});
            if (!sizes.empty()) grid.add({x, y});
            return allPts.size() <= (size_t)opts.maxNodes;
        });
        if (allPts.size() > (size_t)opts.maxNodes) { failTooManyNodes(mesh, opts.maxNodes); return mesh; }
        const double edgeEps = 1e-9 * std::min(dx, dy);
        const auto seeds = gapSeeds(mask, nx, ny, materials, opts, pixelSize, minS, walls);
        for (const auto& s : seeds) {
            const Point2D q{s.lattice.x * dx, s.lattice.y * dy};
            // Interior nodes strictly inside; interface nodes may lie on a side.
            const double in = s.onInterface ? -edgeEps : edgeEps;
            if (q.x < x0 + in || q.x > x1 - in || q.y < y0 + in || q.y > y1 - in) continue;
            const int cx = std::max(0, std::min(gx - 1, (int)std::floor((q.x - x0) / cell)));
            const int cy = std::max(0, std::min(gy - 1, (int)std::floor((q.y - y0) / cell)));
            Point2D p = q;
            // Not next to a grid point of a sized mesh (a near-zero edge).
            if (placeGapSeed(segGrid[(size_t)cy * gx + cx], s, p) && !grid.near(p, std::min(kGapSeedClearance * s.h, grid.b))) {
                allPts.push_back(p);
                ++mesh.gapNodes;
            }
        }
    }
    // Extra interior points (from adaptive refinement).
    for (const auto& p : extraInterior) allPts.push_back(p);

    mark("contours_and_points");
    // Deduplicate vertices by coordinate (CDT requires unique vertices).
    std::map<std::pair<long long,long long>, int> uniqMap;
    std::vector<Point2D> uPts;
    auto vkey = [](const Point2D& p) { return std::make_pair(std::llround(p.x * 1e9), std::llround(p.y * 1e9)); };
    for (const auto& p : allPts) {
        if (uniqMap.emplace(vkey(p), (int)uPts.size()).second) uPts.push_back(p);
    }

    // CDT vertices and constraint edges.
    std::vector<CDT::V2d<double>> verts;
    verts.reserve(uPts.size());
    for (const auto& p : uPts) verts.push_back(CDT::V2d<double>(p.x, p.y));
    std::vector<CDT::Edge> edges;
    std::set<std::pair<int,int>> constraintSet;
    for (size_t pi = 0; pi < polylines.size(); ++pi) {
        const auto& pl = polylines[pi];
        const size_t n = pl.size();
        const size_t segs = polylineClosed[pi] ? n : n - 1;
        for (size_t i = 0; i < segs; ++i) {
            const int a = uniqMap.at(vkey(pl[i]));
            const int b = uniqMap.at(vkey(pl[(i + 1) % n]));
            if (a == b) continue;
            const auto key = std::minmax(a, b);
            if (!constraintSet.insert({key.first, key.second}).second) continue;
            edges.push_back(CDT::Edge((CDT::VertInd)a, (CDT::VertInd)b));
        }
    }

    // A vertex closer than this to a constraint edge is treated as lying on it
    // and splits the edge. With 0, interior grid points or Steiner points that
    // sit on a constraint up to rounding left zero-area slivers and tiny
    // unfilled gaps (FEM_MESH_FAILED on round/slanted shapes at n=256).
    const double minDistToConstraint = 1e-6 * std::min(dx, dy);
    CDT::Triangulation<double> tri(CDT::VertexInsertionOrder::Auto,
                                    CDT::IntersectingConstraintEdges::NotAllowed,
                                    minDistToConstraint);
    mark("prepare_cdt");
    tri.insertVertices(verts);
    mark("cdt_vertices");
    bool refinementFailed = false;
    try {
        tri.insertEdges(edges);
        mark("cdt_edges");
        // Ruppert-style refinement to remove small angles from staircased boundaries.
        const double refineTargetDeg = refinementTargetDeg(opts.minAngleDeg);
        try {
            tri.refineTriangles((CDT::VertInd)opts.maxNodes, CDT::RefinementCriterion::SmallestAngle,
                                CDT::degToRad(refineTargetDeg), nullptr, 1e-9,
                                CDT::RefinementOrder::WorstFirst);
        } catch (...) {
            refinementFailed = true;
        }
    } catch (...) {
        mesh.quality.passed = false;
        mesh.quality.failureReason = "CDT constraint insertion failed";
        return mesh;
    }
    mark("cdt_refine");
    // Constrained (interface + domain boundary) edges after refinement, in
    // CDT vertex indices; remapped below with the vertices.
    std::vector<std::pair<int,int>> fixedCdt;
    for (const auto& e : tri.fixedEdges) fixedCdt.push_back({(int)e.v1(), (int)e.v2()});

    // De-duplicate again after CDT refinement (Steiner insertion can create
    // coincident points), then discard degenerate and out-of-domain triangles.
    std::vector<int> finalIndex(tri.vertices.size(), -1);
    {
        std::map<std::pair<long long,long long>, int> uniq;
        std::vector<int> remap(tri.vertices.size(), -1);
        std::vector<CDT::V2d<double>> newVerts;
        for (size_t i = 0; i < tri.vertices.size(); ++i) {
            const auto& p = tri.vertices[i];
            const auto key = std::make_pair(std::llround(p.x*1e9), std::llround(p.y*1e9));
            auto it = uniq.find(key);
            if (it == uniq.end()) {
                remap[i] = (int)newVerts.size();
                uniq[key] = remap[i];
                newVerts.push_back(p);
            } else remap[i] = it->second;
        }
        std::vector<CDT::Triangle> newTris;
        const double tolDom = 1e-9;
        for (const auto& t : tri.triangles) {
            CDT::Triangle nt = t;
            for (int k=0;k<3;++k) nt.vertices[k] = remap[t.vertices[k]];
            if (nt.vertices[0] == nt.vertices[1] || nt.vertices[1] == nt.vertices[2] || nt.vertices[2] == nt.vertices[0]) continue;
            const auto& a = newVerts[nt.vertices[0]];
            const auto& b = newVerts[nt.vertices[1]];
            const auto& c = newVerts[nt.vertices[2]];
            const double area2 = (b.x-a.x)*(c.y-a.y) - (c.x-a.x)*(b.y-a.y);
            if (std::fabs(area2) < 1e-24) continue;
            const double cx = (a.x+b.x+c.x)/3.0, cy = (a.y+b.y+c.y)/3.0;
            if (cx < x0-tolDom || cx > x1+tolDom || cy < y0-tolDom || cy > y1+tolDom) continue;
            newTris.push_back(nt);
        }
        std::vector<char> used(newVerts.size(), 0);
        for (const auto& t : newTris) for (int k=0;k<3;++k) used[t.vertices[k]] = 1;
        std::vector<int> compact(newVerts.size(), -1);
        std::vector<CDT::V2d<double>> finalVerts;
        for (size_t i=0;i<newVerts.size();++i) if (used[i]) {
            compact[i] = (int)finalVerts.size();
            finalVerts.push_back(newVerts[i]);
        }
        for (auto& t : newTris) for (int k=0;k<3;++k) t.vertices[k] = compact[t.vertices[k]];
        for (size_t i = 0; i < remap.size(); ++i) finalIndex[i] = remap[i] >= 0 ? compact[remap[i]] : -1;
        tri.vertices = finalVerts;
        tri.triangles = newTris;
    }

    mark("dedupe");
    // Build FemMesh.
    mesh.vertices.reserve(tri.vertices.size());
    for (size_t i = 0; i < tri.vertices.size(); ++i) {
        MeshVertex mv;
        mv.p = {tri.vertices[i].x, tri.vertices[i].y};
        mesh.vertices.push_back(mv);
    }
    mesh.triangles.reserve(tri.triangles.size());
    for (const auto& t : tri.triangles) {
        MeshTriangle mt;
        mt.v[0] = (int)t.vertices[0];
        mt.v[1] = (int)t.vertices[1];
        mt.v[2] = (int)t.vertices[2];
        if (mt.v[0] == mt.v[1] || mt.v[0] == mt.v[2] || mt.v[1] == mt.v[2]) continue;
        const auto& a = mesh.vertices[mt.v[0]].p;
        const auto& b = mesh.vertices[mt.v[1]].p;
        const auto& c = mesh.vertices[mt.v[2]].p;
        if (std::fabs((b.x-a.x)*(c.y-a.y) - (c.x-a.x)*(b.y-a.y)) < 1e-18) continue;
        mt.material = kImplicitAirMaterial; // assigned per region below
        mesh.triangles.push_back(mt);
    }

    mark("copy");
    // Repair small triangular gaps left by constrained refinement. A gap whose
    // three boundary edges are all unmatched is filled deterministically; larger
    // holes remain visible to the coverage/non-conformance quality gates.
    {
        // Hashed edge counts, updated incrementally as triangles are added
        // (the former full rebuild per added triangle was quadratic). The
        // boundary edges are visited in sorted order, as before, so the
        // repaired mesh is unchanged.
        std::unordered_map<uint64_t,int> edgeCount;
        std::unordered_set<std::array<int,3>, TriKeyHash> existing;
        edgeCount.reserve(mesh.triangles.size() * 2);
        existing.reserve(mesh.triangles.size() * 2);
        auto addTriangle = [&](const MeshTriangle& t) {
            std::array<int,3> key = {t.v[0],t.v[1],t.v[2]};
            std::sort(key.begin(), key.end());
            existing.insert(key);
            for (int k=0;k<3;++k) ++edgeCount[edgeKey(t.v[k],t.v[(k+1)%3])];
        };
        for (const auto& t : mesh.triangles) addTriangle(t);
        bool added = true;
        while (added) {
            added = false;
            std::vector<uint64_t> boundaryEdges;
            for (const auto& kv : edgeCount) if (kv.second == 1) boundaryEdges.push_back(kv.first);
            std::sort(boundaryEdges.begin(), boundaryEdges.end());
            std::map<int,std::vector<int>> boundaryAdj;
            for (uint64_t e : boundaryEdges) {
                boundaryAdj[edgeFirst(e)].push_back(edgeSecond(e));
                boundaryAdj[edgeSecond(e)].push_back(edgeFirst(e));
            }
            for (const auto& kv : boundaryAdj) {
                const int v = kv.first;
                const auto& adj = kv.second;
                for (size_t i=0;i<adj.size();++i) for (size_t j=i+1;j<adj.size();++j) {
                    int a=adj[i], b=adj[j];
                    auto it=edgeCount.find(edgeKey(a,b));
                    if (it==edgeCount.end() || it->second!=1) continue;
                    std::array<int,3> key={v,a,b}; std::sort(key.begin(),key.end());
                    if (existing.count(key)) continue;
                    const auto& p0=mesh.vertices[v].p; const auto& p1=mesh.vertices[a].p; const auto& p2=mesh.vertices[b].p;
                    const double area2=(p1.x-p0.x)*(p2.y-p0.y)-(p2.x-p0.x)*(p1.y-p0.y);
                    if (std::fabs(area2)<1e-24) continue;
                    if (area2 < 0.0) std::swap(a,b);
                    const double cx=(p0.x+p1.x+p2.x)/3.0, cy=(p0.y+p1.y+p2.y)/3.0;
                    if (cx<x0 || cx>x1 || cy<y0 || cy>y1) continue;
                    MeshTriangle mt; mt.v[0]=v;mt.v[1]=a;mt.v[2]=b;mt.material=kImplicitAirMaterial;
                    mesh.triangles.push_back(mt);
                    addTriangle(mt);
                    added=true;
                    break;
                }
                if (added) break;
            }
        }
    }

    mark("gap_repair");
    // Material per region. Constrained edges partition the mesh into regions
    // that each lie on one side of every interface, so one material per region
    // is exact. It is the area-weighted majority of the pixel under each
    // triangle centroid (nearest pixel centre); a centroid near a simplified
    // diagonal may sample the neighbouring pixel, but never the majority.
    // Per-triangle lookup made the material layout depend on the mesh.
    {
        std::unordered_set<uint64_t> fixedSet;
        for (const auto& e : fixedCdt) {
            const int a = finalIndex[e.first], b = finalIndex[e.second];
            if (a >= 0 && b >= 0 && a != b) fixedSet.insert(edgeKey(a, b));
        }
        // Triangles of each edge in ascending triangle order (as the former
        // map of vectors), from one sort of (edge, triangle) pairs.
        std::vector<std::pair<uint64_t,int>> edgeTriPairs;
        edgeTriPairs.reserve(mesh.triangles.size() * 3);
        for (int ti = 0; ti < (int)mesh.triangles.size(); ++ti)
            for (int k = 0; k < 3; ++k) {
                const auto& t = mesh.triangles[ti];
                edgeTriPairs.push_back({edgeKey(t.v[k], t.v[(k+1)%3]), ti});
            }
        std::sort(edgeTriPairs.begin(), edgeTriPairs.end());
        auto edgeTris = [&](uint64_t e) {
            auto lo = std::lower_bound(edgeTriPairs.begin(), edgeTriPairs.end(), std::make_pair(e, INT_MIN));
            auto hi = lo;
            while (hi != edgeTriPairs.end() && hi->first == e) ++hi;
            return std::make_pair(lo, hi);
        };
        std::vector<int> region(mesh.triangles.size(), -1);
        int regions = 0;
        for (int seed = 0; seed < (int)mesh.triangles.size(); ++seed) {
            if (region[seed] >= 0) continue;
            std::vector<int> members, stack = {seed};
            region[seed] = regions;
            std::map<int, double> votes;
            while (!stack.empty()) {
                const int ti = stack.back(); stack.pop_back();
                members.push_back(ti);
                const auto& t = mesh.triangles[ti];
                const auto& a = mesh.vertices[t.v[0]].p;
                const auto& b = mesh.vertices[t.v[1]].p;
                const auto& c = mesh.vertices[t.v[2]].p;
                const double area = 0.5 * std::fabs((b.x-a.x)*(c.y-a.y) - (c.x-a.x)*(b.y-a.y));
                const int ix = std::min(nx - 1, std::max(0, (int)std::lround((a.x+b.x+c.x) / (3.0*dx))));
                const int iy = std::min(ny - 1, std::max(0, (int)std::lround((a.y+b.y+c.y) / (3.0*dy))));
                votes[mask[(size_t)iy * nx + ix]] += area;
                for (int k = 0; k < 3; ++k) {
                    const uint64_t e = edgeKey(t.v[k], t.v[(k+1)%3]);
                    if (fixedSet.count(e)) continue;
                    const auto range = edgeTris(e);
                    for (auto it = range.first; it != range.second; ++it) {
                        const int nb = it->second;
                        if (region[nb] < 0) { region[nb] = regions; stack.push_back(nb); }
                    }
                }
            }
            int best = kImplicitAirMaterial; double bestArea = -1.0;
            for (const auto& kv : votes) if (kv.second > bestArea) { bestArea = kv.second; best = kv.first; }
            for (int ti : members) mesh.triangles[ti].material = best;
            ++regions;
        }
    }

    mark("regions");
    MeshBuilder::evaluateQuality(mesh, opts, refinementFailed);
    mark("quality");
    if (mesh.quality.passed) {
        // A region that disappeared would silently drop its current or gap.
        const int lost = lostRegionPixel(mask, mesh);
        if (lost >= 0) {
            const int m = mask[lost];
            const std::string name = m >= 0 && m < (int)materials.size() ? materials[m].name : "air";
            mesh.quality.passed = false;
            mesh.quality.failureReason = "a region of material '" + name + "' at image pixel (" +
                std::to_string(lost % nx) + ", " + std::to_string(ny - 1 - lost / nx) +
                ") has no area in the mesh; lower solver.fem.mesh.boundary_tolerance";
        }
    }
    mark("lost_region_check");
    return mesh;
}

// For one periodic direction, append the mirror image of every boundary node
// that has no partner on the opposite side.
void mirrorUnmatched(const FemMesh& mesh, bool xSides, std::vector<Point2D>& forced) {
    const DomainRect d = domainRect(mesh.nx, mesh.ny, mesh.dx, mesh.dy, xSides, !xSides);
    const double low = xSides ? d.x0 : d.y0, high = xSides ? d.x1 : d.y1;
    const double tol = 1e-6 * std::min(mesh.dx, mesh.dy);
    std::vector<double> lo, hi; // coordinate along each of the two sides
    for (const auto& v : mesh.vertices) {
        const double across = xSides ? v.p.x : v.p.y;
        const double along = xSides ? v.p.y : v.p.x;
        if (std::fabs(across - low) < tol) lo.push_back(along);
        if (std::fabs(across - high) < tol) hi.push_back(along);
    }
    std::sort(lo.begin(), lo.end());
    std::sort(hi.begin(), hi.end());
    auto mirror = [&](const std::vector<double>& from, const std::vector<double>& to, double across) {
        for (double c : from) {
            const auto it = std::lower_bound(to.begin(), to.end(), c - tol);
            if (it != to.end() && *it <= c + tol) continue;
            forced.push_back(xSides ? Point2D{across, c} : Point2D{c, across});
        }
    };
    mirror(lo, hi, high);
    mirror(hi, lo, low);
}
} // anon

// ---------- polar lattice ----------
// The pixel lattice is meshed as in buildOnce, in lattice units (pixel
// steps), and mapped to metres by opts.polar before the triangulation, which
// runs in metres. Lattice lines along theta are arcs: every pixel step is a
// vertex before the simplification, so a chord stays within the tolerance of
// the arc. Triangles outside the annulus (sector) are dropped per region,
// and the boundary vertices are put on the exact arcs and rays.
namespace {
struct PolarFrame {
    PolarLattice P;
    DomainRect L;          // lattice domain (pixel units)
    double aMin, aMax, bMin, bMax;
    bool fullTurn, apex;   // apex: rStart == 0, the inner side is the origin
    double a(const Point2D& l) const { return P.rOnColumns ? l.x : l.y; }
    double b(const Point2D& l) const { return P.rOnColumns ? l.y : l.x; }
    Point2D lat(double av, double bv) const { return P.rOnColumns ? Point2D{av, bv} : Point2D{bv, av}; }
    double radius(const Point2D& l) const { return P.rStart + a(l) * P.dr; }
    bool inside(const Point2D& l, double tol) const {
        if (a(l) < aMin - tol || a(l) > aMax + tol) return false;
        return fullTurn || (b(l) >= bMin - tol && b(l) <= bMax + tol);
    }
};

PolarFrame polarFrame(const MeshBuildOptions& opts, int nx, int ny) {
    PolarFrame f;
    f.P = opts.polar;
    f.L = domainRect(nx, ny, 1.0, 1.0, opts.periodicX, opts.periodicY);
    const bool c = f.P.rOnColumns;
    f.aMin = c ? f.L.x0 : f.L.y0; f.aMax = c ? f.L.x1 : f.L.y1;
    f.bMin = c ? f.L.y0 : f.L.x0; f.bMax = c ? f.L.y1 : f.L.x1;
    f.fullTurn = f.P.fullTurn;
    f.apex = f.P.rStart <= 0.0;
    const double turn = 2.0 * M_PI / f.P.dtheta;
    f.P.branchLow = f.fullTurn ? f.bMin : f.bMin - 0.5 * (turn - (f.bMax - f.bMin));
    return f;
}

// Lattice points from a to b (straight in the lattice) with a vertex at
// least every `step` metres and every 1/32 turn; a excluded, b included.
void appendLatticeSegment(const PolarFrame& f, const Point2D& la, const Point2D& lb, double step,
                          std::vector<Point2D>& outLattice) {
    const double da = f.a(lb) - f.a(la), db = f.b(lb) - f.b(la);
    const double rMax = std::max(f.radius(la), f.radius(lb));
    const double len = std::hypot(da * f.P.dr, db * f.P.dtheta * rMax);
    int n = std::max(1, (int)std::ceil(len / step - 1e-9));
    n = std::max(n, (int)std::ceil(std::fabs(db) * f.P.dtheta / (2.0 * M_PI / 32.0) - 1e-9));
    for (int k = 1; k < n; ++k) {
        const double t = (double)k / n;
        outLattice.push_back(f.lat(f.a(la) + t * da, f.b(la) + t * db));
    }
    outLattice.push_back(lb);
}

FemMesh buildPolarOnce(const cv::Mat& imageRgb,
                       const std::vector<MaterialDesc>& materials,
                       const MeshBuildOptions& opts,
                       const std::vector<Point2D>& extraInterior,
                       const std::vector<Point2D>& forcedLattice) {
    FemMesh mesh;
    mesh.dx = mesh.dy = 1.0;
    cv::Mat rgb;
    if (imageRgb.channels() == 3) cv::cvtColor(imageRgb, rgb, cv::COLOR_BGR2RGB);
    else rgb = imageRgb.clone();
    cv::Mat flipped;
    cv::flip(rgb, flipped, 0);
    mesh.nx = flipped.cols;
    mesh.ny = flipped.rows;
    const int nx = mesh.nx, ny = mesh.ny;
    const PolarFrame F = polarFrame(opts, nx, ny);
    mesh.polar = F.P;
    // Full turn: the last theta side is the first one (the same metres, to
    // the bit, so that the two ends of a chain across it are one vertex).
    auto phys = [&](Point2D l) {
        if (F.fullTurn && std::fabs(F.b(l) - F.bMax) < 1e-9) l = F.lat(F.a(l), F.bMin);
        return F.P.toPhysical(l.x, l.y);
    };

    auto mask = MeshBuilder::buildMask(flipped, materials);
    mesh.contours = MeshBuilder::extractContours(mask, nx, ny, 1.0, 1.0, opts.periodicX, opts.periodicY);
    for (auto& c : mesh.contours) for (auto& p : c.points) p = phys(p);

    const double rMaxAll = F.P.rStart + F.aMax * F.P.dr;
    const double minS = opts.minSpacing > 0 ? opts.minSpacing : kDefaultMinSpacingPx * F.P.dr;
    const double maxS = opts.maxSpacing > 0 ? opts.maxSpacing : kDefaultMaxSpacingPx * F.P.dr;
    // Interfaces are simplified in lattice units, as buildOnce does in pixels
    // (a lattice line stays exact, a staircase is smoothed alike), then each
    // lattice segment is mapped to metres with a vertex every minSpacing, so
    // that the chords follow the arcs.
    const double tolL = opts.boundaryTolerance > 0 ? opts.boundaryTolerance / F.P.dr : kDefaultBoundaryTolerancePx;
    const double thinTolL = std::min(tolL, kThinFeatureTolerancePx);
    const double minSL = opts.minSpacing > 0 ? opts.minSpacing / F.P.dr : kDefaultMinSpacingPx;
    auto toMetres = [&](const std::vector<Point2D>& lat, bool closed) {
        std::vector<Point2D> latDense;
        latDense.push_back(lat[0]);
        const size_t n = lat.size(), segs = closed ? n : n - 1;
        for (size_t k = 0; k < segs; ++k) appendLatticeSegment(F, lat[k], lat[(k + 1) % n], minS, latDense);
        if (closed) latDense.pop_back();
        std::vector<Point2D> out;
        for (const auto& l : latDense) out.push_back(phys(l));
        return out;
    };
    std::vector<std::vector<Point2D>> polylines;
    std::vector<char> polylineClosed;
    std::vector<Point2D> stopsL = forcedLattice; // lattice points on the domain boundary
    for (const auto& ch : interfaceChains(mask, nx, ny)) {
        const auto corners = dropCollinear(ch.corners, ch.closed);
        std::vector<Point2D> pts;
        std::vector<double> ptTol;
        for (const auto& q : corners) {
            pts.push_back(cornerPosition(q.first, q.second, F.L, 1.0, 1.0));
            bool thin = false;
            for (int j = std::max(0, q.second - 1); j <= std::min(ny - 1, q.second); ++j)
                for (int i = std::max(0, q.first - 1); i <= std::min(nx - 1, q.first); ++i)
                    thin = thin || thinPixel(mask, nx, ny, i, j);
            ptTol.push_back(thin ? thinTolL : tolL);
        }
        if (pts.size() < 2) continue;
        std::vector<Point2D> simp;
        if (ch.closed) {
            size_t far = 0; double best = -1.0;
            for (size_t k = 0; k < pts.size(); ++k) {
                const double d = std::hypot(pts[k].x - pts[0].x, pts[k].y - pts[0].y);
                if (d > best) { best = d; far = k; }
            }
            if (far == 0) continue;
            std::vector<Point2D> h1(pts.begin(), pts.begin() + far + 1);
            std::vector<Point2D> h2(pts.begin() + far, pts.end());
            h2.push_back(pts[0]);
            std::vector<double> t1(ptTol.begin(), ptTol.begin() + far + 1);
            std::vector<double> t2(ptTol.begin() + far, ptTol.end());
            t2.push_back(ptTol[0]);
            auto s1 = resampleOpen(simplifyOpen(h1, t1), minSL);
            auto s2 = resampleOpen(simplifyOpen(h2, t2), minSL);
            simp = s1;
            simp.insert(simp.end(), s2.begin() + 1, s2.end() - 1);
        } else {
            simp = resampleOpen(simplifyOpen(pts, ptTol), minSL);
            stopsL.push_back(simp.front());
            stopsL.push_back(simp.back());
        }
        simp = toMetres(simp, ch.closed);
        polylines.push_back(simp);
        polylineClosed.push_back(ch.closed ? 1 : 0);
    }
    // Full turn: the seam ray between the first and the last theta row is an
    // interface wherever their pixels differ (interfaceChains sees the image
    // edge there).
    if (F.fullTurn) {
        const int na = F.P.rOnColumns ? nx : ny, nb = F.P.rOnColumns ? ny : nx;
        auto pix = [&](int a, int b) { return F.P.rOnColumns ? mask[(size_t)b * nx + a] : mask[(size_t)a * nx + b]; };
        for (int k = 0; k < na; ) {
            if (pix(k, 0) == pix(k, nb - 1)) { ++k; continue; }
            int k1 = k;
            while (k1 + 1 < na && pix(k1 + 1, 0) != pix(k1 + 1, nb - 1)) ++k1;
            std::vector<Point2D> run;
            for (int c = k; c <= k1 + 1; ++c) {
                const double av = std::min(std::max(c - 0.5, F.aMin), F.aMax);
                run.push_back(phys(F.lat(av, F.bMin)));
            }
            stopsL.push_back(F.lat(std::max(k - 0.5, F.aMin), F.bMin));
            stopsL.push_back(F.lat(std::min(k1 + 0.5, F.aMax), F.bMin));
            polylines.push_back(run);
            polylineClosed.push_back(0);
            k = k1 + 1;
        }
    }
    // Domain boundary: two circles (full turn) or the lattice rectangle,
    // split at every chain end on it and subdivided in metres.
    const double eps = 1e-9;
    std::vector<std::vector<Point2D>> ringsL; // closed lattice rings (for the area)
    if (F.fullTurn) {
        const double nTurn = F.bMax - F.bMin;
        for (int side = 0; side < 2; ++side) {
            if (side == 0 && F.apex) continue;
            const double av = side == 0 ? F.aMin : F.aMax;
            std::vector<double> bs;
            for (const auto& l : stopsL)
                if (std::fabs(F.a(l) - av) < eps) {
                    double bv = F.b(l);
                    bv -= nTurn * std::floor((bv - F.bMin) / nTurn);
                    bs.push_back(bv);
                }
            if (bs.empty()) bs.push_back(F.bMin);
            std::sort(bs.begin(), bs.end());
            std::vector<double> ub;
            for (double v : bs) if (ub.empty() || v - ub.back() > eps) ub.push_back(v);
            if (ub.size() > 1 && ub.front() + nTurn - ub.back() < eps) ub.pop_back();
            std::vector<Point2D> ringL;
            for (size_t k = 0; k < ub.size(); ++k) {
                const double b0 = ub[k], b1 = k + 1 < ub.size() ? ub[k + 1] : ub[0] + nTurn;
                ringL.push_back(F.lat(av, b0));
                appendLatticeSegment(F, F.lat(av, b0), F.lat(av, b1), minS, ringL);
                ringL.pop_back(); // the next stop starts the next piece
            }
            ringsL.push_back(ringL);
        }
    } else {
        const Point2D cornersL[4] = {{F.L.x0, F.L.y0}, {F.L.x1, F.L.y0}, {F.L.x1, F.L.y1}, {F.L.x0, F.L.y1}};
        const double Lx = F.L.x1 - F.L.x0, Ly = F.L.y1 - F.L.y0;
        auto perim = [&](const Point2D& p) -> double {
            if (std::fabs(p.y - F.L.y0) < eps) return p.x - F.L.x0;
            if (std::fabs(p.x - F.L.x1) < eps) return Lx + (p.y - F.L.y0);
            if (std::fabs(p.y - F.L.y1) < eps) return Lx + Ly + (F.L.x1 - p.x);
            if (std::fabs(p.x - F.L.x0) < eps) return 2.0 * Lx + Ly + (F.L.y1 - p.y);
            return -1.0;
        };
        const size_t nStops = stopsL.size();
        for (size_t k = 0; k < nStops; ++k) {
            const Point2D p = stopsL[k];
            if (opts.periodicX && std::fabs(p.x - F.L.x0) < eps) stopsL.push_back({F.L.x1, p.y});
            if (opts.periodicX && std::fabs(p.x - F.L.x1) < eps) stopsL.push_back({F.L.x0, p.y});
            if (opts.periodicY && std::fabs(p.y - F.L.y0) < eps) stopsL.push_back({p.x, F.L.y1});
            if (opts.periodicY && std::fabs(p.y - F.L.y1) < eps) stopsL.push_back({p.x, F.L.y0});
        }
        std::vector<std::pair<double,Point2D>> stops;
        for (const auto& c : cornersL) stops.push_back({perim(c), c});
        for (const auto& p : stopsL) { const double s = perim(p); if (s >= 0.0) stops.push_back({s, p}); }
        std::sort(stops.begin(), stops.end(), [](const auto& x, const auto& y) { return x.first < y.first; });
        std::vector<Point2D> ring;
        for (const auto& s : stops)
            if (ring.empty() || std::hypot(s.second.x - ring.back().x, s.second.y - ring.back().y) > eps)
                ring.push_back(s.second);
        if (ring.size() > 1 && std::hypot(ring.front().x - ring.back().x, ring.front().y - ring.back().y) < eps)
            ring.pop_back();
        std::vector<Point2D> ringL;
        for (size_t k = 0; k < ring.size(); ++k) {
            ringL.push_back(ring[k]);
            appendLatticeSegment(F, ring[k], ring[(k + 1) % ring.size()], minS, ringL);
            ringL.pop_back();
        }
        ringsL.push_back(ringL);
    }
    for (const auto& ringL : ringsL) {
        std::vector<Point2D> ringP;
        for (const auto& l : ringL) {
            const Point2D p = phys(l);
            // The apex (rStart = 0) collapses the inner side to the origin.
            if (!ringP.empty() && std::hypot(p.x - ringP.back().x, p.y - ringP.back().y) < 1e-12) continue;
            ringP.push_back(p);
        }
        if (ringP.size() > 1 && std::hypot(ringP.front().x - ringP.back().x, ringP.front().y - ringP.back().y) < 1e-12)
            ringP.pop_back();
        polylines.push_back(ringP);
        polylineClosed.push_back(1);
    }

    // Interior points: a grid (metres) at the target element size inside the
    // domain, away from the constraints.
    std::vector<Point2D> allPts;
    for (const auto& pl : polylines) allPts.insert(allPts.end(), pl.begin(), pl.end());
    double bx0 = 1e300, bx1 = -1e300, by0 = 1e300, by1 = -1e300;
    for (const auto& p : allPts) { bx0 = std::min(bx0, p.x); bx1 = std::max(bx1, p.x); by0 = std::min(by0, p.y); by1 = std::max(by1, p.y); }
    // Top grid step: the largest target size, at most the domain size.
    const double step = std::max(std::max(maxS, minS),
                                 std::min(largestSpacing(materials, minS, maxS), std::max(bx1 - bx0, by1 - by0)));
    // Pixel (i, j) size [m] along the lattice x and y directions.
    const auto sizeOf = [&](int i, int j, double& sx, double& sy) {
        const double r = std::max(F.P.rStart + (F.P.rOnColumns ? i : j) * F.P.dr, 0.5 * F.P.dr);
        const double sr = F.P.dr, st = r * F.P.dtheta;
        sx = F.P.rOnColumns ? sr : st;
        sy = F.P.rOnColumns ? st : sr;
    };
    // Walls: the inner side (not the apex), the outer side, and the
    // theta sides of a sector that is not periodic.
    const bool thetaWall = !(F.P.rOnColumns ? opts.periodicY : opts.periodicX) && !F.fullTurn;
    const bool rLow = !F.apex;
    const bool walls[4] = {F.P.rOnColumns ? rLow : thetaWall, F.P.rOnColumns ? true : thetaWall,
                           F.P.rOnColumns ? thetaWall : rLow, F.P.rOnColumns ? thetaWall : true};
    const std::vector<double> sizes = sizeField(mask, nx, ny, materials, opts, sizeOf, minS, maxS, walls);
    {
        const double cell = std::max(maxS, minS); // constraint buckets
        const int gx = std::max(1, (int)std::ceil((bx1 - bx0) / cell) + 1), gy = std::max(1, (int)std::ceil((by1 - by0) / cell) + 1);
        std::vector<std::vector<std::pair<Point2D,Point2D>>> segGrid((size_t)gx * gy);
        for (size_t pi = 0; pi < polylines.size(); ++pi) {
            const auto& pl = polylines[pi];
            const size_t n = pl.size();
            const size_t segs = polylineClosed[pi] ? n : n - 1;
            for (size_t i = 0; i < segs; ++i) {
                const Point2D a = pl[i], b = pl[(i + 1) % n];
                const int ix0 = std::max(0, (int)std::floor((std::min(a.x, b.x) - bx0) / cell) - 1);
                const int ix1 = std::min(gx - 1, (int)std::floor((std::max(a.x, b.x) - bx0) / cell) + 1);
                const int iy0 = std::max(0, (int)std::floor((std::min(a.y, b.y) - by0) / cell) - 1);
                const int iy1 = std::min(gy - 1, (int)std::floor((std::max(a.y, b.y) - by0) / cell) + 1);
                for (int cy = iy0; cy <= iy1; ++cy)
                    for (int cx = ix0; cx <= ix1; ++cx) segGrid[(size_t)cy * gx + cx].push_back({a, b});
            }
        }
        const double clearance = 0.5 * minS;
        // The sizes over a cell: samples inside the domain, at most the
        // smallest pixel size in the cell apart (dr, or the arc of dtheta at
        // the cell's inner radius); a cell wholly outside is not split.
        const auto target = [&](double x, double y, double c, double& lo, double& hi) {
            if (sizes.empty()) { lo = hi = step; return; } // the uniform grid
            // The lattice is about the origin.
            const double rIn = std::max(std::hypot(x, y) - 0.75 * c, std::max(F.P.rStart, 0.5 * F.P.dr));
            const double unit = std::min(F.P.dr, rIn * F.P.dtheta);
            if (!cellRange(sizes, nx, ny, x, y, c, unit, [&](const Point2D& p) { return mesh.lattice(p); },
                           [&](const Point2D& l) { return F.inside(l, 0.5); }, lo, hi))
                lo = hi = step;
        };
        PointBuckets grid;
        grid.b = minS;
        sizedGrid(bx0, by0, bx1, by1, step, target, [&](double x, double y) {
            if (!F.inside(mesh.lattice({x, y}), -0.5)) return true;
            const int cx = std::max(0, std::min(gx - 1, (int)std::floor((x - bx0) / cell)));
            const int cy = std::max(0, std::min(gy - 1, (int)std::floor((y - by0) / cell)));
            for (const auto& s : segGrid[(size_t)cy * gx + cx])
                if (distToSegment({x, y}, s.first, s.second) < clearance) return true;
            allPts.push_back({x, y});
            if (!sizes.empty()) grid.add({x, y});
            return allPts.size() <= (size_t)opts.maxNodes;
        });
        if (allPts.size() > (size_t)opts.maxNodes) { failTooManyNodes(mesh, opts.maxNodes); return mesh; }
        // Narrow gaps between bodies (an air gap between rotor and stator):
        // nodes on the (r, theta) lattice, metres along r and the arc.
        for (const auto& s : gapSeeds(mask, nx, ny, materials, opts, sizeOf, minS, walls)) {
            if (!F.inside(s.lattice, s.onInterface ? 1e-9 : -1e-9)) continue;
            const Point2D q = phys(s.lattice);
            if (q.x < bx0 || q.x > bx1 || q.y < by0 || q.y > by1) continue;
            const int cx = std::min(gx - 1, (int)std::floor((q.x - bx0) / cell));
            const int cy = std::min(gy - 1, (int)std::floor((q.y - by0) / cell));
            Point2D p = q;
            if (placeGapSeed(segGrid[(size_t)cy * gx + cx], s, p) && !grid.near(p, std::min(kGapSeedClearance * s.h, grid.b))) {
                allPts.push_back(p);
                ++mesh.gapNodes;
            }
        }
    }
    for (const auto& p : extraInterior) allPts.push_back(p);

    std::map<std::pair<long long,long long>, int> uniqMap;
    std::vector<Point2D> uPts;
    auto vkey = [](const Point2D& p) { return std::make_pair(std::llround(p.x * 1e9), std::llround(p.y * 1e9)); };
    for (const auto& p : allPts)
        if (uniqMap.emplace(vkey(p), (int)uPts.size()).second) uPts.push_back(p);
    std::vector<CDT::V2d<double>> verts;
    verts.reserve(uPts.size());
    for (const auto& p : uPts) verts.push_back(CDT::V2d<double>(p.x, p.y));
    std::vector<CDT::Edge> edges;
    std::set<std::pair<int,int>> constraintSet;
    for (size_t pi = 0; pi < polylines.size(); ++pi) {
        const auto& pl = polylines[pi];
        const size_t n = pl.size();
        const size_t segs = polylineClosed[pi] ? n : n - 1;
        for (size_t i = 0; i < segs; ++i) {
            const int a = uniqMap.at(vkey(pl[i]));
            const int b = uniqMap.at(vkey(pl[(i + 1) % n]));
            if (a == b) continue;
            const auto key = std::minmax(a, b);
            if (!constraintSet.insert({key.first, key.second}).second) continue;
            edges.push_back(CDT::Edge((CDT::VertInd)a, (CDT::VertInd)b));
        }
    }
    const double smallest = std::min(F.P.dr, std::max(F.P.rStart, 0.5 * F.P.dr) * F.P.dtheta);
    CDT::Triangulation<double> tri(CDT::VertexInsertionOrder::Auto,
                                    CDT::IntersectingConstraintEdges::NotAllowed, 1e-6 * smallest);
    tri.insertVertices(verts);
    bool refinementFailed = false;
    try {
        tri.insertEdges(edges);
        try {
            tri.refineTriangles((CDT::VertInd)opts.maxNodes, CDT::RefinementCriterion::SmallestAngle,
                                CDT::degToRad(refinementTargetDeg(opts.minAngleDeg)), nullptr, 1e-9,
                                CDT::RefinementOrder::WorstFirst);
        } catch (...) { refinementFailed = true; }
    } catch (...) {
        mesh.quality.passed = false;
        mesh.quality.failureReason = "CDT constraint insertion failed";
        return mesh;
    }
    // Vertices (deduplicated) and non-degenerate triangles.
    std::vector<int> remap(tri.vertices.size(), -1);
    std::vector<Point2D> vpos;
    {
        std::map<std::pair<long long,long long>, int> uniq;
        for (size_t i = 0; i < tri.vertices.size(); ++i) {
            const Point2D p{tri.vertices[i].x, tri.vertices[i].y};
            auto it = uniq.find(vkey(p));
            if (it == uniq.end()) { remap[i] = (int)vpos.size(); uniq[vkey(p)] = remap[i]; vpos.push_back(p); }
            else remap[i] = it->second;
        }
    }
    std::vector<std::array<int,3>> tris;
    for (const auto& t : tri.triangles) {
        std::array<int,3> v = {remap[t.vertices[0]], remap[t.vertices[1]], remap[t.vertices[2]]};
        if (v[0] == v[1] || v[1] == v[2] || v[2] == v[0]) continue;
        const auto& a = vpos[v[0]]; const auto& b = vpos[v[1]]; const auto& c = vpos[v[2]];
        if (std::fabs((b.x-a.x)*(c.y-a.y) - (c.x-a.x)*(b.y-a.y)) < 1e-24) continue;
        tris.push_back(v);
    }
    std::unordered_set<uint64_t> fixedSet;
    for (const auto& e : tri.fixedEdges) {
        const int a = remap[e.v1()], b = remap[e.v2()];
        if (a >= 0 && b >= 0 && a != b) fixedSet.insert(edgeKey(a, b));
    }
    // Regions between constraints lie wholly inside or outside the domain:
    // keep those whose area is mostly inside.
    auto floodRegions = [&](const std::vector<std::array<int,3>>& ts, std::vector<int>& region) {
        std::vector<std::pair<uint64_t,int>> et;
        et.reserve(ts.size() * 3);
        for (int ti = 0; ti < (int)ts.size(); ++ti)
            for (int k = 0; k < 3; ++k) et.push_back({edgeKey(ts[ti][k], ts[ti][(k+1)%3]), ti});
        std::sort(et.begin(), et.end());
        region.assign(ts.size(), -1);
        int regions = 0;
        for (int seed = 0; seed < (int)ts.size(); ++seed) {
            if (region[seed] >= 0) continue;
            std::vector<int> stack = {seed};
            region[seed] = regions;
            while (!stack.empty()) {
                const int ti = stack.back(); stack.pop_back();
                for (int k = 0; k < 3; ++k) {
                    const uint64_t e = edgeKey(ts[ti][k], ts[ti][(k+1)%3]);
                    if (fixedSet.count(e)) continue;
                    auto lo = std::lower_bound(et.begin(), et.end(), std::make_pair(e, INT_MIN));
                    for (auto it = lo; it != et.end() && it->first == e; ++it)
                        if (region[it->second] < 0) { region[it->second] = regions; stack.push_back(it->second); }
                }
            }
            ++regions;
        }
        return regions;
    };
    auto triArea = [&](const std::array<int,3>& v) {
        const auto& a = vpos[v[0]]; const auto& b = vpos[v[1]]; const auto& c = vpos[v[2]];
        return 0.5 * std::fabs((b.x-a.x)*(c.y-a.y) - (c.x-a.x)*(b.y-a.y));
    };
    auto centroid = [&](const std::array<int,3>& v) {
        return Point2D{(vpos[v[0]].x + vpos[v[1]].x + vpos[v[2]].x) / 3.0,
                       (vpos[v[0]].y + vpos[v[1]].y + vpos[v[2]].y) / 3.0};
    };
    {
        std::vector<int> region;
        const int nr = floodRegions(tris, region);
        std::vector<double> in(nr, 0.0), out(nr, 0.0);
        for (size_t ti = 0; ti < tris.size(); ++ti) {
            const double A = triArea(tris[ti]);
            if (F.inside(mesh.lattice(centroid(tris[ti])), 0.0)) in[region[ti]] += A;
            else out[region[ti]] += A;
        }
        std::vector<std::array<int,3>> kept;
        for (size_t ti = 0; ti < tris.size(); ++ti) if (in[region[ti]] > out[region[ti]]) kept.push_back(tris[ti]);
        tris.swap(kept);
    }
    // Small gaps left by the constrained refinement (as buildOnce).
    {
        std::unordered_map<uint64_t,int> edgeCount;
        std::unordered_set<std::array<int,3>, TriKeyHash> existing;
        auto addTriangle = [&](const std::array<int,3>& t) {
            std::array<int,3> key = t;
            std::sort(key.begin(), key.end());
            existing.insert(key);
            for (int k = 0; k < 3; ++k) ++edgeCount[edgeKey(t[k], t[(k+1)%3])];
        };
        for (const auto& t : tris) addTriangle(t);
        bool added = true;
        while (added) {
            added = false;
            std::vector<uint64_t> boundaryEdges;
            for (const auto& kv : edgeCount) if (kv.second == 1) boundaryEdges.push_back(kv.first);
            std::sort(boundaryEdges.begin(), boundaryEdges.end());
            std::map<int,std::vector<int>> boundaryAdj;
            for (uint64_t e : boundaryEdges) {
                boundaryAdj[edgeFirst(e)].push_back(edgeSecond(e));
                boundaryAdj[edgeSecond(e)].push_back(edgeFirst(e));
            }
            for (const auto& kv : boundaryAdj) {
                const int v = kv.first;
                const auto& adj = kv.second;
                for (size_t i = 0; i < adj.size() && !added; ++i) for (size_t j = i + 1; j < adj.size(); ++j) {
                    int a = adj[i], b = adj[j];
                    auto it = edgeCount.find(edgeKey(a, b));
                    if (it == edgeCount.end() || it->second != 1) continue;
                    std::array<int,3> key = {v, a, b}; std::sort(key.begin(), key.end());
                    if (existing.count(key)) continue;
                    const auto& p0 = vpos[v]; const auto& p1 = vpos[a]; const auto& p2 = vpos[b];
                    const double area2 = (p1.x-p0.x)*(p2.y-p0.y) - (p2.x-p0.x)*(p1.y-p0.y);
                    if (std::fabs(area2) < 1e-24) continue;
                    if (area2 < 0.0) std::swap(a, b);
                    const Point2D c{(p0.x+p1.x+p2.x)/3.0, (p0.y+p1.y+p2.y)/3.0};
                    if (!F.inside(mesh.lattice(c), 0.25)) continue;
                    const std::array<int,3> t = {v, a, b};
                    tris.push_back(t);
                    addTriangle(t);
                    added = true;
                    break;
                }
                if (added) break;
            }
        }
    }
    // Compact the vertices; put the boundary vertices on the exact sides
    // (Steiner points on a boundary chord lie inside the arc).
    std::vector<int> compact(vpos.size(), -1);
    for (const auto& t : tris) for (int k = 0; k < 3; ++k) compact[t[k]] = 0;
    for (size_t i = 0, n = 0; i < vpos.size(); ++i) if (compact[i] == 0) compact[i] = (int)n++;
    for (size_t i = 0; i < vpos.size(); ++i)
        if (compact[i] >= 0) { MeshVertex mv; mv.p = vpos[i]; mesh.vertices.resize(std::max(mesh.vertices.size(), (size_t)compact[i] + 1)); mesh.vertices[compact[i]] = mv; }
    for (const auto& t : tris) {
        MeshTriangle mt;
        for (int k = 0; k < 3; ++k) mt.v[k] = compact[t[k]];
        mt.material = kImplicitAirMaterial;
        mesh.triangles.push_back(mt);
    }
    {
        std::unordered_map<uint64_t,int> edgeCount;
        for (const auto& t : mesh.triangles) for (int k = 0; k < 3; ++k) ++edgeCount[edgeKey(t.v[k], t.v[(k+1)%3])];
        std::vector<char> onBoundary(mesh.vertices.size(), 0);
        for (const auto& kv : edgeCount) if (kv.second == 1) { onBoundary[edgeFirst(kv.first)] = 1; onBoundary[edgeSecond(kv.first)] = 1; }
        for (size_t vi = 0; vi < mesh.vertices.size(); ++vi) {
            if (!onBoundary[vi]) continue;
            Point2D l = mesh.lattice(mesh.vertices[vi].p);
            double av = F.a(l), bv = F.b(l);
            if (std::hypot(mesh.vertices[vi].p.x, mesh.vertices[vi].p.y) < 1e-12) continue; // the apex
            // A node on a theta ray (straight, so exact up to rounding)
            // keeps its radius; any other boundary node lies on an arc or
            // on one of its chords and moves radially onto the arc.
            if (!F.fullTurn && std::fabs(bv - F.bMin) < 1e-6) bv = F.bMin;
            else if (!F.fullTurn && std::fabs(bv - F.bMax) < 1e-6) bv = F.bMax;
            else if (F.apex || std::fabs(av - F.aMax) < std::fabs(av - F.aMin)) av = F.aMax;
            else av = F.aMin;
            const Point2D s = F.lat(av, bv);
            mesh.vertices[vi].p = phys(s);
        }
    }
    // Material per region (as buildOnce), from the pixel under the centroid.
    {
        std::vector<std::array<int,3>> ts;
        std::unordered_set<uint64_t> fixedCompact;
        for (uint64_t e : fixedSet) {
            const int a = compact[edgeFirst(e)], b = compact[edgeSecond(e)];
            if (a >= 0 && b >= 0) fixedCompact.insert(edgeKey(a, b));
        }
        fixedSet.swap(fixedCompact);
        for (const auto& t : mesh.triangles) ts.push_back({t.v[0], t.v[1], t.v[2]});
        vpos.clear();
        for (const auto& v : mesh.vertices) vpos.push_back(v.p);
        std::vector<int> region;
        const int nr = floodRegions(ts, region);
        std::vector<std::map<int,double>> votes(nr);
        for (size_t ti = 0; ti < ts.size(); ++ti) {
            const Point2D l = mesh.lattice(centroid(ts[ti]));
            const int ix = std::min(nx - 1, std::max(0, (int)std::lround(l.x)));
            const int iy = std::min(ny - 1, std::max(0, (int)std::lround(l.y)));
            votes[region[ti]][mask[(size_t)iy * nx + ix]] += triArea(ts[ti]);
        }
        std::vector<int> best(nr, kImplicitAirMaterial);
        for (int r = 0; r < nr; ++r) {
            double bestArea = -1.0;
            for (const auto& kv : votes[r]) if (kv.second > bestArea) { bestArea = kv.second; best[r] = kv.first; }
        }
        for (size_t ti = 0; ti < ts.size(); ++ti) mesh.triangles[ti].material = best[region[ti]];
    }
    MeshBuilder::evaluateQuality(mesh, opts, refinementFailed);
    if (mesh.quality.passed) {
        const int lost = lostRegionPixel(mask, mesh);
        if (lost >= 0) {
            const int m = mask[lost];
            const std::string name = m >= 0 && m < (int)materials.size() ? materials[m].name : "air";
            mesh.quality.passed = false;
            mesh.quality.failureReason = "a region of material '" + name + "' at image pixel (" +
                std::to_string(lost % nx) + ", " + std::to_string(ny - 1 - lost / nx) +
                ") has no area in the mesh; lower solver.fem.mesh.boundary_tolerance";
        }
    }
    return mesh;
}

// Theta-periodic sector: mirror every theta-side node without a partner
// (lattice coordinates).
void mirrorPolarUnmatched(const FemMesh& mesh, const MeshBuildOptions& opts, std::vector<Point2D>& forcedLattice) {
    const PolarFrame F = polarFrame(opts, mesh.nx, mesh.ny);
    const double tol = 1e-6;
    std::vector<double> lo, hi;
    for (const auto& v : mesh.vertices) {
        if (std::hypot(v.p.x, v.p.y) < 1e-12) continue;
        const Point2D l = mesh.lattice(v.p);
        if (std::fabs(F.b(l) - F.bMin) < tol) lo.push_back(F.a(l));
        if (std::fabs(F.b(l) - F.bMax) < tol) hi.push_back(F.a(l));
    }
    std::sort(lo.begin(), lo.end());
    std::sort(hi.begin(), hi.end());
    auto mirror = [&](const std::vector<double>& from, const std::vector<double>& to, double side) {
        for (double c : from) {
            const auto it = std::lower_bound(to.begin(), to.end(), c - tol);
            if (it != to.end() && *it <= c + tol) continue;
            forcedLattice.push_back(F.lat(c, side));
        }
    };
    mirror(lo, hi, F.bMax);
    mirror(hi, lo, F.bMin);
}
} // anon

FemMesh MeshBuilder::build(const cv::Mat& imageRgb,
                           const std::vector<MaterialDesc>& materials,
                           double dx, double dy,
                           const MeshBuildOptions& opts,
                           const std::vector<Point2D>& extraInterior) {
    // Periodic sides need the same nodes on both sides, including those that
    // Ruppert refinement adds: mirror the unmatched ones and remesh until the
    // two sides agree.
    constexpr int kMaxPeriodicPasses = 10;
    std::vector<Point2D> forced;
    if (opts.polar.enabled) {
        // Theta-periodic sector: the theta sides are the lattice x (r on the
        // rows) or y (r on the columns) sides.
        const bool thetaPeriodic = opts.polar.rOnColumns ? opts.periodicY : opts.periodicX;
        for (int pass = 0; ; ++pass) {
            FemMesh mesh = buildPolarOnce(imageRgb, materials, opts, extraInterior, forced);
            if (!mesh.quality.passed || !thetaPeriodic || opts.polar.fullTurn) return mesh;
            const size_t before = forced.size();
            mirrorPolarUnmatched(mesh, opts, forced);
            if (forced.size() == before) return mesh;
            if (pass == kMaxPeriodicPasses) {
                mesh.quality.passed = false;
                mesh.quality.failureReason = "periodic boundary nodes could not be matched";
                return mesh;
            }
        }
    }
    for (int pass = 0; ; ++pass) {
        FemMesh mesh = buildOnce(imageRgb, materials, dx, dy, opts, extraInterior, forced);
        if (!mesh.quality.passed) return mesh;
        const size_t before = forced.size();
        if (opts.periodicX) mirrorUnmatched(mesh, true, forced);
        if (opts.periodicY) mirrorUnmatched(mesh, false, forced);
        if (forced.size() == before) return mesh;
        if (pass == kMaxPeriodicPasses) {
            mesh.quality.passed = false;
            mesh.quality.failureReason = "periodic boundary nodes could not be matched";
            return mesh;
        }
    }
}

// ---------- evaluateQuality ----------
// The mesh must tile the whole rectangular domain (domainRect)
// (every pixel, registered material or implicit air, is part of the physical
// problem), so coverage is checked against the domain area: a deficit means a
// hole, an excess means overlapping triangles. Both fail the gate.
void MeshBuilder::evaluateQuality(FemMesh& mesh, const MeshBuildOptions& opts, bool refinementFailed) {
    const double dx = mesh.dx, dy = mesh.dy;
    double minA = 180, maxA = 0, triangleArea = 0.0;
    int inv = 0, nonconf = 0;
    for (const auto& t : mesh.triangles) {
        std::vector<Point2D> tri = { mesh.vertices[t.v[0]].p, mesh.vertices[t.v[1]].p, mesh.vertices[t.v[2]].p };
        double a = minAngleDeg(tri);
        auto ang = [&](int i, int j, int k) {
            double ax = tri[j].x - tri[i].x, ay = tri[j].y - tri[i].y;
            double bx = tri[k].x - tri[i].x, by = tri[k].y - tri[i].y;
            double dot = ax*bx + ay*by;
            double la = std::hypot(ax, ay), lb = std::hypot(bx, by);
            if (la < kDegenerate || lb < kDegenerate) return 0.0;
            double c = dot / (la * lb);
            c = std::max(-1.0, std::min(1.0, c));
            return std::acos(c) * 180.0 / M_PI;
        };
        double a1 = ang(0,1,2), a2 = ang(1,0,2), a3 = ang(2,0,1);
        double mx = std::max({a1,a2,a3});
        if (a < minA) minA = a;
        if (mx > maxA) maxA = mx;
        double area = (tri[1].x-tri[0].x)*(tri[2].y-tri[0].y) - (tri[2].x-tri[0].x)*(tri[1].y-tri[0].y);
        triangleArea += 0.5 * std::fabs(area); // |cross| is twice the triangle area
        if (area <= 0) inv++;
    }
    std::vector<uint64_t> edgeKeys;
    edgeKeys.reserve(mesh.triangles.size() * 3);
    for (const auto& t : mesh.triangles)
        for (int k=0;k<3;++k) edgeKeys.push_back(edgeKey(t.v[k], t.v[(k+1)%3]));
    std::sort(edgeKeys.begin(), edgeKeys.end());
    const DomainRect d = domainRect(mesh.nx, mesh.ny, dx, dy, opts.periodicX, opts.periodicY);
    const double Lx = d.x1 - d.x0, Ly = d.y1 - d.y0, boundaryTol = 1e-9;
    // Polar: the domain sides in lattice coordinates (a = radial, b = angular
    // index); the apex (rStart = 0) is a boundary vertex on no arc.
    const PolarLattice& P = mesh.polar;
    const double aLo = P.rOnColumns ? d.x0 : d.y0, aHi = P.rOnColumns ? d.x1 : d.y1;
    const double bLo = P.rOnColumns ? d.y0 : d.x0, bHi = P.rOnColumns ? d.y1 : d.x1;
    const double latTol = 1e-6;
    auto isApex = [&](int vi) { return P.enabled && std::hypot(mesh.vertices[vi].p.x, mesh.vertices[vi].p.y) < 1e-12; };
    // Radial lattice index of a vertex on an arc side, or -1.
    auto arcSide = [&](int vi) -> double {
        if (isApex(vi)) return -1.0;
        const Point2D l = mesh.lattice(mesh.vertices[vi].p);
        const double a = P.rOnColumns ? l.x : l.y;
        if (std::fabs(a - aLo) < latTol) return aLo;
        if (std::fabs(a - aHi) < latTol) return aHi;
        return -1.0;
    };
    auto onDomainBoundary = [&](int vi) {
        if (P.enabled) {
            if (isApex(vi) || arcSide(vi) >= 0.0) return true;
            if (P.fullTurn) return false;
            const Point2D l = mesh.lattice(mesh.vertices[vi].p);
            const double b = P.rOnColumns ? l.y : l.x;
            return std::fabs(b - bLo) < latTol || std::fabs(b - bHi) < latTol;
        }
        const auto& p = mesh.vertices[vi].p;
        return std::fabs(p.x-d.x0)<boundaryTol || std::fabs(p.x-d.x1)<boundaryTol ||
               std::fabs(p.y-d.y0)<boundaryTol || std::fabs(p.y-d.y1)<boundaryTol;
    };
    // Polar: the exact area of the annulus (sector), less the circular
    // segments that the boundary chords on the outer arc cut off, plus those
    // on the inner arc.
    double polarArea = 0.0;
    if (P.enabled) {
        const double r0 = P.rStart + aLo * P.dr, r1 = P.rStart + aHi * P.dr;
        const double span = P.fullTurn ? 2.0 * M_PI : (bHi - bLo) * P.dtheta;
        polarArea = 0.5 * (r1 * r1 - r0 * r0) * span;
    }
    for (size_t i = 0; i < edgeKeys.size(); ) {
        size_t j = i;
        while (j < edgeKeys.size() && edgeKeys[j] == edgeKeys[i]) ++j;
        const size_t count = j - i;
        const uint64_t e = edgeKeys[i];
        i = j;
        if (count == 2) continue;
        if (count == 1 && onDomainBoundary(edgeFirst(e)) && onDomainBoundary(edgeSecond(e))) {
            if (P.enabled) {
                const double s0 = arcSide(edgeFirst(e)), s1 = arcSide(edgeSecond(e));
                if (s0 >= 0.0 && s0 == s1) {
                    const auto& p0 = mesh.vertices[edgeFirst(e)].p;
                    const auto& p1 = mesh.vertices[edgeSecond(e)].p;
                    const double r = P.rStart + s0 * P.dr;
                    const double chord = std::hypot(p1.x - p0.x, p1.y - p0.y);
                    const double phi = 2.0 * std::asin(std::min(1.0, 0.5 * chord / r));
                    const double segment = 0.5 * r * r * (phi - std::sin(phi));
                    polarArea += s0 == aLo && aLo != aHi ? segment : -segment;
                }
            }
            continue;
        }
        ++nonconf;
    }
    const double expectedArea = P.enabled ? polarArea : Lx * Ly;
    // Relative signed coverage error: < 0 hole/deficit, > 0 overlap/excess.
    const double coverageError = expectedArea > kDegenerate ? (triangleArea - expectedArea) / expectedArea : 1.0;
    if (std::getenv("OMFDM_PROFILE")) {
        std::fprintf(stderr, "FEM_PROFILE mesh_area: expectedArea=%.6g triangleArea=%.6g coverageError=%.3e\n",
                     expectedArea, triangleArea, coverageError);
    }
    if (mesh.triangles.empty()) { minA = 0; maxA = 0; }
    const bool coverageOk = std::fabs(coverageError) <= kCoverageTolerance;
    mesh.quality.minAngleDeg = minA;
    mesh.quality.maxAngleDeg = maxA;
    mesh.quality.invertedCount = inv;
    mesh.quality.nonConformingCount = nonconf;
    mesh.quality.coverageError = coverageError;
    mesh.quality.passed = mesh.triangles.size() > 0 && inv == 0 && nonconf == 0 &&
                          minA + 0.05 >= opts.minAngleDeg && coverageOk && !refinementFailed;
    mesh.quality.failureReason.clear();
    if (!mesh.quality.passed) {
        if (mesh.triangles.empty()) mesh.quality.failureReason = "no triangles produced";
        else if (inv > 0) mesh.quality.failureReason = "inverted triangles";
        else if (nonconf > 0) mesh.quality.failureReason = "non-conforming or hanging edges";
        else if (refinementFailed) mesh.quality.failureReason = "CDT refinement failed";
        else if (minA + 0.05 < opts.minAngleDeg) mesh.quality.failureReason = "min angle below configured gate";
        else if (coverageError < 0.0) mesh.quality.failureReason = "mesh does not cover the domain (coverage deficit)";
        else mesh.quality.failureReason = "mesh triangles overlap (coverage excess)";
    }
}

std::string FemMesh::hash() const {
    std::ostringstream ss;
    ss.precision(17);
    ss << nx << "," << ny << "," << dx << "," << dy << ";";
    for (const auto& c : contours) {
        ss << c.materialInside << "," << c.materialOutside << "," << (c.isHole ? 1 : 0) << ":";
        for (const auto& p : c.points) ss << p.x << "," << p.y << ";";
        ss << "|";
    }
    for (const auto& v : vertices) { ss << v.p.x << "," << v.p.y << "," << v.material << ";"; }
    for (const auto& t : triangles) { ss << t.v[0] << "," << t.v[1] << "," << t.v[2] << "," << t.material << ";"; }
    std::string s = ss.str();
    std::vector<unsigned char> hash(picosha2::k_digest_size);
    picosha2::hash256(s.begin(), s.end(), hash.begin(), hash.end());
    return picosha2::bytes_to_hex_string(hash.begin(), hash.end());
}

} // namespace fem
} // namespace omfdm
