#include "FemMesh.h"

#include "picosha2.h"

#include <CDT.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <climits>
#include <cstdlib>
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
    if (len < 1e-30) return std::hypot(p.x - a.x, p.y - a.y);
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
        if (segLen < 1e-30) continue;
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
        if (la < 1e-30 || lb < 1e-30) return 0.0;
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
        const int i = std::min(nx - 1, std::max(0, (int)std::lround((a.x+b.x+c.x) / (3.0*mesh.dx))));
        const int j = std::min(ny - 1, std::max(0, (int)std::lround((a.y+b.y+c.y) / (3.0*mesh.dy))));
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
    if (L < 1e-30) return dp;
    double spacing = minSpacing > 0 ? minSpacing : (maxSpacing > 0 ? maxSpacing * 0.5 : L / (double)dp.size());
    if (maxSpacing > 0 && spacing > maxSpacing) spacing = maxSpacing;
    if (minSpacing > 0 && spacing < minSpacing) spacing = minSpacing;
    auto rs = resampleClosed(dp, spacing);
    if (rs.size() < 3) return dp;
    return rs;
}

// ---------- build ----------
namespace {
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
    const double tol = opts.boundaryTolerance > 0 ? opts.boundaryTolerance : 0.5 * std::min(dx, dy);
    // Next to 1 px features the interface stays less than half a pixel from the
    // pixel edges, so that it cannot reach the pixel centres and erase them.
    const double thinTol = std::min(tol, 0.499 * std::min(dx, dy));
    const double minS = opts.minSpacing > 0 ? opts.minSpacing : dx;
    const double maxS = opts.maxSpacing > 0 ? opts.maxSpacing : 10.0 * dx;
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

    // Interior points: uniform grid at maxSpacing over the whole domain.
    std::vector<Point2D> allPts;
    for (const auto& pl : polylines) allPts.insert(allPts.end(), pl.begin(), pl.end());
    // A grid point much closer to a constraint than the constraint vertex
    // spacing (e.g. on a pixel-edge line) only forces Ruppert to grade the mesh
    // down to that distance, so grid points within 0.5*minS of a constraint
    // segment are skipped.
    double step = std::max(maxS, minS);
    {
        const double cell = step;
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
        for (double y = y0 + step * 0.5; y <= y1 + 1e-12; y += step)
            for (double x = x0 + step * 0.5; x <= x1 + 1e-12; x += step) {
                const int cx = std::min(gx - 1, (int)std::floor((x - x0) / cell));
                const int cy = std::min(gy - 1, (int)std::floor((y - y0) / cell));
                bool nearConstraint = false;
                for (const auto& s : segGrid[(size_t)cy * gx + cx])
                    if (distToSegment({x, y}, s.first, s.second) < clearance) { nearConstraint = true; break; }
                if (!nearConstraint) allPts.push_back({x, y});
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
            if (la < 1e-30 || lb < 1e-30) return 0.0;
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
    auto onDomainBoundary = [&](int vi) {
        const auto& p = mesh.vertices[vi].p;
        return std::fabs(p.x-d.x0)<boundaryTol || std::fabs(p.x-d.x1)<boundaryTol ||
               std::fabs(p.y-d.y0)<boundaryTol || std::fabs(p.y-d.y1)<boundaryTol;
    };
    for (size_t i = 0; i < edgeKeys.size(); ) {
        size_t j = i;
        while (j < edgeKeys.size() && edgeKeys[j] == edgeKeys[i]) ++j;
        const size_t count = j - i;
        const uint64_t e = edgeKeys[i];
        i = j;
        if (count == 2) continue;
        if (count == 1 && onDomainBoundary(edgeFirst(e)) && onDomainBoundary(edgeSecond(e))) continue;
        ++nonconf;
    }
    const double expectedArea = Lx * Ly;
    // Relative signed coverage error: < 0 hole/deficit, > 0 overlap/excess.
    const double coverageError = expectedArea > 1e-30 ? (triangleArea - expectedArea) / expectedArea : 1.0;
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
