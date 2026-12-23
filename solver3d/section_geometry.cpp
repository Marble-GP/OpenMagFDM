#include "section_geometry.h"
#include <CDT.h>
#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <sstream>
#include <unordered_map>

namespace omfdm::d3 {
namespace {
using P2 = std::array<double, 2>;
constexpr double kPi = 3.14159265358979323846;
constexpr double kTwoPi = 2 * kPi;
P2 plus(const P2& a, const P2& b) { return {a[0] + b[0], a[1] + b[1]}; }
P2 minus(const P2& a, const P2& b) { return {a[0] - b[0], a[1] - b[1]}; }
P2 times(double s, const P2& a) { return {s * a[0], s * a[1]}; }
double dot(const P2& a, const P2& b) { return a[0] * b[0] + a[1] * b[1]; }
double crossz(const P2& a, const P2& b) { return a[0] * b[1] - a[1] * b[0]; }
double length(const P2& a) { return std::hypot(a[0], a[1]); }
double dist(const P2& a, const P2& b) { return length(minus(a, b)); }
double wrap(double a) {
    a = std::fmod(a, kTwoPi);
    return a < 0 ? a + kTwoPi : a;
}
P2 onCircle(const P2& c, double r, double t) { return {c[0] + r * std::cos(t), c[1] + r * std::sin(t)}; }
std::string where(const P2& x) {
    std::ostringstream s;
    s << "(" << x[0] * 1e3 << ", " << x[1] * 1e3 << ") mm";
    return s.str();
}

// One input curve with the points that cut it (parameter in [0, 1] along the curve, point index).
struct Item {
    Curve g;
    int circle = -1; // canonical circle of an arc
    bool closed = false;
    int ends[2] = {-1, -1};
    std::vector<std::pair<double, int>> cuts;
    double box[4] = {0, 0, 0, 0};
};

// Parameter of the point of `it` nearest to x, and whether x lies within tol of the curve.
bool project(const Item& it, const P2& x, double tol, double& s) {
    const Curve& g = it.g;
    if (!g.arc) {
        const P2 d = minus(g.q, g.p);
        const double L2 = dot(d, d);
        s = std::clamp(dot(minus(x, g.p), d) / L2, 0.0, 1.0);
        return dist(plus(g.p, times(s, d)), x) <= tol;
    }
    if (std::abs(dist(x, g.c) - g.r) > tol) return false;
    const double t = std::atan2(x[1] - g.c[1], x[0] - g.c[0]);
    const double span = std::abs(g.sweep);
    const double off = g.sweep > 0 ? wrap(t - g.t0) : wrap(g.t0 - t);
    if (it.closed) {
        s = off / span;
        return true;
    }
    if (off <= span) {
        s = off / span;
        return true;
    }
    // beyond the end: within tol of an end point?
    if (dist(x, g.q) <= tol) { s = 1; return true; }
    if (dist(x, g.p) <= tol) { s = 0; return true; }
    return false;
}

// Points where two curves cross or touch (not their overlaps, which the end-point tests below handle).
std::vector<P2> crossings(const Item& A, const Item& B, double tol) {
    std::vector<P2> out;
    const Curve &a = A.g, &b = B.g;
    if (!a.arc && !b.arc) {
        const P2 d1 = minus(a.q, a.p), d2 = minus(b.q, b.p);
        const double den = crossz(d1, d2);
        const double L1 = length(d1), L2 = length(d2);
        // parallel or collinear: no proper crossing (collinear overlaps come from the end points)
        if (std::abs(den) <= 1e-14 * L1 * L2) return out;
        auto lineDist = [&](const P2& x) { return std::abs(crossz(d1, minus(x, a.p))) / L1; };
        if (lineDist(b.p) <= tol && lineDist(b.q) <= tol) return out;
        const P2 w = minus(b.p, a.p);
        const double t = crossz(w, d2) / den, u = crossz(w, d1) / den;
        if (t >= -tol / L1 && t <= 1 + tol / L1 && u >= -tol / L2 && u <= 1 + tol / L2) out.push_back(plus(a.p, times(t, d1)));
        return out;
    }
    if (a.arc && b.arc) {
        if (A.circle == B.circle) return out; // same circle: overlaps only
        const P2 dc = minus(b.c, a.c);
        const double d = length(dc);
        if (d <= tol || d > a.r + b.r + tol || d < std::abs(a.r - b.r) - tol) return out;
        const double x = (d * d + a.r * a.r - b.r * b.r) / (2 * d);
        const double h2 = a.r * a.r - x * x;
        const P2 u = times(1 / d, dc), n{-u[1], u[0]};
        const P2 m = plus(a.c, times(x, u));
        const bool tangent = std::abs(d - (a.r + b.r)) <= tol || std::abs(d - std::abs(a.r - b.r)) <= tol || h2 <= 0;
        if (tangent) out.push_back(m);
        else {
            const double h = std::sqrt(h2);
            out.push_back(plus(m, times(h, n)));
            out.push_back(minus(m, times(h, n)));
        }
        return out;
    }
    const Curve& l = a.arc ? b : a;
    const Curve& c = a.arc ? a : b;
    const P2 d = minus(l.q, l.p);
    const double L2 = dot(d, d);
    const double s0 = dot(minus(c.c, l.p), d) / L2;
    const P2 foot = plus(l.p, times(s0, d));
    const double hd = dist(foot, c.c);
    if (hd > c.r + tol) return out;
    if (hd >= c.r - tol) {
        out.push_back(foot);
        return out;
    }
    const double w = std::sqrt(c.r * c.r - hd * hd) / std::sqrt(L2);
    out.push_back(plus(l.p, times(s0 - w, d)));
    out.push_back(plus(l.p, times(s0 + w, d)));
    return out;
}

// Even-odd crossings of the ray from x towards +x with a curve (half-open in y, so shared ends count once).
int rayCrossings(const Curve& g, const P2& x) {
    auto segment = [&](const P2& u, const P2& v) {
        if ((u[1] > x[1]) == (v[1] > x[1])) return 0;
        const double xi = u[0] + (x[1] - u[1]) * (v[0] - u[0]) / (v[1] - u[1]);
        return xi > x[0] ? 1 : 0;
    };
    if (!g.arc) return segment(g.p, g.q);
    // split the arc where y is extremal (t = pi/2 + k pi); each piece is monotone in y
    double lo = g.t0, hi = g.t0 + g.sweep;
    if (lo > hi) std::swap(lo, hi);
    std::vector<double> t{lo};
    for (double e = std::ceil((lo - kPi / 2) / kPi) * kPi + kPi / 2; e < hi; e += kPi)
        if (e > lo) t.push_back(e);
    t.push_back(hi);
    int n = 0;
    const double sn = std::clamp((x[1] - g.c[1]) / g.r, -1.0, 1.0), base = std::asin(sn);
    // the arc's own end points at its ends, exactly as the neighbouring curves have them (a ray through a shared
    // vertex must see the same y on both sides of it)
    const P2& atLo = g.sweep > 0 ? g.p : g.q;
    const P2& atHi = g.sweep > 0 ? g.q : g.p;
    for (size_t i = 0; i + 1 < t.size(); ++i) {
        const P2 u = i == 0 ? atLo : onCircle(g.c, g.r, t[i]);
        const P2 v = i + 2 == t.size() ? atHi : onCircle(g.c, g.r, t[i + 1]);
        if ((u[1] > x[1]) == (v[1] > x[1])) continue;
        // the angle in [t_i, t_i+1] with sin = sn
        // (each candidate's copy nearest the piece's middle, so a root a rounding error below t_i is not pushed a
        // whole turn away)
        double best = t[i], bestErr = 1e300;
        const double mid = .5 * (t[i] + t[i + 1]);
        for (double cand : {base, kPi - base}) {
            const double a = cand + kTwoPi * std::round((mid - cand) / kTwoPi);
            const double err = std::max({0.0, t[i] - a, a - t[i + 1]});
            if (err < bestErr) { bestErr = err; best = a; }
        }
        if (g.c[0] + g.r * std::cos(best) > x[0]) ++n;
    }
    return n;
}
bool inside(const std::vector<std::vector<Curve>>& loops, const P2& x) {
    int n = 0;
    for (const auto& loop : loops)
        for (const auto& g : loop) n += rayCrossings(g, x);
    return n % 2 == 1;
}

// Twice the signed area swept from the origin along a curve piece (Green: integral of x dy - y dx).
double green(const Curve& g) {
    if (!g.arc) return crossz(g.p, g.q);
    const double t1 = g.t0 + g.sweep;
    return g.r * g.r * g.sweep + g.r * (g.c[0] * (std::sin(t1) - std::sin(g.t0)) - g.c[1] * (std::cos(t1) - std::cos(g.t0)));
}

struct UnionFind {
    std::vector<int> parent;
    explicit UnionFind(size_t n) : parent(n) { std::iota(parent.begin(), parent.end(), 0); }
    int find(int x) {
        while (parent[size_t(x)] != x) x = parent[size_t(x)] = parent[size_t(parent[size_t(x)])];
        return x;
    }
    void unite(int a, int b) {
        a = find(a);
        b = find(b);
        if (a != b) parent[size_t(std::max(a, b))] = std::min(a, b); // the smaller index represents the set
    }
};

uint64_t edgeKey(int a, int b) { return (uint64_t(uint32_t(a)) << 32) | uint32_t(b); }
} // namespace

Curve Curve::line(const P2& p, const P2& q) {
    Curve c;
    c.p = p;
    c.q = q;
    return c;
}
Curve Curve::arcAbout(const P2& c, double r, double t0, double sweep) {
    require(r > 0 && std::isfinite(r) && std::isfinite(t0) && sweep != 0 && std::abs(sweep) <= kTwoPi * (1 + 1e-12), "Invalid arc");
    Curve a;
    a.arc = true;
    a.c = c;
    a.r = r;
    a.t0 = t0;
    a.sweep = std::clamp(sweep, -kTwoPi, kTwoPi);
    a.p = onCircle(c, r, t0);
    a.q = std::abs(a.sweep) == kTwoPi ? a.p : onCircle(c, r, t0 + a.sweep);
    return a;
}
Curve Curve::circle(const P2& c, double r) { return arcAbout(c, r, 0, kTwoPi); }
Curve Curve::bulge(const P2& p, const P2& q, double b) {
    require(std::isfinite(b), "Invalid bulge");
    if (b == 0) return line(p, q);
    const P2 d = minus(q, p);
    require(length(d) > 0, "Bulge between coincident points");
    const P2 n{-d[1], d[0]}; // left normal, |n| = |d|
    // centre at (1 - b^2) / (4 b) |d| to the left of the chord's midpoint (b = tan(sweep / 4))
    const P2 c = plus(times(.5, plus(p, q)), times((1 - b * b) / (4 * b), n));
    Curve a;
    a.arc = true;
    a.c = c;
    a.r = dist(p, c);
    a.t0 = std::atan2(p[1] - c[1], p[0] - c[0]);
    a.sweep = 4 * std::atan(b);
    a.p = p;
    a.q = q;
    return a;
}
P2 Curve::at(double s) const {
    if (!arc) return plus(p, times(s, minus(q, p)));
    if (s <= 0) return p;
    if (s >= 1 && std::abs(sweep) < kTwoPi) return q;
    return onCircle(c, r, t0 + s * sweep);
}

Arrangement buildArrangement(const SectionOutline& outline, const BandSpec* band, const ArrangementOptions& options) {
    require(outline.domain.size() >= 1, "The section has no domain boundary");
    require(options.deflection > 0, "Invalid arc deflection");
    // ---- items: domain, parts, band circles
    std::vector<Item> items;
    auto addLoop = [&](const std::vector<Curve>& loop, const std::string& what) {
        require(!loop.empty(), "Empty loop in " + what);
        for (const Curve& g : loop) {
            Item it;
            it.g = g;
            it.closed = g.arc && std::abs(g.sweep) >= kTwoPi * (1 - 1e-12);
            require(it.closed || dist(g.p, g.q) > 0, "Zero-length curve in " + what);
            items.push_back(it);
        }
    };
    addLoop(outline.domain, "the domain");
    for (size_t k = 0; k < outline.parts.size(); ++k) {
        require(outline.labelAt || !outline.parts[k].loops.empty(), "Part " + std::to_string(k) + " has no loops");
        for (const auto& loop : outline.parts[k].loops) addLoop(loop, "part " + std::to_string(k));
    }
    for (const auto& chain : outline.boundaries) addLoop(chain, "a boundary");
    if (band) {
        require(band->rInner > 0 && band->rOuter > band->rInner, "Invalid band radii");
        addLoop({Curve::circle({0, 0}, band->rInner)}, "the band");
        addLoop({Curve::circle({0, 0}, band->rOuter)}, "the band");
    }
    // extent and tolerance
    double ext[4] = {1e300, 1e300, -1e300, -1e300};
    for (Item& it : items) {
        const Curve& g = it.g;
        if (g.arc) {
            it.box[0] = g.c[0] - g.r;
            it.box[1] = g.c[1] - g.r;
            it.box[2] = g.c[0] + g.r;
            it.box[3] = g.c[1] + g.r;
        } else {
            it.box[0] = std::min(g.p[0], g.q[0]);
            it.box[1] = std::min(g.p[1], g.q[1]);
            it.box[2] = std::max(g.p[0], g.q[0]);
            it.box[3] = std::max(g.p[1], g.q[1]);
        }
        for (int k = 0; k < 2; ++k) {
            ext[k] = std::min(ext[k], it.box[k]);
            ext[k + 2] = std::max(ext[k + 2], it.box[k + 2]);
        }
    }
    const double size = std::hypot(ext[2] - ext[0], ext[3] - ext[1]);
    require(size > 0 && std::isfinite(size), "Degenerate section outline");
    const double tol = options.tolerance > 0 ? options.tolerance : 1e-8 * size;
    for (Item& it : items) {
        it.box[0] -= tol;
        it.box[1] -= tol;
        it.box[2] += tol;
        it.box[3] += tol;
    }
    // loops must close
    {
        auto check = [&](const std::vector<Curve>& loop, const std::string& what) {
            for (size_t k = 0; k < loop.size(); ++k) {
                const Curve &g = loop[k], &h = loop[(k + 1) % loop.size()];
                require(dist(g.q, h.p) <= tol, "A loop of " + what + " does not close at " + where(g.q));
            }
        };
        check(outline.domain, "the domain");
        for (size_t k = 0; k < outline.parts.size(); ++k)
            for (const auto& loop : outline.parts[k].loops) check(loop, "part " + std::to_string(k));
    }

    // ---- canonical circles: arcs of one circle (centre and radius within tol) share it exactly
    std::vector<std::pair<P2, double>> circles;
    for (Item& it : items) {
        if (!it.g.arc) continue;
        Curve& g = it.g;
        for (size_t k = 0; k < circles.size() && it.circle < 0; ++k)
            if (dist(circles[k].first, g.c) <= tol && std::abs(circles[k].second - g.r) <= tol) it.circle = int(k);
        if (it.circle < 0) {
            it.circle = int(circles.size());
            circles.emplace_back(g.c, g.r);
            continue;
        }
        const auto& [c, r] = circles[size_t(it.circle)];
        if (c == g.c && r == g.r) continue;
        // re-centre, keeping the end points and the sweep's sense and size
        const double t0 = std::atan2(g.p[1] - c[1], g.p[0] - c[0]);
        double sweep = g.sweep;
        if (!it.closed) {
            const double t1 = std::atan2(g.q[1] - c[1], g.q[0] - c[0]);
            const double raw = t1 - t0;
            sweep = raw + kTwoPi * std::round((g.sweep - raw) / kTwoPi);
        }
        g.c = c;
        g.r = r;
        g.t0 = t0;
        g.sweep = sweep;
    }

    // ---- points: curve ends first (they win when points merge), then crossings
    std::vector<P2> pts;
    for (Item& it : items) {
        if (it.closed) continue;
        it.ends[0] = int(pts.size());
        pts.push_back(it.g.p);
        it.ends[1] = int(pts.size());
        pts.push_back(it.g.q);
        it.cuts.push_back({0.0, it.ends[0]});
        it.cuts.push_back({1.0, it.ends[1]});
    }
    {
        std::vector<size_t> order(items.size());
        std::iota(order.begin(), order.end(), size_t(0));
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return items[a].box[0] < items[b].box[0]; });
        for (size_t oi = 0; oi < order.size(); ++oi) {
            Item& A = items[order[oi]];
            for (size_t oj = oi + 1; oj < order.size(); ++oj) {
                Item& B = items[order[oj]];
                if (B.box[0] > A.box[2]) break;
                if (B.box[1] > A.box[3] || B.box[3] < A.box[1]) continue;
                // ends of one curve on the other (T-junctions, overlaps)
                for (int w = 0; w < 2; ++w) {
                    Item& X = w ? A : B; // curve that is cut
                    const Item& Y = w ? B : A;
                    if (Y.closed) continue;
                    for (int e = 0; e < 2; ++e) {
                        double s = 0;
                        const P2& y = pts[size_t(Y.ends[e])];
                        if (project(X, y, tol, s)) X.cuts.push_back({s, Y.ends[e]});
                    }
                }
                for (const P2& x : crossings(A, B, tol)) {
                    double sa = 0, sb = 0;
                    if (!project(A, x, tol, sa) || !project(B, x, tol, sb)) continue;
                    const int id = int(pts.size());
                    pts.push_back(x);
                    A.cuts.push_back({sa, id});
                    B.cuts.push_back({sb, id});
                }
            }
        }
    }
    // merge points within tol (grid of cell tol, neighbour cells)
    UnionFind same(pts.size());
    {
        std::unordered_map<uint64_t, std::vector<int>> grid;
        auto cell = [&](double v) { return int64_t(std::floor(v / tol)); };
        auto key = [](int64_t i, int64_t j) { return (uint64_t(uint32_t(int32_t(i))) << 32) | uint32_t(int32_t(j)); };
        for (size_t i = 0; i < pts.size(); ++i) {
            const int64_t ci = cell(pts[i][0]), cj = cell(pts[i][1]);
            for (int64_t di = -1; di <= 1; ++di)
                for (int64_t dj = -1; dj <= 1; ++dj) {
                    auto it = grid.find(key(ci + di, cj + dj));
                    if (it == grid.end()) continue;
                    for (int k : it->second)
                        if (dist(pts[size_t(k)], pts[i]) <= tol) same.unite(k, int(i));
                }
            grid[key(ci, cj)].push_back(int(i));
        }
    }

    // ---- pieces between consecutive cuts
    struct Piece {
        Curve g;
        int circle = -1;
        int a = -1, b = -1; // point representatives
        bool closed = false;
    };
    std::vector<Piece> pieces;
    auto makePiece = [&](const Item& it, double s0, double s1, int a, int b) {
        Piece pc;
        pc.a = a;
        pc.b = b;
        pc.circle = it.circle;
        if (!it.g.arc) {
            if (a == b) return;
            pc.g = Curve::line(pts[size_t(a)], pts[size_t(b)]);
        } else {
            const double sweep = (s1 - s0) * it.g.sweep;
            pc.closed = a == b;
            if (pc.closed && std::abs(sweep) < kTwoPi * (1 - 1e-9)) return; // a sliver between merged points
            pc.g.arc = true;
            pc.g.c = it.g.c;
            pc.g.r = it.g.r;
            pc.g.t0 = it.g.t0 + s0 * it.g.sweep;
            pc.g.sweep = sweep;
            pc.g.p = pts[size_t(a)];
            pc.g.q = pts[size_t(b)];
        }
        pieces.push_back(pc);
    };
    std::map<int, int> anchor; // circle -> its point when no other curve cuts it (shared by repeated circles)
    for (Item& it : items) {
        std::vector<std::pair<double, int>> cuts;
        for (const auto& [s, id] : it.cuts) cuts.push_back({s, same.find(id)});
        std::sort(cuts.begin(), cuts.end());
        std::vector<std::pair<double, int>> u;
        for (const auto& c : cuts)
            if (u.empty() || u.back().second != c.second) u.push_back(c);
        if (it.closed) {
            if (u.size() > 1 && u.front().second == u.back().second) u.pop_back();
            if (u.empty()) {
                auto [a, fresh] = anchor.try_emplace(it.circle, int(pts.size()));
                if (fresh) {
                    pts.push_back(onCircle(it.g.c, it.g.r, 0));
                    same.parent.push_back(a->second);
                }
                double s = 0;
                project(it, pts[size_t(a->second)], tol, s);
                u.push_back({s, a->second});
            }
            for (size_t k = 0; k < u.size(); ++k) {
                const auto& c0 = u[k];
                const auto& c1 = k + 1 < u.size() ? u[k + 1] : std::pair<double, int>{u[0].first + 1, u[0].second};
                makePiece(it, c0.first, c1.first, c0.second, c1.second);
            }
        } else {
            for (size_t k = 0; k + 1 < u.size(); ++k) makePiece(it, u[k].first, u[k + 1].first, u[k].second, u[k + 1].second);
        }
    }
    // identical pieces (shared boundaries given by both parts, repeated circles) become one
    {
        std::map<std::tuple<int, int, int>, std::vector<size_t>> seen;
        std::vector<Piece> kept;
        for (size_t i = 0; i < pieces.size(); ++i) {
            const Piece& pc = pieces[i];
            const auto key = std::make_tuple(std::min(pc.a, pc.b), std::max(pc.a, pc.b), pc.g.arc ? pc.circle : -1);
            auto& list = seen[key];
            bool duplicate = false;
            for (size_t j : list) {
                if (!pc.g.arc) { duplicate = true; break; }
                const Piece& o = kept[j];
                // the two arcs of one circle between the same points have antipodal midpoints
                if (pc.closed || dist(pc.g.at(.5), o.g.at(.5)) < pc.g.r) { duplicate = true; break; }
            }
            if (duplicate) continue;
            list.push_back(kept.size());
            kept.push_back(pc);
        }
        pieces = std::move(kept);
    }
    // polylines: lines by their ends, arcs within the deflection
    std::vector<std::vector<P2>> poly(pieces.size());
    for (size_t i = 0; i < pieces.size(); ++i) {
        const Piece& pc = pieces[i];
        auto& P = poly[i];
        P.push_back(pts[size_t(pc.a)]);
        if (pc.g.arc) {
            const double half = std::acos(std::max(-1.0, 1 - options.deflection / pc.g.r));
            const int n = std::max(pc.closed ? 3 : 1, int(std::ceil(std::abs(pc.g.sweep) / (2 * half) - 1e-9)));
            for (int k = 1; k < n; ++k) P.push_back(onCircle(pc.g.c, pc.g.r, pc.g.t0 + pc.g.sweep * k / n));
        }
        P.push_back(pts[size_t(pc.b)]);
    }

    // ---- faces: CDT of all polylines, flood fill across unconstrained edges
    std::vector<int> cdtId(pts.size(), -1);
    std::vector<CDT::V2d<double>> verts;
    std::vector<P2> vp;
    auto vertexOf = [&](int rep) {
        if (cdtId[size_t(rep)] < 0) {
            cdtId[size_t(rep)] = int(verts.size());
            verts.push_back(CDT::V2d<double>(pts[size_t(rep)][0], pts[size_t(rep)][1]));
            vp.push_back(pts[size_t(rep)]);
        }
        return cdtId[size_t(rep)];
    };
    std::vector<CDT::Edge> cons;
    std::unordered_map<uint64_t, int> constraintOf; // directed constraint edge -> piece
    std::vector<std::pair<int, int>> firstSegment(pieces.size());
    for (size_t i = 0; i < pieces.size(); ++i) {
        const auto& P = poly[i];
        std::vector<int> ids;
        ids.push_back(vertexOf(pieces[i].a));
        for (size_t k = 1; k + 1 < P.size(); ++k) {
            ids.push_back(int(verts.size()));
            verts.push_back(CDT::V2d<double>(P[k][0], P[k][1]));
            vp.push_back(P[k]);
        }
        ids.push_back(vertexOf(pieces[i].b));
        firstSegment[i] = {ids[0], ids[1]};
        for (size_t k = 0; k + 1 < ids.size(); ++k) {
            cons.emplace_back(CDT::VertInd(ids[k]), CDT::VertInd(ids[k + 1]));
            constraintOf[edgeKey(ids[k], ids[k + 1])] = int(i);
            constraintOf[edgeKey(ids[k + 1], ids[k])] = int(i);
        }
    }
    {
        const CDT::DuplicatesInfo dup = CDT::FindDuplicates<double>(verts.begin(), verts.end(), [](const CDT::V2d<double>& v) { return v.x; },
                                                                    [](const CDT::V2d<double>& v) { return v.y; });
        require(dup.duplicates.empty(), "Two boundaries overlap near " + (dup.duplicates.empty() ? std::string() : where(vp[dup.duplicates[0]])));
    }
    CDT::Triangulation<double> tri(CDT::VertexInsertionOrder::Auto, CDT::IntersectingConstraintEdges::NotAllowed, 0.0);
    try {
        tri.insertVertices(verts);
        tri.insertEdges(cons);
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string("Section boundaries cross between their polyline points (nearly tangent curves?): ") + e.what());
    }
    // a constraint through another point is split by CDT: its pieces would be no constraint for the flood fill below
    require(tri.pieceToOriginals.empty(), "A section boundary passes through a point of another boundary without being cut there");
    tri.eraseSuperTriangle();
    const size_t T = tri.triangles.size();
    std::unordered_map<uint64_t, int> leftOf; // directed edge -> triangle on its left
    leftOf.reserve(3 * T);
    for (size_t t = 0; t < T; ++t) {
        auto v = tri.triangles[t].vertices;
        const P2 &a = vp[v[0]], &b = vp[v[1]], &c = vp[v[2]];
        if (crossz(minus(b, a), minus(c, a)) < 0) std::swap(v[1], v[2]);
        for (int k = 0; k < 3; ++k) leftOf[edgeKey(int(v[size_t(k)]), int(v[size_t((k + 1) % 3)]))] = int(t);
    }
    std::vector<int> comp(T, -1);
    int ncomp = 0;
    for (size_t t0 = 0; t0 < T; ++t0) {
        if (comp[t0] >= 0) continue;
        std::vector<size_t> stack{t0};
        comp[t0] = ncomp;
        while (!stack.empty()) {
            const size_t t = stack.back();
            stack.pop_back();
            const auto& v = tri.triangles[t].vertices;
            for (int k = 0; k < 3; ++k) {
                const int a = int(v[size_t(k)]), b = int(v[size_t((k + 1) % 3)]);
                if (constraintOf.count(edgeKey(a, b))) continue;
                for (const uint64_t key : {edgeKey(a, b), edgeKey(b, a)}) {
                    auto it = leftOf.find(key);
                    if (it == leftOf.end() || comp[size_t(it->second)] >= 0) continue;
                    comp[size_t(it->second)] = ncomp;
                    stack.push_back(size_t(it->second));
                }
            }
        }
        ++ncomp;
    }
    // per component: area and the centroid of its largest triangle
    std::vector<double> compArea(size_t(ncomp), 0.0), bestArea(size_t(ncomp), -1.0);
    std::vector<P2> sample(static_cast<size_t>(ncomp));
    for (size_t t = 0; t < T; ++t) {
        const auto& v = tri.triangles[t].vertices;
        const P2 &a = vp[v[0]], &b = vp[v[1]], &c = vp[v[2]];
        const double ar = .5 * std::abs(crossz(minus(b, a), minus(c, a)));
        const size_t k = size_t(comp[t]);
        compArea[k] += ar;
        if (ar > bestArea[k]) {
            bestArea[k] = ar;
            sample[k] = {(a[0] + b[0] + c[0]) / 3, (a[1] + b[1] + c[1]) / 3};
        }
    }
    // labels: -3 outside the domain, -2 band, -1 air, k >= 0 part k (the last part that contains the point)
    constexpr int kOutside = -3, kBand = -2, kAir = -1;
    std::vector<int> label(static_cast<size_t>(ncomp));
    std::vector<std::map<int, double>> votes; // with labelAt: area per label of every component
    if (outline.labelAt) {
        votes.resize(static_cast<size_t>(ncomp));
        for (size_t t = 0; t < T; ++t) {
            const auto& v = tri.triangles[t].vertices;
            const P2 &a = vp[v[0]], &b = vp[v[1]], &c = vp[v[2]];
            votes[size_t(comp[t])][outline.labelAt({(a[0] + b[0] + c[0]) / 3, (a[1] + b[1] + c[1]) / 3})] += std::abs(crossz(minus(b, a), minus(c, a)));
        }
    }
    for (int k = 0; k < ncomp; ++k) {
        const P2& x = sample[size_t(k)];
        if (!inside({outline.domain}, x)) { label[size_t(k)] = kOutside; continue; }
        int top = kAir;
        if (outline.labelAt) {
            double most = -1;
            for (const auto& [l, a] : votes[size_t(k)])
                if (a > most) { most = a; top = l; }
            require(top >= kAir && top < int(outline.parts.size()), "The section's label function gave an unknown part " + std::to_string(top));
        } else {
            for (size_t p = outline.parts.size(); p-- > 0;)
                if (inside(outline.parts[p].loops, x)) { top = int(p); break; }
        }
        const double r = length(x);
        if (band && r > band->rInner && r < band->rOuter) {
            require(top == kAir, "Part " + std::to_string(top) + " reaches into the air-gap band at " + where(x));
            top = kBand;
        }
        label[size_t(k)] = top;
    }
    // sides of every piece; a piece with the same label on both sides is no boundary
    UnionFind faceOf(size_t(ncomp) + 1); // the last entry: outside the triangulation
    const int hull = ncomp;
    std::vector<std::pair<int, int>> sides(pieces.size());
    std::vector<uint8_t> keep(pieces.size(), 0);
    auto labelOf = [&](int c) { return c == hull ? kOutside : label[size_t(c)]; };
    for (size_t i = 0; i < pieces.size(); ++i) {
        const auto [u, w] = firstSegment[i];
        auto l = leftOf.find(edgeKey(u, w)), r = leftOf.find(edgeKey(w, u));
        const int cl = l == leftOf.end() ? hull : comp[size_t(l->second)];
        const int cr = r == leftOf.end() ? hull : comp[size_t(r->second)];
        sides[i] = {cl, cr};
        if (labelOf(cl) == labelOf(cr)) faceOf.unite(cl, cr);
        else keep[i] = 1;
    }
    // faces: connected sets of components with one label (outside dropped)
    Arrangement out;
    std::vector<int> faceIndex(size_t(ncomp) + 1, -1);
    std::vector<double> faceBest;
    for (int k = 0; k < ncomp; ++k) {
        const int root = faceOf.find(k);
        if (labelOf(root) == kOutside || labelOf(k) == kOutside) continue;
        int& f = faceIndex[size_t(root)];
        if (f < 0) {
            f = int(out.faces.size());
            const int lb = label[size_t(k)];
            Arrangement::Face face;
            face.part = lb >= 0 ? lb : -1;
            face.role = lb >= 0 ? outline.parts[size_t(lb)].role : (lb == kBand ? "band" : "air");
            out.faces.push_back(face);
            faceBest.push_back(-1);
        }
        if (bestArea[size_t(k)] > faceBest[size_t(f)]) {
            faceBest[size_t(f)] = bestArea[size_t(k)];
            out.faces[size_t(f)].sample = sample[size_t(k)];
        }
    }
    // exact areas from the kept pieces (face on the left: +, on the right: -)
    std::vector<double> twice(out.faces.size(), 0.0);
    std::vector<int> vertexIndex(pts.size(), -1);
    for (size_t i = 0; i < pieces.size(); ++i) {
        if (!keep[i]) continue;
        const double g = green(pieces[i].g);
        const int fl = faceIndex[size_t(faceOf.find(sides[i].first))], fr = faceIndex[size_t(faceOf.find(sides[i].second))];
        if (fl >= 0) twice[size_t(fl)] += g;
        if (fr >= 0) twice[size_t(fr)] -= g;
        Arrangement::Edge e;
        for (int end = 0; end < 2; ++end) {
            const int rep = end ? pieces[i].b : pieces[i].a;
            int& vi = vertexIndex[size_t(rep)];
            if (vi < 0) {
                vi = int(out.vertices.size());
                out.vertices.push_back(pts[size_t(rep)]);
            }
            (end ? e.b : e.a) = vi;
        }
        e.points = poly[i];
        out.edges.push_back(std::move(e));
    }
    double total = 0, domainArea = 0;
    for (size_t f = 0; f < out.faces.size(); ++f) {
        out.faces[f].area = .5 * twice[f];
        require(out.faces[f].area > 0, "Section face " + std::to_string(f) + " near " + where(out.faces[f].sample) + " has no area (inconsistent boundaries)");
        total += out.faces[f].area;
    }
    for (const Curve& g : outline.domain) domainArea += .5 * green(g);
    require(std::abs(total - std::abs(domainArea)) <= 1e-9 * std::abs(domainArea) + 1e-6 * tol * size,
            "Section faces do not tile the domain (" + std::to_string(total) + " against " + std::to_string(std::abs(domainArea)) + " m^2)");
    out.parts = Json::array();
    for (const auto& p : outline.parts) {
        Json d = p.data.is_object() ? p.data : Json::object();
        d["role"] = p.role;
        out.parts.push_back(d);
    }
    return out;
}

SectionOutline sectorOutline(const SectionOutline& outline, const SectorSpec& sector) {
    require(sector.count >= 2, "A sector needs a count of 2 or more sectors in the full turn");
    require(!outline.domain.empty(), "The section has no domain boundary");
    // the domain counter-clockwise
    std::vector<Curve> loop = outline.domain;
    double area = 0;
    for (const Curve& g : loop) area += .5 * green(g);
    if (area < 0) {
        std::reverse(loop.begin(), loop.end());
        for (Curve& g : loop) g = g.arc ? Curve::arcAbout(g.c, g.r, g.t0 + g.sweep, -g.sweep) : Curve::line(g.q, g.p);
    }
    require(inside({loop}, {0, 0}), "A sector model needs the axis (the origin) inside the domain");
    double extent = 0;
    for (const Curve& g : loop)
        for (const P2& x : {g.p, g.q, g.c}) extent = std::max(extent, length(x) + (g.arc ? g.r : 0));
    const double tol = 1e-9 * extent;
    // where the ray at angle t leaves the domain: the curve and its parameter (once only: a star-shaped domain)
    struct Hit {
        size_t curve = 0;
        double s = 0;
        P2 x{};
    };
    auto leave = [&](double t) {
        const P2 u{std::cos(t), std::sin(t)};
        std::vector<Hit> hits;
        auto add = [&](size_t k, double s, double r) {
            if (r <= tol || s < -1e-12 || s > 1 + 1e-12) return;
            hits.push_back({k, std::clamp(s, 0.0, 1.0), times(r, u)});
        };
        for (size_t k = 0; k < loop.size(); ++k) {
            const Curve& g = loop[k];
            if (!g.arc) { // r u = p + s (q - p)
                const P2 d = minus(g.q, g.p);
                const double det = crossz(u, d);
                if (std::abs(det) <= 1e-15 * length(d)) continue; // parallel
                add(k, crossz(g.p, u) / det, crossz(g.p, d) / det);
                continue;
            }
            const double b = dot(u, g.c), q = b * b - (dot(g.c, g.c) - g.r * g.r);
            if (q < 0) continue;
            for (double r : {b - std::sqrt(q), b + std::sqrt(q)}) {
                const P2 x = times(r, u);
                const double a = std::atan2(x[1] - g.c[1], x[0] - g.c[0]);
                const double off = g.sweep > 0 ? wrap(a - g.t0) : wrap(g.t0 - a);
                double s = off / std::abs(g.sweep);
                if (std::abs(g.sweep) >= kTwoPi * (1 - 1e-12) && s > 1 - 1e-12) s = 0; // a full circle: its start
                if (s > 1 && (kTwoPi - off) * g.r <= tol) s = 0;                        // just before the start
                add(k, s, r);
            }
        }
        std::vector<Hit> distinct;
        for (const Hit& h : hits)
            if (std::none_of(distinct.begin(), distinct.end(), [&](const Hit& o) { return dist(o.x, h.x) <= 1e3 * tol; })) distinct.push_back(h);
        require(distinct.size() == 1, "A sector side must meet the domain boundary once (the domain must be star-shaped about the axis)");
        return distinct.front();
    };
    const double t0 = sector.start, t1 = t0 + kTwoPi / sector.count;
    const Hit a = leave(t0), b = leave(t1);
    // the piece of curve k from parameter s0 to s1
    auto piece = [&](size_t k, double s0, double s1, std::vector<Curve>& out) {
        const Curve& g = loop[k];
        if (s1 - s0 <= 1e-12) return;
        if (g.arc) out.push_back(Curve::arcAbout(g.c, g.r, g.t0 + s0 * g.sweep, (s1 - s0) * g.sweep));
        else out.push_back(Curve::line(g.at(s0), g.at(s1)));
    };
    SectionOutline out = outline;
    out.domain.clear();
    out.domain.push_back(Curve::line({0, 0}, a.x));
    std::vector<Curve> boundary;
    if (a.curve == b.curve && b.s > a.s) {
        piece(a.curve, a.s, b.s, boundary);
    } else {
        piece(a.curve, a.s, 1, boundary);
        for (size_t k = (a.curve + 1) % loop.size(); k != b.curve; k = (k + 1) % loop.size()) boundary.push_back(loop[k]);
        piece(b.curve, 0, b.s, boundary);
    }
    require(!boundary.empty(), "Degenerate sector");
    // the pieces join the rays exactly
    if (!boundary.front().arc) boundary.front().p = a.x;
    if (!boundary.back().arc) boundary.back().q = b.x;
    out.domain.insert(out.domain.end(), boundary.begin(), boundary.end());
    out.domain.push_back(Curve::line(boundary.back().q, {0, 0}));
    out.domain.front().q = boundary.front().p;
    return out;
}

int partAt(const SectionOutline& o, const P2& x) {
    if (!inside({o.domain}, x)) return -2;
    for (size_t p = o.parts.size(); p-- > 0;)
        if (inside(o.parts[p].loops, x)) return int(p);
    return -1;
}

std::array<double, 2> nearestPartRadii(const SectionOutline& o, double rInner, double rOuter, const std::function<bool(int)>& counts, int rays) {
    require(rInner > 0 && rOuter > rInner && rays >= 1, "nearestPartRadii: 0 < rInner < rOuter and rays >= 1");
    // samples from 1/64 of the band's width next to it, each step 10 % longer than the last (a part thinner than about a
    // tenth of its distance from the band may be missed; a ray costs ~log(distance / width) samples)
    const double width = rOuter - rInner, tolerance = width * 1e-4;
    // 1: a counted part at radius r on the ray at angle t, 0: anything else, -1: outside the domain
    const auto at = [&](double r, double t) {
        const P2 x{r * std::cos(t), r * std::sin(t)};
        const int p = partAt(o, x);
        if (p == -2) return -1;
        const int label = o.labelAt ? o.labelAt(x) : p;
        return label >= 0 && counts(label) ? 1 : 0;
    };
    // from the band circle r0 along dir (-1 inward, +1 outward): the radius where the first counted part starts, or -1
    // (also when it would lie at or beyond `stop`, the nearest found so far; < 0: none yet)
    const auto search = [&](double t, double r0, double dir, double stop) {
        double before = r0, step = width / 64;
        for (int k = 1; k <= 100000; ++k, step *= 1.1) {
            if (stop > 0 && (before - stop) * dir >= 0) return -1.0;
            const double r = dir < 0 ? std::max(before - step, .5 * before) : before + step; // inward: at most halving
            if (r < tolerance) return -1.0;
            const int a = at(r, t);
            if (a < 0) return -1.0;
            if (a == 1) {
                double out = before, in = r; // out: not counted, in: counted
                while (std::abs(in - out) > tolerance) {
                    const double m = .5 * (out + in);
                    (at(m, t) == 1 ? in : out) = m;
                }
                return in;
            }
            before = r;
        }
        return -1.0;
    };
    double inner = -1, outer = -1;
    for (int k = 0; k < rays; ++k) {
        const double t = 2 * kPi * (k + .5) / rays;
        const double ri = search(t, rInner, -1, inner), ro = search(t, rOuter, 1, outer);
        if (ri > 0) inner = std::max(inner, ri);
        if (ro > 0) outer = outer > 0 ? std::min(outer, ro) : ro;
    }
    return {inner > 0 ? std::min(inner, rInner) : rInner, outer > 0 ? std::max(outer, rOuter) : rOuter};
}

bool isPolygonSection(const Json& j) { return j.is_object() && j.contains("domain") && j.contains("parts") && !j.contains("edges"); }

SectionOutline polygonSection(const Json& j) {
    require(isPolygonSection(j), "Not a polygon section (needs \"domain\" and \"parts\")");
    const std::string units = j.value("units", std::string("mm"));
    require(units == "mm" || units == "m", "Polygon section units must be \"mm\" or \"m\"");
    const double scale = units == "mm" ? 1e-3 : 1.0;
    auto point = [&](const Json& v) -> P2 {
        require(v.is_array() && (v.size() == 2 || v.size() == 3), "A polygon vertex is [x, y] or [x, y, bulge]");
        return {v[0].get<double>() * scale, v[1].get<double>() * scale};
    };
    auto loop = [&](const Json& L) {
        require(L.is_array() && L.size() >= 2, "A polygon loop needs at least two vertices");
        std::vector<Curve> out;
        for (size_t i = 0; i < L.size(); ++i) {
            const P2 a = point(L[i]), b = point(L[(i + 1) % L.size()]);
            const double bulge = L[i].size() == 3 ? L[i][2].get<double>() : 0.0;
            if (a == b) { // the closing vertex repeated
                require(bulge == 0, "A bulge on a zero-length polygon segment");
                continue;
            }
            out.push_back(Curve::bulge(a, b, bulge));
        }
        require(out.size() >= 2, "A polygon loop needs at least two segments");
        return out;
    };
    auto circle = [&](const Json& c) {
        const double r = c.at("radius").get<double>() * scale;
        require(r > 0, "A circle needs a positive radius");
        return std::vector<Curve>{Curve::circle(point(c.at("center")), r)};
    };
    SectionOutline o;
    const Json& d = j.at("domain");
    if (d.contains("box")) {
        const Json& b = d.at("box");
        require(b.is_array() && b.size() == 4, "domain box is [x0, y0, x1, y1]");
        const double x0 = b[0].get<double>() * scale, y0 = b[1].get<double>() * scale, x1 = b[2].get<double>() * scale, y1 = b[3].get<double>() * scale;
        require(x1 > x0 && y1 > y0, "domain box needs x1 > x0 and y1 > y0");
        o.domain = {Curve::line({x0, y0}, {x1, y0}), Curve::line({x1, y0}, {x1, y1}), Curve::line({x1, y1}, {x0, y1}), Curve::line({x0, y1}, {x0, y0})};
    } else if (d.contains("circle")) {
        o.domain = circle(d.at("circle"));
    } else {
        require(d.contains("loop"), "The polygon section's domain needs \"box\", \"circle\" or \"loop\"");
        o.domain = loop(d.at("loop"));
    }
    require(j.at("parts").is_array(), "\"parts\" must be a list");
    for (const Json& p : j.at("parts")) {
        SectionPart part;
        if (p.contains("loops"))
            for (const Json& L : p.at("loops")) part.loops.push_back(loop(L));
        if (p.contains("circles"))
            for (const Json& c : p.at("circles")) part.loops.push_back(circle(c));
        require(!part.loops.empty(), "A polygon part needs \"loops\" or \"circles\"");
        part.role = p.value("role", std::string("part"));
        part.data = p;
        part.data.erase("loops");
        part.data.erase("circles");
        o.parts.push_back(std::move(part));
    }
    return o;
}

SectionOutline readPolygonSection(const fs::path& path) { return polygonSection(readJson(path)); }

Json arrangementJson(const Arrangement& a, double scale) {
    require(scale > 0, "Invalid arrangement scale");
    auto pt = [&](const P2& p) { return Json::array({p[0] / scale, p[1] / scale}); };
    Json j = {{"vertices", Json::array()}, {"edges", Json::array()}, {"faces", Json::array()}, {"parts", a.parts.is_array() ? a.parts : Json::array()}};
    for (const P2& v : a.vertices) j["vertices"].push_back(pt(v));
    for (const auto& e : a.edges) {
        Json points = Json::array();
        for (const P2& p : e.points) points.push_back(pt(p));
        j["edges"].push_back({{"v", {e.a, e.b}}, {"points", points}});
    }
    for (const auto& f : a.faces) j["faces"].push_back({{"role", f.role}, {"part", f.part}, {"sample", pt(f.sample)}, {"area", f.area / (scale * scale)}});
    return j;
}
} // namespace omfdm::d3
