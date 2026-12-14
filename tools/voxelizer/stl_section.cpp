#include "stl.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace omfdm::voxel {
namespace {
constexpr double kPi = 3.14159265358979323846;
constexpr double kCircleMatch = .05; // circumcircles along one arc agree to this fraction of the radius
using P2 = std::array<double, 2>;

double dist(const P2& a, const P2& b) { return std::hypot(a[0] - b[0], a[1] - b[1]); }
// The signed turn at b from the direction a->b to b->c (counter-clockwise positive).
double turnAt(const P2& a, const P2& b, const P2& c) {
    const double ux = b[0] - a[0], uy = b[1] - a[1], vx = c[0] - b[0], vy = c[1] - b[1];
    return std::atan2(ux * vy - uy * vx, ux * vx + uy * vy);
}

struct Circle {
    P2 c{};
    double r = 0;
    bool ok = false;
};
Circle circumcircle(const P2& a, const P2& b, const P2& c) {
    const double bx = b[0] - a[0], by = b[1] - a[1], cx = c[0] - a[0], cy = c[1] - a[1];
    const double d = 2 * (bx * cy - by * cx);
    if (!(std::abs(d) > 0)) return {};
    const double b2 = bx * bx + by * by, c2 = cx * cx + cy * cy;
    const double ux = (cy * b2 - by * c2) / d, uy = (bx * c2 - cx * b2) / d;
    return {{a[0] + ux, a[1] + uy}, std::hypot(ux, uy), std::isfinite(ux) && std::isfinite(uy)};
}
// Solves the symmetric 3x3 system m x = y; false when singular.
bool solve3(std::array<std::array<double, 3>, 3> m, std::array<double, 3> y, std::array<double, 3>& x) {
    for (int c = 0; c < 3; ++c) {
        int piv = c;
        for (int r = c + 1; r < 3; ++r)
            if (std::abs(m[size_t(r)][size_t(c)]) > std::abs(m[size_t(piv)][size_t(c)])) piv = r;
        if (!(std::abs(m[size_t(piv)][size_t(c)]) > 0)) return false;
        std::swap(m[size_t(c)], m[size_t(piv)]);
        std::swap(y[size_t(c)], y[size_t(piv)]);
        for (int r = c + 1; r < 3; ++r) {
            const double f = m[size_t(r)][size_t(c)] / m[size_t(c)][size_t(c)];
            for (int k = c; k < 3; ++k) m[size_t(r)][size_t(k)] -= f * m[size_t(c)][size_t(k)];
            y[size_t(r)] -= f * y[size_t(c)];
        }
    }
    for (int r = 2; r >= 0; --r) {
        double s = y[size_t(r)];
        for (int k = r + 1; k < 3; ++k) s -= m[size_t(r)][size_t(k)] * x[size_t(k)];
        x[size_t(r)] = s / m[size_t(r)][size_t(r)];
    }
    return true;
}
// Least-squares circle through q[i % n], i = a..b: algebraic fit, then geometric Gauss-Newton steps.
Circle fitCircle(const std::vector<P2>& q, int a, int b) {
    const int n = int(q.size());
    auto at = [&](int i) -> const P2& { return q[size_t(i % n)]; };
    P2 m{0, 0};
    for (int i = a; i <= b; ++i) {
        m[0] += at(i)[0];
        m[1] += at(i)[1];
    }
    const double count = b - a + 1;
    m[0] /= count;
    m[1] /= count;
    double sxx = 0, sxy = 0, syy = 0, sxz = 0, syz = 0, sz = 0;
    for (int i = a; i <= b; ++i) {
        const double x = at(i)[0] - m[0], y = at(i)[1] - m[1], z = x * x + y * y;
        sxx += x * x;
        sxy += x * y;
        syy += y * y;
        sxz += x * z;
        syz += y * z;
        sz += z;
    }
    const double det = sxx * syy - sxy * sxy;
    if (!(std::abs(det) > 0)) return {};
    const double d = (-sxz * syy + syz * sxy) / det, e = (-syz * sxx + sxz * sxy) / det, f = -sz / count;
    Circle c{{m[0] - d / 2, m[1] - e / 2}, std::sqrt(std::max(0.0, (d * d + e * e) / 4 - f)), true};
    for (int it = 0; it < 4; ++it) {
        std::array<std::array<double, 3>, 3> jtj{};
        std::array<double, 3> jtr{}, step{};
        for (int i = a; i <= b; ++i) {
            const double dx = at(i)[0] - c.c[0], dy = at(i)[1] - c.c[1], len = std::hypot(dx, dy);
            if (!(len > 0)) return {};
            const std::array<double, 3> j{-dx / len, -dy / len, -1};
            const double res = len - c.r;
            for (int r = 0; r < 3; ++r) {
                jtr[size_t(r)] -= j[size_t(r)] * res;
                for (int k = 0; k < 3; ++k) jtj[size_t(r)][size_t(k)] += j[size_t(r)] * j[size_t(k)];
            }
        }
        if (!solve3(jtj, jtr, step)) break;
        c.c[0] += step[0];
        c.c[1] += step[1];
        c.r += step[2];
    }
    c.ok = std::isfinite(c.c[0]) && std::isfinite(c.c[1]) && c.r > 0 && std::isfinite(c.r);
    return c;
}
double maxResidual(const std::vector<P2>& q, int a, int b, const Circle& c) {
    double worst = 0;
    for (int i = a; i <= b; ++i) worst = std::max(worst, std::abs(dist(q[size_t(i) % q.size()], c.c) - c.r));
    return worst;
}

// The section polylines of a closed mesh at z (material on the left), points of consecutive duplicates removed.
std::vector<std::vector<P2>> sliceLoops(const Mesh& m, double z, double tolerance, int id) {
    struct Segment {
        std::uint64_t from, to;
        P2 p, q; // start and end
    };
    auto key = [](std::uint32_t a, std::uint32_t b) { return (std::uint64_t(std::min(a, b)) << 32) | std::max(a, b); };
    // the crossing of an edge, from the lexicographically smaller end: equal edges of different solids agree exactly
    auto cut = [&](std::uint32_t a, std::uint32_t b) -> P2 {
        const Vec3 *p = &m.vertices[a], *r = &m.vertices[b];
        if (*r < *p) std::swap(p, r);
        const double w = ((*p)[2] == z) ? 0 : (z - (*p)[2]) / ((*r)[2] - (*p)[2]);
        return {(*p)[0] + w * ((*r)[0] - (*p)[0]), (*p)[1] + w * ((*r)[1] - (*p)[1])};
    };
    std::vector<Segment> segs;
    for (const auto& f : m.faces) {
        bool up[3];
        int ups = 0;
        bool flat = true;
        for (int k = 0; k < 3; ++k) {
            const double zk = m.vertices[f[size_t(k)]][2];
            up[k] = zk >= z; // a point on the plane counts as above
            ups += up[k];
            flat = flat && std::abs(zk - z) <= tolerance;
        }
        if (flat) throw std::runtime_error("The section plane lies on a face of solid " + std::to_string(id) + ": choose another z");
        if (ups == 0 || ups == 3) continue;
        int k = 0;
        while (up[k] == (ups == 2)) ++k; // the vertex alone on its side
        const std::uint32_t l = f[size_t(k)], a = f[size_t((k + 1) % 3)], b = f[size_t((k + 2) % 3)];
        if (up[k]) segs.push_back({key(l, a), key(l, b), cut(l, a), cut(l, b)});
        else segs.push_back({key(l, b), key(l, a), cut(l, b), cut(l, a)});
    }
    std::unordered_map<std::uint64_t, std::vector<std::size_t>> out;
    for (std::size_t i = 0; i < segs.size(); ++i) out[segs[i].from].push_back(i);
    std::vector<char> used(segs.size(), 0);
    std::vector<std::vector<P2>> loops;
    for (std::size_t i0 = 0; i0 < segs.size(); ++i0) {
        if (used[i0]) continue;
        std::vector<P2> loop;
        std::size_t i = i0;
        for (;;) {
            used[i] = 1;
            loop.push_back(segs[i].p);
            const auto it = out.find(segs[i].to);
            std::size_t next = segs.size();
            double best = -10;
            // the incoming direction from the last point off the junction (a segment through a vertex on the plane
            // has no length)
            P2 from = segs[i].p;
            for (std::size_t b = loop.size(); b-- > 0;)
                if (dist(loop[b], segs[i].q) > 0) {
                    from = loop[b];
                    break;
                }
            if (it != out.end())
                for (std::size_t j : it->second) {
                    if (used[j] && j != i0) continue;
                    if (it->second.size() == 1) {
                        next = j;
                        break;
                    }
                    // several ways on (the solid touches itself): the leftmost turn that does not go back
                    double t = turnAt(from, segs[j].p, segs[j].q);
                    if (t > kPi - 1e-9) t = -kPi;
                    if (t > best) {
                        best = t;
                        next = j;
                    }
                }
            if (next == segs.size())
                throw std::runtime_error("The section of solid " + std::to_string(id) + " has an open loop (an open or self-crossing mesh?)");
            if (next == i0) break;
            i = next;
        }
        std::vector<P2> clean;
        for (const P2& p : loop)
            if (clean.empty() || dist(p, clean.back()) > tolerance) clean.push_back(p);
        while (clean.size() > 1 && dist(clean.front(), clean.back()) <= tolerance) clean.pop_back();
        if (clean.size() >= 3) loops.push_back(std::move(clean));
    }
    return loops;
}

// Drops points within tol of the line through their neighbours (triangle diagonals, collinear chords), starting
// from the sharpest turn.
std::vector<P2> simplify(std::vector<P2> q, double tol) {
    const std::size_t n = q.size();
    std::size_t s0 = 0;
    double sharpest = -1;
    for (std::size_t k = 0; k < n; ++k) {
        const double t = std::abs(turnAt(q[(k + n - 1) % n], q[k], q[(k + 1) % n]));
        if (t > sharpest) {
            sharpest = t;
            s0 = k;
        }
    }
    std::rotate(q.begin(), q.begin() + std::ptrdiff_t(s0), q.end());
    std::vector<P2> out{q[0]};
    std::size_t kept = 0; // index in q of out.back()
    for (std::size_t k = 1; k < n; ++k) {
        const P2 &a = out.back(), &c = q[(k + 1) % n];
        const double ux = c[0] - a[0], uy = c[1] - a[1], len2 = ux * ux + uy * uy;
        // every point dropped since the last kept one must stay within tol of the new chord, not only the newest
        bool drop = len2 > 0;
        for (std::size_t i = kept + 1; drop && i <= k; ++i) {
            const P2& b = q[i];
            const double t = ((b[0] - a[0]) * ux + (b[1] - a[1]) * uy) / len2;
            const double d = std::abs(ux * (b[1] - a[1]) - uy * (b[0] - a[0])) / std::sqrt(len2);
            drop = d <= tol && t > 0 && t < 1;
        }
        if (drop) continue;
        out.push_back(q[k]);
        kept = k;
    }
    return out;
}

struct Piece {
    int start = 0;
    int circle = -1; // raw circle index (arcs), -1 for a line
    bool ccw = false;
    bool whole = false; // the loop is this circle
};
struct LoopFit {
    std::size_t solid = 0;
    std::vector<P2> q;
    std::vector<Piece> pieces;
};
struct RawCircle {
    Circle c;
    std::vector<P2> points; // the arc's points (none: merged into another arc)
};

// Lines and arcs of one simplified loop.
std::vector<Piece> fitLoop(std::vector<P2>& q, double fitTol, double corner, std::vector<RawCircle>& raw) {
    const int n = int(q.size());
    std::vector<double> turn(q.size());
    std::vector<Circle> circ(q.size());
    std::vector<char> cand(q.size());
    auto update = [&]() {
        for (int k = 0; k < n; ++k) {
            const P2 &a = q[size_t((k + n - 1) % n)], &b = q[size_t(k)], &c = q[size_t((k + 1) % n)];
            turn[size_t(k)] = turnAt(a, b, c);
            circ[size_t(k)] = circumcircle(a, b, c);
            cand[size_t(k)] = circ[size_t(k)].ok && std::abs(turn[size_t(k)]) < corner && turn[size_t(k)] != 0;
        }
    };
    update();
    auto near = [&](const Circle& a, const Circle& b) {
        return dist(a.c, b.c) <= kCircleMatch * b.r && std::abs(a.r - b.r) <= kCircleMatch * b.r;
    };
    auto addRaw = [&](const Circle& c, int a, int b) {
        RawCircle rc{c, {}};
        for (int i = a; i <= b; ++i) rc.points.push_back(q[size_t(i % n)]);
        raw.push_back(std::move(rc));
        return int(raw.size()) - 1;
    };
    bool allCand = true;
    for (int k = 0; k < n; ++k) allCand = allCand && cand[size_t(k)] && (turn[size_t(k)] > 0) == (turn[0] > 0);
    if (allCand) {
        const Circle c = fitCircle(q, 0, n - 1);
        bool one = c.ok && maxResidual(q, 0, n - 1, c) <= fitTol;
        for (int k = 0; one && k < n; ++k) one = near(circ[size_t(k)], c);
        if (one) return {Piece{0, addRaw(c, 0, n - 1), turn[0] > 0, true}};
    }
    int s0 = -1;
    for (int k = 0; k < n && s0 < 0; ++k)
        if (!cand[size_t(k)]) s0 = k;
    if (s0 > 0) {
        std::rotate(q.begin(), q.begin() + s0, q.end());
        update();
    }
    std::vector<Piece> pieces;
    int lineFrom = 0, k = 1;
    while (k <= n - 1) {
        if (!cand[size_t(k)]) {
            ++k;
            continue;
        }
        Circle c = circ[size_t(k)];
        const bool ccw = turn[size_t(k)] > 0;
        int e = k;
        while (e + 1 <= n - 1 && cand[size_t(e + 1)] && (turn[size_t(e + 1)] > 0) == ccw && near(circ[size_t(e + 1)], c)) {
            const Circle d = fitCircle(q, k - 1, e + 2);
            if (!d.ok || maxResidual(q, k - 1, e + 2, d) > fitTol) break;
            c = d;
            ++e;
        }
        if (e > k) { // two or more points inside: an arc from k - 1 to e + 1
            for (int i = lineFrom; i < k - 1; ++i) pieces.push_back({i});
            pieces.push_back({k - 1, addRaw(c, k - 1, e + 1), ccw});
            lineFrom = e + 1;
            k = e + 2;
        } else {
            ++k;
        }
    }
    for (int i = lineFrom; i < n; ++i) pieces.push_back({i});
    // no corner in the loop: an arc may run through point 0
    if (s0 < 0 && pieces.size() > 1 && pieces.front().circle >= 0 && pieces.back().circle >= 0 &&
        pieces.front().start == 0 && pieces.front().ccw == pieces.back().ccw &&
        near(raw[size_t(pieces.back().circle)].c, raw[size_t(pieces.front().circle)].c)) {
        const int a = pieces.back().start, b = (pieces.size() > 1 ? pieces[1].start : n) + n;
        const Circle c = fitCircle(q, a, b);
        if (c.ok && maxResidual(q, a, b, c) <= fitTol) {
            raw.pop_back(); // the last arc's own entry, replaced by the joined one
            raw[size_t(pieces.front().circle)].points.clear();
            pieces.back().circle = addRaw(c, a, b);
            pieces.erase(pieces.begin());
        }
    }
    return pieces;
}
} // namespace

std::vector<SectionLoops> meshSections(const Model& model, const SectionOptions& o, double tolerance, SectionSummary& sum) {
    if (!(o.fitToleranceMm > 0) || !std::isfinite(o.fitToleranceMm)) throw std::runtime_error("The fit tolerance must be positive");
    if (!(o.cornerDeg > 0 && o.cornerDeg < 180)) throw std::runtime_error("The corner angle must be in (0, 180) degrees");
    const double corner = o.cornerDeg * kPi / 180;
    std::vector<LoopFit> fits;
    std::vector<RawCircle> raw;
    for (std::size_t i = 0; i < model.solids.size(); ++i) {
        const Solid& s = model.solids[i];
        if (!s.mesh) throw std::runtime_error("Solid " + std::to_string(i + 1) + " has no mesh");
        if (o.zMm < s.bounds.min[2] - tolerance || o.zMm > s.bounds.max[2] + tolerance) continue;
        for (auto& loop : sliceLoops(*s.mesh, o.zMm, tolerance, int(i) + 1)) {
            LoopFit f;
            f.solid = i;
            f.q = simplify(std::move(loop), .1 * o.fitToleranceMm);
            if (f.q.size() < 3) continue;
            f.pieces = fitLoop(f.q, o.fitToleranceMm, corner, raw);
            fits.push_back(std::move(f));
        }
    }
    // One circle for arcs (of any solid or loop) whose points together fit a circle within the fit tolerance: short
    // arcs alone give poor centres, and coinciding boundaries of two solids must coincide exactly.
    std::vector<std::size_t> order;
    for (std::size_t r = 0; r < raw.size(); ++r)
        if (!raw[r].points.empty()) order.push_back(r);
    std::stable_sort(order.begin(), order.end(), [&](std::size_t x, std::size_t y) { return raw[x].points.size() > raw[y].points.size(); });
    std::vector<RawCircle> unified;
    std::vector<int> clusterOf(raw.size(), -1);
    for (std::size_t r : order) {
        const Circle& c = raw[r].c;
        std::vector<std::pair<double, std::size_t>> near;
        for (std::size_t u = 0; u < unified.size(); ++u) {
            const Circle& m = unified[u].c;
            const double d = dist(m.c, c.c) + std::abs(m.r - c.r);
            if (d <= kCircleMatch * m.r) near.emplace_back(d, u);
        }
        std::sort(near.begin(), near.end());
        for (const auto& [d, u] : near) {
            std::vector<P2> all = unified[u].points;
            all.insert(all.end(), raw[r].points.begin(), raw[r].points.end());
            const Circle j = fitCircle(all, 0, int(all.size()) - 1);
            if (!j.ok || maxResidual(all, 0, int(all.size()) - 1, j) > o.fitToleranceMm) continue;
            unified[u] = {j, std::move(all)};
            clusterOf[r] = int(u);
            break;
        }
        if (clusterOf[r] < 0) {
            clusterOf[r] = int(unified.size());
            unified.push_back(raw[r]);
        }
    }
    // arc ends onto their circle; a point shared by solids moves the same way everywhere
    std::map<P2, std::set<int>> endsOn;
    for (const LoopFit& f : fits)
        for (std::size_t p = 0; p < f.pieces.size(); ++p) {
            const Piece& pc = f.pieces[p];
            if (pc.circle < 0 || pc.whole) continue;
            const int u = clusterOf[size_t(pc.circle)];
            endsOn[f.q[size_t(pc.start)]].insert(u);
            endsOn[f.q[size_t(f.pieces[(p + 1) % f.pieces.size()].start)]].insert(u);
        }
    std::map<P2, P2> moved;
    for (const auto& [p, on] : endsOn) {
        // the nearest point on all its circles (Levenberg-Marquardt from p; tangent circles keep p along the tangent)
        P2 x = p;
        for (int it = 0; it < 20; ++it) {
            double a11 = 0, a12 = 0, a22 = 0, g1 = 0, g2 = 0, res = 0;
            for (int u : on) {
                const Circle& c = unified[size_t(u)].c;
                const double dx = x[0] - c.c[0], dy = x[1] - c.c[1], d = std::hypot(dx, dy);
                if (!(d > 0)) continue;
                const double j1 = dx / d, j2 = dy / d, f = d - c.r;
                a11 += j1 * j1;
                a12 += j1 * j2;
                a22 += j2 * j2;
                g1 += j1 * f;
                g2 += j2 * f;
                res = std::max(res, std::abs(f));
            }
            if (res < 1e-15 * (1 + std::abs(x[0]) + std::abs(x[1]))) break;
            const double mu = 1e-9 * (a11 + a22), det = (a11 + mu) * (a22 + mu) - a12 * a12;
            if (!(std::abs(det) > 0)) break;
            x[0] -= ((a22 + mu) * g1 - a12 * g2) / det;
            x[1] -= ((a11 + mu) * g2 - a12 * g1) / det;
        }
        if (dist(x, p) <= o.fitToleranceMm) moved[p] = x;
    }
    std::vector<SectionLoops> out(model.solids.size());
    auto extend = [](SectionLoops& l, double x, double y) {
        l.xy[0] = std::min(l.xy[0], x);
        l.xy[1] = std::min(l.xy[1], y);
        l.xy[2] = std::max(l.xy[2], x);
        l.xy[3] = std::max(l.xy[3], y);
    };
    for (LoopFit& f : fits) {
        SectionLoops& l = out[f.solid];
        for (P2& p : f.q) {
            const auto it = moved.find(p);
            if (it != moved.end()) p = it->second;
        }
        if (f.pieces.size() == 1 && f.pieces[0].whole) {
            const Circle& c = unified[size_t(clusterOf[size_t(f.pieces[0].circle)])].c;
            l.circles.push_back({{"center", {c.c[0], c.c[1]}}, {"radius", c.r}});
            extend(l, c.c[0] - c.r, c.c[1] - c.r);
            extend(l, c.c[0] + c.r, c.c[1] + c.r);
            ++sum.circles;
            continue;
        }
        const int n = int(f.q.size());
        nlohmann::json loop = nlohmann::json::array();
        for (std::size_t p = 0; p < f.pieces.size(); ++p) {
            const Piece& pc = f.pieces[p];
            const P2& a = f.q[size_t(pc.start)];
            extend(l, a[0], a[1]);
            if (pc.circle < 0) {
                loop.push_back({a[0], a[1]});
                ++sum.lines;
                continue;
            }
            const Circle& c = unified[size_t(clusterOf[size_t(pc.circle)])].c;
            const int endIndex = p + 1 < f.pieces.size() ? f.pieces[p + 1].start : f.pieces[0].start + n;
            const P2& b = f.q[size_t(endIndex % n)];
            // the sweep nearest the chords' own angles
            double expected = 0;
            for (int i = pc.start; i < endIndex; ++i)
                expected += 2 * std::asin(std::min(1.0, dist(f.q[size_t(i % n)], f.q[size_t((i + 1) % n)]) / (2 * c.r)));
            if (!pc.ccw) expected = -expected;
            const double t0 = std::atan2(a[1] - c.c[1], a[0] - c.c[0]);
            double sweep = std::atan2(b[1] - c.c[1], b[0] - c.c[0]) - t0;
            sweep += 2 * kPi * std::round((expected - sweep) / (2 * kPi));
            const int halves = std::abs(sweep) > kPi * (1 + 1e-9) ? 2 : 1;
            for (int h = 0; h < halves; ++h) {
                const double t = t0 + h * sweep / halves;
                const P2 s = h == 0 ? a : P2{c.c[0] + c.r * std::cos(t), c.c[1] + c.r * std::sin(t)};
                loop.push_back({s[0], s[1], std::tan(sweep / (4 * halves))});
            }
            for (int axis = 0; axis < 4; ++axis) { // the arc's extreme points
                double d = axis * kPi / 2 - t0;
                d -= 2 * kPi * std::floor(d / (2 * kPi));
                if (sweep < 0) d -= 2 * kPi;
                if (std::abs(d) <= std::abs(sweep))
                    extend(l, c.c[0] + c.r * std::cos(axis * kPi / 2), c.c[1] + c.r * std::sin(axis * kPi / 2));
            }
            ++sum.arcs;
        }
        l.loops.push_back(loop);
        ++sum.loops;
    }
    return out;
}
} // namespace omfdm::voxel
