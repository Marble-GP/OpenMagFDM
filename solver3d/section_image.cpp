#include "section_image.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <numeric>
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
double angleOf(const P2& v) { return std::atan2(v[1], v[0]); }
double wrapPi(double a) { return a - kTwoPi * std::round(a / kTwoPi); } // to [-pi, pi]

// A straight line (point a, unit direction d along the chain) or a circle (centre c, radius r, signed sweep from
// the first to the last sample) fitted to samples first..last of a chain. Lengths in pixels.
struct Prim {
    bool fitted = false; // false: a short run, joined straight to its neighbours
    bool arc = false, closed = false;
    P2 a{}, d{}, c{};
    double r = 0, sweep = 0;
    double dev = 0, rms = 0;
    int first = 0, last = 0;
    bool concentric = false; // centre exactly the rotation centre
    bool band = false;       // and the radius one of the band's
};

double signedDistance(const Prim& p, const P2& x) { return p.arc ? dist(x, p.c) - p.r : crossz(p.d, minus(x, p.a)); }
P2 gradient(const Prim& p, const P2& x) {
    if (!p.arc) return {-p.d[1], p.d[0]};
    const P2 v = minus(x, p.c);
    const double n = length(v);
    return n > 0 ? times(1 / n, v) : P2{1, 0};
}
P2 projectOn(const Prim& p, const P2& x) {
    if (!p.arc) return plus(p.a, times(dot(minus(x, p.a), p.d), p.d));
    const P2 v = minus(x, p.c);
    const double n = length(v);
    return n > 0 ? plus(p.c, times(p.r / n, v)) : plus(p.c, P2{p.r, 0});
}
// The samples a line or arc is fitted to and measured on: the end samples of a run of five or more are left out
// (next to a corner they belong to both neighbours, so to neither).
int trimOf(int first, int last, bool closed) { return !closed && last - first + 1 >= 5 ? 1 : 0; }
void measure(Prim& p, const std::vector<P2>& S) {
    const int t = trimOf(p.first, p.last, p.closed);
    p.dev = 0;
    double s2 = 0;
    for (int k = p.first + t; k <= p.last - t; ++k) {
        const double e = std::abs(signedDistance(p, S[size_t(k)]));
        p.dev = std::max(p.dev, e);
        s2 += e * e;
    }
    p.rms = std::sqrt(s2 / (p.last - p.first + 1 - 2 * t));
}
// The squared distances summed over the measured samples.
double squaredError(const Prim& p) { return p.rms * p.rms * (p.last - p.first + 1 - 2 * trimOf(p.first, p.last, p.closed)); }

// Total least squares line along samples first..last (at least two).
Prim fitLine(const std::vector<P2>& S, int first, int last) {
    Prim p;
    p.first = first;
    p.last = last;
    const int a = first + trimOf(first, last, false), b = last - trimOf(first, last, false);
    const int n = b - a + 1;
    P2 m{0, 0};
    for (int k = a; k <= b; ++k) m = plus(m, S[size_t(k)]);
    m = times(1.0 / n, m);
    double sxx = 0, sxy = 0, syy = 0;
    for (int k = a; k <= b; ++k) {
        const P2 v = minus(S[size_t(k)], m);
        sxx += v[0] * v[0];
        sxy += v[0] * v[1];
        syy += v[1] * v[1];
    }
    const double t = .5 * std::atan2(2 * sxy, sxx - syy);
    p.a = m;
    p.d = {std::cos(t), std::sin(t)};
    if (dot(p.d, minus(S[size_t(last)], S[size_t(first)])) < 0) p.d = times(-1, p.d);
    p.fitted = true;
    measure(p, S);
    return p;
}

// The sweep about c from the first to the last sample, or 0 when the samples go back along it by more than a
// pixel or around it (an open run).
double sweepAbout(const std::vector<P2>& S, int first, int last, const P2& c, double r, bool closed) {
    double sweep = 0;
    double t = angleOf(minus(S[size_t(first)], c));
    for (int k = first + 1; k <= last; ++k) {
        const double u = angleOf(minus(S[size_t(k)], c));
        sweep += wrapPi(u - t);
        t = u;
    }
    if (closed) return sweep > 0 ? kTwoPi : -kTwoPi;
    double worstBack = 0;
    t = angleOf(minus(S[size_t(first)], c));
    for (int k = first + 1; k <= last; ++k) {
        const double u = angleOf(minus(S[size_t(k)], c));
        const double step = wrapPi(u - t);
        if (step * sweep < 0) worstBack = std::max(worstBack, std::abs(step) * r);
        t = u;
    }
    return worstBack > 1 || std::abs(sweep) >= kTwoPi - 1e-6 ? 0 : sweep;
}

// Circle along samples first..last (algebraic fit, then geometric Gauss-Newton); the sweep follows the samples.
// Fails (fitted false) when degenerate or when the samples run backwards along it.
Prim fitCircle(const std::vector<P2>& S, int first, int last, bool closed) {
    Prim p;
    p.first = first;
    p.last = last;
    p.arc = true;
    p.closed = closed;
    const int a = first + trimOf(first, last, closed), b = last - trimOf(first, last, closed);
    const int n = b - a + 1;
    if (n < 3) return p;
    P2 m{0, 0};
    for (int k = a; k <= b; ++k) m = plus(m, S[size_t(k)]);
    m = times(1.0 / n, m);
    double scale = 0;
    for (int k = a; k <= b; ++k) scale += dot(minus(S[size_t(k)], m), minus(S[size_t(k)], m));
    scale = std::sqrt(scale / n);
    if (!(scale > 0)) return p;
    // x^2 + y^2 + D x + E y + F = 0 in centred, scaled coordinates
    double A[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, B[3] = {0, 0, 0};
    for (int k = a; k <= b; ++k) {
        const P2 v = times(1 / scale, minus(S[size_t(k)], m));
        const double row[3] = {v[0], v[1], 1}, z = -(v[0] * v[0] + v[1] * v[1]);
        for (int i = 0; i < 3; ++i) {
            B[i] += row[i] * z;
            for (int j = 0; j < 3; ++j) A[i][j] += row[i] * row[j];
        }
    }
    auto solve3 = [](double M[3][3], double rhs[3], double x[3]) {
        const double det = M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0]) +
                           M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]);
        if (!(std::abs(det) > 1e-300)) return false;
        for (int c = 0; c < 3; ++c) {
            double T[3][3];
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) T[i][j] = j == c ? rhs[i] : M[i][j];
            x[c] = (T[0][0] * (T[1][1] * T[2][2] - T[1][2] * T[2][1]) - T[0][1] * (T[1][0] * T[2][2] - T[1][2] * T[2][0]) +
                    T[0][2] * (T[1][0] * T[2][1] - T[1][1] * T[2][0])) /
                   det;
        }
        return true;
    };
    double x[3];
    if (!solve3(A, B, x)) return p;
    P2 c{-x[0] / 2, -x[1] / 2};
    double r2 = dot(c, c) - x[2];
    if (!(r2 > 0)) return p;
    c = plus(m, times(scale, c));
    double r = scale * std::sqrt(r2);
    for (int it = 0; it < 20; ++it) {
        double M[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, g[3] = {0, 0, 0};
        for (int k = a; k <= b; ++k) {
            const P2 v = minus(S[size_t(k)], c);
            const double rho = length(v);
            if (!(rho > 0)) return p;
            const double J[3] = {-v[0] / rho, -v[1] / rho, -1}, e = rho - r;
            for (int i = 0; i < 3; ++i) {
                g[i] -= J[i] * e;
                for (int j = 0; j < 3; ++j) M[i][j] += J[i] * J[j];
            }
        }
        double dx[3];
        if (!solve3(M, g, dx)) return p;
        c = plus(c, P2{dx[0], dx[1]});
        r += dx[2];
        if (std::hypot(std::hypot(dx[0], dx[1]), dx[2]) < 1e-12 * (1 + r)) break;
    }
    if (!(r > 0) || !std::isfinite(r) || r > 1e6) return p;
    p.c = c;
    p.r = r;
    p.sweep = sweepAbout(S, first, last, c, r, closed);
    if (p.sweep == 0) return p;
    p.fitted = true;
    measure(p, S);
    return p;
}

// A traced boundary between two labels: pixel corners (pixel units, y up) and the midpoints of the pixel edges
// between them, cut at junctions (three or more labels, or the image border) or closed.
struct Chain {
    std::vector<P2> corner; // m + 1 corners; a cycle repeats its first corner at the end
    std::vector<P2> S;      // m midpoints; a cycle repeats its first one at the end
    std::vector<size_t> cornerId;
    bool cycle = false;
    int junction[2] = {-1, -1};
    std::vector<Prim> pieces;
    std::vector<P2> join; // pieces.size() + 1 points
};

struct Fitter {
    const ImageFitOptions& o;
    double rmsMax;
    bool accept(const Prim& p) const {
        return p.fitted && p.dev <= o.tolerance && p.rms <= rmsMax && (!p.arc || p.closed || p.r >= o.minRadius);
    }

    // p's kind (line or arc) over samples a..b; a short piece (not fitted) becomes a line
    Prim refit(const std::vector<P2>& S, const Prim& p, int a, int b) const {
        if (b - a + 1 < 2) return Prim{};
        if (p.fitted && p.arc) return b - a + 1 >= o.minArc ? fitCircle(S, a, b, false) : Prim{};
        return fitLine(S, a, b);
    }

    // A line, else an arc; a shallow arc can pass as a line within the tolerance, so an arc that fits clearly better
    // (half the squared error) wins over a line.
    Prim tryFit(const std::vector<P2>& S, int a, int b) const {
        const int n = b - a + 1;
        Prim l = n >= 2 ? fitLine(S, a, b) : Prim{};
        if (!accept(l)) l = Prim{};
        if (n >= o.minArc) {
            Prim c = fitCircle(S, a, b, false);
            if (accept(c) && (l.fitted ? c.rms * c.rms < .5 * l.rms * l.rms : !corner(S, c))) return c;
        }
        return l;
    }

    // A corner the pixels round passes as a small arc: two lines meeting near the sample farthest from the chord
    // that fit clearly better (half the squared error) make it a corner, which segment then splits.
    bool corner(const std::vector<P2>& S, const Prim& c) const {
        const int a = c.first, b = c.last;
        if (c.r * (1 - std::cos(c.sweep / 4)) > 2 * o.tolerance) return false; // too curved for two lines
        const P2 ab = minus(S[size_t(b)], S[size_t(a)]);
        const double L = length(ab);
        int mid = a + 1;
        double far = -1;
        for (int k = a + 1; k < b; ++k) {
            const double h = L > 1e-9 ? std::abs(crossz(ab, minus(S[size_t(k)], S[size_t(a)]))) / L : dist(S[size_t(k)], S[size_t(a)]);
            if (h > far) { far = h; mid = k; }
        }
        for (int k = std::max(a + 2, mid - 2); k <= std::min(b - 2, mid + 2); ++k) {
            const Prim u = fitLine(S, a, k), v = fitLine(S, k, b);
            if (accept(u) && accept(v) && squaredError(u) + squaredError(v) < .5 * squaredError(c)) return true;
        }
        return false;
    }

    // Lines and arcs along samples a..b: recursive split at the sample farthest from the chord, then merge of
    // neighbours whose union fits (best fit first).
    std::vector<Prim> segment(const std::vector<P2>& S, int a, int b) const {
        std::vector<Prim> out;
        std::vector<std::pair<int, int>> todo{{a, b}};
        while (!todo.empty()) {
            const auto [s, e] = todo.back();
            todo.pop_back();
            const int n = e - s + 1;
            Prim p = n >= 2 ? tryFit(S, s, e) : Prim{};
            if (p.fitted || n <= 3) {
                if (!p.fitted) {
                    p = n >= 2 ? fitLine(S, s, e) : Prim{};
                    p.first = s;
                    p.last = e;
                }
                out.push_back(p);
                continue;
            }
            const P2 &A = S[size_t(s)], &B = S[size_t(e)];
            const P2 ab = minus(B, A);
            const double L = length(ab);
            int split = s + 1;
            double far = -1;
            for (int k = s + 1; k < e; ++k) {
                const double h = L > 1e-9 ? std::abs(crossz(ab, minus(S[size_t(k)], A))) / L : dist(S[size_t(k)], A);
                if (h > far) { far = h; split = k; }
            }
            todo.push_back({split, e});
            todo.push_back({s, split});
        }
        for (;;) {
            int best = -1;
            Prim merged;
            for (size_t k = 0; k + 1 < out.size(); ++k) {
                const Prim u = tryFit(S, out[k].first, out[k + 1].last);
                if (u.fitted && (best < 0 || u.rms < merged.rms)) {
                    best = int(k);
                    merged = u;
                }
            }
            if (best < 0) break;
            out[size_t(best)] = merged;
            out.erase(out.begin() + best + 1);
        }
        // a short piece between two others goes when they, extended over it, still fit (a corner the pixels round)
        for (size_t k = 1; k + 1 < out.size();) {
            const Prim &A = out[k - 1], &B = out[k + 1];
            if (out[k].last - out[k].first + 1 > 4 * o.minArc) {
                ++k;
                continue;
            }
            Prim bestA, bestB;
            double best = 1e300;
            for (int j = out[k].first; j <= out[k].last; ++j) {
                const Prim a = refit(S, A, A.first, j), b = refit(S, B, j, B.last);
                if (!accept(a) || !accept(b)) continue;
                const double cost = squaredError(a) + squaredError(b);
                if (cost < best) { best = cost; bestA = a; bestB = b; }
            }
            if (best < 1e300) {
                out[k - 1] = bestA;
                out[k + 1] = bestB;
                out.erase(out.begin() + long(k));
            } else {
                ++k;
            }
        }
        // the split or a merge can leave a sample or two of one side in the other: each boundary moves (by up to
        // three samples, both sides keeping five or more, so that both leave out their end samples and the errors
        // compare over the same samples) to where its two neighbours fit best
        for (size_t k = 0; k + 1 < out.size(); ++k) {
            const Prim A = out[k], B = out[k + 1];
            if (A.last - A.first + 1 < 5 || B.last - B.first + 1 < 5) continue;
            double best = accept(A) && accept(B) ? squaredError(A) + squaredError(B) : 1e300;
            for (int j = std::max(A.first + 4, A.last - 3); j <= std::min(B.last - 4, A.last + 3); ++j) {
                if (j == A.last) continue;
                const Prim a = refit(S, A, A.first, j), b = refit(S, B, j, B.last);
                if (!accept(a) || !accept(b) || squaredError(a) + squaredError(b) >= best) continue;
                best = squaredError(a) + squaredError(b);
                out[k] = a;
                out[k + 1] = b;
            }
        }
        for (Prim& p : out) p.fitted = accept(p) && p.last - p.first + 1 >= o.minRun;
        return out;
    }
};

// The point nearest to all the primitives (least squares weighted by their sample counts, a weak pull towards x0),
// on the image border where `fixed` says so (bit 0: u, bit 1: v), or x0 moved onto them when that point is
// farther than maxMove. Newton steps with the curvature of the circles where the point is outside them, and a
// backtracking line search: a line and a circle that nearly touch have no crossing, and plain Gauss-Newton runs
// along their common tangent instead of stopping where they come closest.
P2 solveJoin(const std::vector<const Prim*>& prims, const P2& x0, int fixed, double maxMove) {
    P2 x = x0;
    if (!prims.empty()) {
        double total = 0;
        for (const Prim* p : prims) total += p->last - p->first + 1;
        const double lambda = 1e-5 * total, big = 1e8 * total;
        auto objective = [&](const P2& y) {
            double f = lambda * dot(minus(y, x0), minus(y, x0));
            for (const Prim* p : prims) f += (p->last - p->first + 1) * signedDistance(*p, y) * signedDistance(*p, y);
            if (fixed & 1) f += big * (y[0] - x0[0]) * (y[0] - x0[0]);
            if (fixed & 2) f += big * (y[1] - x0[1]) * (y[1] - x0[1]);
            return f;
        };
        double f = objective(x);
        for (int it = 0; it < 60; ++it) {
            double H[2][2] = {{lambda, 0}, {0, lambda}};
            P2 g = times(lambda, minus(x, x0));
            for (const Prim* p : prims) {
                const double w = p->last - p->first + 1;
                const P2 n = gradient(*p, x);
                const double e = signedDistance(*p, x);
                H[0][0] += w * n[0] * n[0];
                H[0][1] += w * n[0] * n[1];
                H[1][1] += w * n[1] * n[1];
                g = plus(g, times(w * e, n));
                const double rho = dist(x, p->c);
                if (p->arc && e > 0 && rho > 0) { // e times the Hessian of the distance, (I - n n^T) / rho
                    const double s = w * e / rho;
                    H[0][0] += s * (1 - n[0] * n[0]);
                    H[0][1] -= s * n[0] * n[1];
                    H[1][1] += s * (1 - n[1] * n[1]);
                }
            }
            H[1][0] = H[0][1];
            if (fixed & 1) { H[0][0] += big; g[0] += big * (x[0] - x0[0]); }
            if (fixed & 2) { H[1][1] += big; g[1] += big * (x[1] - x0[1]); }
            const double det = H[0][0] * H[1][1] - H[0][1] * H[1][0];
            const P2 dx{-(H[1][1] * g[0] - H[0][1] * g[1]) / det, -(H[0][0] * g[1] - H[1][0] * g[0]) / det};
            double t = 1, ft = objective(plus(x, dx));
            for (int k = 0; k < 40 && !(ft <= f); ++k) ft = objective(plus(x, times(t *= .5, dx)));
            if (!(ft <= f)) break;
            x = plus(x, times(t, dx));
            const bool done = t * length(dx) < 1e-12 || f - ft <= 1e-15 * f;
            f = ft;
            if (done) break;
        }
        if (!(dist(x, x0) <= maxMove)) {
            P2 m{0, 0};
            for (const Prim* p : prims) m = plus(m, projectOn(*p, x0));
            x = times(1.0 / double(prims.size()), m);
        }
    }
    if (fixed & 1) x[0] = x0[0];
    if (fixed & 2) x[1] = x0[1];
    // exact circles keep their points on them (on the image border: where the circle crosses it, nearest to x)
    for (const Prim* p : prims) {
        if (!p->concentric) continue;
        if (fixed == 1 || fixed == 2) {
            const int u = fixed == 1 ? 0 : 1, v = 1 - u;
            const double du = x[size_t(u)] - p->c[size_t(u)], s = p->r * p->r - du * du;
            if (s >= 0) {
                const double w = std::sqrt(s);
                P2 y = x;
                y[size_t(v)] = x[size_t(v)] >= p->c[size_t(v)] ? p->c[size_t(v)] + w : p->c[size_t(v)] - w;
                return y;
            }
            return x;
        }
        return fixed ? x : projectOn(*p, x);
    }
    return x;
}
} // namespace

LabelImage labelImage(int width, int height, const unsigned char* rgb, const std::vector<std::array<int, 3>>& colours,
                      const std::array<int, 3>& airColour, double pixel, const std::array<double, 2>& origin) {
    require(width > 0 && height > 0 && pixel > 0, "Invalid label image size");
    auto key = [](int r, int g, int b) { return (uint32_t(r) << 16) | (uint32_t(g) << 8) | uint32_t(b); };
    auto valid = [](const std::array<int, 3>& c) { return std::all_of(c.begin(), c.end(), [](int v) { return v >= 0 && v <= 255; }); };
    require(valid(airColour), "The air colour is not 8-bit RGB");
    std::unordered_map<uint32_t, int> index;
    index[key(airColour[0], airColour[1], airColour[2])] = -1;
    for (size_t k = 0; k < colours.size(); ++k) {
        const auto& c = colours[k];
        require(valid(c), "Part " + std::to_string(k) + " has a colour that is not 8-bit RGB");
        require(index.emplace(key(c[0], c[1], c[2]), int(k)).second,
                "Part " + std::to_string(k) + " has the colour of air or of another part (" + std::to_string(c[0]) + ", " + std::to_string(c[1]) +
                    ", " + std::to_string(c[2]) + ")");
    }
    LabelImage im;
    im.width = width;
    im.height = height;
    im.pixel = pixel;
    im.origin = origin;
    im.label.resize(size_t(width) * size_t(height));
    size_t unknown = 0, firstUnknown = 0;
    for (size_t i = 0; i < im.label.size(); ++i) {
        const unsigned char* p = rgb + 3 * i;
        auto it = index.find(key(p[0], p[1], p[2]));
        if (it == index.end()) {
            if (unknown++ == 0) firstUnknown = i;
            continue;
        }
        im.label[i] = it->second;
    }
    if (unknown > 0) {
        const unsigned char* p = rgb + 3 * firstUnknown;
        throw std::runtime_error(std::to_string(unknown) + " pixels have a colour of no part, the first (" + std::to_string(p[0]) + ", " +
                                 std::to_string(p[1]) + ", " + std::to_string(p[2]) + ") at column " + std::to_string(firstUnknown % size_t(width)) +
                                 ", row " + std::to_string(firstUnknown / size_t(width)));
    }
    return im;
}

LabelImage squareFromPolar(const LabelImage& polar, const PolarGrid& g, double pixel) {
    const int nr = g.rOnColumns ? polar.width : polar.height, nt = g.rOnColumns ? polar.height : polar.width;
    require(polar.label.size() == size_t(polar.width) * size_t(polar.height) && nr >= 2 && nt >= 8, "Invalid polar label image");
    require(g.rStart >= 0 && g.rEnd > g.rStart && pixel > 0, "Invalid polar image grid");
    const double dr = (g.rEnd - g.rStart) / (nr - 1), dt = kTwoPi / nt;
    const double side = 2 * (std::ceil(g.rEnd / pixel) + 2);
    require(side * side <= 2.5e8, "The polar image on square pixels of " + std::to_string(pixel) + " m would have " + std::to_string(side) + " x " +
                                      std::to_string(side) + " pixels: give a larger pixel size");
    const int half = int(side / 2);
    LabelImage sq;
    sq.width = sq.height = 2 * half;
    sq.pixel = pixel;
    sq.origin = {-half * pixel, -half * pixel};
    sq.label.assign(size_t(sq.width) * size_t(sq.height), -1);
    for (int row = 0; row < sq.height; ++row) {
        const double y = (half - row - .5) * pixel;
        for (int i = 0; i < sq.width; ++i) {
            const double x = (i - half + .5) * pixel, r = std::hypot(x, y);
            if (r < g.rStart || r > g.rEnd) continue;
            const int a = std::clamp(int(std::floor((r - g.rStart) / dr + .5)), 0, nr - 1);
            const double t = (std::atan2(y, x) - g.thetaOffset) / dt;
            long long b = (long long)std::floor(t + .5) % nt;
            if (b < 0) b += nt;
            const int column = g.rOnColumns ? a : int(b), fromBottom = g.rOnColumns ? int(b) : a;
            sq.label[size_t(row) * size_t(sq.width) + size_t(i)] = polar.at(column, polar.height - 1 - fromBottom);
        }
    }
    return sq;
}

SectionOutline imageSection(const LabelImage& image, std::vector<SectionPart> parts, const ImageFitOptions& o, ImageFitReport* report) {
    const int W = image.width, H = image.height;
    require(W > 0 && H > 0 && image.pixel > 0 && image.label.size() == size_t(W) * size_t(H), "Invalid label image");
    require(o.tolerance > 0 && o.minRun >= 2 && o.minArc >= 3 && o.maxMove > 0, "Invalid image fit options");
    for (int l : image.label)
        if (l < -1 || l >= int(parts.size())) throw std::runtime_error("Image label " + std::to_string(l) + " has no part");
    const double h = image.pixel;
    const P2 origin = image.origin;
    auto world = [&](const P2& u) { return P2{origin[0] + u[0] * h, origin[1] + u[1] * h}; };

    // ---- pixel edges between different labels; corner (i, j): column i, row j from the top
    const size_t CW = size_t(W) + 1;
    auto cid = [&](int i, int j) { return size_t(j) * CW + size_t(i); };
    auto cpos = [&](size_t id) { return P2{double(id % CW), double(H) - double(id / CW)}; };
    // pixel edges between different labels. Vertical edge (i, j): x = i between corner rows j and j + 1, pixels
    // (i - 1, j) | (i, j), index j CW + i. Horizontal edge (i, j): corner row j between columns i and i + 1, pixels
    // (i, j - 1) above and (i, j) below, index nV + j W + i.
    const size_t nV = CW * size_t(H);
    std::vector<char> bound(nV + size_t(W) * (size_t(H) + 1), 0), seen(bound.size(), 0);
    for (int j = 0; j < H; ++j)
        for (int i = 1; i < W; ++i) bound[size_t(j) * CW + size_t(i)] = image.at(i - 1, j) != image.at(i, j);
    for (int j = 1; j < H; ++j)
        for (int i = 0; i < W; ++i) bound[nV + size_t(j) * size_t(W) + size_t(i)] = image.at(i, j - 1) != image.at(i, j);
    // the boundary edge leaving a corner in direction dir (0 right, 1 up, 2 left, 3 down) and its far corner; -1: none
    auto edge = [&](size_t id, int dir, size_t& next) -> long long {
        const int i = int(id % CW), j = int(id / CW);
        long long e = -1;
        switch (dir) {
        case 0: if (i < W) { next = cid(i + 1, j); e = (long long)(nV + size_t(j) * size_t(W) + size_t(i)); } break;
        case 1: if (j > 0) { next = cid(i, j - 1); e = (long long)(size_t(j - 1) * CW + size_t(i)); } break;
        case 2: if (i > 0) { next = cid(i - 1, j); e = (long long)(nV + size_t(j) * size_t(W) + size_t(i - 1)); } break;
        default: if (j < H) { next = cid(i, j + 1); e = (long long)(size_t(j) * CW + size_t(i)); } break;
        }
        return e >= 0 && bound[size_t(e)] ? e : -1;
    };
    auto degree = [&](size_t id) {
        int n = 0;
        size_t next = 0;
        for (int d = 0; d < 4; ++d) n += edge(id, d, next) >= 0;
        return n;
    };
    // ---- chains: walk from every junction along unvisited edges, then the remaining cycles
    std::vector<Chain> chains;
    std::unordered_map<size_t, int> junctionOf;
    std::vector<size_t> junctionCorner;
    auto walk = [&](size_t start, int dir) {
        Chain ch;
        ch.cornerId.push_back(start);
        size_t at = start;
        int d = dir;
        for (;;) {
            size_t next = 0;
            seen[size_t(edge(at, d, next))] = 1;
            ch.cornerId.push_back(next);
            at = next;
            if (at == start || degree(at) != 2) break;
            // the other edge at a corner of degree 2
            int nd = -1;
            for (int e = 0; e < 4 && nd < 0; ++e)
                if (e != (d + 2) % 4 && edge(at, e, next) >= 0) nd = e;
            d = nd;
        }
        return ch;
    };
    const size_t nCorners = CW * (size_t(H) + 1);
    for (size_t id = 0; id < nCorners; ++id) {
        const int deg = degree(id);
        if (deg == 0 || deg == 2) continue;
        junctionOf[id] = int(junctionCorner.size());
        junctionCorner.push_back(id);
    }
    for (size_t jn : junctionCorner)
        for (int d = 0; d < 4; ++d) {
            size_t next = 0;
            const long long e = edge(jn, d, next);
            if (e < 0 || seen[size_t(e)]) continue;
            Chain ch = walk(jn, d);
            ch.junction[0] = junctionOf.at(ch.cornerId.front());
            ch.junction[1] = junctionOf.at(ch.cornerId.back());
            chains.push_back(std::move(ch));
        }
    for (size_t id = 0; id < nCorners; ++id)
        for (int d : {0, 3}) {
            size_t next = 0;
            const long long e = edge(id, d, next);
            if (e < 0 || seen[size_t(e)]) continue;
            Chain ch = walk(id, d);
            require(ch.cornerId.back() == id, "Internal error: an open boundary chain without junctions");
            ch.cycle = true;
            chains.push_back(std::move(ch));
        }
    for (Chain& ch : chains) {
        for (size_t id : ch.cornerId) ch.corner.push_back(cpos(id));
        for (size_t k = 0; k + 1 < ch.corner.size(); ++k) ch.S.push_back(times(.5, plus(ch.corner[k], ch.corner[k + 1])));
    }

    // ---- fit every chain
    const Fitter fitter{o, std::max(0.29, 0.53 * o.tolerance)};
    const P2 centre{(o.centre[0] - origin[0]) / h, (o.centre[1] - origin[1]) / h};
    const bool haveBand = o.band[1] > o.band[0] && o.band[0] > 0;
    const double bandPx[2] = {o.band[0] / h, o.band[1] / h};
    for (Chain& ch : chains) {
        const int m = int(ch.S.size());
        if (ch.cycle) {
            Prim c = m >= o.minArc ? fitCircle(ch.S, 0, m - 1, true) : Prim{};
            if (fitter.accept(c)) {
                ch.pieces.push_back(c);
                continue;
            }
            // start at the sharpest turn, repeat the first sample at the end
            const int w = std::max(1, std::min(std::max(o.minRun, 3), m / 4));
            int k0 = 0;
            double sharp = -1;
            for (int k = 0; k < m; ++k) {
                const P2 &A = ch.S[size_t((k - w + m) % m)], &B = ch.S[size_t((k + w) % m)];
                const P2 ab = minus(B, A);
                const double L = length(ab);
                const double dev = L > 1e-9 ? std::abs(crossz(ab, minus(ch.S[size_t(k)], A))) / L : dist(ch.S[size_t(k)], A);
                if (dev > sharp) { sharp = dev; k0 = k; }
            }
            auto rotate = [&](int s) {
                std::rotate(ch.S.begin(), ch.S.begin() + s, ch.S.end());
                ch.corner.pop_back();
                std::rotate(ch.corner.begin(), ch.corner.begin() + s, ch.corner.end());
                ch.corner.push_back(ch.corner.front());
            };
            rotate(k0);
            ch.S.push_back(ch.S.front());
            ch.pieces = fitter.segment(ch.S, 0, m);
            // a start inside a line or arc: restart at the end of the first piece
            if (ch.pieces.size() > 1) {
                const Prim& last = ch.pieces.back();
                const int b = ch.pieces.front().last;
                std::vector<P2> wrap(ch.S.begin() + last.first, ch.S.end());
                wrap.insert(wrap.end(), ch.S.begin() + 1, ch.S.begin() + b + 1);
                if (fitter.tryFit(wrap, 0, int(wrap.size()) - 1).fitted) {
                    ch.S.pop_back();
                    rotate(b);
                    ch.S.push_back(ch.S.front());
                    ch.pieces = fitter.segment(ch.S, 0, m);
                }
            }
        } else {
            ch.pieces = fitter.segment(ch.S, 0, m - 1);
        }
    }

    // ---- arcs about the rotation centre: an arc (centred within snapCentre or 15 % of its radius) that also fits
    // about the centre becomes concentric; arcs and lines along a band circle (within the tolerance and snapRadius)
    // take it exactly; concentric radii closer than snapRadius become one
    auto about = [&](const Prim& p, const std::vector<P2>& S, double r) {
        Prim q = p;
        q.arc = true;
        q.c = centre;
        const int t = trimOf(p.first, p.last, p.closed);
        if (r <= 0) {
            double sum = 0;
            for (int i = p.first + t; i <= p.last - t; ++i) sum += dist(S[size_t(i)], centre);
            r = sum / (p.last - p.first + 1 - 2 * t);
        }
        q.r = r;
        q.sweep = sweepAbout(S, p.first, p.last, centre, r, p.closed);
        q.fitted = q.sweep != 0 && r > 0;
        measure(q, S);
        q.concentric = true;
        return q;
    };
    struct Ref { Chain* ch; size_t k; };
    std::vector<Ref> loose;
    for (Chain& ch : chains)
        for (size_t k = 0; k < ch.pieces.size(); ++k) {
            Prim& p = ch.pieces[k];
            if (!p.fitted) continue;
            bool done = false;
            for (int b = 0; b < 2 && haveBand && !done; ++b) {
                Prim q = about(p, ch.S, bandPx[b]);
                if (q.fitted && q.dev <= o.tolerance + o.snapRadius) {
                    q.band = true;
                    p = q;
                    done = true;
                }
            }
            if (done || !p.arc || dist(p.c, centre) > std::max(o.snapCentre, .15 * p.r)) continue;
            Prim q = about(p, ch.S, 0);
            if (!fitter.accept(q)) continue;
            p = q;
            loose.push_back({&ch, k});
        }
    std::sort(loose.begin(), loose.end(), [](const Ref& a, const Ref& b) { return a.ch->pieces[a.k].r < b.ch->pieces[b.k].r; });
    for (size_t s = 0; s < loose.size();) {
        size_t e = s;
        double sum = 0;
        int count = 0;
        const double r0 = loose[s].ch->pieces[loose[s].k].r;
        for (; e < loose.size() && loose[e].ch->pieces[loose[e].k].r - r0 < o.snapRadius; ++e) {
            const Prim& p = loose[e].ch->pieces[loose[e].k];
            const int t = trimOf(p.first, p.last, p.closed);
            for (int i = p.first + t; i <= p.last - t; ++i) sum += dist(loose[e].ch->S[size_t(i)], centre);
            count += p.last - p.first + 1 - 2 * t;
        }
        for (size_t i = s; i < e && e > s + 1; ++i) {
            Prim q = about(loose[i].ch->pieces[loose[i].k], loose[i].ch->S, sum / count);
            if (fitter.accept(q)) loose[i].ch->pieces[loose[i].k] = q;
        }
        s = e;
    }
    // neighbours on one circle about the centre become one arc (no vertex between them)
    for (Chain& ch : chains)
        for (size_t k = 0; k + 1 < ch.pieces.size();) {
            Prim &A = ch.pieces[k], &B = ch.pieces[k + 1];
            if (A.fitted && B.fitted && A.concentric && B.concentric && A.r == B.r && A.sweep * B.sweep > 0) {
                Prim q = A;
                q.last = B.last;
                q.sweep = sweepAbout(ch.S, q.first, q.last, centre, q.r, false);
                if (q.sweep != 0) {
                    measure(q, ch.S);
                    A = q;
                    ch.pieces.erase(ch.pieces.begin() + long(k) + 1);
                    continue;
                }
            }
            ++k;
        }
    // without fitting, only the band's circles stay: everything else follows the pixel edges
    if (!o.fit)
        for (Chain& ch : chains)
            for (Prim& p : ch.pieces)
                if (!p.band) p.fitted = false;

    // ---- junctions: nearest point to the end lines and arcs of their chains, on the image border if they are on it
    std::vector<std::vector<const Prim*>> atJunction(junctionCorner.size());
    for (Chain& ch : chains) {
        if (ch.cycle) continue;
        if (ch.pieces.front().fitted) atJunction[size_t(ch.junction[0])].push_back(&ch.pieces.front());
        if (ch.pieces.back().fitted) atJunction[size_t(ch.junction[1])].push_back(&ch.pieces.back());
    }
    std::vector<P2> junctionAt(junctionCorner.size());
    for (size_t j = 0; j < junctionCorner.size(); ++j) {
        const P2 x0 = cpos(junctionCorner[j]);
        const int fixed = (x0[0] == 0 || x0[0] == W ? 1 : 0) | (x0[1] == 0 || x0[1] == H ? 2 : 0);
        junctionAt[j] = solveJoin(atJunction[j], x0, fixed, o.maxMove);
    }
    // ---- corners inside the chains
    for (Chain& ch : chains) {
        const size_t n = ch.pieces.size();
        ch.join.assign(n + 1, P2{0, 0});
        if (ch.cycle && n == 1 && ch.pieces[0].closed) continue;
        auto inner = [&](const Prim& p, const Prim& q, int sample) {
            const P2& x0 = ch.S[size_t(sample)];
            std::vector<const Prim*> ps;
            if (p.fitted) ps.push_back(&p);
            if (q.fitted) ps.push_back(&q);
            return ps.size() == 2 ? solveJoin(ps, x0, 0, o.maxMove) : ps.size() == 1 ? projectOn(*ps[0], x0) : x0;
        };
        for (size_t k = 1; k < n; ++k) ch.join[k] = inner(ch.pieces[k - 1], ch.pieces[k], ch.pieces[k].first);
        if (ch.cycle) {
            ch.join[0] = ch.join[n] = inner(ch.pieces[n - 1], ch.pieces[0], 0);
        } else {
            ch.join[0] = junctionAt[size_t(ch.junction[0])];
            ch.join[n] = junctionAt[size_t(ch.junction[1])];
        }
    }

    // ---- curves (in metres); nothing may enter the band between its circles
    auto clip = [&](P2 x) {
        if (!haveBand) return x;
        const double r = dist(x, centre);
        if (r > bandPx[0] && r < bandPx[1]) x = plus(centre, times((r - bandPx[0] < bandPx[1] - r ? bandPx[0] : bandPx[1]) / r, minus(x, centre)));
        return x;
    };
    auto onBandCircle = [&](const P2& x) {
        if (!haveBand) return -1;
        const double r = dist(x, centre);
        for (int b = 0; b < 2; ++b)
            if (std::abs(r - bandPx[b]) <= 1e-9 * bandPx[b]) return b;
        return -1;
    };
    // a piece shorter than a quarter pixel goes: its ends meet at the one that is a junction, else at their midpoint
    // (on the band circle when both are on it). The fit cannot place corners that finely, and the mesher keeps a
    // sliver at such a piece (polar images: steps of more than a square pixel far from the axis).
    for (Chain& ch : chains) {
        const size_t n = ch.pieces.size();
        if (n == 0 || (ch.cycle && n == 1 && ch.pieces[0].closed)) continue;
        for (size_t k = 0; k < n; ++k) {
            P2 &A = ch.join[k], &B = ch.join[k + 1];
            if (dist(A, B) >= .25 || dist(A, B) == 0) continue;
            const Prim& p = ch.pieces[k];
            if (p.fitted && p.arc && p.r * std::abs(p.sweep) >= .25) continue; // a long arc whose ends are close
            const bool fixedA = k == 0 && !ch.cycle, fixedB = k + 1 == n && !ch.cycle;
            if (fixedA && fixedB) continue;
            const int bA = onBandCircle(A), bB = onBandCircle(B);
            // an end on a band circle stays on it
            if ((fixedA && bA < 0 && bB >= 0) || (fixedB && bB < 0 && bA >= 0)) continue;
            P2 m = fixedA ? A : fixedB ? B : times(.5, plus(A, B));
            if (!fixedA && !fixedB) {
                if (bA >= 0 && bA == bB)
                    m = plus(centre, times(bandPx[bA] / dist(m, centre), minus(m, centre)));
                else if (bA >= 0)
                    m = A;
                else if (bB >= 0)
                    m = B;
            }
            A = B = m;
            if (ch.cycle && k == 0) ch.join[n] = m;
            if (ch.cycle && k + 1 == n) ch.join[0] = m;
        }
    }
    ImageFitReport rep;
    rep.chains = int(chains.size());
    rep.junctions = int(junctionCorner.size());
    SectionOutline out;
    const P2 box0 = origin, box1{origin[0] + W * h, origin[1] + H * h};
    out.domain = {Curve::line(box0, {box1[0], box0[1]}), Curve::line({box1[0], box0[1]}, box1), Curve::line(box1, {box0[0], box1[1]}),
                  Curve::line({box0[0], box1[1]}, box0)};
    auto arcCurves = [&](std::vector<Curve>& cs, const P2& A, const P2& B, const P2& c, double fittedSweep) {
        const double raw = wrapPi(angleOf(minus(B, c)) - angleOf(minus(A, c)));
        const double sweep = raw + kTwoPi * std::round((fittedSweep - raw) / kTwoPi);
        if (dist(A, B) < 1e-9 || sweep == 0) return;
        if (std::abs(sweep) > 1.5 * kPi) {
            const double r = .5 * (dist(A, c) + dist(B, c)), tm = angleOf(minus(A, c)) + sweep / 2;
            const P2 M{c[0] + r * std::cos(tm), c[1] + r * std::sin(tm)};
            cs.push_back(Curve::bulge(world(A), world(M), std::tan(sweep / 8)));
            cs.push_back(Curve::bulge(world(M), world(B), std::tan(sweep / 8)));
        } else {
            cs.push_back(Curve::bulge(world(A), world(B), std::tan(sweep / 4)));
        }
    };
    auto lineCurve = [&](std::vector<Curve>& cs, const P2& A, const P2& B) {
        if (dist(A, B) < 1e-9) return;
        const int a = onBandCircle(A), b = onBandCircle(B);
        if (a >= 0 && a == b) { // a chord of a band circle would cut into the band: follow the circle
            arcCurves(cs, A, B, centre, wrapPi(angleOf(minus(B, centre)) - angleOf(minus(A, centre))));
            return;
        }
        cs.push_back(Curve::line(world(A), world(B)));
    };
    // Pixel edges: corners in the band or within 3 pixels of its circles go onto them (nearer, the steps crowd the
    // band's circle segments, a few pixels long, and the mesher's refinement splits them), and a run along a circle
    // keeps only its ends (one at a polyline's end; one point when shorter than 3 pixels), so the circles get no
    // crowd of vertices (each takes a band node) and no chord dips into the band.
    auto polyline = [&](std::vector<Curve>& cs, std::vector<P2> P) {
        std::vector<int> on(P.size(), -1);
        for (size_t k = 0; k < P.size(); ++k) {
            P[k] = clip(P[k]);
            if (!haveBand) continue;
            const double r = dist(P[k], centre);
            for (int b = 0; b < 2; ++b)
                if (std::abs(r - bandPx[b]) < 3) {
                    P[k] = plus(centre, times(bandPx[b] / r, minus(P[k], centre)));
                    on[k] = b;
                }
        }
        std::vector<P2> keep;
        for (size_t k = 0; k < P.size();) {
            size_t e = k + 1;
            if (on[k] >= 0)
                while (e < P.size() && on[e] == on[k]) ++e;
            if (e - k == 1) {
                keep.push_back(P[k]);
            } else if (k == 0 && e == P.size()) {
                keep.push_back(P[k]);
                keep.push_back(P[e - 1]);
            } else if (k == 0) { // a long run keeps its far end too: a chord from the polyline's end would dip into the band
                keep.push_back(P[0]);
                if (dist(P[0], P[e - 1]) >= 3) keep.push_back(P[e - 1]);
            } else if (e == P.size()) {
                if (dist(P[k], P[e - 1]) >= 3) keep.push_back(P[k]);
                keep.push_back(P[e - 1]);
            } else if (dist(P[k], P[e - 1]) >= 3) {
                keep.push_back(P[k]);
                keep.push_back(P[e - 1]);
            } else {
                keep.push_back(P[(k + e - 1) / 2]);
            }
            k = e;
        }
        std::vector<P2> q;
        for (const P2& x : keep) {
            if (!q.empty() && dist(q.back(), x) < 1e-9) continue;
            // drop a corner between collinear pixel edges
            if (q.size() >= 2 && std::abs(crossz(minus(q.back(), q[q.size() - 2]), minus(x, q.back()))) < 1e-12 &&
                dot(minus(q.back(), q[q.size() - 2]), minus(x, q.back())) > 0)
                q.back() = x;
            else
                q.push_back(x);
        }
        for (size_t k = 0; k + 1 < q.size(); ++k) lineCurve(cs, q[k], q[k + 1]);
    };
    for (Chain& ch : chains) {
        std::vector<Curve> cs;
        const size_t n = ch.pieces.size();
        if (ch.cycle) ++rep.cycles;
        if (ch.cycle && n == 1 && ch.pieces[0].closed) {
            const Prim& p = ch.pieces[0];
            if (p.fitted) {
                cs.push_back(Curve::circle(world(p.c), p.r * h));
                ++rep.circles;
                rep.concentric += p.concentric;
                rep.worstDeviation = std::max(rep.worstDeviation, p.dev);
            } else {
                std::vector<P2> P(ch.corner.begin(), ch.corner.end());
                polyline(cs, P);
            }
            if (!cs.empty()) out.boundaries.push_back(cs);
            continue;
        }
        for (size_t k = 0; k < n; ++k) {
            const Prim& p = ch.pieces[k];
            const P2 A = clip(ch.join[k]), B = clip(ch.join[k + 1]);
            if ((p.fitted || o.fit) && dist(A, B) < 1e-9) continue; // collapsed above: no curve, not counted
            if (p.fitted) {
                rep.worstDeviation = std::max(rep.worstDeviation, p.dev);
                rep.concentric += p.concentric;
                if (p.arc) {
                    ++rep.arcs;
                    arcCurves(cs, A, B, p.c, p.sweep);
                } else {
                    ++rep.lines;
                    lineCurve(cs, A, B);
                }
            } else if (o.fit) {
                ++rep.short_;
                lineCurve(cs, A, B);
            } else {
                // the pixel edges from the midpoint of the piece's first edge to that of its last
                std::vector<P2> P{A};
                for (int i = p.first + 1; i <= p.last; ++i) P.push_back(ch.corner[size_t(i)]);
                P.push_back(B);
                polyline(cs, P);
            }
        }
        if (!cs.empty()) out.boundaries.push_back(cs);
    }
    // ---- parts and labels
    rep.rasterArea.assign(parts.size(), 0.0);
    for (int l : image.label)
        if (l >= 0) rep.rasterArea[size_t(l)] += h * h;
    for (SectionPart& p : parts) p.loops.clear();
    out.parts = std::move(parts);
    auto labels = std::make_shared<const std::vector<int>>(image.label);
    out.labelAt = [labels, W, H, h, origin](const P2& x) {
        const int i = std::clamp(int(std::floor((x[0] - origin[0]) / h)), 0, W - 1);
        const int jb = std::clamp(int(std::floor((x[1] - origin[1]) / h)), 0, H - 1);
        return (*labels)[size_t(H - 1 - jb) * size_t(W) + size_t(i)];
    };
    if (report) *report = rep;
    return out;
}
} // namespace omfdm::d3
