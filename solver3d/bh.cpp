#include "bh.h"
#include "core.h"
#include <algorithm>
#include <cmath>

namespace omfdm::d3 {
namespace {
constexpr double kMu0 = 4e-7 * 3.14159265358979323846;
constexpr double kZeroH = 1e-12, kZeroB = 1e-9; // as the 2D normalizeBHTable
} // namespace

BHCurve::BHCurve(std::vector<double> H, std::vector<double> B, Interpolation interpolation)
    : H_(std::move(H)), B_(std::move(B)), interpolation_(interpolation) {
    require(H_.size() >= 2 && H_.size() == B_.size(), "B-H curve needs at least two matching H, B points");
    for (size_t k = 0; k < H_.size(); ++k)
        require(std::isfinite(H_[k]) && std::isfinite(B_[k]) && H_[k] >= -kZeroH,
                "B-H curve: H must be finite and >= 0 (magnets use a remanence, not a demagnetisation curve)");
    if (H_[0] > kZeroH) {
        require(B_[0] > 0, "B-H curve: B <= 0 at H > 0");
        H_.insert(H_.begin(), 0.0);
        B_.insert(B_.begin(), 0.0);
    } else {
        require(std::abs(B_[0]) <= kZeroB, "B-H curve has a remanence (B != 0 at H = 0)");
    }
    H_[0] = B_[0] = 0;
    const size_t n = B_.size();
    for (size_t k = 1; k < n; ++k)
        require(B_[k] > B_[k - 1] && H_[k] >= H_[k - 1], "B-H curve: B must increase strictly and H must not decrease");
    require(H_[1] > kZeroH, "B-H curve: zero initial reluctivity (H[1] must be > 0)");

    // Hermite slopes: PCHIP (weighted harmonic mean of the neighbouring secants, zero next to a flat
    // segment) inside, the first secant at the origin, and at the last point the slope 1/mu0 of the
    // continuation when the monotonicity bound 3 x secant allows it.
    std::vector<double> width(n - 1), secant(n - 1);
    for (size_t k = 0; k + 1 < n; ++k) {
        width[k] = B_[k + 1] - B_[k];
        secant[k] = (H_[k + 1] - H_[k]) / width[k];
    }
    M_.assign(n, 0.0);
    M_[0] = secant[0];
    for (size_t k = 1; k + 1 < n; ++k) {
        if (secant[k - 1] <= 0 || secant[k] <= 0) continue;
        const double w1 = 2 * width[k] + width[k - 1], w2 = width[k] + 2 * width[k - 1];
        M_[k] = (w1 + w2) / (w1 / secant[k - 1] + w2 / secant[k]);
    }
    M_[n - 1] = std::min(1 / kMu0, 3 * secant[n - 2]);
    W_.assign(n, 0.0);
    peakNu_ = H_[1] / B_[1];
    for (size_t k = 0; k + 1 < n; ++k) {
        const double hk = width[k];
        W_[k + 1] = W_[k] + hk * (.5 * (H_[k] + H_[k + 1]) +
                                  (interpolation_ == Interpolation::MonotoneCubic ? hk * (M_[k] - M_[k + 1]) / 12 : 0.0));
        peakNu_ = std::min(peakNu_, H_[k + 1] / B_[k + 1]);
    }
}

BHCurve BHCurve::fromFunction(const std::function<double(double)>& B, int samples, double hMin, double hMax, Interpolation interpolation) {
    require(samples >= 1 && hMin > 0 && hMax > hMin, "B-H sampling: samples >= 1 and 0 < hMin < hMax");
    std::vector<double> h, b;
    for (int k = 0; k <= samples; ++k) {
        const double x = hMin * std::pow(hMax / hMin, double(k) / samples), y = B(x);
        require(std::isfinite(y), "B-H law is not finite");
        if (y > (b.empty() ? 0.0 : b.back())) {
            h.push_back(x);
            b.push_back(y);
        }
    }
    return BHCurve(std::move(h), std::move(b), interpolation);
}

BHCurve BHCurve::linear(double mur) {
    require(mur > 0 && std::isfinite(mur), "Relative permeability must be positive");
    // far beyond any field: the saturating continuation is out of reach
    return BHCurve({0, 1e12}, {0, kMu0 * mur * 1e12}, Interpolation::Linear);
}

size_t BHCurve::segment(double b) const {
    if (b >= B_.back()) return B_.size() - 1;
    return size_t(std::upper_bound(B_.begin(), B_.end(), b) - B_.begin()) - 1;
}

void BHCurve::evaluate(double b, double& h, double& slope) const {
    const size_t k = segment(b);
    if (k + 1 == B_.size()) {
        slope = 1 / kMu0;
        h = H_[k] + slope * (b - B_[k]);
        return;
    }
    const double hk = B_[k + 1] - B_[k];
    if (interpolation_ == Interpolation::Linear) {
        slope = (H_[k + 1] - H_[k]) / hk;
        h = H_[k] + slope * (b - B_[k]);
        return;
    }
    const double t = (b - B_[k]) / hk, t2 = t * t, t3 = t2 * t;
    h = (2 * t3 - 3 * t2 + 1) * H_[k] + (t3 - 2 * t2 + t) * hk * M_[k] + (3 * t2 - 2 * t3) * H_[k + 1] + (t3 - t2) * hk * M_[k + 1];
    slope = (6 * t2 - 6 * t) * (H_[k] - H_[k + 1]) / hk + (3 * t2 - 4 * t + 1) * M_[k] + (3 * t2 - 2 * t) * M_[k + 1];
}

double BHCurve::slope(double b) const {
    double h, s;
    evaluate(std::max(b, 0.0), h, s);
    return s;
}

double BHCurve::h(double b) const {
    double h, s;
    evaluate(std::max(b, 0.0), h, s);
    return h;
}

double BHCurve::nu(double b) const {
    if (!(b > 0)) return M_[0]; // h'(0): the first secant
    return h(b) / b;
}

double BHCurve::dnu(double b) const {
    if (!(b > 0)) return 0;
    double h, s;
    evaluate(b, h, s);
    return (s - h / b) / b;
}

double BHCurve::energy(double b) const {
    b = std::max(b, 0.0);
    const size_t k = segment(b);
    const double d = b - B_[k];
    if (k + 1 == B_.size()) return W_[k] + H_[k] * d + .5 * d * d / kMu0;
    const double hk = B_[k + 1] - B_[k];
    if (interpolation_ == Interpolation::Linear) return W_[k] + H_[k] * d + .5 * (H_[k + 1] - H_[k]) / hk * d * d;
    const double t = d / hk, t2 = t * t, t3 = t2 * t, t4 = t3 * t;
    return W_[k] + hk * ((t4 / 2 - t3 + t) * H_[k] + (t4 / 4 - 2 * t3 / 3 + t2 / 2) * hk * M_[k] + (t3 - t4 / 2) * H_[k + 1] +
                         (t4 / 4 - t3 / 3) * hk * M_[k + 1]);
}

double pureIronB(double H) {
    return (H / (40 + 0.52 * H) + kMu0 * H) / (1 + std::exp(-0.1 * (H - 40)));
}
} // namespace omfdm::d3
