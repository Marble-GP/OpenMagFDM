#pragma once
#include <functional>
#include <vector>

// Isotropic soft-magnetic material for the nonlinear solvers: |H|(|B|) through a monotone table, the
// first segment from the origin, and above the table a straight continuation with slope 1/mu0
// (saturation, M constant), as in the 2D FEM (FemEngine::evalNu / evalDnu).
//
//   H = nu(|B|) B,   nu = h(b) / b (secant),   dH/dB = nu I + (dnu/db / b) B B^T
//
// Interpolation between the table points: monotone cubic Hermite (Fritsch-Carlson, the PCHIP slopes)
// by default, so that dh/db is continuous; piecewise linear (the 2D FEM's choice) on request. The
// kinks of the linear table cost Newton its quadratic convergence when many quadrature points sit in
// the knee: IEEJ-D at rated current converged linearly at about 0.5 per step over six steps. Both keep
// h monotone, so both eigenvalues of dH/dB (nu across B, h'(b) along B) stay positive, the Newton
// tangent is symmetric positive definite on the curl space and the energy w(b) = int_0^b h db' is convex.
namespace omfdm::d3 {
class BHCurve {
public:
    enum class Interpolation { MonotoneCubic, Linear };
    BHCurve() = default;
    // Table of (H [A/m], B [T]) pairs: B strictly increasing, H nondecreasing, H[1] > 0 after an
    // implicit (0, 0) is put in front when H[0] > 0. Remanent (B(0) != 0) and demagnetisation (H < 0)
    // curves are rejected: magnets use MachineMaterial::br.
    BHCurve(std::vector<double> H, std::vector<double> B, Interpolation interpolation = Interpolation::MonotoneCubic);
    // B(H) sampled at `samples` + 1 log-spaced H in [hMin, hMax] (the 2D FEM samples a law the same
    // way: 600 points from 1e-3 to 1e6 A/m). Points where B does not increase are dropped.
    static BHCurve fromFunction(const std::function<double(double H)>& B, int samples = 600, double hMin = 1e-3, double hMax = 1e6,
                                Interpolation interpolation = Interpolation::MonotoneCubic);
    // Straight line B = mu0 mur H: the nonlinear path with a linear material (tests).
    static BHCurve linear(double mur);

    double h(double b) const;      // |H| [A/m] at |B| = b >= 0
    double nu(double b) const;     // secant reluctivity h(b) / b [m/H] (initial slope at b = 0)
    double slope(double b) const;  // differential reluctivity dh/db [m/H]
    double dnu(double b) const;    // d nu / d b = (slope - nu) / b [m/(H T)]
    double energy(double b) const; // energy density int_0^b h db' [J/m^3]
    // smallest secant reluctivity H/B over the table points (the peak permeability) [m/H]
    double peakNu() const { return peakNu_; }
    const std::vector<double>& tableH() const { return H_; }
    const std::vector<double>& tableB() const { return B_; }
    Interpolation interpolation() const { return interpolation_; }

private:
    size_t segment(double b) const; // k with B_k <= b < B_{k+1}; n - 1 above the table
    // h and dh/db at b (b >= 0)
    void evaluate(double b, double& h, double& slope) const;
    std::vector<double> H_, B_, M_, W_; // M_k = dh/db at B_k (Hermite slopes), W_k = energy at B_k
    Interpolation interpolation_ = Interpolation::MonotoneCubic;
    double peakNu_ = 0;
};

// The pure-iron model of the 2D IEEJ-D benchmark (benchmarks/solver_speed/ieej_12step.yaml):
// B(H) = (H / (40 + 0.52 H) + mu0 H) / (1 + exp(-0.1 (H - 40))).
double pureIronB(double H);
} // namespace omfdm::d3
