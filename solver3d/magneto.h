#pragma once
#include <functional>
#include "operators.h"

namespace omfdm::d3 {
// Linear magnetostatics on a uniform hexahedral grid, A-formulation with
// lowest-order edge unknowns (line integrals of A). Prototype for design P1.
//
//   curl(nu curl A) = J + curl(M0)         (H = nu B - M0, nu = 1/mu)
//   K a = C^T M_nu C a = f + C^T m
//
// C is CubicalComplex::curl (edge -> face), M_nu a diagonal face "reluctance"
// (series combination of the two adjacent cells, so a normal-B continuous
// interface is exact), f the current through each edge's dual face and m the
// magnetisation integral along each face's dual edge. This is the Finite
// Integration Technique; on a uniform grid it equals the lowest-order Nedelec
// element with a lumped (diagonal) reluctivity mass matrix (experiment E1
// compares it with the consistent mass matrix).
//
// Boundary: tangential A is prescribed on the outer box (zero by default). The
// system is singular in the gradient nullspace; the source is made discretely
// divergence free and the nullspace is left to the Krylov method (ungauged CG).
using EdgeField = CubicalComplex::Field;

struct MagnetoModel {
    Index cells{};
    Vec spacing{1, 1, 1};
    std::vector<double> nu;          // reluctivity per cell [m/H], index x + nx*(y + ny*z)
    std::vector<Vec> magnetization;  // optional M0 per cell [A/m] (B = mu (H + M0))
    EdgeField current;               // optional: current through the dual face of each edge [A]
    std::function<double(int axis, const Index& edge)> boundaryValue; // optional A line integral on boundary edges [Wb]
};

enum class Preconditioner { None, Jacobi, SymmetricGaussSeidel, HiptmairXu };
const char* name(Preconditioner p);

struct MagnetoOptions {
    Preconditioner preconditioner = Preconditioner::HiptmairXu;
    double tolerance = 1e-8;     // relative residual of the reduced system
    int maxIterations = 3000;
    bool projectSource = true;   // remove the discrete divergence of the source
};

struct MagnetoResult {
    EdgeField a;                 // A line integrals, all edges incl. boundary [Wb]
    EdgeField b;                 // B face fluxes, C a [Wb]
    std::vector<Vec> cellB;      // cell-centred B from the two opposite face fluxes [T]
    bool converged = false;
    int iterations = 0;
    double relativeResidual = 0;
    double sourceDivergence = 0;     // max |G^T f| / max |f| before projection
    double divergenceB = 0;          // max |div b| / max |b|
    double energy = 0;               // 1/2 sum nu |B|^2 V [J]
    double setupSeconds = 0, solveSeconds = 0;
    size_t unknowns = 0, nonzeros = 0;
};

MagnetoResult solveMagnetostatic(const MagnetoModel& model, const MagnetoOptions& options = {});
} // namespace omfdm::d3
