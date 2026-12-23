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

// Metric of a rectilinear (axis-wise non-uniform) hexahedral grid: all lengths,
// areas and dual areas come from here so that operators never see the spacing
// directly. Cell i of axis a spans node[a][i] .. node[a][i+1].
struct GridGeometry {
    Index cells{};
    std::array<std::vector<double>, 3> node;   // coordinates, cells[a] + 1 per axis [m]
    std::array<std::vector<double>, 3> width;  // cell widths = edge lengths [m]
    GridGeometry() = default;
    GridGeometry(const Index& cellCount, const Vec& spacing);                         // uniform
    GridGeometry(const Index& cellCount, const std::array<std::vector<double>, 3>& nodes); // rectilinear
    double cell(int axis, int i) const { return width[axis][size_t(i)]; }
    // Width of the dual cell around node i (half cells at the box boundary).
    double dual(int axis, int i) const {
        const double lo = i > 0 ? width[axis][size_t(i) - 1] : 0, hi = i < cells[axis] ? width[axis][size_t(i)] : 0;
        return .5 * (lo + hi);
    }
    double centre(int axis, int i) const { return .5 * (node[axis][size_t(i)] + node[axis][size_t(i) + 1]); }
    double volume(const Index& p) const { return width[0][size_t(p[0])] * width[1][size_t(p[1])] * width[2][size_t(p[2])]; }
    // Area of the face with normal `axis` that belongs to cell column p (the u, w extent of cell p).
    double area(int axis, const Index& p) const {
        const int u = (axis + 1) % 3, w = (axis + 2) % 3;
        return width[u][size_t(p[u])] * width[w][size_t(p[w])];
    }
    // Largest ratio between the longest and shortest cell width of one cell.
    double maxAspect() const;
};
// Node coordinates of an axis: `inner` uniform cells of width h from `start`, then `outer`
// cells on each side growing geometrically by `ratio` (outer = 0 gives a uniform axis).
std::vector<double> stretchedNodes(double start, double h, int inner, int outer, double ratio);

struct MagnetoModel {
    Index cells{};
    Vec spacing{1, 1, 1};            // uniform cell width, used when `nodes` is empty
    std::array<std::vector<double>, 3> nodes; // optional rectilinear node coordinates (cells[a] + 1 per axis)
    GridGeometry geometry() const { return nodes[0].empty() ? GridGeometry(cells, spacing) : GridGeometry(cells, nodes); }
    std::vector<double> nu;          // reluctivity per cell [m/H], index x + nx*(y + ny*z)
    std::vector<Vec> nuAxis;         // optional diagonal reluctivity tensor per cell (mixed cells); overrides nu in the
                                     // face reluctance and the energy, nu then only weights the preconditioner
    std::vector<Vec> magnetization;  // optional M0 per cell [A/m] (B = mu (H + M0))
    // optional face reluctance M_f [1/H] per face of each axis (CubicalComplex::faces order); a value > 0
    // replaces the series combination of the two cells (partially filled cells, see faceReluctanceFromSampler)
    std::array<std::vector<double>, 3> faceReluctance;
    // optional off-diagonal reluctivity per cell (xy, yz, zx), with nuAxis the full symmetric tensor. It couples
    // the cell-mean flux densities, energy V (nu_xy Bx By + nu_yz By Bz + nu_zx Bz Bx), so K stays SPD
    // whenever the tensor is positive definite (the face terms hold the mean of the squares, which is larger).
    std::vector<Vec> nuOffDiagonal;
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
    // prism solver, Hiptmair-Xu: exact block Gauss-Seidel over the z levels (horizontal edges) and the layers
    // (vertical edges). Without it, layerSubspace adds the per-layer vertical-edge subspace (one AMG cycle).
    bool layerBlocks = true;
    bool layerSubspace = true;
    bool gradientCorrection = false; // Hiptmair-Xu gradient correction (see krylov::EdgeSystem; off for these singular systems)
    // prism solver: remove the gradient part of the solution (discrete Coulomb gauge with unit weights).
    // B does not change; warm starts of a sequence of solves then do not accumulate null-space components.
    bool gaugeSolution = false;
    // prism solver, a source with a divergence: project it and gauge the solution with the edge mass matrix (the
    // physical Helmholtz projection: the removed current is a gradient field, decaying with distance) instead of unit
    // weights (the graph Laplacian spreads a local divergence over node hops, through a few coarse layers deep into
    // a stack: open coil ends on the test machine lost 58 % of the mid-stack gap B^2, 6 % with the mass matrix)
    // End rings: the stage inside the conductor uses the edge mass matrix even when this is off.
    bool massProjection = true;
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

// Reluctivity of a cell cut by a plane interface (a laminate of two materials): the field
// normal to the interface sees the series value (B_n continuous: volume mean of nu), the
// tangential field the parallel value (H_t continuous: volume mean of mu). The diagonal of
// the laminate tensor in grid axes, nu_aa = n_a^2 nu_series + (1 - n_a^2) nu_parallel.
// fractionB is the volume fraction of material B, normal any vector across the interface.
Vec laminateReluctivity(double nuA, double nuB, double fractionB, const Vec& normal);
// Full laminate tensor: diagonal in `diagonal`, (xy, yz, zx) in `offDiagonal`.
void laminateTensor(double nuA, double nuB, double fractionB, const Vec& normal, Vec& diagonal, Vec& offDiagonal);
// Magnetisation source M0 (H = nu B - M0) of the same laminate. Normal to the layers the MMFs add
// (series): M_n = (1-f) M_A + f M_B. Along the layers the remanent fluxes add (parallel):
// M_t = nu_parallel ((1-f) M_A / nu_A + f M_B / nu_B). A plain volume mean of M0 would overstate a
// magnet layer next to iron by up to nu_magnet / nu_iron.
Vec laminateMagnetization(double nuA, const Vec& mA, double nuB, const Vec& mB, double fractionB, const Vec& normal);

// Face reluctance of partially filled cells: the dual edge of a face (half of each neighbouring
// cell along the face normal) is cut into `slices` slabs; each slab gets the area mean of the
// permeability over the face (parallel), and the slabs add in series along the normal:
//   M_f = sum_k (dl_k / A_f) / <mu>_k.
// mu(x, y, z) gives the permeability at a point (in the coordinates of model.geometry() nodes); only faces
// whose dual volume is not uniform are written (others stay 0 = use the cell values).
void faceReluctanceFromSampler(MagnetoModel& model, const std::function<double(double, double, double)>& mu,
                               int slices = 8, int samples = 8);

// Current through the dual face of every edge from a cell-centred current density
// [A/m^2] (for example MagFDM3D prepare-current output). The dual face of an edge
// covers a quarter of each of the four cells around it, so the value is the mean
// of their J components times the dual area. It is divergence free only to the
// accuracy of the density; solveMagnetostatic's source projection removes the rest.
EdgeField edgeCurrentFromCellDensity(const Index& cells, const Vec& spacing, const std::vector<Vec>& density);
EdgeField edgeCurrentFromCellDensity(const GridGeometry& geometry, const std::vector<Vec>& density);

// Nonlinear materials, prototype: Picard (successive substitution) with damping.
// nu(cell, |B|^2) returns the reluctivity of a cell. A Newton iteration with the
// differential reluctivity is the production plan (design P2).
struct NonlinearOptions {
    MagnetoOptions linear;
    std::function<double(size_t cell, double b2)> nu;
    int maxIterations = 200;
    double tolerance = 1e-6;   // max relative change of the cell reluctivity
    double damping = 0.7;      // nu_new = (1 - damping) nu_old + damping nu(B)
};
struct NonlinearResult {
    MagnetoResult field;
    bool converged = false;
    int iterations = 0, linearIterations = 0;
    double change = 0;
    std::vector<double> reluctivity;
};
NonlinearResult solveNonlinear(MagnetoModel model, const NonlinearOptions& options);

// Net force on everything inside the cell box [lo, hi) from the Maxwell stress on
// its surface. The surface must lie in uniform air (reluctivity nuAir).
Vec maxwellForce(const MagnetoModel& model, const MagnetoResult& result, const Index& lo, const Index& hi, double nuAir, double* absoluteScale = nullptr);
} // namespace omfdm::d3
