#pragma once
#include <functional>
#include <set>
#include "prism.h"
#include "tet_mesh.h"

// Magnetostatics with lowest-order edge (Whitney) elements on tetrahedra: the whole 3D model meshed by a mesher
// (tet_mesh.h), body-fitted everywhere.
//
//   curl(nu curl A) = J + curl(M0)  in weak form: sum_e a_e int nu curl w_e . curl w_f = int J . w_f + int M0 . curl w_f
//
// Basis of the edge i -> j of a tetrahedron (barycentric l): w = l_i grad l_j - l_j grad l_i, curl w = 2 grad l_i x
// grad l_j (constant: B is constant in each tetrahedron). The discrete gradient G, the nodal vector interpolation Pi
// and the nu-weighted P1 Laplacian feed the Hiptmair-Xu preconditioner (krylov::EdgeSystem), as for the prisms.
//
// A sector of a machine (TetMesh::sector) has the unknowns of its first side on the second one too, turned and, when it is
// anti-periodic, of the other sign. Sources, energies and linkages are the sector's.
//
// Nonlinear materials (B-H curves, also along the normal of laminated iron) make the solve a Newton iteration with the
// prism path's options (NewtonOptions: energy line search, Eisenstat-Walker CG tolerances, the preconditioner kept
// over the iterations). B is constant in a tetrahedron, so the law is evaluated once per tetrahedron and the tangent
// dH/dB is exact.
namespace omfdm::d3 {
// A winding: its current density per tetrahedron per unit of its current (a coil's for 1 A, tet_coil.h).
struct TetWinding {
    std::vector<size_t> tets;
    std::vector<Vec> current;
};

struct TetModel {
    const TetMesh* mesh = nullptr;
    std::vector<double> nu;          // per tetrahedron [m/H]
    std::vector<Vec> magnetization;  // optional M0 per tetrahedron [A/m] (H = nu B - M0)
    std::vector<Vec> current;        // optional J per tetrahedron [A/m^2]
    std::function<Vec(const Vec&)> currentField;      // optional J(x), integrated with a degree-2 rule
    std::function<Vec(const Vec&)> boundaryPotential; // optional A(x) on the Dirichlet edges (Simpson line integral)
    // Exterior faces are Dirichlet (tangential A given: flux parallel to them) unless their file triangle belongs to
    // one of these surface groups: those are natural (H x n = 0: flux normal to them, a symmetry plane).
    std::set<int> naturalSurfaces;
    const std::vector<double>* initial = nullptr; // optional initial edge values (all edges)
    // Optional nonlinear material per tetrahedron (nullptr: the linear nu); the curves must outlive the call.
    std::vector<const BHCurve*> curve;
    // Optional laminated tetrahedra: sheets normal to laminationNormal[t] (a unit vector; zero: isotropic). The law above
    // (nu or curve) acts on the part of B in the sheet plane, nuNormal or curveNormal on the part along the normal:
    // H = nu(|B_p|) B_p + nu_n(|B_n|) B_n, energy density w(|B_p|) + w_n(|B_n|) (laminatedLaw in machine.h gives the
    // laws of a stacking factor).
    std::vector<Vec> laminationNormal;
    std::vector<double> nuNormal;
    std::vector<const BHCurve*> curveNormal;
    // Optional windings whose linkage int A . J dV the solve reports (TetResult::linkage).
    std::vector<TetWinding> windings;
    // Some winding's own current has a divergence (coil sides with open ends: only their sum closes, through the
    // projection). Its linkage depends on the gauge, so with MagnetoOptions::massProjection the solution is gauged with
    // the mass matrix even when the total source has no divergence (no load), as in the steps whose source is projected.
    bool divergentWindings = false;
    // Optional, per tetrahedron: the conductors (coils whose current must stay in the copper, such as loops with a
    // uniform current density whose bends leave a divergence). A source divergence is removed inside them first.
    std::vector<uint8_t> conductor;
};

struct TetResult {
    std::vector<double> a;     // line integrals of A on all edges [Wb]
    std::vector<Vec> B;        // flux density per tetrahedron [T]
    bool converged = false;
    int iterations = 0;
    double relativeResidual = 0;
    double sourceDivergence = 0; // max |G^T f| / max |f| before the projection
    double energy = 0;           // 1/2 int nu |B|^2 [J]
    double coenergy = 0;         // 1/2 f . a with the projected source (free unknowns)
    double setupSeconds = 0, solveSeconds = 0;
    size_t unknowns = 0, nonzeros = 0, dirichletEdges = 0;
    // Newton (nonlinear materials): `iterations` sums the CG iterations, `converged` refers to the Newton tolerance,
    // energy = int w(B) dV and coenergy = f . a - energy.
    int newtonIterations = 0;
    int preconditionerBuilds = 0;
    int lineSearchEvaluations = 0;
    double nonlinearResidual = 0;        // |R| / |f| at the end
    std::vector<double> residualHistory; // |R| / |f| at every Newton iterate
    // int A . J dV of every TetModel winding [Wb per unit of its current]: on the gauged solution when the source is
    // projected (then gauge invariant), with the projection's weights.
    std::vector<double> linkage;
};

TetResult solveTet(const TetModel& model, const MagnetoOptions& options = {}, const NewtonOptions& newton = {});

// The field strength H = dw/dB - M0 of tetrahedron t at flux density B (its law, lamination and magnetisation) [A/m],
// and the energy density w(B) of its law (without the magnetisation) [J/m^3]. nu: the secant reluctivity along x, y, z
// (the tensor's diagonal when laminated).
Vec tetH(const TetModel& model, size_t t, const Vec& B, Vec* nu = nullptr);
double tetEnergyDensity(const TetModel& model, size_t t, const Vec& B);

// int A . J dV of a winding for the edge values a (all edges): f_w . a with the winding's source vector f_w (exact: A is
// linear and J constant in a tetrahedron). It does not change when a gradient is added to a only if that current is
// discretely divergence-free; TetResult::linkage is gauge invariant whenever the source is projected.
double tetWindingLinkage(const TetMesh& mesh, const std::vector<double>& a, const TetWinding& winding);

// Flux density of tetrahedron t and the vector potential at barycentric coordinates l (the edge interpolation of a).
Vec tetB(const TetMesh& mesh, const std::vector<double>& a, size_t t);
Vec tetA(const TetMesh& mesh, const std::vector<double>& a, size_t t, const std::array<double, 4>& l);
} // namespace omfdm::d3
