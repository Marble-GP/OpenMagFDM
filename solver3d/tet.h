#pragma once
#include <functional>
#include <set>
#include "magneto.h"
#include "tet_mesh.h"

// Magnetostatics with lowest-order edge (Whitney) elements on tetrahedra: the whole 3D model meshed by a mesher
// (tet_mesh.h), body-fitted everywhere.
//
//   curl(nu curl A) = J + curl(M0)  in weak form: sum_e a_e int nu curl w_e . curl w_f = int J . w_f + int M0 . curl w_f
//
// Basis of the edge i -> j of a tetrahedron (barycentric l): w = l_i grad l_j - l_j grad l_i, curl w = 2 grad l_i x
// grad l_j (constant: B is constant in each tetrahedron). The discrete gradient G, the nodal vector interpolation Pi
// and the nu-weighted P1 Laplacian feed the Hiptmair-Xu preconditioner (krylov::EdgeSystem), as for the prisms.
namespace omfdm::d3 {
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
};

TetResult solveTet(const TetModel& model, const MagnetoOptions& options = {});

// Flux density of tetrahedron t and the vector potential at barycentric coordinates l (the edge interpolation of a).
Vec tetB(const TetMesh& mesh, const std::vector<double>& a, size_t t);
Vec tetA(const TetMesh& mesh, const std::vector<double>& a, size_t t, const std::array<double, 4>& l);
} // namespace omfdm::d3
