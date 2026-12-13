#pragma once
#include <Eigen/Sparse>
#include <memory>
#include "magneto.h"

// Preconditioned CG for the singular (consistent) edge systems of the hexahedral and the prism
// solvers, with the Hiptmair-Xu auxiliary-space preconditioner. Only the matrices differ between
// the two discretisations: the discrete gradient G, the nodal vector interpolation Pi and a scalar
// nodal Laplacian come with the mesh.
namespace omfdm::d3::krylov {
using Sparse = Eigen::SparseMatrix<double, Eigen::RowMajor>;
using Vector = Eigen::VectorXd;

struct Stats {
    bool converged = false;
    int iterations = 0;
    double relativeResidual = 0;
};

// Solves the nodal Laplacian A x = b to a tight tolerance (AMG-preconditioned CG).
Vector solveLaplacian(const Sparse& A, const Vector& b);

class EdgeSystem {
public:
    // K: reduced edge matrix (interior edges). For HiptmairXu: G (edges x nodes), Pi (edges x 3 nodes,
    // component blocks of `nodes` columns) and the scalar Laplacian used for each component of the vector
    // correction (and the gradient correction). The references must outlive the object.
    // gradientCorrection adds G L^-1 G^T. The magnetostatic systems are singular (no mass term) with a
    // consistent right-hand side, where the correction only feeds the nullspace: its growth stalls CG
    // through rounding (IEEJ-D 0.25 mm, current only: no convergence in 1500 iterations with it, 208
    // without). hypre's AMS likewise skips it for singular problems. Off by default.
    EdgeSystem(const Sparse& K, Preconditioner preconditioner, const Sparse* G = nullptr, const Sparse* Pi = nullptr,
               Sparse laplacian = Sparse(), bool gradientCorrection = false);
    ~EdgeSystem();
    // CG from x (zero when x is empty or has the wrong size); stops at |r| <= tolerance |rhs|.
    Stats solve(const Vector& rhs, Vector& x, double tolerance, int maxIterations) const;
    // Extra subspace correction P (P^T K P)^-1 P^T, applied with the auxiliary spaces (one AMG V-cycle).
    void addSubspace(Sparse P);

private:
    struct Amg;
    void apply(const Vector& r, Vector& z) const;
    const Sparse& K_;
    Preconditioner pc_;
    const Sparse *G_, *Pi_;
    Sparse Gt_, Pit_;
    Vector diag_;
    std::unique_ptr<Amg> amg_;
    bool gradient_ = false;
    Sparse P_, Pt_;
    std::unique_ptr<Amg> amgP_;
};
} // namespace omfdm::d3::krylov
