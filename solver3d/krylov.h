#pragma once
#include <Eigen/Sparse>
#include <memory>
#include <vector>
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
    bool breakdown = false; // stopped where the preconditioner was not positive (r.z <= 0; EdgeSystem::solve)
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
    // CG from x (zero when x is empty or has the wrong size); stops at |r| <= tolerance |rhs|. stopOnBreakdown: also
    // stop when r.z <= 0 (Stats::breakdown; a preconditioner kept from another matrix need not stay positive).
    Stats solve(const Vector& rhs, Vector& x, double tolerance, int maxIterations, bool stopOnBreakdown = false) const;
    // Extra subspace correction P (P^T K P)^-1 P^T, applied with the auxiliary spaces (one AMG V-cycle).
    void addSubspace(Sparse P);
    // Block Gauss-Seidel in place of the point sweeps around the auxiliary corrections (Hiptmair-Xu): every block
    // (a list of unknowns; together they must cover all) is solved exactly (sparse LDL^T of its diagonal block
    // of K). Groups run in order (in reverse after the corrections); the blocks of one group must not couple and
    // run in parallel.
    // `gauge` (optional, shaped like `groups`): per block, columns of G (nodes). After the block solve, the
    // least-squares gradient of those nodes is taken out of the correction, d -= G phi with
    // phi = (G_b^T G_b)^-1 G_b^T d (G_b: G on the block's rows and these columns). K G = 0, so the preconditioner
    // is unchanged up to the null space, which would otherwise grow and stall CG through rounding.
    void addBlockSmoother(std::vector<std::vector<std::vector<int>>> groups,
                          std::vector<std::vector<std::vector<int>>> gauge = {});
    size_t blockFactorNonZeros() const { return blockNonZeros_; } // stored entries of the block factors
    // The preconditioner for the current values of K (same pattern) and a new nodal Laplacian (same pattern as at
    // construction): the point diagonal, the AMG hierarchies on their first transfer operators (amgcl rebuild) and
    // the block factors on their first symbolic analysis. Cheaper than a new system.
    void refresh(Sparse laplacian);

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
    struct Block;
    std::vector<std::vector<std::unique_ptr<Block>>> blocks_;
    void blockSweep(const Vector& r, Vector& z, bool forward) const;
    size_t blockNonZeros_ = 0;
};
} // namespace omfdm::d3::krylov
