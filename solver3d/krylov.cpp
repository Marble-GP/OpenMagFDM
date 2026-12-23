#include "krylov.h"
#include <sstream>
#include <algorithm>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/amg.hpp>
#include <amgcl/backend/builtin.hpp>
#include <amgcl/coarsening/smoothed_aggregation.hpp>
#include <amgcl/make_solver.hpp>
#include <amgcl/relaxation/spai0.hpp>
#include <amgcl/solver/cg.hpp>
#include <Eigen/SparseCholesky>

namespace omfdm::d3::krylov {
namespace {
using AmgPrecond = amgcl::amg<amgcl::backend::builtin<double>, amgcl::coarsening::smoothed_aggregation, amgcl::relaxation::spai0>;

// In-place Gauss-Seidel sweep on a CSR matrix with sorted columns.
void gaussSeidel(const Sparse& K, const Vector& diag, const Vector& rhs, Vector& x, bool forward) {
    const int n = int(K.rows());
    const int* outer = K.outerIndexPtr();
    const int* inner = K.innerIndexPtr();
    const double* value = K.valuePtr();
    auto row = [&](int i) {
        double s = rhs[i];
        for (int k = outer[i]; k < outer[i + 1]; ++k)
            if (inner[k] != i) s -= value[k] * x[inner[k]];
        x[i] = s / diag[i];
    };
    if (forward)
        for (int i = 0; i < n; ++i) row(i);
    else
        for (int i = n - 1; i >= 0; --i) row(i);
}
} // namespace

struct EdgeSystem::Amg {
    Sparse A; // keeps the CRS arrays alive for the hierarchy build
    std::vector<int> ptr, col;
    std::vector<double> val;
    std::unique_ptr<AmgPrecond> precond;
    explicit Amg(Sparse matrix) : A(std::move(matrix)) {
        A.makeCompressed();
        const int n = int(A.rows());
        ptr.assign(A.outerIndexPtr(), A.outerIndexPtr() + n + 1);
        col.assign(A.innerIndexPtr(), A.innerIndexPtr() + A.nonZeros());
        val.assign(A.valuePtr(), A.valuePtr() + A.nonZeros());
        // The coarsest level is factored (skyline LU) at every setup and refresh: at most 1000 unknowns. amgcl's 3000
        // made a half sector of IEEJ-D (its level 1: 2850 unknowns, the sides coupled) set up 5x slower than the whole
        // section, whose level 1 (5700) was coarsened once more.
        AmgPrecond::params prm;
        prm.coarse_enough = 1000;
        precond = std::make_unique<AmgPrecond>(std::tie(n, ptr, col, val), prm);
    }
    // New values on the same pattern: the coarse operators and smoothers again, the transfer operators kept.
    void rebuild(Sparse matrix) {
        matrix.makeCompressed();
        const int n = int(matrix.rows());
        require(n == int(A.rows()) && matrix.nonZeros() == A.nonZeros() &&
                    std::equal(ptr.begin(), ptr.end(), matrix.outerIndexPtr()) &&
                    std::equal(col.begin(), col.end(), matrix.innerIndexPtr()),
                "AMG rebuild: the matrix pattern changed");
        A = std::move(matrix);
        val.assign(A.valuePtr(), A.valuePtr() + A.nonZeros());
        precond->rebuild(std::tie(n, ptr, col, val));
    }
    // One V-cycle from a zero guess: a fixed symmetric operator, safe inside CG.
    void apply(const Vector& rhs, Vector& x) const {
        std::vector<double> r(rhs.data(), rhs.data() + rhs.size()), y(rhs.size(), 0.0);
        precond->apply(r, y);
        x = Eigen::Map<Vector>(y.data(), Eigen::Index(y.size()));
    }
};

Vector solveLaplacian(const Sparse& A, const Vector& b) {
    using Solver = amgcl::make_solver<AmgPrecond, amgcl::solver::cg<amgcl::backend::builtin<double>>>;
    const int n = int(A.rows());
    std::vector<int> ptr(A.outerIndexPtr(), A.outerIndexPtr() + n + 1), col(A.innerIndexPtr(), A.innerIndexPtr() + A.nonZeros());
    std::vector<double> val(A.valuePtr(), A.valuePtr() + A.nonZeros());
    Solver::params prm;
    prm.solver.tol = 1e-13;
    prm.solver.maxiter = 2000;
    Solver solver(std::tie(n, ptr, col, val), prm);
    std::vector<double> rhs(b.data(), b.data() + n), x(n, 0.0);
    require(b.allFinite(), "Laplacian solve: the right-hand side is not finite");
    const auto [iterations, residual] = solver(rhs, x);
    const Eigen::Map<Vector> result(x.data(), n);
    // the target is 1e-13; a few digits above it is rounding, further away the solve has failed
    if (!(std::isfinite(residual) && residual <= 1e-8 && result.allFinite())) {
        std::ostringstream msg; // std::to_string would print a residual of 1e-7 as 0.000000
        msg << "Laplacian solve did not converge (" << iterations << " iterations, residual " << residual << ")";
        require(false, msg.str());
    }
    return result;
}

EdgeSystem::EdgeSystem(const Sparse& K, Preconditioner preconditioner, const Sparse* G, const Sparse* Pi, Sparse laplacian,
                       bool gradientCorrection)
    : K_(K), pc_(preconditioner), G_(G), Pi_(Pi), gradient_(gradientCorrection) {
    diag_ = K.diagonal();
    for (Eigen::Index i = 0; i < diag_.size(); ++i) require(diag_[i] > 0, "Singular edge row");
    if (pc_ == Preconditioner::HiptmairXu) {
        require(G && Pi && laplacian.rows() == G->cols() && Pi->cols() == 3 * G->cols(), "Hiptmair-Xu needs G, Pi and the nodal Laplacian");
        Gt_ = G->transpose();
        Pit_ = Pi->transpose();
        if (laplacian.rows() > 0) amg_ = std::make_unique<Amg>(std::move(laplacian)); // no interior nodes: no nodal corrections
    }
}

struct EdgeSystem::Block {
    std::vector<int> index, nodes;
    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt, gauge; // the block, G_b^T G_b
    Eigen::SparseMatrix<double> Gb;                                 // G on the block's rows and `nodes`
    Eigen::SparseMatrix<double> A;                                  // the block of K
    std::vector<size_t> source;                                     // per stored entry of A: its entry in K
};

EdgeSystem::~EdgeSystem() = default;

void EdgeSystem::addBlockSmoother(std::vector<std::vector<std::vector<int>>> groups, std::vector<std::vector<std::vector<int>>> gauge) {
    require(pc_ == Preconditioner::HiptmairXu, "Block smoother: only used by Hiptmair-Xu");
    require(gauge.empty() || (gauge.size() == groups.size() && G_), "Block smoother: one gauge list per group, and G");
    const int n = int(K_.rows());
    const int nn = G_ ? int(G_->cols()) : 0;
    // index within its block, the block, the block whose gauge correction writes the unknown
    std::vector<int> local(size_t(n), -1), owner(size_t(n), -1), writer(size_t(n), -1);
    std::vector<char> covered(size_t(n), 0);
    blocks_.clear();
    blockNonZeros_ = 0;
    // the checks inside the loops set flags (require builds its message on every call)
    bool inRange = true, disjoint = true, nodeInRange = true, separate = true;
    for (size_t gi = 0; gi < groups.size(); ++gi) {
        auto& group = groups[gi];
        require(gauge.empty() || gauge[gi].size() == group.size(), "Block smoother: one gauge node list per block");
        std::vector<std::unique_ptr<Block>> made(group.size());
        for (size_t b = 0; b < group.size(); ++b) {
            auto blk = std::make_unique<Block>();
            blk->index = std::move(group[b]);
            if (!gauge.empty()) blk->nodes = std::move(gauge[gi][b]);
            for (size_t i = 0; i < blk->index.size(); ++i) {
                if (blk->index[i] < 0 || blk->index[i] >= n) {
                    inRange = false;
                    continue;
                }
                const size_t u = size_t(blk->index[i]);
                disjoint = disjoint && owner[u] < 0;
                local[u] = int(i);
                owner[u] = int(b);
                covered[u] = 1;
            }
            for (int node : blk->nodes) {
                if (node < 0 || node >= nn) {
                    nodeInRange = false;
                    continue;
                }
                for (Sparse::InnerIterator it(Gt_, node); it; ++it) {
                    int& w = writer[size_t(it.col())];
                    separate = separate && (w < 0 || w == int(b));
                    w = int(b);
                }
            }
            made[b] = std::move(blk);
        }
        require(inRange && nodeInRange, "Block smoother: unknown or gauge node out of range");
        require(disjoint, "Block smoother: the blocks of a group must be disjoint");
        require(separate, "Block smoother: gauge corrections of one group overlap");
        int coupled = 0, failed = 0;
#pragma omp parallel reduction(+ : coupled, failed)
        {
        std::vector<int> column; // gauge node -> local column, per thread, reset after each block
#pragma omp for schedule(dynamic, 1)
        for (int b = 0; b < int(made.size()); ++b) {
            Block& blk = *made[size_t(b)];
            const int m = int(blk.index.size());
            // the block of K, its stored entries first holding their positions in K (exact in a double)
            std::vector<Eigen::Triplet<double>> t;
            const int* outer = K_.outerIndexPtr();
            const int* inner = K_.innerIndexPtr();
            const double* value = K_.valuePtr();
            for (int i = 0; i < m; ++i) {
                const int r = blk.index[size_t(i)];
                for (int q = outer[r]; q < outer[r + 1]; ++q) {
                    const size_t u = size_t(inner[q]);
                    if (owner[u] == b) t.emplace_back(i, local[u], double(q));
                    else if (value[q] != 0 && (owner[u] >= 0 || (writer[u] >= 0 && writer[u] != b))) ++coupled;
                }
            }
            blk.A.resize(m, m);
            blk.A.setFromTriplets(t.begin(), t.end());
            blk.source.resize(size_t(blk.A.nonZeros()));
            for (Eigen::Index q = 0; q < blk.A.nonZeros(); ++q) {
                blk.source[size_t(q)] = size_t(blk.A.valuePtr()[q]);
                blk.A.valuePtr()[q] = value[blk.source[size_t(q)]];
            }
            blk.ldlt.analyzePattern(blk.A);
            blk.ldlt.factorize(blk.A);
            if (blk.ldlt.info() != Eigen::Success) ++failed;
            if (!blk.nodes.empty()) {
                if (column.empty()) column.assign(size_t(nn), -1);
                for (size_t j = 0; j < blk.nodes.size(); ++j) column[size_t(blk.nodes[j])] = int(j);
                std::vector<Eigen::Triplet<double>> g;
                for (int i = 0; i < m; ++i)
                    for (Sparse::InnerIterator it(*G_, blk.index[size_t(i)]); it; ++it)
                        if (column[size_t(it.col())] >= 0) g.emplace_back(i, column[size_t(it.col())], it.value());
                blk.Gb.resize(m, int(blk.nodes.size()));
                blk.Gb.setFromTriplets(g.begin(), g.end());
                for (int node : blk.nodes) column[size_t(node)] = -1;
                blk.gauge.compute(Eigen::SparseMatrix<double>(blk.Gb.transpose() * blk.Gb));
                if (blk.gauge.info() != Eigen::Success) ++failed;
            }
        }
        }
        require(coupled == 0, "Block smoother: blocks of one group are coupled");
        require(failed == 0, "Block smoother: factorisation failed");
        for (const auto& blk : made) {
            blockNonZeros_ += size_t(blk->ldlt.matrixL().nestedExpression().nonZeros());
            if (!blk->nodes.empty()) blockNonZeros_ += size_t(blk->gauge.matrixL().nestedExpression().nonZeros());
            for (int i : blk->index) local[size_t(i)] = owner[size_t(i)] = -1;
            for (int node : blk->nodes)
                for (Sparse::InnerIterator it(Gt_, node); it; ++it) writer[size_t(it.col())] = -1;
        }
        blocks_.push_back(std::move(made));
    }
    require(std::find(covered.begin(), covered.end(), char(0)) == covered.end(), "Block smoother: the blocks must cover every unknown");
}

void EdgeSystem::refresh(Sparse laplacian) {
    diag_ = K_.diagonal();
    for (Eigen::Index i = 0; i < diag_.size(); ++i) require(diag_[i] > 0, "Singular edge row");
    if (amg_) amg_->rebuild(std::move(laplacian));
    if (amgP_) amgP_->rebuild(Pt_ * (K_ * P_));
    for (auto& group : blocks_) {
        int failed = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : failed)
        for (int b = 0; b < int(group.size()); ++b) {
            Block& blk = *group[size_t(b)];
            for (size_t q = 0; q < blk.source.size(); ++q) blk.A.valuePtr()[q] = K_.valuePtr()[blk.source[q]];
            blk.ldlt.factorize(blk.A);
            if (blk.ldlt.info() != Eigen::Success) ++failed;
        }
        require(failed == 0, "Block smoother: factorisation failed");
    }
}

void EdgeSystem::blockSweep(const Vector& r, Vector& z, bool forward) const {
    const int ng = int(blocks_.size());
    for (int gi = 0; gi < ng; ++gi) {
        const auto& group = blocks_[size_t(forward ? gi : ng - 1 - gi)];
#pragma omp parallel for schedule(dynamic, 1)
        for (int b = 0; b < int(group.size()); ++b) {
            const Block& blk = *group[size_t(b)];
            const int m = int(blk.index.size());
            Eigen::VectorXd res(m);
            for (int i = 0; i < m; ++i) {
                const int row = blk.index[size_t(i)];
                double s = r[row];
                for (Sparse::InnerIterator it(K_, row); it; ++it) s -= it.value() * z[it.col()];
                res[i] = s;
            }
            const Eigen::VectorXd d = blk.ldlt.solve(res);
            for (int i = 0; i < m; ++i) z[blk.index[size_t(i)]] += d[i];
            if (!blk.nodes.empty()) {
                // z -= G phi: the block's rows and the other edges at these nodes (rows no other block of the
                // group reads or writes when the gauge nodes touch only the block and its own neighbours)
                const Eigen::VectorXd phi = blk.gauge.solve(blk.Gb.transpose() * d);
                for (size_t j = 0; j < blk.nodes.size(); ++j)
                    for (Sparse::InnerIterator it(Gt_, blk.nodes[j]); it; ++it) z[it.col()] -= it.value() * phi[Eigen::Index(j)];
            }
        }
    }
}

void EdgeSystem::addSubspace(Sparse P) {
    require(P.rows() == K_.rows(), "Subspace size mismatch");
    P_ = std::move(P);
    Pt_ = P_.transpose();
    Sparse Kc = Pt_ * (K_ * P_);
    amgP_ = std::make_unique<Amg>(std::move(Kc));
}

void EdgeSystem::apply(const Vector& r, Vector& z) const {
    const Eigen::Index ne = r.size();
    switch (pc_) {
    case Preconditioner::None: z = r; break;
    case Preconditioner::Jacobi: z = r.cwiseQuotient(diag_); break;
    case Preconditioner::SymmetricGaussSeidel:
        z.setZero(ne);
        gaussSeidel(K_, diag_, r, z, true);
        gaussSeidel(K_, diag_, r, z, false);
        break;
    case Preconditioner::HiptmairXu: {
        // Forward GS, auxiliary-space corrections on the new residual, backward GS. The block smoother, when
        // set, covers every unknown and replaces the point sweeps.
        const Eigen::Index nn = G_->cols();
        z.setZero(ne);
        if (blocks_.empty()) gaussSeidel(K_, diag_, r, z, true);
        else blockSweep(r, z, true);
        const Vector residual = r - K_ * z;
        if (gradient_ && amg_) {
            Vector nodal;
            amg_->apply(Gt_ * residual, nodal);
            z += *G_ * nodal;
        }
        if (amg_) {
            const Vector pr = Pit_ * residual;
            Vector nodal3(3 * nn);
            for (int a = 0; a < 3; ++a) {
                Vector part = pr.segment(a * nn, nn), sol;
                amg_->apply(part, sol);
                nodal3.segment(a * nn, nn) = sol;
            }
            z += *Pi_ * nodal3;
        }
        if (amgP_) {
            Vector c;
            amgP_->apply(Pt_ * residual, c);
            z += P_ * c;
        }
        if (blocks_.empty()) gaussSeidel(K_, diag_, r, z, false);
        else blockSweep(r, z, false);
        break;
    }
    }
}

Stats EdgeSystem::solve(const Vector& rhs, Vector& x, double tolerance, int maxIterations, bool stopOnBreakdown) const {
    const Eigen::Index ne = rhs.size();
    Stats s;
    if (x.size() != ne) x = Vector::Zero(ne);
    require(rhs.allFinite() && x.allFinite(), "Edge solve: the right-hand side or the start vector is not finite");
    const double bnorm = rhs.norm();
    if (!(bnorm > 0)) {
        x.setZero();
        s.converged = true;
        return s;
    }
    Vector r = rhs - K_ * x, z(ne), p(ne), Kp(ne);
    s.relativeResidual = r.norm() / bnorm;
    if (s.relativeResidual <= tolerance) { s.converged = true; return s; }
    apply(r, z);
    p = z;
    double rz = r.dot(z);
    if (stopOnBreakdown && !(rz > 0)) {
        s.breakdown = true;
        return s;
    }
    for (int it = 0; it < maxIterations; ++it) {
        Kp = K_ * p;
        const double alpha = rz / p.dot(Kp);
        x += alpha * p;
        r -= alpha * Kp;
        s.iterations = it + 1;
        s.relativeResidual = r.norm() / bnorm;
        if (s.relativeResidual <= tolerance) { s.converged = true; break; }
        apply(r, z);
        const double rzNew = r.dot(z);
        if (stopOnBreakdown && !(rzNew > 0)) {
            s.breakdown = true;
            break;
        }
        p = z + (rzNew / rz) * p;
        rz = rzNew;
    }
    return s;
}
} // namespace omfdm::d3::krylov
