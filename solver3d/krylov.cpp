#include "krylov.h"
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/amg.hpp>
#include <amgcl/backend/builtin.hpp>
#include <amgcl/coarsening/smoothed_aggregation.hpp>
#include <amgcl/make_solver.hpp>
#include <amgcl/relaxation/spai0.hpp>
#include <amgcl/solver/cg.hpp>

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
        precond = std::make_unique<AmgPrecond>(std::tie(n, ptr, col, val));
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
    solver(rhs, x);
    return Eigen::Map<Vector>(x.data(), n);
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

EdgeSystem::~EdgeSystem() = default;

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
        // Forward GS, auxiliary-space corrections on the new residual, backward GS.
        const Eigen::Index nn = G_->cols();
        z.setZero(ne);
        gaussSeidel(K_, diag_, r, z, true);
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
        gaussSeidel(K_, diag_, r, z, false);
        break;
    }
    }
}

Stats EdgeSystem::solve(const Vector& rhs, Vector& x, double tolerance, int maxIterations) const {
    const Eigen::Index ne = rhs.size();
    Stats s;
    if (x.size() != ne) x = Vector::Zero(ne);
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
        p = z + (rzNew / rz) * p;
        rz = rzNew;
    }
    return s;
}
} // namespace omfdm::d3::krylov
