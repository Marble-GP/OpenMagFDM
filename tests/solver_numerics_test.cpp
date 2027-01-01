#include "MagneticFieldAnalyzer.h"
#include "PolarGridAccess.h"
#include "TangentKrylovWorkspace.h"
#include "SolverExperiments.h"
#include "TransientPredictionHistory.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <algorithm>
#include <limits>
#include <sstream>
#include <functional>
#include <memory>
#include <Eigen/SparseLU>
#include <amgcl/adapter/eigen.hpp>
#include <amgcl/adapter/zero_copy.hpp>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "legacy_stencil_reference.inc"

struct SolverNumericsTest {
    static void require(bool yes, const char* message) {
        if (!yes) throw std::runtime_error(message);
    }
    static MagneticFieldAnalyzer::BoundaryCondition bc(const std::string& type, int size = 0) {
        MagneticFieldAnalyzer::BoundaryCondition b;
        b.type = type; b.value = 0.017; b.alpha = 1.3; b.beta = 0.004; b.gamma = -0.008;
        for (int k = 0; k < size; ++k) b.profile.push_back(0.013 * std::sin(0.7 * k));
        return b;
    }
    static void grid(MagneticFieldAnalyzer& a, bool polar, bool horizontal, int radial = 8, int theta = 12) {
        a.coordinate_system = polar ? "polar" : "cartesian";
        a.r_orientation = horizontal ? "horizontal" : "vertical";
        a.nr = radial; a.ntheta = theta;
        a.nx = horizontal ? radial : theta; a.ny = horizontal ? theta : radial;
        a.dx = 0.0013; a.dy = 0.0021; a.dr = 0.0027; a.dtheta = 0.23;
        a.r_start = 0.009;
        a.r_end = a.r_start + (radial - 1) * a.dr;
        a.config["polar_domain"]["r_start"] = a.r_start;
        a.config["polar_domain"]["r_end"] = a.r_end;
        a.r_coords.resize(radial);
        for (int i = 0; i < radial; ++i) a.r_coords[i] = a.r_start + i * a.dr;
        a.mu_map.resize(a.ny, a.nx);
        a.jz_map.resize(a.ny, a.nx);
        a.Jz_mag_map.resize(a.ny, a.nx);
    }
    static double check(MagneticFieldAnalyzer& a, bool polar, MagneticFieldAnalyzer::RowMatrix& A) {
        const int n = a.nx * a.ny;
        Eigen::VectorXd x(n), b, R, direct_b, old_b;
        double worst = 0;
        for (int update = 0; update < 3; ++update) {
            // Changing every material coefficient/source simulates slide and
            // rollback invalidation; a cached numeric value fails this test.
            for (int j = 0; j < a.ny; ++j) for (int i = 0; i < a.nx; ++i) {
                a.mu_map(j, i) = 4e-7 * M_PI * (1.1 + ((3*i + 7*j + 11*update) % 29) * 47.0);
                a.jz_map(j, i) = 9e4 * std::sin(0.8*i + 0.3*j + update);
                a.Jz_mag_map(j, i) = 3e4 * std::cos(0.2*i - 0.9*j + update);
            }
            for (int k = 0; k < n; ++k) x[k] = 0.027 * std::sin(0.31*k + update);
            Eigen::SparseMatrix<double> reference;
            if (polar) a.buildMatrixPolarReference(reference, old_b);
            else a.buildMatrixReference(reference, old_b);
            a.buildRowSystem(A, b, polar);
            a.evaluateDiscreteResidual(x, R, direct_b, polar);
            const double scale = reference.norm() * x.norm() + old_b.norm();
            Eigen::SparseMatrix<double> converted = A;
            const double matrix_error = (converted - reference).norm() / std::max(1.0, reference.norm());
            const double residual_error = (R - (reference * x - old_b)).norm() / std::max(1.0, scale);
            const double rhs_error = (b - old_b).norm() / std::max(1.0, scale);
            require(std::isfinite(residual_error) && residual_error <= 1e-11, "direct residual differs from v1.6.2");
            require(matrix_error <= 1e-13 && rhs_error <= 1e-13, "cached assembly differs from v1.6.2");
            require((b - direct_b).norm() <= 1e-13 * std::max(1.0, scale), "residual RHS mismatch");
            worst = std::max(worst, residual_error);
        }
        return worst;
    }
    static void run(MagneticFieldAnalyzer& a) {
        MagneticFieldAnalyzer::RowMatrix A;
        int cases = 0;
        double worst = 0;
        for (bool horizontal : {false, true}) {
            grid(a, false, horizontal);
            for (const std::string left : {"dirichlet", "neumann", "robin", "periodic"})
            for (const std::string bottom : {"dirichlet", "neumann", "robin", "periodic"}) {
                a.bc_left = bc(left); a.bc_right = bc(left);
                a.bc_bottom = bc(bottom); a.bc_top = bc(bottom);
                worst = std::max(worst, check(a, false, A)); ++cases;
            }
            grid(a, true, horizontal);
            for (const std::string radial : {"dirichlet", "neumann", "robin"})
            for (const std::string angular : {"dirichlet", "robin", "periodic"})
            for (bool profile : {false, true})
            for (double sign : {1.0, -1.0}) {
                a.bc_inner = bc(radial, profile ? a.ntheta : 0);
                a.bc_outer = bc(radial, profile ? a.ntheta : 0);
                a.bc_theta_min = bc(angular, profile ? a.nr : 0);
                a.bc_theta_max = bc(angular, profile ? a.nr : 0);
                if (angular == "periodic") a.bc_theta_min.value = a.bc_theta_max.value = sign;
                worst = std::max(worst, check(a, true, A)); ++cases;
            }
            // Axis row is Dirichlet in the supported polar model.
            a.bc_inner = bc("dirichlet", a.ntheta); a.bc_outer = bc("robin", a.ntheta);
            a.bc_theta_min = a.bc_theta_max = bc("periodic");
            for (int i = 0; i < a.nr; ++i) a.r_coords[i] = i * a.dr;
            worst = std::max(worst, check(a, true, A)); ++cases;
            // Same DOF count, different connections: must invalidate cache.
            grid(a, true, horizontal, 12, 8);
            a.bc_inner = a.bc_outer = bc("dirichlet");
            worst = std::max(worst, check(a, true, A)); ++cases;
        }
        std::cout << "stencil cases=" << cases << " updates=" << cases*3
                  << " max_normalized_residual_error=" << worst << '\n';
    }
    static void nonlinearFixture(MagneticFieldAnalyzer& a, bool polar, bool horizontal) {
        grid(a, polar, horizontal);
        a.image = cv::Mat(a.ny, a.nx, CV_8UC3);
        a.material_mu.clear(); a.material_bh_tables.clear(); a.rgb_to_material.clear();
        MagneticFieldAnalyzer::MuValue m;
        m.type = MagneticFieldAnalyzer::MuType::TABLE;
        m.H_table = {0, 10, 100, 400, 1600, 6400, 25600};
        const double B[] = {0, 0.1, 0.55, 1.1, 1.55, 1.8, 2.0};
        m.mu_table.push_back(8000);
        for (size_t k = 1; k < m.H_table.size(); ++k)
            m.mu_table.push_back(B[k] / (4e-7*M_PI*m.H_table[k]));
        a.precomputeMuTableCache(m);
        a.material_mu["iron"] = m;
        a.material_mu["air"] = MagneticFieldAnalyzer::MuValue();
        a.rgb_to_material[0xffffff].name = "iron";
        a.rgb_to_material[0x808080].name = "air";
        a.generateBHTable("iron", m);
        for (int row = 0; row < a.ny; ++row) for (int col = 0; col < a.nx; ++col) {
            const bool iron = (row + 3*col) % 5 != 0;
            a.image.at<cv::Vec3b>(a.ny-1-row, col) = iron ? cv::Vec3b(255,255,255) : cv::Vec3b(128,128,128);
            a.mu_map(row,col) = 4e-7*M_PI * (iron ? 8000 : 1);
            a.jz_map(row,col) = 1e4*std::sin(row + col);
            a.Jz_mag_map(row,col) = 3e4*std::cos(0.31*row + col);
        }
    }
    static Eigen::VectorXd residual(MagneticFieldAnalyzer& a, const Eigen::VectorXd& x, bool polar) {
        a.Az.resize(a.ny, a.nx);
        if (polar) {
            for (int i = 0; i < a.nr; ++i) for (int j = 0; j < a.ntheta; ++j) {
                if (a.r_orientation == "horizontal") a.Az(j,i) = x[i*a.ntheta+j];
                else a.Az(i,j) = x[i*a.ntheta+j];
            }
            a.calculateMagneticFieldPolar();
        } else {
            for (int j = 0; j < a.ny; ++j) for (int i = 0; i < a.nx; ++i) a.Az(j,i) = x[j*a.nx+i];
            a.calculateMagneticField();
        }
        a.calculateHField(); a.updateMuDistribution();
        Eigen::SparseMatrix<double> A;
        Eigen::VectorXd b;
        if (polar) a.buildMatrixPolarReference(A,b); else a.buildMatrixReference(A,b);
        return A*x-b;
    }
    static void derivativeTests(MagneticFieldAnalyzer& a) {
        double worst = 0;
        int directions = 0;
        for (bool polar : {false, true}) for (bool horizontal : {false, true}) {
            nonlinearFixture(a, polar, horizontal);
            for (int boundary = 0; boundary < 4; ++boundary) {
                a.bc_left = bc(boundary == 2 ? "robin" : "dirichlet");
                a.bc_right = bc("dirichlet");
                a.bc_bottom = a.bc_top = bc(boundary == 0 ? "periodic" : "dirichlet");
                a.bc_inner = bc(boundary == 2 ? "robin" : boundary == 3 ? "neumann" : "dirichlet", a.ntheta);
                a.bc_outer = bc("dirichlet", a.ntheta);
                a.bc_theta_min = a.bc_theta_max = bc(boundary < 2 ? "periodic" : "robin", a.nr);
                if (boundary == 1) a.bc_theta_min.value = a.bc_theta_max.value = -1;
                for (double amplitude : {0.0002, 0.003, 0.015}) {
                    const int n = a.nx*a.ny;
                    Eigen::VectorXd x(n);
                    for (int k = 0; k < n; ++k) x[k] = amplitude * (std::sin(0.3*k) + 0.41*std::cos(0.77*k));
                    const auto R = residual(a,x,polar);
                    MagneticFieldAnalyzer::RowMatrix A,J;
                    Eigen::VectorXd b;
                    a.buildRowSystem(A,b,polar);
                    a.buildConsistentTangent(J,x);
                    MagneticFieldAnalyzer::TangentMaterialWorkspace workspace;
                    MagneticFieldAnalyzer::RowMatrix cached;
                    for (int repeat = 0; repeat < 2; ++repeat) {
                        a.buildConsistentTangent(cached,x,&workspace);
                        require((cached-J).norm() <= 1e-13*std::max(1.0,J.norm()),
                                "material workspace changed tangent");
                    }
                    Eigen::SparseMatrix<double> jc = J;
                    Eigen::SparseLU<Eigen::SparseMatrix<double>> lu;
                    lu.compute(jc);
                    require(lu.info() == Eigen::Success, "small tangent factorization failed");
                    const Eigen::VectorXd update = lu.solve(-R);
                    for (int which = 0; which < 4; ++which) {
                        Eigen::VectorXd v = Eigen::VectorXd::Zero(n);
                        if (which == 0) for (int k = 0; k < n; ++k) v[k] = std::cos(0.43*k);
                        if (which == 1) v[polar ? a.ntheta*3 : a.nx*3] = 1; // seam/boundary
                        if (which == 2) v[n/2+3] = 1; // material interface / saturation
                        if (which == 3) v = update; // actual Newton update direction
                        const Eigen::VectorXd jv = J*v;
                        double best = 1e100;
                        for (double epsilon : {1e-4,1e-5,1e-6,1e-7,1e-8}) {
                            const double h = epsilon*std::max(x.norm(),1e-4)/std::max(v.norm(),1e-30);
                            const Eigen::VectorXd rp = residual(a,x+h*v,polar);
                            const Eigen::VectorXd rm = residual(a,x-h*v,polar);
                            const double error = ((rp-rm)/(2*h)-jv).norm()/std::max(jv.norm(),1e-30);
                            best = std::min(best,error);
                        }
                        if (!(std::isfinite(best) && best < 1e-5))
                            std::cerr << "Jv failure polar=" << polar << " horizontal=" << horizontal
                                      << " bc=" << boundary << " amplitude=" << amplitude
                                      << " direction=" << which << " error=" << best << '\n';
                        require(std::isfinite(best) && best < 1e-5, "tangent Jv mismatch");
                        worst = std::max(worst,best); ++directions;
                    }
                    residual(a,x,polar);
                    // Structural reuse after a new iterate changes every mu.
                    a.buildConsistentTangent(J,x);
                }
            }
        }
        std::cout << "tangent directions=" << directions << " max_best_relative_Jv_error=" << worst << '\n';
    }
    static void slidingTangentTests(MagneticFieldAnalyzer& a) {
        double worst = 0;
        int checks = 0;
        for (bool horizontal : {false, true}) for (bool axis : {false, true})
        for (bool anti : {false, true}) {
            nonlinearFixture(a, true, horizontal);
            if (axis) {
                a.r_start = 0;
                a.r_end = (a.nr-1)*a.dr;
                for (int i = 0; i < a.nr; ++i) a.r_coords[i] = i*a.dr;
            }
            a.bc_inner = a.bc_outer = bc("dirichlet");
            a.bc_inner.value = a.bc_outer.value = 0;
            a.bc_theta_min = a.bc_theta_max = bc("periodic");
            a.bc_theta_min.value = a.bc_theta_max.value = anti ? -1 : 1;
            MagneticFieldAnalyzer::SlideRegion slide;
            slide.direction = horizontal ? "vertical" : "horizontal";
            slide.region_start = 0; slide.region_end = a.nr/2;
            slide.pixels_per_step = 3;
            slide.wrap_mode = anti ? "antiperiodic" : "periodic";
            a.transient_config.slides = {slide};
            a.slide_sign_map.release();
            a.rect_slide_states.clear(); a.slide_step_counter = 0;
            const int n = a.nr*a.ntheta;
            Eigen::VectorXd x(n), v(n), b;
            for (int k = 0; k < n; ++k) {
                x[k] = 0.002*(std::sin(0.3*k)+0.41*std::cos(0.77*k));
                v[k] = std::cos(0.43*k);
            }
            MagneticFieldAnalyzer::RowMatrix A, cached;
            const double* storage = nullptr;
            for (int step = 0; step < 4; ++step) {
                if (step) {
                    const auto before = a.image.clone();
                    a.slideImageRegion();
                    require(cv::norm(before, a.image, cv::NORM_INF) > 0,
                            "sliding fixture did not move the material interface");
                }
                // Seed static/nonlinear cells according to the moved image;
                // residual() then refreshes B/H/mu from the candidate state.
                for (int row = 0; row < a.ny; ++row) for (int col = 0; col < a.nx; ++col) {
                    const auto pixel = a.image.at<cv::Vec3b>(a.ny-1-row,col);
                    a.mu_map(row,col) = 4e-7*M_PI*(pixel[0] == 255 ? 8000 : 1);
                }
                residual(a,x,true);
                a.buildRowSystem(A,b,true);
                a.buildConsistentTangent(cached,x);
                // A slide starts a new solve-local material workspace.
                MagneticFieldAnalyzer::TangentMaterialWorkspace workspace;
                MagneticFieldAnalyzer::RowMatrix prepared;
                a.buildConsistentTangent(prepared,x,&workspace);
                require((prepared-cached).norm() <= 1e-13*std::max(1.0,cached.norm()),
                        "material references stale after sliding");
                residual(a,1.03*x,true);
                a.buildConsistentTangent(prepared,1.03*x,&workspace);
                MagneticFieldAnalyzer::RowMatrix changed;
                a.buildConsistentTangent(changed,1.03*x);
                require((prepared-changed).norm() <= 1e-13*std::max(1.0,changed.norm()),
                        "cached chain coefficients stale at a new iterate");
                residual(a,x,true);
                if (!step) storage = cached.valuePtr();
                else require(storage == cached.valuePtr(), "slide rebuilt the fixed tangent graph");
                MagneticFieldAnalyzer::RowMatrix fresh;
                a.buildConsistentTangent(fresh,x);
                require((fresh-cached).norm() <= 1e-13*std::max(1.0,fresh.norm()),
                        "sliding tangent retained stale coefficients");
                const Eigen::VectorXd jv = cached*v;
                double best = 1e100;
                for (double epsilon : {1e-4,1e-5,1e-6,1e-7,1e-8}) {
                    const double h = epsilon*x.norm()/v.norm();
                    const auto rp = residual(a,x+h*v,true);
                    const auto rm = residual(a,x-h*v,true);
                    best = std::min(best, ((rp-rm)/(2*h)-jv).norm()/std::max(jv.norm(),1e-30));
                }
                require(std::isfinite(best) && best < 1e-5, "axis/sliding tangent Jv mismatch");
                worst = std::max(worst,best); ++checks;
            }
        }
        a.transient_config.slides.clear(); a.slide_sign_map.release();
        std::cout << "axis/sliding tangent checks=" << checks << " max_relative_Jv_error=" << worst << '\n';
    }
    static void materialDerivativeTests(MagneticFieldAnalyzer& a) {
        nonlinearFixture(a, false, true);
        auto m = a.material_mu.at("iron");
        double worst = 0;
        for (double H : {1e-7, 0.17, 4.1, 37.0, 210.0, 917.0, 3091.0, 13013.0, 27111.0, 3e6}) {
            const double h = 1e-5 * std::max(H, 1e-5);
            const double fd = (a.evaluateMu(m,H+h)-a.evaluateMu(m,H-h))/(2*h);
            const double d = a.evaluateMuValueDerivative(m,H);
            const double err = std::abs(fd-d)/std::max({std::abs(d),std::abs(fd),1e-6});
            // Very low H involves cancellation in B(H)/H; evaluate its limiting
            // derivative away from the special H<=1e-12 branch separately.
            if (H > 1e-5) { require(err < 1e-5, "PCHIP value derivative mismatch"); worst = std::max(worst,err); }
        }
        // Branch-consistent one-sided derivatives at original-table endpoints.
        for (double H : {m.H_table[1], m.H_table[3], m.H_table.back()}) {
            const double h = 1e-7 * H;
            const double fd = (a.evaluateMu(m,H+h)-a.evaluateMu(m,H))/h;
            const double d = a.evaluateMuValueDerivative(m,H);
            require(std::abs(fd-d) < 1e-4*std::max(std::abs(d),1e-6), "one-sided mu derivative mismatch");
        }
        m.has_dmu_extrapolation = true; m.dmu_r_extrap_const = 123;
        require(a.evaluateMuValueDerivative(m,1e6) == 0, "constant extrapolation must have zero value derivative");
        auto clamp = a.parseMuValue(YAML::Load("[[1,2,3], [0.2,0.2,0.2]]"));
        a.precomputeMuTableCache(clamp);
        require(a.evaluateMuValueDerivative(clamp,1.7) == 0, "clamped table derivative must be zero");
        auto formula = a.parseMuValue(YAML::Load("'1 + 4000/(1 + $H/100)'"));
        for (double H : {0.0,3.7,271.0,13903.0}) {
            const double exact = -40/std::pow(1+H/100,2);
            require(std::abs(a.evaluateMuValueDerivative(formula,H)/exact-1) < 1e-6,
                    "numerical formula derivative mismatch");
        }
        const auto& table = a.material_bh_tables.at("iron");
        for (size_t k : {size_t(3),size_t(111),table.B_values.size()-1}) {
            const double B = table.B_values[k];
            const double h = 1e-8*std::max(B,1e-4);
            const double fd = (a.interpolateH_from_B(table,B+h)-a.interpolateH_from_B(table,B))/h;
            const double d = a.inverseBHDerivative(table,B);
            require(std::abs(fd/d-1) < 1e-5, "one-sided inverse-table derivative mismatch");
        }
        std::cout << "material derivatives max_relative_error=" << worst << '\n';
    }
    static void energyDiagnostic(MagneticFieldAnalyzer& a) {
        nonlinearFixture(a,false,true);
        a.material_bh_tables.clear();
        a.material_mu["iron"] = MagneticFieldAnalyzer::MuValue();
        a.mu_map.setConstant(4e-7*M_PI);
        a.jz_map.setZero(); a.Jz_mag_map.setZero();
        a.bc_left = a.bc_right = a.bc_top = a.bc_bottom = bc("dirichlet");
        a.bc_left.value = a.bc_right.value = a.bc_top.value = a.bc_bottom.value = 0;
        Eigen::VectorXd x(a.nx*a.ny), v = Eigen::VectorXd::Zero(a.nx*a.ny);
        for (int k = 0; k < x.size(); ++k) x[k] = 0.003*std::sin(0.31*k);
        v[a.nx*4+3] = 1;
        const auto R = residual(a,x,false);
        const double h = 1e-7;
        residual(a,x+h*v,false); const double wp = a.computeEnergyObjective();
        residual(a,x-h*v,false); const double wm = a.computeEnergyObjective();
        const double derivative = (wp-wm)/(2*h), residual_derivative = -a.dx*a.dy*R.dot(v);
        std::cout << "energy diagnostic FD=" << derivative << " scaled_negative_R_dot_v="
                  << residual_derivative << " (not assumed equal)\n";
        require(std::isfinite(derivative) && std::isfinite(residual_derivative), "energy diagnostic nonfinite");
    }
    static void environment(const char* name, const char* value) {
#ifdef _WIN32
        _putenv_s(name,value);
#else
        if (*value) setenv(name,value,1); else unsetenv(name);
#endif
    }
    struct Capture {
        std::ostringstream stream;
        std::streambuf* original = std::cout.rdbuf(stream.rdbuf());
        ~Capture() { std::cout.rdbuf(original); }
    };
    static void accelerationTests(MagneticFieldAnalyzer& a) {
        int accepted = 0, rejected = 0;
        for (double amplitude : {0.001,0.01,0.04}) {
            Eigen::MatrixXd reference_Az, reference_mu;
            double reference_residual = 0;
            for (int assembled = 0; assembled < 2; ++assembled) {
                nonlinearFixture(a,true,true);
                a.bc_inner = a.bc_outer = bc("dirichlet");
                a.bc_inner.value = a.bc_outer.value = 0;
                a.bc_theta_min = a.bc_theta_max = bc("periodic");
                a.has_nonlinear_materials = true;
                a.nonlinear_config.max_iterations = 12;
                a.nonlinear_config.tolerance = 1e-8;
                a.nonlinear_config.verbose = true;
                a.nonlinear_config.anderson.enabled = true;
                a.nonlinear_config.anderson.depth = 3;
                a.nonlinear_config.anderson.beta = 1;
                a.nonlinear_config.jacobian_tangent = false;
                a.dd_warm_start_ = true;
                Eigen::VectorXd x(a.nr*a.ntheta);
                for (int k = 0; k < x.size(); ++k) x[k] = amplitude*std::sin(0.4*k);
                residual(a,x,true);
                environment("OMFDM_ASSEMBLED_RESIDUAL", assembled ? "1" : "");
                std::string log;
                { Capture capture; a.solveNonlinearNewtonKrylov(); log = capture.stream.str(); }
                environment("OMFDM_ASSEMBLED_RESIDUAL", "");
                require(a.Az.allFinite() && a.mu_map.allFinite(), "AA exported nonfinite state");
                for (int i = 0; i < a.nr; ++i) for (int j = 0; j < a.ntheta; ++j) x[i*a.ntheta+j] = a.Az(j,i);
                const auto R = residual(a,x,true);
                Eigen::SparseMatrix<double> matrix;
                Eigen::VectorXd b;
                a.buildMatrixPolarReference(matrix,b);
                const double checked = R.norm()/(b.norm()+1e-12);
                require(std::abs(checked-a.last_nonlinear_residual_) < 1e-10*std::max(1.0,checked),
                        "AA/max-iteration rollback residual does not describe exported state");
                if (!assembled) {
                    reference_Az = a.Az; reference_mu = a.mu_map; reference_residual = checked;
                    accepted += log.find("[AA accepted:") != std::string::npos;
                    rejected += log.find("[AA rejected ") != std::string::npos;
                } else {
                    require((reference_Az-a.Az).norm() < 1e-9*std::max(1.0,a.Az.norm()), "AA direct/assembled state differs");
                    require((reference_mu-a.mu_map).norm() < 1e-9*std::max(1.0,a.mu_map.norm()), "AA direct/assembled mu differs");
                    require(std::abs(reference_residual-checked) < 1e-9*std::max(1.0,checked), "AA direct/assembled residual differs");
                }
            }
        }
        require(accepted > 0 && rejected > 0, "AA fixtures must exercise both acceptance and rejection");
        std::cout << "AA acceptance cases=" << accepted << " rejection/rollback cases=" << rejected << '\n';
        a.nonlinear_config.verbose = false;
    }
    static void optimizationTests(MagneticFieldAnalyzer& a) {
        long long field_hits = 0, krylov_hits = 0;
        int cases = 0, ls_failures = 0;
        environment("OMFDM_TANGENT_PRECONDITIONER","tangent-amg");
        for (int scenario = 0; scenario < 8; ++scenario) {
            Eigen::MatrixXd saved_Az, saved_mu;
            double saved_residual = 0;
            int saved_iterations = 0;
            const bool table_valid = scenario != 5;
            for (unsigned mask : {0u,1u,2u,4u,6u,7u,8u,15u}) {
                const bool polar = scenario != 7;
                nonlinearFixture(a,polar,scenario % 2 == 0);
                a.bc_inner = a.bc_outer = a.bc_left = a.bc_right = a.bc_top = a.bc_bottom = bc("dirichlet");
                a.bc_inner.value = a.bc_outer.value = a.bc_left.value = a.bc_right.value = a.bc_top.value = a.bc_bottom.value = 0;
                a.bc_theta_min = a.bc_theta_max = bc("periodic");
                a.bc_theta_min.value = a.bc_theta_max.value = scenario == 1 ? -1 : 1;
                if (!table_valid) a.material_bh_tables.clear();
                a.has_nonlinear_materials = true;
                a.analysis_convergence_ok_ = true;
                a.nonlinear_config = MagneticFieldAnalyzer::NonlinearSolverConfig();
                a.nonlinear_config.max_iterations = scenario == 6 ? 1 : 12;
                a.nonlinear_config.tolerance = 1e-8;
                a.nonlinear_config.verbose = true;
                a.nonlinear_config.jacobian_tangent = true;
                a.nonlinear_config.line_search_energy = scenario < 3;
                a.nonlinear_config.anderson.enabled = scenario == 2 || scenario == 3;
                a.nonlinear_config.anderson.depth = 3;
                if (scenario == 4) {
                    a.nonlinear_config.line_search_adaptive = false;
                    a.nonlinear_config.line_search_alpha_init = 1e6;
                    a.nonlinear_config.line_search_max_trials = 1;
                }
                a.dd_warm_start_ = true;
                Eigen::VectorXd x(a.nx*a.ny);
                for (int k = 0; k < x.size(); ++k) x[k] = 0.003*std::sin(0.4*k);
                residual(a,x,polar);
                a.linear_profile_ = {};
                const auto flag = std::to_string(mask);
                environment("OMFDM_TANGENT_OPTIMIZATIONS",flag.c_str());
                std::string log;
                { Capture capture; a.solveNonlinearNewtonKrylov(); log = capture.stream.str(); }
                require(a.Az.allFinite() && a.mu_map.allFinite(), "optimization exported nonfinite state");
                if (!mask) {
                    saved_Az = a.Az; saved_mu = a.mu_map;
                    saved_residual = a.last_nonlinear_residual_;
                    saved_iterations = a.last_nonlinear_iterations_;
                } else {
                    require((saved_Az-a.Az).norm() <= 1e-10*std::max(1.0,saved_Az.norm()), "optimization changed final Az");
                    require((saved_mu-a.mu_map).norm() <= 1e-10*std::max(1.0,saved_mu.norm()), "optimization changed final mu");
                    require(std::abs(saved_residual-a.last_nonlinear_residual_) <= 1e-9*std::max(1.0,saved_residual), "optimization changed true residual");
                    require(saved_iterations == a.last_nonlinear_iterations_, "optimization changed outer iterations");
                }
                if (!table_valid || !(mask & 8))
                    require(a.linear_profile_.field_reuses == 0, "ineligible field evaluation was skipped");
                field_hits += a.linear_profile_.field_reuses;
                krylov_hits += a.linear_profile_.workspace_reuses;
                ls_failures += log.find("[LS failed,") != std::string::npos;
                ++cases;
            }
        }
        require(field_hits > 0 && krylov_hits > 0, "reuse optimizations were not exercised");
        require(ls_failures > 0, "line-search exhaustion was not exercised");
        environment("OMFDM_TANGENT_OPTIMIZATIONS","16");
        bool threw = false;
        try { omfdm::SolverExperiments::fromEnvironment(); } catch (const std::invalid_argument&) { threw = true; }
        require(threw, "invalid optimization mask accepted");
        environment("OMFDM_TANGENT_OPTIMIZATIONS","");
        environment("OMFDM_TANGENT_PRECONDITIONER","");
        a.nonlinear_config.verbose = false;
        std::cout << "optimization comparisons=" << cases << " field_reuses=" << field_hits
                  << " krylov_reuses=" << krylov_hits << " ls_exhaustions=" << ls_failures << '\n';
    }
    // A failed line search falls back to the fixed-point (polarization)
    // iteration with the constant operator K_FP; Newton resumes once the
    // residual meets the Armijo decrease. A single full-step trial with a
    // strict Armijo constant (each step must cut the residual by 70 %)
    // rejects the Newton steps far from the solution; the run must still
    // reach the plain Newton solution. An exhausted budget must end
    // non-converged with the best evaluated state.
    static void fixedPointTests(MagneticFieldAnalyzer& a) {
        const double mu0 = 4e-7 * M_PI;
        {
            MagneticFieldAnalyzer::MuValue s;
            s.static_value = 37.0;
            require(std::abs(a.fixedPointPermeability(s) - 37.0 * mu0) < 1e-15, "fixed-point mu of a static material");
            nonlinearFixture(a, false, true);
            const double mu_fp = a.fixedPointPermeability(a.material_mu["iron"]);
            // Between the saturated slope (about mu0) and the initial 8000 mu0,
            // and the mid-range of reluctivities lies within a factor 2 of mu0.
            require(mu_fp > mu0 && mu_fp < 2.0 * mu0 + 1e-12, "fixed-point mu of the iron table out of range");
        }
        int cases = 0, steps = 0;
        double worst = 0;
        for (bool polar : {false, true}) for (bool horizontal : {false, true}) {
            auto setup = [&]() {
                nonlinearFixture(a, polar, horizontal);
                a.bc_inner = a.bc_outer = a.bc_left = a.bc_right = a.bc_top = a.bc_bottom = bc("dirichlet");
                a.bc_inner.value = a.bc_outer.value = a.bc_left.value = a.bc_right.value = a.bc_top.value = a.bc_bottom.value = 0;
                a.bc_theta_min = a.bc_theta_max = bc("periodic");
                a.bc_theta_min.value = a.bc_theta_max.value = horizontal ? -1 : 1;
                a.has_nonlinear_materials = true;
                a.dd_warm_start_ = false;
                a.coarsening_enabled = false;
                a.analysis_convergence_ok_ = true;
                a.nonlinear_config = MagneticFieldAnalyzer::NonlinearSolverConfig();
                a.nonlinear_config.max_iterations = 100;
                a.nonlinear_config.tolerance = 1e-9;
                a.nonlinear_config.jacobian_tangent = true;
                a.nonlinear_config.anderson.enabled = false;
                a.jz_map *= 30.0; a.Jz_mag_map *= 30.0;  // into saturation
                a.Az = Eigen::MatrixXd::Zero(a.ny, a.nx);
            };
            setup();
            { Capture capture; a.solveNonlinearNewtonKrylov(); }
            require(a.last_nonlinear_converged_, "fixed-point baseline did not converge");
            const Eigen::MatrixXd reference = a.Az;

            setup();
            a.nonlinear_config.line_search_adaptive = false;
            a.nonlinear_config.line_search_alpha_init = 1.0;
            a.nonlinear_config.line_search_max_trials = 1;
            a.nonlinear_config.line_search_c = 0.7;
            { Capture capture; a.solveNonlinearNewtonKrylov(); }
            require(a.last_nonlinear_converged_, "Newton + fixed-point fallback did not converge");
            const double diff = (a.Az - reference).cwiseAbs().maxCoeff()
                              / std::max(reference.cwiseAbs().maxCoeff(), 1e-30);
            require(diff < 1e-6, "fixed-point fallback reached a different solution");
            worst = std::max(worst, diff);
            steps += a.getLastFixedPointSteps();

            // One outer iteration (fixed-point budget 20 steps): the run ends
            // non-converged, at the iteration limit or with the budget spent.
            setup();
            a.nonlinear_config.max_iterations = 1;
            a.nonlinear_config.tolerance = 1e-14;
            a.nonlinear_config.line_search_adaptive = false;
            a.nonlinear_config.line_search_alpha_init = 1e6;
            a.nonlinear_config.line_search_max_trials = 1;
            { Capture capture; a.solveNonlinearNewtonKrylov(); }
            require(!a.last_nonlinear_converged_ && !a.analysis_convergence_ok_, "exhausted fixed-point budget reported converged");
            require(a.Az.allFinite() && a.mu_map.allFinite() && std::isfinite(a.last_nonlinear_residual_),
                    "exhausted fixed-point budget left a nonfinite state");
            ++cases;
        }
        // Not every grid rejects a Newton step at this Armijo constant.
        require(steps > 0, "fixed-point fallback never used");
        std::cout << "fixed_point cases=" << cases << " steps=" << steps
                  << " max_rel_diff_to_newton=" << worst << '\n';
    }
    static void initializationTests(MagneticFieldAnalyzer& a) {
        environment("NK_PROF", "1");
        environment("OMFDM_TANGENT_OPTIMIZATIONS", "6");
        environment("OMFDM_TANGENT_PRECONDITIONER", "tangent-amg");
        int cases = 0;
        for (bool polar : {false, true}) for (bool horizontal : {false, true}) {
            nonlinearFixture(a, polar, horizontal);
            a.bc_inner = a.bc_outer = a.bc_left = a.bc_right = a.bc_top = a.bc_bottom = bc("dirichlet");
            a.bc_inner.value = a.bc_outer.value = a.bc_left.value = a.bc_right.value = a.bc_top.value = a.bc_bottom.value = 0;
            a.bc_theta_min = a.bc_theta_max = bc("periodic");
            a.bc_theta_min.value = a.bc_theta_max.value = horizontal ? -1 : 1;
            a.has_nonlinear_materials = true;
            a.dd_warm_start_ = false;
            a.coarsening_enabled = false;
            a.nonlinear_config = MagneticFieldAnalyzer::NonlinearSolverConfig();
            a.nonlinear_config.max_iterations = 100;
            a.nonlinear_config.tolerance = 1e-8;
            a.nonlinear_config.jacobian_tangent = true;
            a.nonlinear_config.anderson.enabled = false;
            a.Az = Eigen::MatrixXd::Zero(a.ny,a.nx);
            a.jz_map *= 0.01; a.Jz_mag_map *= 0.01;
            environment("OMFDM_NK_INITIALIZATION", "linear");
            { Capture capture; a.solveNonlinearNewtonKrylov(); }
            require(a.last_nonlinear_converged_, "initialization baseline did not converge");
            const Eigen::MatrixXd reference = a.Az, mu = a.mu_map;
            Eigen::VectorXd seed(a.nx*a.ny);
            for (int row = 0; row < a.ny; ++row) for (int col = 0; col < a.nx; ++col) {
                const int k = polar ? (horizontal ? col*a.ntheta+row : row*a.ntheta+col) : row*a.nx+col;
                seed[k] = reference(row,col);
            }
            for (int scenario = 0; scenario < 5; ++scenario) {
                a.Az = reference; a.mu_map = mu;
                a.previous_solution = seed;
                a.transient_newton_seed_ready_ = scenario != 1;
                if (scenario == 2) a.previous_solution[0] = std::numeric_limits<double>::quiet_NaN();
                if (scenario == 3) a.previous_solution.resize(1);
                const auto tables = a.material_bh_tables;
                if (scenario == 4) a.material_bh_tables.clear();
                environment("OMFDM_NK_INITIALIZATION", "direct");
                std::string log;
                { Capture capture; a.solveNonlinearNewtonKrylov(); log = capture.stream.str(); }
                require(!a.transient_newton_seed_ready_, "one-shot seed flag survived solve");
                require(log.find(scenario == 0 ? "direct_used=1" : "direct_used=0") != std::string::npos,
                        "direct initialization eligibility mismatch");
                require(a.Az.allFinite() && a.mu_map.allFinite(), "initialization exported invalid state");
                if (scenario != 4) {
                    require(a.last_nonlinear_converged_, "initialization trial did not converge");
                    require((a.Az-reference).norm() < 1e-8*std::max(1.0,reference.norm()),
                            "direct initialization changed converged field");
                }
                a.material_bh_tables = tables;
                ++cases;
            }
        }
        environment("OMFDM_NK_INITIALIZATION", "typo");
        a.transient_newton_seed_ready_ = true;
        bool threw = false;
        try { a.solveNonlinearNewtonKrylov(); } catch (const std::invalid_argument&) { threw = true; }
        require(threw && !a.transient_newton_seed_ready_, "invalid mode left seed eligible");
        environment("OMFDM_NK_INITIALIZATION", "");
        environment("OMFDM_TANGENT_OPTIMIZATIONS", "");
        environment("OMFDM_TANGENT_PRECONDITIONER", "");
        environment("NK_PROF", "");
        std::cout << "direct initialization cases=" << cases << " passed\n";
    }
    static void predictionTests(MagneticFieldAnalyzer& a) {
        omfdm::TransientPredictionHistory history;
        require(!history.ready(0,"grid"), "prediction on cold start");
        history.observe(0,true,"grid");
        require(!history.ready(1,"grid"), "prediction with one state");
        history.observe(1,true,"grid");
        require(history.ready(2,"grid"), "two strict states not eligible");
        require(!history.ready(2,"new-grid") && !history.ready(3,"grid"), "incompatible history accepted");
        history.observe(2,false,"grid");
        require(!history.ready(3,"grid"), "failed state retained for prediction");
        history.observe(3,true,"grid");
        require(!history.ready(4,"grid"), "prediction after only one recovered state");
        history.observe(4,true,"grid");
        require(history.ready(5,"grid"), "prediction did not recover");
        history.observe(5,true,"");
        require(!history.ready(6,"grid"), "unsupported motion retained history");
        history = omfdm::TransientPredictionHistory();
        require(!history.ready(6,"grid"), "chunk/restart retained history");

        environment("NK_PROF","1");
        environment("OMFDM_TANGENT_OPTIMIZATIONS","6");
        environment("OMFDM_TANGENT_PRECONDITIONER","tangent-amg");
        int cases = 0;
        for (bool horizontal : {false,true}) for (bool anti : {false,true}) for (bool axis : {false,true}) {
            nonlinearFixture(a,true,horizontal);
            if (axis) {
                a.r_start = 0; a.r_end = (a.nr-1)*a.dr;
                for(int k=0;k<a.nr;++k) a.r_coords[k]=k*a.dr;
            }
            a.bc_inner = a.bc_outer = bc("dirichlet");
            a.bc_inner.value = a.bc_outer.value = 0;
            a.bc_theta_min = a.bc_theta_max = bc("periodic");
            a.bc_theta_min.value = a.bc_theta_max.value = anti ? -1 : 1;
            a.transient_config.enable_sliding = true;
            MagneticFieldAnalyzer::SlideRegion slide;
            slide.direction = horizontal ? "vertical" : "horizontal";
            slide.pixels_per_step = 1; slide.region_end = a.nr/2;
            a.transient_config.slides = {slide};
            const auto key = a.nonlinearPredictionKey();
            require(!key.empty(), "supported polar motion excluded");
            a.transient_config.slides[0].pixels_per_step = 2;
            require(key != a.nonlinearPredictionKey(), "step change not detected");
            a.transient_config.slides[0] = slide;
            a.bc_inner.profile = {0,0.1};
            require(key != a.nonlinearPredictionKey(), "boundary/gauge profile change not detected");
            a.bc_inner.profile.clear();
            a.dr *= 2;
            require(key != a.nonlinearPredictionKey(), "mesh change not detected");
            a.dr /= 2;
            a.transient_config.slides[0].kind = "rectangle";
            require(a.nonlinearPredictionKey().empty(), "variable rectangular motion accepted");
            a.transient_config.slides[0] = slide;
            a.coordinate_system = "cartesian";
            require(a.nonlinearPredictionKey().empty(), "Cartesian motion mislabelled angular");
            a.coordinate_system = "polar";
            a.has_nonlinear_materials = true; a.dd_warm_start_ = false;
            a.coarsening_enabled = false; a.adaptive_mesh_enabled = false;
            a.nonlinear_config = MagneticFieldAnalyzer::NonlinearSolverConfig();
            a.nonlinear_config.max_iterations = 100; a.nonlinear_config.tolerance = 1e-8;
            a.nonlinear_config.jacobian_tangent = true; a.nonlinear_config.anderson.enabled = false;
            a.Az = Eigen::MatrixXd::Zero(a.ny,a.nx);
            a.jz_map *= 0.01; a.Jz_mag_map *= 0.01;
            environment("OMFDM_NK_INITIALIZATION","linear");
            { Capture capture; a.solveNonlinearNewtonKrylov(); }
            require(a.last_nonlinear_converged_, "prediction reference not converged");
            const Eigen::MatrixXd reference = a.Az, mu = a.mu_map;
            Eigen::VectorXd seed(a.nr*a.ntheta);
            for(int i=0;i<a.nr;++i) for(int j=0;j<a.ntheta;++j)
                seed[i*a.ntheta+j] = horizontal ? reference(j,i) : reference(i,j);
            for (int scenario=0;scenario<7;++scenario) {
                a.Az=reference; a.mu_map=mu;
                a.previous_solution=0.9*seed; a.previous_previous_solution=0.8*seed;
                a.transient_newton_seed_ready_=true; a.transient_newton_predictor_ready_=scenario!=2;
                if(scenario==1) a.previous_previous_solution=2.0*seed;
                if(scenario==3) a.previous_previous_solution[0]=std::numeric_limits<double>::quiet_NaN();
                if(scenario==4) a.previous_previous_solution.resize(1);
                if(scenario==5) a.previous_previous_solution.setConstant(std::numeric_limits<double>::max());
                if(scenario==6) a.transient_newton_seed_ready_=false;
                environment("OMFDM_NK_INITIALIZATION","predict");
                std::string log;
                { Capture capture; a.solveNonlinearNewtonKrylov(); log=capture.stream.str(); }
                require(!a.transient_newton_seed_ready_ && !a.transient_newton_predictor_ready_, "prediction flags survived solve");
                require(log.find(scenario==0 ? "prediction_used=1" : "prediction_used=0")!=std::string::npos,
                        "prediction accept/reject mismatch");
                require(a.last_nonlinear_converged_ && a.Az.allFinite() && a.mu_map.allFinite(), "prediction fallback not converged/finite");
                require((a.Az-reference).norm()<1e-8*std::max(1.0,reference.norm()), "prediction changed final field");
                ++cases;
            }
        }
        environment("OMFDM_NK_INITIALIZATION","typo");
        a.transient_newton_seed_ready_=a.transient_newton_predictor_ready_=true;
        bool threw=false;
        try { a.solveNonlinearNewtonKrylov(); } catch(const std::invalid_argument&) { threw=true; }
        require(threw && !a.transient_newton_seed_ready_ && !a.transient_newton_predictor_ready_, "exception retained prediction flags");
        environment("OMFDM_NK_INITIALIZATION",""); environment("NK_PROF","");
        environment("OMFDM_TANGENT_OPTIMIZATIONS",""); environment("OMFDM_TANGENT_PRECONDITIONER","");
        std::cout << "prediction acceptance/fallback cases=" << cases << " passed\n";
    }
    static void innerSolverTests(MagneticFieldAnalyzer& a) {
        MagneticFieldAnalyzer::RowMatrix A(40,40), J(40,40);
        std::vector<Eigen::Triplet<double>> entries;
        for (int k = 0; k < 40; ++k) {
            entries.emplace_back(k,k,3.0);
            if (k > 0) entries.emplace_back(k,k-1,-1.0);
            if (k < 39) entries.emplace_back(k,k+1,-1.0);
        }
        A.setFromTriplets(entries.begin(),entries.end()); J = A;
        for (int k = 0; k < 39; ++k) J.coeffRef(k,k+1) += 0.31;
        J.makeCompressed();
        // Borrowed operator must neither copy nor own the analyzer's CRS.
        // Compare copied and borrowed products, including a numeric refresh.
        {
            const auto view = amgcl::adapter::zero_copy_direct(J.rows(), J.cols(),
                J.outerIndexPtr(), J.innerIndexPtr(), J.valuePtr());
            require(!view->own_data && view->ptr == J.outerIndexPtr() &&
                    view->col == J.innerIndexPtr() && view->val == J.valuePtr(),
                    "Krylov operator is not a borrowed CRS view");
            for (int refresh = 0; refresh < 2; ++refresh) {
                if (refresh) J.valuePtr()[0] += 0.125;
                amgcl::backend::crs<double> copied(J);
                std::vector<double> x(40, 1.0), borrowed(40), reference(40);
                amgcl::backend::spmv(1.0, *view, x, 0.0, borrowed);
                amgcl::backend::spmv(1.0, copied, x, 0.0, reference);
                require(borrowed == reference, "borrowed/copied Krylov product differs");
            }
        }
        const MagneticFieldAnalyzer::RowMatrix saved_J = J;
        Eigen::VectorXd b = Eigen::VectorXd::Ones(40), direction;
        for (const char* candidate : {"secant-amg", "tangent-amg", "tangent-ilut"}) {
            environment("OMFDM_TANGENT_PRECONDITIONER",candidate);
            require(a.solveTangentSystem(J,A,b,1e-6,direction), "FGMRES candidate did not solve small system");
            require((J*direction-b).norm()/b.norm() <= 1e-6, "FGMRES returned invalid direction");
            require((J-saved_J).norm() == 0, "FGMRES mutated borrowed tangent matrix");
        }
        b[3] = std::numeric_limits<double>::quiet_NaN();
        require(!a.solveTangentSystem(J,A,b,1e-6,direction), "nonfinite inner RHS accepted");
        environment("OMFDM_TANGENT_PRECONDITIONER","tangent-amg");
        omfdm::TangentKrylovWorkspace work;
        for (int repeat = 0; repeat < 6; ++repeat) {
            b = repeat == 1 ? Eigen::VectorXd::Zero(40).eval() : Eigen::VectorXd::Constant(40,1.0+repeat).eval();
            J.coeffRef(0,0) += 0.1;
            const double tol = repeat % 2 ? 1e-8 : 1e-4;
            Eigen::VectorXd fresh;
            const auto allocations = a.linear_profile_.workspace_allocations;
            require(a.solveTangentSystem(J,A,b,tol,direction,&work), "reused FGMRES failed");
            require(a.linear_profile_.workspace_allocations == allocations + (repeat == 0), "workspace not reused");
            require(a.solveTangentSystem(J,A,b,tol,fresh), "fresh FGMRES failed");
            require((direction-fresh).norm() < 1e-13*std::max(1.0,fresh.norm()), "FGMRES storage leaked history");
        }
        b[3] = std::numeric_limits<double>::quiet_NaN();
        require(!a.solveTangentSystem(J,A,b,1e-6,direction,&work) && !work.solver && work.x.capacity() == 0,
                "failed FGMRES retained storage");
        b.setOnes();
        require(a.solveTangentSystem(J,A,b,1e-6,direction,&work), "FGMRES did not recover after invalid RHS");
        MagneticFieldAnalyzer::RowMatrix singular = J;
        std::fill(singular.valuePtr(), singular.valuePtr()+singular.nonZeros(), 0.0);
        require(!a.solveTangentSystem(singular,A,b,1e-6,direction,&work) && !work.solver,
                "AMG setup exception retained workspace");
        require(a.solveTangentSystem(J,A,b,1e-6,direction,&work), "FGMRES did not recover after setup failure");
        require(!omfdm::tangentDirectionAccepted(100,1e-9,1e-9,1e-6,true), "iteration-cap direction accepted");
        require(!omfdm::tangentDirectionAccepted(3,1e-9,1e-2,1e-6,true), "false reported convergence accepted");
        require(!omfdm::tangentDirectionAccepted(3,1e-9,1e-9,1e-6,false), "nonfinite direction accepted");
        require(work.prepare(41,1e-4) && work.x.size() == 41, "FGMRES size change not rebuilt");
        work.clear();
        require(!work.solver && work.b.capacity() == 0 && work.x.capacity() == 0, "workspace not released");
        environment("OMFDM_TANGENT_PRECONDITIONER","");
        std::cout << "FGMRES A/B/C and nonfinite rejection passed\n";
    }
    // ---- Review round 3: input validation, polar stencil sides, slides ----
    static std::unique_ptr<MagneticFieldAnalyzer> analyzerFor(const std::filesystem::path& dir, const std::string& name,
                                                              const std::string& yaml, const cv::Mat& image) {
        const auto y = dir / (name + ".yaml"), p = dir / (name + ".png");
        std::ofstream f(y); f << yaml; f.close();
        if (!cv::imwrite(p.string(), image)) throw std::runtime_error("fixture image write failed: " + name);
        return std::make_unique<MagneticFieldAnalyzer>(y.string(), p.string());
    }
    static void requireThrows(const std::function<void()>& fn, const std::string& needle, const char* message) {
        try { fn(); } catch (const std::exception& e) {
            if (std::string(e.what()).find(needle) != std::string::npos) return;
            throw std::runtime_error(std::string(message) + " (wrong error: " + e.what() + ")");
        }
        throw std::runtime_error(std::string(message) + " (no error)");
    }
    static void reviewRound3Tests(MagneticFieldAnalyzer& a, const std::filesystem::path& dir) {
        const cv::Mat white(12, 8, CV_8UC3, cv::Scalar(255,255,255));
        const std::string head = "omp: {threads: 2}\ncoordinate_system: cartesian\nmesh: {dx: 0.001, dy: 0.001}\nexport: {async: false}\n";
        const std::string air = "materials:\n  air: {rgb: [255,255,255], mu_r: 1, jz: 0}\n";
        auto cartBc = [](const std::string& left, const std::string& right) {
            return "boundary_conditions:\n  left: {type: " + left + "}\n  right: {type: " + right +
                   "}\n  bottom: {type: dirichlet}\n  top: {type: dirichlet}\n";
        };
        // Boundary types: a typo or a lone periodic side is an error, not a silent natural side.
        requireThrows([&]{ analyzerFor(dir, "bc_typo", head + air + cartBc("dirichelt", "dirichlet"), white); },
                      "boundary_conditions.left.type 'dirichelt'", "BC type typo accepted");
        requireThrows([&]{ analyzerFor(dir, "bc_half", head + air + cartBc("periodic", "neumann"), white); },
                      "left and right must both be periodic", "lone periodic side accepted");
        const std::string polarHead = "omp: {threads: 2}\ncoordinate_system: polar\nexport: {async: false}\n"
                                      "polar_domain: {r_start: 0.01, r_end: 0.02, theta_range: pi/4}\n";
        requireThrows([&]{ analyzerFor(dir, "bc_inner", polarHead + air +
                          "polar_boundary_conditions:\n  inner: {type: periodic}\n", white); },
                      "polar_boundary_conditions.inner.type 'periodic'", "periodic radial side accepted");
        requireThrows([&]{ analyzerFor(dir, "bc_theta", polarHead + air +
                          "polar_boundary_conditions:\n  theta_min: {type: periodic}\n  theta_max: {type: neumann}\n", white); },
                      "theta_min and theta_max must both be periodic", "lone periodic theta side accepted");
        // A polar robin side divides by beta: beta = 0 (its default) is an error.
        requireThrows([&]{ analyzerFor(dir, "bc_robin0", polarHead + air +
                          "polar_boundary_conditions:\n  outer: {type: robin, alpha: 1}\n", white); },
                      "polar robin side needs beta != 0", "polar robin with beta = 0 accepted");
        // Numbers: expressions are evaluated, text that is not a number is an error.
        {
            cv::Mat img = white.clone();
            img(cv::Rect(2, 3, 3, 4)).setTo(cv::Scalar(255, 0, 0)); // BGR of rgb [0,0,255]
            auto m = analyzerFor(dir, "num_ok", "omp: {threads: 2}\ncoordinate_system: cartesian\nmesh: {dx: 2*0.0005, dy: 0.001}\n"
                "export: {async: false}\nmaterials:\n  air: {rgb: [255,255,255], mu_r: 1, jz: [1.0e6, 2.0e6]}\n"
                "  magnet: {rgb: [0,0,255], mu_r: 1.05, magnetization: {Br: 1.2*0.5, pattern: parallel, angle: 45+45}}\n", img);
            require(std::fabs(m->dx - 0.001) < 1e-15, "mesh.dx expression not evaluated");
            const auto& mc = m->material_magnetization.at("magnet");
            // Remanence: B = Br at H = 0 on the recoil line, so M0 = Br/(mu0*mu_r).
            require(std::fabs(mc.Hc * 4e-7 * M_PI * 1.05 - 0.6) < 1e-12, "magnetization.Br expression not evaluated");
            require(std::fabs(mc.angle_deg - 90.0) < 1e-12, "magnetization.angle expression not evaluated");
            // A static run takes the first value of a jz array (total_steps is 0).
            require(std::fabs(m->jz_map(0, 0) - 1.0e6) < 1e-6, "static jz array did not use its first value");
            // A coercivity is M0 itself; a demagnetisation curve gives Br and the recoil mu_r.
            auto hc = analyzerFor(dir, "num_hc", head + "materials:\n  air: {rgb: [255,255,255], mu_r: 1, jz: 0}\n"
                "  magnet: {rgb: [0,0,255], mu_r: 1.05, magnetization: {Hc: 9.0e5, pattern: parallel}}\n", img);
            require(std::fabs(hc->material_magnetization.at("magnet").Hc - 9.0e5) < 1e-6, "magnetization.Hc changed");
            auto dm = analyzerFor(dir, "num_demag", head + "materials:\n  air: {rgb: [255,255,255], mu_r: 1, jz: 0}\n"
                "  magnet: {rgb: [0,0,255], B-H: [[-9.0e5, 0.0], [0.0, 1.2]], magnetization: {pattern: parallel}}\n", img);
            const double recoil = dm->material_mu.at("magnet").static_value;
            require(recoil > 1.0 && std::fabs(dm->material_magnetization.at("magnet").Hc * 4e-7 * M_PI * recoil - 1.2) < 1e-9,
                    "demagnetisation-curve remanence not on the recoil line");
            requireThrows([&]{ analyzerFor(dir, "num_bad", head + "materials:\n  air: {rgb: [255,255,255], mu_r: 1, jz: 0}\n"
                              "  magnet: {rgb: [0,0,255], mu_r: 1.05, magnetization: {Br: abc, pattern: parallel}}\n", img); },
                          "materials.magnet.magnetization.Br: 'abc'", "non-numeric Br accepted");
        }
        // Transient steps keep the anti-aliased edge pixels of the static setup.
        {
            cv::Mat img = white.clone();
            img(cv::Rect(0, 0, 4, 12)).setTo(cv::Scalar(0, 0, 0));
            img.at<cv::Vec3b>(5, 4) = cv::Vec3b(128, 128, 128);
            auto m = analyzerFor(dir, "aa", head + "materials:\n  air: {rgb: [255,255,255], mu_r: 1, anti_aliasing: true}\n"
                "  iron: {rgb: [0,0,0], mu_r: 1000, anti_aliasing: true}\n", img);
            const double staticMu = m->mu_map(12 - 1 - 5, 4);
            require(staticMu > 1.5 * 4e-7 * M_PI, "fixture: anti-aliased pixel not blended"); // harmonic blend: ~2 mu0
            m->setupMaterialPropertiesForStep(0);
            require(std::fabs(m->mu_map(12 - 1 - 5, 4) - staticMu) <= 1e-12 * staticMu,
                    "transient step dropped the anti-aliased permeability");
        }
        // Polar sector with zero-flux (neumann) theta sides: the stencil stays on the grid, is
        // symmetric, and a theta-uniform source gives a theta-uniform field.
        for (bool horizontal : {true, false}) {
            grid(a, true, horizontal);
            a.bc_inner = a.bc_outer = bc("dirichlet");
            a.bc_inner.value = a.bc_outer.value = 0.0;
            a.bc_theta_min = a.bc_theta_max = bc("neumann");
            a.mu_map.setConstant(4e-7 * M_PI);
            a.jz_map.setConstant(1e6);
            a.Jz_mag_map.setZero();
            MagneticFieldAnalyzer::RowMatrix A; Eigen::VectorXd b;
            a.buildRowSystem(A, b, true);
            const Eigen::SparseMatrix<double> S = A;
            require((S - Eigen::SparseMatrix<double>(S.transpose())).norm() <= 1e-12 * S.norm(),
                    "theta-neumann polar matrix not symmetric");
            Eigen::SparseLU<Eigen::SparseMatrix<double>> lu(S);
            require(lu.info() == Eigen::Success, "theta-neumann polar matrix singular");
            const Eigen::VectorXd x = lu.solve(b);
            double spread = 0.0;
            for (int i = 0; i < a.nr; ++i) {
                const auto ring = x.segment(i * a.ntheta, a.ntheta);
                spread = std::max(spread, ring.maxCoeff() - ring.minCoeff());
            }
            require(x.cwiseAbs().maxCoeff() > 0 && spread <= 1e-10 * x.cwiseAbs().maxCoeff(),
                    "theta-neumann sides are not zero-flux");
        }
        // Path flux linkage in polar: Az at a physical point (x, y) about the origin.
        for (bool horizontal : {true, false}) {
            grid(a, true, horizontal);
            a.theta_offset = 0.1;
            a.Az.resize(a.ny, a.nx);
            for (int ir = 0; ir < a.nr; ++ir) for (int it = 0; it < a.ntheta; ++it)
                (horizontal ? a.Az(it, ir) : a.Az(ir, it)) = ir + 10.0 * it;
            auto azAt = [&](double ia, double ib) {
                const double r = a.r_start + ia * a.dr, th = a.theta_offset + ib * a.dtheta;
                return a.interpolateAz(r * std::cos(th), r * std::sin(th));
            };
            a.bc_theta_min = a.bc_theta_max = bc("dirichlet");
            require(std::fabs(azAt(3.25, 4.5) - 48.25) < 1e-9, "polar path Az interpolation (sector)");
            a.bc_theta_min = a.bc_theta_max = bc("periodic");
            a.bc_theta_min.value = a.bc_theta_max.value = 1.0;
            require(std::fabs(azAt(3.25, a.ntheta + 2.5) - 28.25) < 1e-9, "polar path Az interpolation (periodic)");
            a.bc_theta_min.value = a.bc_theta_max.value = -1.0;
            require(std::fabs(azAt(3.25, a.ntheta + 2.5) + 28.25) < 1e-9, "polar path Az interpolation (antiperiodic)");
            a.theta_offset = 0.0;
        }
        // Metre slide bounds: nearest nodes, both ends included, rows counted from the bottom.
        {
            grid(a, false, true);   // nx = 8, ny = 12
            a.transient_config.enabled = a.transient_config.enable_sliding = true;
            MagneticFieldAnalyzer::SlideRegion rows, cols;
            rows.direction = "horizontal"; rows.region_in_metres = true;
            rows.region_start_m = 0.0; rows.region_end_m = 2 * a.dy;
            cols.direction = "vertical"; cols.region_in_metres = true;
            cols.region_start_m = 1 * a.dx; cols.region_end_m = 3 * a.dx;
            a.transient_config.slides = {rows, cols};
            a.finalizeSlideRegionUnits();
            const auto& r = a.transient_config.slides[0];
            const auto& c = a.transient_config.slides[1];
            require(r.region_start == 9 && r.region_end == 12, "metre row band not mirrored to image rows");
            require(c.region_start == 1 && c.region_end == 4, "metre column band end not inclusive");
            a.transient_config.enabled = false;
        }
        // A periodic band shift beyond the axis length wraps (whole turns change an
        // antiperiodic band's sign).
        for (bool anti : {false, true}) {
            grid(a, false, true);
            cv::Mat img(a.ny, a.nx, CV_8UC3);
            for (int y = 0; y < a.ny; ++y) for (int x = 0; x < a.nx; ++x)
                img.at<cv::Vec3b>(y, x) = cv::Vec3b((uchar)(20 * y), (uchar)(30 * x), 7);
            auto slideBy = [&](int shift, cv::Mat& sign) {
                a.image = img.clone();
                a.slide_sign_map.release();
                a.rect_slide_states.clear(); a.slide_step_counter = 0;
                MagneticFieldAnalyzer::SlideRegion s;
                s.direction = "vertical"; s.region_start = 0; s.region_end = a.nx;
                s.pixels_per_step = shift; s.wrap_mode = anti ? "antiperiodic" : "periodic";
                a.transient_config.slides = {s};
                a.slideImageRegion();
                sign = a.slide_sign_map.clone();
                return a.image.clone();
            };
            cv::Mat s1, sBig;
            const cv::Mat one = slideBy(1, s1), big = slideBy(a.ny + 1, sBig);
            require(cv::norm(one, big, cv::NORM_INF) == 0, "band shift beyond the axis does not wrap");
            cv::Mat s1n; s1.convertTo(s1n, CV_32S, anti ? -1 : 1);
            cv::Mat sBigI; sBig.convertTo(sBigI, CV_32S);
            require(cv::norm(s1n, sBigI, cv::NORM_INF) == 0, "full-turn sign of a wrapped band");
        }
        // Domain decomposition assumes r along the image columns.
        {
            grid(a, true, false);
            requireThrows([&]{ a.solveDomainDecomposition(); }, "r_orientation: horizontal",
                          "domain decomposition accepted r_orientation: vertical");
        }
        std::cout << "review round 3 checks passed\n";
    }

    // A Halbach ring in air has a field of p poles on one side only. With mu_r = 1, P = p/2 and the
    // radii a < b its amplitude is Br*P/(P-1)*(1-(a/b)^(P-1))*(r/a)^(P-1) inside (Br*ln(b/a) for P = 1)
    // and Br*P/(P+1)*(1-(a/b)^(P+1))*(b/r)^(P+1) outside, where the side at R with Az = 0 takes the part
    // (r/R)^(2P) off; M and B point outward at the first pole's middle.
    static void halbachRingTests(const std::filesystem::path& dir) {
        const int nr = 241, nth = 180;
        const double r0 = 0.001, dr = 0.0005, a = 0.02025, b = 0.03025, Br = 1.2;  // the ring's nodes: 0.0205 to 0.03 m
        cv::Mat img(nth, nr, CV_8UC3, cv::Scalar(255, 255, 255));
        for (int i = 0; i < nr; ++i) if (const double r = r0 + i * dr; r > a && r < b) img.col(i).setTo(cv::Scalar(0, 0, 255));
        const auto ring = [&](const std::string& keys, const std::string& more = "", const std::string& domain = "") {
            auto m = analyzerFor(dir, "halbach", "omp: {threads: 2}\ncoordinate_system: polar\nexport: {async: false}\n"
                "polar_domain: {r_start: 0.001, r_end: 0.121, r_orientation: horizontal, theta_range: 2*pi" + domain + "}\n"
                "polar_boundary_conditions:\n  inner: {type: dirichlet, value: 0}\n  outer: {type: dirichlet, value: 0}\n"
                "  theta_min: {type: periodic, value: 1}\n  theta_max: {type: periodic, value: 1}\n"
                "materials:\n  air: {rgb: [255,255,255], mu_r: 1}\n  ring: {rgb: [255,0,0], mu_r: 1, magnetization: "
                "{Br: 1.2, pattern: halbach_continuous, " + keys + "}}\n" + more, img);
            m->solve();
            return m;
        };
        for (const int p : {2, 4, 6}) for (const bool inside : {true, false}) for (const double offset : {0.0, 25.0}) {
            const std::string name = "p = " + std::to_string(p) + (inside ? ", inside" : ", outside");
            const auto m = ring("p: " + std::to_string(p) + ", orientation_offset: " + std::to_string(offset) +
                                (offset > 0 ? ", direction: inward" : "") + (inside ? "" : ", field_side: outside"));
            const double P = p / 2.0, middle = offset * M_PI / 180.0 + M_PI / p;
            // Br of the harmonic n at the radius of node i, positive where it points outward at the first pole's middle
            const auto radial = [&](int i, int n) {
                double s = 0;
                for (int j = 0; j < nth; ++j) s += m->Az(j, i) * std::sin(n * (j * 2 * M_PI / nth - middle));
                return 2.0 / nth * s * n / (r0 + i * dr) * (offset > 0 ? -1 : 1);
            };
            const auto amplitude = [&](int i) {
                double s = 0;
                for (int j = 0; j < nth; ++j) s = std::max(s, std::fabs(m->Az(j, i)));
                return s;
            };
            const int in = 28, out = 78;  // r = 0.015 and 0.04 m
            const double ri = r0 + in * dr, ro = r0 + out * dr, mirror = std::pow(ro / (r0 + (nr - 1) * dr), 2 * P);
            const double want = inside ? Br * (p == 2 ? std::log(b / a) : P / (P - 1) * (1 - std::pow(a / b, P - 1)) * std::pow(ri / a, P - 1))
                                       : Br * P / (P + 1) * (1 - std::pow(a / b, P + 1)) * std::pow(b / ro, P + 1) * (1 - mirror);
            const double got = radial(inside ? in : out, p / 2);
            require(std::fabs(got - want) < 0.01 * want, ("Halbach ring, " + name + ": B = " + std::to_string(got) + " T instead of " + std::to_string(want)).c_str());
            // Nothing but this harmonic, and next to nothing on the other side.
            const double all = amplitude(inside ? in : out) * P / (inside ? ri : ro);
            require(std::fabs(all - want) < 0.01 * want, ("Halbach ring, " + name + ": other harmonics").c_str());
            require(amplitude(inside ? out : in) * P / (inside ? ro : ri) < (0.01 + (inside ? 0.0 : 2 * mirror)) * want, ("Halbach ring, " + name + ": a field on the other side").c_str());
        }
        // The bands of a domain decomposition see the magnets at the model's theta_offset.
        {
            const std::string keys = "p: 4, field_side: outside", offset = ", theta_offset: 0.6";
            const auto whole = ring(keys, "", offset);
            const auto bands = ring(keys, "domain_decomposition: {enabled: true, bands: [[0, 100, 1, 1], [100, 241, 1, 1]], max_outer: 40, tol: 1.0e-5}\n", offset);
            const double error = (bands->Az - whole->Az).cwiseAbs().maxCoeff() / whole->Az.cwiseAbs().maxCoeff();
            require(error < 0.02, ("domain decomposition with theta_offset differs by " + std::to_string(error)).c_str());
        }
        const auto config = [](const std::string& keys) {
            return "coordinate_system: cartesian\nmesh: {dx: 0.001, dy: 0.001}\nexport: {async: false}\nmaterials:\n"
                   "  ring: {rgb: [255,255,255], mu_r: 1, magnetization: {Br: 1, pattern: halbach_continuous, " + keys + "}}\n";
        };
        const cv::Mat white(12, 8, CV_8UC3, cv::Scalar(255, 255, 255));
        requireThrows([&]{ analyzerFor(dir, "halbach_p", config("p: 0"), white); }, "the number of poles, 1 or more", "Halbach array of no poles accepted");
        requireThrows([&]{ analyzerFor(dir, "halbach_side", config("p: 4, field_side: outward"), white); }, "field_side: inside or outside",
                      "unknown field_side accepted");
        std::cout << "Halbach ring checks passed\n";
    }
};

int main(int argc, char** argv) {
    try {
        const auto dir = std::filesystem::path(argc > 1 ? argv[1] : "solver_numerics_fixture");
        std::filesystem::create_directories(dir);
        const auto yaml = dir / "fixture.yaml", png = dir / "fixture.png";
        std::ofstream f(yaml);
        f << "omp: {threads: 2}\ncoordinate_system: cartesian\nmesh: {dx: 0.001, dy: 0.001}\n"
             "boundary_conditions:\n  left: {type: dirichlet, value: 0}\n"
             "  right: {type: dirichlet, value: 0}\n  bottom: {type: dirichlet, value: 0}\n"
             "  top: {type: dirichlet, value: 0}\n"
             "materials:\n  air: {rgb: [255,255,255], mu_r: 1, jz: 0}\nexport: {async: false}\n";
        f.close();
        if (!cv::imwrite(png.string(), cv::Mat(12, 8, CV_8UC3, cv::Scalar(255,255,255))))
            throw std::runtime_error("fixture image write failed");
        MagneticFieldAnalyzer a(yaml.string(), png.string());
        SolverNumericsTest::run(a);
        SolverNumericsTest::derivativeTests(a);
        SolverNumericsTest::slidingTangentTests(a);
        SolverNumericsTest::materialDerivativeTests(a);
        SolverNumericsTest::energyDiagnostic(a);
        SolverNumericsTest::accelerationTests(a);
        SolverNumericsTest::innerSolverTests(a);
        SolverNumericsTest::optimizationTests(a);
        SolverNumericsTest::fixedPointTests(a);
        SolverNumericsTest::initializationTests(a);
        SolverNumericsTest::predictionTests(a);
        SolverNumericsTest::reviewRound3Tests(a, dir);
        SolverNumericsTest::halbachRingTests(dir);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n'; return 1;
    }
}
