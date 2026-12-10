#include "FemEngine.h"
#include "FemConstants.h"

#include <amgcl/adapter/eigen.hpp>
#include <amgcl/amg.hpp>
#include <amgcl/backend/builtin.hpp>
#include <amgcl/coarsening/smoothed_aggregation.hpp>
#include <amgcl/relaxation/spai0.hpp>
#include <amgcl/solver/cg.hpp>

#include "MagneticFieldAnalyzer.h"

#include <Eigen/Sparse>
#include <Eigen/Cholesky>
#include <opencv2/opencv.hpp>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <future>
#include <cmath>
#include <complex>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <queue>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <vector>

AMGCL_USE_EIGEN_VECTORS_WITH_BUILTIN_BACKEND();

namespace omfdm {
namespace fem {

namespace fs = std::filesystem;

namespace {

static std::string engineName(const YAML::Node& c) {
    if (c["solver"] && c["solver"]["engine"]) return c["solver"]["engine"].as<std::string>();
    return "fdm";
}

static bool pointInTri(double px, double py, const FemMesh& m, int ti, double& l0, double& l1, double& l2) {
    const auto& t = m.triangles[ti];
    const auto& a = m.vertices[t.v[0]].p;
    const auto& b = m.vertices[t.v[1]].p;
    const auto& c = m.vertices[t.v[2]].p;
    double denom = (b.y - c.y)*(a.x - c.x) + (c.x - b.x)*(a.y - c.y);
    if (std::fabs(denom) < kDegenerate) return false;
    l0 = ((b.y - c.y)*(px - c.x) + (c.x - b.x)*(py - c.y)) / denom;
    l1 = ((c.y - a.y)*(px - c.x) + (a.x - c.x)*(py - c.y)) / denom;
    l2 = 1.0 - l0 - l1;
    return l0 >= -kBarycentricTolerance && l1 >= -kBarycentricTolerance && l2 >= -kBarycentricTolerance;
}

// The FEM matrices (K, the Newton tangent for a monotone B-H table, K_FP)
// are symmetric, so a sparse LDL^T replaces SparseLU. The solution is
// accepted only if its residual is small; otherwise (an indefinite tangent
// of a non-monotone table) SparseLU solves the system.
using SpMat = Eigen::SparseMatrix<double>;
static bool ldltSolveChecked(Eigen::SimplicialLDLT<SpMat>& ldlt, const SpMat& M,
                             const Eigen::VectorXd& b, Eigen::VectorXd& x) {
    if (ldlt.info() != Eigen::Success) return false;
    x = ldlt.solve(b);
    return ldlt.info() == Eigen::Success && x.allFinite() &&
           (M * x - b).norm() <= kSolveResidualTolerance * std::max(b.norm(), kTinyNorm);
}
static bool luSolve(const SpMat& M, const Eigen::VectorXd& b, Eigen::VectorXd& x) {
    Eigen::SparseLU<SpMat> lu;
    lu.compute(M);
    if (lu.info() != Eigen::Success) return false;
    x = lu.solve(b);
    return lu.info() == Eigen::Success && x.allFinite();
}
static std::string jsonString(const std::string& s) {
    std::string out = "\"";
    for (char ch : s) {
        if (ch == '"' || ch == '\\') { out += '\\'; out += ch; }
        else if ((unsigned char)ch < 0x20) out += ' ';
        else out += ch;
    }
    return out + "\"";
}
static std::string jsonNumber(double v) {
    if (!std::isfinite(v)) return "null";
    std::ostringstream os;
    os.precision(10);
    os << v;
    return os.str();
}

static bool solveSymmetric(const SpMat& M, const Eigen::VectorXd& b, Eigen::VectorXd& x) {
    Eigen::SimplicialLDLT<SpMat> ldlt(M);
    return ldltSolveChecked(ldlt, M, b, x) || luSolve(M, b, x);
}

} // namespace

// Normalise a soft-magnetic B-H table to the form the FEM constitutive law
// assumes: it starts at the origin, B strictly increases and H is
// nondecreasing with H[1] > 0, so nu(|B|) = H/B is finite and positive for
// every |B| >= 0 (including the origin limit and the saturating extension).
// Mirrors the FDM array-format rules (MagneticFieldAnalyzer.cpp):
//   - H[0] > 0          -> implicit (0,0) is prepended;
//   - H[0] == 0, B[0]!=0 -> remanent curve; FDM treats it as a magnet, FEM
//                           rejects it (use `magnetization:` instead);
//   - any H < 0         -> demagnetization curve; rejected in FEM.
bool normalizeBHTable(std::vector<double>& H, std::vector<double>& B,
                      const std::string& name, std::string& err) {
    const double hTol = kBHZeroH, bTol = kBHZeroB;
    if (H.size() < 2 || H.size() != B.size()) {
        err = "FEM_INVALID_BH: material '" + name + "' needs at least two matching H/B points";
        return false;
    }
    for (double h : H) {
        if (h < -hTol) {
            err = "FEM_UNSUPPORTED: material '" + name +
                  "' has a demagnetization B-H curve (H < 0); use 'magnetization' for permanent magnets";
            return false;
        }
    }
    if (H[0] > hTol) {
        if (B[0] <= 0.0) {
            err = "FEM_INVALID_BH: material '" + name + "' has B <= 0 at H > 0";
            return false;
        }
        H.insert(H.begin(), 0.0);
        B.insert(B.begin(), 0.0);
    } else if (std::fabs(B[0]) > bTol) {
        err = "FEM_UNSUPPORTED: material '" + name +
              "' B-H curve has remanence (B != 0 at H = 0); use 'magnetization' for permanent magnets";
        return false;
    }
    H[0] = 0.0;
    B[0] = 0.0;
    for (size_t k = 1; k < B.size(); ++k) {
        if (B[k] <= B[k-1] || H[k] < H[k-1]) {
            err = "FEM_INVALID_BH: material '" + name + "' requires strictly increasing B and nondecreasing H";
            return false;
        }
    }
    if (H[1] <= hTol) {
        err = "FEM_INVALID_BH: material '" + name + "' has zero initial reluctivity (H[1] must be > 0)";
        return false;
    }
    return true;
}

namespace {

static int findTri(const FemMesh& m, double px, double py) {
    for (int i = 0; i < (int)m.triangles.size(); ++i) {
        double l0,l1,l2;
        if (pointInTri(px,py,m,i,l0,l1,l2)) return i;
    }
    return -1;
}

static YAML::Node mergeYaml(const YAML::Node& base, const YAML::Node& over) {
    if (!base.IsDefined()) return YAML::Clone(over);
    if (!over.IsDefined()) return YAML::Clone(base);
    if (base.IsMap() && over.IsMap()) {
        YAML::Node out = YAML::Clone(base);
        for (auto it = over.begin(); it != over.end(); ++it) {
            const std::string key = it->first.as<std::string>();
            out[key] = mergeYaml(base[key], it->second);
        }
        return out;
    }
    return YAML::Clone(over);
}

// A number, or an expression of numbers as the FDM model reads one (its
// $variables are already expanded in the configuration the FEM reads).
static bool readFiniteDouble(const YAML::Node& n, double& value) {
    if (!n.IsDefined() || !n.IsScalar()) return false;
    double v = 0.0;
    if (!MagneticFieldAnalyzer::evaluateNumberText(n.Scalar(), v)) return false;
    value = v;
    return true;
}

// A numeric setting: the fallback when absent, else a number or an expression
// of numbers (as the FDM model reads it); other text is an error, never a
// silent default.
static double configNumber(const YAML::Node& n, double fallback, const std::string& key) {
    if (!n.IsDefined() || n.IsNull()) return fallback;
    double v = 0.0;
    if (readFiniteDouble(n, v)) return v;
    throw std::runtime_error(key + ": '" + (n.IsScalar() ? n.Scalar() : std::string("<not a scalar>")) +
                             "' is not a number or an expression of numbers");
}

// ofstream reports failures only through its state: check before declaring an
// output written.
static void closeChecked(std::ofstream& out, const fs::path& path) {
    const bool opened = out.is_open();
    out.close();
    if (!opened || out.fail()) throw std::runtime_error("cannot write " + path.string());
}

static void writeImageChecked(const std::string& path, const cv::Mat& image) {
    if (!cv::imwrite(path, image)) throw std::runtime_error("cannot write " + path);
}

static double polygonSignedArea(const std::vector<Point2D>& points) {
    double area = 0.0;
    if (points.size() < 3) return 0.0;
    for (size_t i = 0; i < points.size(); ++i) {
        const auto& a = points[i];
        const auto& b = points[(i + 1) % points.size()];
        area += a.x * b.y - b.x * a.y;
    }
    return 0.5 * area;
}

static void triangleGradients(const Point2D& p0, const Point2D& p1, const Point2D& p2,
                              double g[3][2], double& area, double& signedArea) {
    signedArea = 0.5 * ((p1.x - p0.x) * (p2.y - p0.y) -
                        (p2.x - p0.x) * (p1.y - p0.y));
    area = std::fabs(signedArea);
    if (area < kDegenerate) {
        for (int i = 0; i < 3; ++i) { g[i][0] = 0.0; g[i][1] = 0.0; }
        return;
    }
    const double inv2A = 1.0 / (2.0 * signedArea);
    g[0][0] = (p1.y - p2.y) * inv2A; g[0][1] = (p2.x - p1.x) * inv2A;
    g[1][0] = (p2.y - p0.y) * inv2A; g[1][1] = (p0.x - p2.x) * inv2A;
    g[2][0] = (p0.y - p1.y) * inv2A; g[2][1] = (p1.x - p0.x) * inv2A;
}

// Flux density of the P1 potential on one element, B = curl(Az ez) =
// (dAz/dy, -dAz/dx), from the shape-function gradients g.
static void elementFluxDensity(const Eigen::VectorXd& A, const int v[3], const double g[3][2],
                               double& Bx, double& By) {
    Bx = 0.0; By = 0.0;
    for (int a = 0; a < 3; ++a) {
        Bx += A[v[a]] * g[a][1];
        By += -A[v[a]] * g[a][0];
    }
}

} // anon

FemEngine::FemEngine(const std::string& configPath, const std::string& imagePath)
    : configPath_(configPath), imagePath_(imagePath) {}

FemEngine::~FemEngine() = default;

// Permeability law of a material from the model: constant mu_r, or the B-H
// curve the FDM evaluates (formula or table mu_r(|H|), B-H formula), sampled
// densely so that the FEM's piecewise-linear B-H follows the FDM's curve.
bool FemEngine::modelPermeability(MatData& md, std::string& err) {
    using MFA = MagneticFieldAnalyzer;
    const MFA::MuValue* mv = model_->modelMu(md.name);
    if (!mv) return true; // the constant mu_r read from the configuration
    if (mv->type == MFA::MuType::STATIC) {
        md.mu_r = mv->static_value > 0.0 ? mv->static_value : 1.0;
        return true;
    }
    std::vector<double> H;
    const double hMax = std::max(kBHSampleMaxH, mv->H_table.empty() ? 0.0 : 10.0 * mv->H_table.back());
    for (int k = 0; k <= kBHSamples; ++k)
        H.push_back(kBHSampleMinH * std::pow(hMax / kBHSampleMinH, k / double(kBHSamples)));
    for (double h : mv->H_table) if (h > 0.0) H.push_back(h);
    std::sort(H.begin(), H.end());
    H.erase(std::unique(H.begin(), H.end(), [](double a, double b) { return std::fabs(a - b) <= kConstantLawTolerance * b; }), H.end());
    std::vector<double> B;
    double muMin = std::numeric_limits<double>::infinity(), muMax = 0.0;
    for (double h : H) {
        const double mr = model_->evaluateMu(*mv, h);
        if (!std::isfinite(mr) || mr <= 0.0) {
            err = "FEM_INVALID_BH: material '" + md.name + "' has a non-finite or non-positive mu_r";
            return false;
        }
        muMin = std::min(muMin, mr); muMax = std::max(muMax, mr);
        B.push_back(kMu0 * mr * h);
    }
    if (muMax - muMin <= kConstantLawTolerance * muMax) { md.mu_r = muMax; return true; } // H-independent
    // The FDM's own |H|(|B|) table: the same points and straight segments
    // as the FDM's interpolation (PCHIP B(H) of a mu_r or B-H table).
    if (const MFA::BHTable* t = model_->modelBHTable(md.name)) {
        md.bhH = t->H_values; md.bhB = t->B_values;
        return normalizeBHTable(md.bhH, md.bhB, md.name, err);
    }
    md.bhH = H; md.bhB = B;
    return normalizeBHTable(md.bhH, md.bhB, md.name, err);
}

bool FemEngine::parseConfig(std::string& err) {
    try { config_ = YAML::LoadFile(configPath_); }
    catch (const std::exception& e) { err = std::string("config load failed: ") + e.what(); return false; }
    // The FDM model of the same configuration: user variables are expanded
    // in its copy of the configuration, and it evaluates jz formulas,
    // permeability laws, magnetization patterns and transient slides
    // exactly as the FDM does. Without it only constant properties work.
    model_.reset();
    try {
        model_ = std::make_unique<MagneticFieldAnalyzer>(configPath_, imagePath_);
        config_ = YAML::Clone(model_->modelConfig());
    } catch (const std::exception& e) {
        model_.reset();
        std::cerr << "[WARNING] FEM: the configuration model could not be built (" << e.what()
                  << "); variables, formulas, magnetization patterns and transient analysis are unavailable" << std::endl;
    }

    // mesh
    nx_ = 0; ny_ = 0; dx_ = 1.0; dy_ = 1.0;
    if (config_["mesh"]) {
        dx_ = configNumber(config_["mesh"]["dx"], dx_, "mesh.dx");
        dy_ = configNumber(config_["mesh"]["dy"], dy_, "mesh.dy");
    }
    if (!std::isfinite(dx_) || !std::isfinite(dy_) || dx_ <= 0.0 || dy_ <= 0.0) {
        err = "FEM_UNSUPPORTED: mesh dx/dy must be finite and positive";
        return false;
    }

    // materials (presets and numeric properties follow the FDM configuration contract)
    matData_.clear();
    std::map<std::string, YAML::Node> presets;
    if (config_["material_presets"]) {
        for (auto it = config_["material_presets"].begin(); it != config_["material_presets"].end(); ++it)
            presets[it->first.as<std::string>()] = it->second;
    }
    if (config_["materials"]) {
        for (auto it = config_["materials"].begin(); it != config_["materials"].end(); ++it) {
            MatData md;
            md.name = it->first.as<std::string>();
            YAML::Node props = it->second;
            if (props["preset"]) {
                const std::string presetName = props["preset"].as<std::string>();
                auto pit = presets.find(presetName);
                if (pit == presets.end()) {
                    err = "FEM_UNSUPPORTED: unknown material preset '" + presetName + "'";
                    return false;
                }
                props = mergeYaml(pit->second, props);
            }
            if (props["rgb"]) {
                const YAML::Node& r = props["rgb"];
                if (!r.IsSequence() || r.size() < 3) {
                    err = "FEM_UNSUPPORTED: material '" + md.name + "' rgb must contain three values";
                    return false;
                }
                double vr = 0, vg = 0, vb = 0;
                if (!readFiniteDouble(r[0], vr) || !readFiniteDouble(r[1], vg) || !readFiniteDouble(r[2], vb) ||
                    vr < 0 || vr > 255 || vg < 0 || vg > 255 || vb < 0 || vb > 255) {
                    err = "FEM_UNSUPPORTED: material '" + md.name + "' has invalid rgb";
                    return false;
                }
                md.rgb = {(uint8_t)std::lround(vr), (uint8_t)std::lround(vg), (uint8_t)std::lround(vb)};
            }
            // Formula and table mu_r come from the model (below).
            const bool muLaw = props["mu_r"] && !readFiniteDouble(props["mu_r"], md.mu_r);
            if (muLaw && !model_) {
                err = "FEM_UNSUPPORTED: formula mu_r is not supported for material '" + md.name + "'";
                return false;
            }
            if (props["jz"] && !readFiniteDouble(props["jz"], md.jz)) {
                if (!model_) {
                    err = "FEM_UNSUPPORTED: formula jz is not supported for material '" + md.name + "'";
                    return false;
                }
                md.jzOfStep = true;
                md.jz = model_->modelMaterialJz(md.name, 0);
                if (!std::isfinite(md.jz)) {
                    err = "FEM_UNSUPPORTED: jz of material '" + md.name + "' is not finite at step 1";
                    return false;
                }
            }
            if (md.mu_r <= 0.0) md.mu_r = 1.0;
            if (!model_ && (props["anti_aliasing"].as<bool>(false) || props["antialias"].as<bool>(false)))
                std::cerr << "[WARNING] FEM: anti_aliasing of material '" << md.name
                          << "' is ignored; pixels are classified by exact RGB" << std::endl;
            if (props["calc_force"]) md.calcForce = props["calc_force"].as<bool>(false);
            if (props["fem_max_spacing"] &&
                (!readFiniteDouble(props["fem_max_spacing"], md.femMaxSpacing) || !(md.femMaxSpacing > 0.0))) {
                err = "FEM_UNSUPPORTED: materials." + md.name + ".fem_max_spacing must be a positive length [m]";
                return false;
            }
            // A B-H curve with remanence is a magnet in the model: its
            // recoil permeability and magnetization come from there.
            const bool modelMagnet = model_ && model_->modelMagnetized(md.name);
            // With the model every B-H curve comes from there (below).
            if (props["B-H"] && !model_) {
                const YAML::Node& bh = props["B-H"];
                if (!bh.IsSequence() || bh.size() != 2 || !bh[0].IsSequence() || !bh[1].IsSequence()) {
                    err = "FEM_INVALID_BH: material '" + md.name + "' must use [[H,...],[B,...]]";
                    return false;
                }
                for (auto v : bh[0]) {
                    double x = 0.0;
                    if (!readFiniteDouble(v, x)) { err = "FEM_INVALID_BH: non-finite H value"; return false; }
                    md.bhH.push_back(x);
                }
                for (auto v : bh[1]) {
                    double x = 0.0;
                    if (!readFiniteDouble(v, x)) { err = "FEM_INVALID_BH: non-finite B value"; return false; }
                    md.bhB.push_back(x);
                }
                if (md.bhH.size() < 2 || md.bhH.size() != md.bhB.size()) {
                    err = "FEM_INVALID_BH: material '" + md.name + "' needs at least two matching H/B points";
                    return false;
                }
                if (!normalizeBHTable(md.bhH, md.bhB, md.name, err)) return false;
            }
            // mu_r and B-H laws (constant, formula or table) follow the model.
            if (model_ && !modelPermeability(md, err)) return false;
            if (props["magnetization"] || modelMagnet) {
                const YAML::Node mg = props["magnetization"] ? props["magnetization"] : YAML::Node(YAML::NodeType::Map);
                const std::string pattern = mg["pattern"] ? mg["pattern"].as<std::string>() : "parallel";
                if (model_) {
                    // Any pattern: the model's magnetization grid, sampled
                    // per element (computeElementMagnetization).
                    md.hasMagnetization = model_->modelMagnetized(md.name);
                    if (pattern == "parallel" && (mg["Br"] || mg["Hc"])) {
                        if (mg["Br"]) { if (readFiniteDouble(mg["Br"], md.Br)) md.Br /= md.recoilMuR(); }
                        else if (readFiniteDouble(mg["Hc"], md.Br)) md.Br *= kMu0;
                        double angleDeg = 0.0;
                        if (mg["angle"]) readFiniteDouble(mg["angle"], angleDeg);
                        md.magAngle = angleDeg * M_PI / 180.0;
                    }
                    matData_.push_back(md);
                    continue;
                }
                if (pattern != "parallel") {
                    err = "FEM_UNSUPPORTED: magnetization pattern '" + pattern + "' is not supported";
                    return false;
                }
                md.hasMagnetization = true;
                if (mg["Br"]) {
                    if (!readFiniteDouble(mg["Br"], md.Br)) { err = "FEM_UNSUPPORTED: invalid magnetization Br"; return false; }
                    md.Br /= md.recoilMuR();
                } else if (mg["Hc"]) {
                    double hc = 0.0;
                    if (!readFiniteDouble(mg["Hc"], hc)) { err = "FEM_UNSUPPORTED: invalid magnetization Hc"; return false; }
                    md.Br = hc * kMu0;
                }
                double angleDeg = 0.0;
                if (mg["angle"] && !readFiniteDouble(mg["angle"], angleDeg)) {
                    err = "FEM_UNSUPPORTED: invalid magnetization angle";
                    return false;
                }
                md.magAngle = angleDeg * M_PI / 180.0;
            }
            matData_.push_back(md);
        }
    }
    // ensure at least air
    if (matData_.empty()) { MatData md; md.name = "air"; matData_.push_back(md); }

    // mesh opts
    meshOpts_ = MeshBuildOptions();
    meshOpts_.gapLayers = kDefaultGapLayers;
    if (!setupPolar(err)) return false;
    if (config_["solver"] && config_["solver"]["fem"] && config_["solver"]["fem"]["mesh"]) {
        const auto& mm = config_["solver"]["fem"]["mesh"];
        meshOpts_.boundaryTolerance = configNumber(mm["boundary_tolerance"], meshOpts_.boundaryTolerance, "solver.fem.mesh.boundary_tolerance");
        meshOpts_.minSpacing = configNumber(mm["min_spacing"], meshOpts_.minSpacing, "solver.fem.mesh.min_spacing");
        meshOpts_.maxSpacing = configNumber(mm["max_spacing"], meshOpts_.maxSpacing, "solver.fem.mesh.max_spacing");
        meshOpts_.minAngleDeg = configNumber(mm["min_angle_deg"], meshOpts_.minAngleDeg, "solver.fem.mesh.min_angle_deg");
        if (mm["max_nodes"]) meshOpts_.maxNodes = mm["max_nodes"].as<int>();
        if (mm["max_growth_ratio"]) {
            meshOpts_.maxGrowthRatio = configNumber(mm["max_growth_ratio"], 0.0, "solver.fem.mesh.max_growth_ratio");
            if (!(meshOpts_.maxGrowthRatio > 1.0)) {
                err = "FEM_UNSUPPORTED: solver.fem.mesh.max_growth_ratio must be greater than 1 (e.g. 1.3)";
                return false;
            }
        }
        if (mm["gap_layers"]) meshOpts_.gapLayers = mm["gap_layers"].as<int>();
        if (mm["boundary_attraction"])
            std::cerr << "[WARNING] FEM: solver.fem.mesh.boundary_attraction has no effect; "
                         "max_growth_ratio grades the mesh from the interfaces" << std::endl;
    }
    // NaN passes every range comparison below, so reject non-finite values first.
    for (double v : {meshOpts_.boundaryTolerance, meshOpts_.minSpacing, meshOpts_.maxSpacing,
                     meshOpts_.minAngleDeg, meshOpts_.maxGrowthRatio}) {
        if (!std::isfinite(v)) { err = "FEM_UNSUPPORTED: invalid FEM mesh/refinement parameters (not finite)"; return false; }
    }
    if (meshOpts_.minSpacing <= 0) meshOpts_.minSpacing = kDefaultMinSpacingPx * dx_;
    if (meshOpts_.maxSpacing <= 0) meshOpts_.maxSpacing = kDefaultMaxSpacingPx * dx_;
    if (meshOpts_.boundaryTolerance <= 0) meshOpts_.boundaryTolerance = kDefaultBoundaryTolerancePx * std::min(dx_, dy_);

    // Transient analysis: the model slides the image and evaluates the
    // sources of every step.
    transient_ = false;
    totalSteps_ = 1;
    if (config_["transient"] && config_["transient"]["enabled"]) {
        bool en = false;
        try { en = config_["transient"]["enabled"].as<bool>(); } catch (...) {}
        if (en && !model_) {
            err = "FEM_UNSUPPORTED: transient analysis needs the configuration model, which could not be built";
            return false;
        }
        if (en) {
            transient_ = model_->modelTransient();
            totalSteps_ = std::max(1, model_->modelTotalSteps());
        }
    }
    exportFields_.clear();
    if (model_) exportFields_ = model_->modelExportFields();
    baseMaterials_ = matData_.size();
    if (config_["domain_decomposition"] && config_["domain_decomposition"]["enabled"]) {
        bool en = false;
        try { en = config_["domain_decomposition"]["enabled"].as<bool>(); } catch (...) {}
        // The FDM's domain decomposition is an accuracy mode of its grid;
        // the FEM solves the whole domain on its own mesh.
        if (en) std::cerr << "[WARNING] FEM: domain_decomposition is an FDM solution mode; the FEM solves "
                             "the whole domain on its adaptive mesh and ignores it" << std::endl;
    }
    if (config_["boundary_conditions"]) {
        const auto& bc = config_["boundary_conditions"];
        for (const char* side : {"left", "right", "bottom", "top"}) {
            if (!bc[side]) continue;
            const std::string type = bc[side]["type"] ? bc[side]["type"].as<std::string>() : "dirichlet";
            if (type != "dirichlet" && type != "neumann" && type != "robin" && type != "periodic") {
                err = std::string("FEM_UNSUPPORTED: unknown boundary condition '") + type + "'";
                return false;
            }
            if (type == "dirichlet" && bc[side]["value"]) {
                double value = 0.0;
                if (!readFiniteDouble(bc[side]["value"], value)) { err = "FEM_UNSUPPORTED: invalid Dirichlet value"; return false; }
            }
            if (type == "periodic" && bc[side]["value"]) {
                double value = 0.0;
                if (!readFiniteDouble(bc[side]["value"], value)) { err = "FEM_UNSUPPORTED: invalid periodic value"; return false; }
            }
            if (type == "robin") {
                // Missing parameters take the FDM defaults (alpha 1, beta 0, gamma 0).
                double alpha = 1.0, beta = 0.0, gamma = 0.0;
                auto given = [&](const char* k, double& v) { return !bc[side][k] || readFiniteDouble(bc[side][k], v); };
                if (!given("alpha", alpha) || !given("beta", beta) || !given("gamma", gamma) ||
                    std::fabs(beta) < kDegenerate) {
                    err = "FEM_UNSUPPORTED: robin requires finite alpha, beta, gamma (defaults 1, 0, 0) with beta != 0";
                    return false;
                }
            }
        }
    }
    if (config_["boundary_conditions"]) {
        const auto& bc = config_["boundary_conditions"];
        auto periodic = [&](const char* side) {
            return bc[side] && bc[side]["type"] && bc[side]["type"].as<std::string>() == "periodic";
        };
        if (periodic("left") != periodic("right") || periodic("bottom") != periodic("top")) {
            err = "FEM_UNSUPPORTED: periodic must be set on both opposite sides (left/right or bottom/top)";
            return false;
        }
        meshOpts_.periodicX = periodic("left");
        meshOpts_.periodicY = periodic("bottom");
    }
    parseNonlinearConfig();
    meshOnly_ = false;
    if (config_["solver"] && config_["solver"]["fem"] && config_["solver"]["fem"]["mesh_only"])
        meshOnly_ = config_["solver"]["fem"]["mesh_only"].as<bool>();
    // refinement config
    refinementEnabled_ = false; refinementMaxRounds_ = kDefaultRefinementRounds;
    refinementTheta_ = kDefaultRefinementTheta; refinementTarget_ = kDefaultRefinementTarget;
    forceRefinement_ = forceRefinementAuto_ = false; forceTolerance_ = kDefaultForceTolerance;
    bool refinementGiven = false, roundsGiven = false;
    if (config_["solver"] && config_["solver"]["fem"] && config_["solver"]["fem"]["refinement"]) {
        const auto& r = config_["solver"]["fem"]["refinement"];
        if (r["enabled"]) { refinementEnabled_ = r["enabled"].as<bool>(); refinementGiven = true; }
        if (r["max_rounds"]) { refinementMaxRounds_ = r["max_rounds"].as<int>(); roundsGiven = true; }
        refinementTheta_ = configNumber(r["theta"], refinementTheta_, "solver.fem.refinement.theta");
        refinementTarget_ = configNumber(r["target_relative_error"], refinementTarget_, "solver.fem.refinement.target_relative_error");
        if (r["force_tolerance"]) { forceTolerance_ = configNumber(r["force_tolerance"], forceTolerance_, "solver.fem.refinement.force_tolerance"); forceRefinement_ = true; }
    }
    // A calc_force body (a source or a nonunit permeability) refines the mesh
    // for its force unless the configuration decides on refinement itself,
    // or the forces are not written (export_fields without Forces).
    bool anyForce = false;
    for (const auto& md : matData_) anyForce = anyForce || (md.calcForce && md.isBody());
    if (!exportEnabled("Forces")) anyForce = false;
    if (!anyForce) forceRefinement_ = false;
    if (anyForce && !refinementGiven) {
        refinementEnabled_ = true;
        forceRefinement_ = forceRefinementAuto_ = true;
        if (!roundsGiven) refinementMaxRounds_ = kDefaultForceRefinementRounds;
    }
    for (double v : {nonlinearTol_, relaxation_, lineSearchC_, lineSearchRho_}) {
        if (!std::isfinite(v)) { err = "FEM_UNSUPPORTED: invalid nonlinear solver parameters (not finite)"; return false; }
    }
    if (!std::isfinite(refinementTheta_) || !std::isfinite(refinementTarget_) || !std::isfinite(forceTolerance_)) {
        err = "FEM_UNSUPPORTED: invalid FEM mesh/refinement parameters (not finite)";
        return false;
    }
    if (nonlinearMaxIter_ < 1 || nonlinearTol_ <= 0.0 || lineSearchMax_ < 1 ||
        lineSearchC_ <= 0.0 || lineSearchC_ >= 1.0 ||
        lineSearchRho_ <= 0.0 || lineSearchRho_ >= 1.0 || relaxation_ <= 0.0 || relaxation_ > 1.0) {
        err = "FEM_UNSUPPORTED: invalid nonlinear solver parameters";
        return false;
    }
    // FEM always uses the exact element tangent. `secant` (the FDM
    // default) is accepted for shared configs but has no FEM meaning.
    if (jacobianMode_ == "secant") {
        std::cerr << "[WARNING] FEM: nonlinear_solver.jacobian 'secant' is not meaningful for FEM; "
                     "using the element tangent (Newton)" << std::endl;
        jacobianMode_ = "tangent";
    } else if (jacobianMode_ != "tangent") {
        err = "FEM_UNSUPPORTED: nonlinear_solver.jacobian '" + jacobianMode_ + "' (expected tangent or secant)";
        return false;
    }
    if (refinementMaxRounds_ < 0 || refinementTheta_ <= 0.0 || refinementTheta_ > 1.0 || refinementTarget_ < 0.0 ||
        forceTolerance_ <= 0.0 ||
        meshOpts_.maxNodes < 3 || meshOpts_.minAngleDeg < 0.0 ||
        (meshOpts_.maxGrowthRatio != 0.0 && !(meshOpts_.maxGrowthRatio > 1.0)) ||
        meshOpts_.maxSpacing < meshOpts_.minSpacing ||
        meshOpts_.gapLayers < 0 || meshOpts_.gapLayers > kMaxGapLayers) {
        err = "FEM_UNSUPPORTED: invalid FEM mesh/refinement parameters";
        return false;
    }
    for (const auto& md : matData_)
        if (md.femMaxSpacing > 0.0 && md.femMaxSpacing < meshOpts_.minSpacing) {
            std::ostringstream os;
            os << "FEM_UNSUPPORTED: materials." << md.name << ".fem_max_spacing " << md.femMaxSpacing
               << " m is below solver.fem.mesh.min_spacing " << meshOpts_.minSpacing << " m";
            err = os.str();
            return false;
        }
    if (meshOpts_.minAngleDeg > kMaxMinAngleGateDeg) {
        // Above ~32 deg the Ruppert refinement does not terminate before
        // max_nodes; reject early instead of failing with FEM_MESH_TOO_LARGE.
        std::ostringstream os;
        os << "FEM_UNSUPPORTED: solver.fem.mesh.min_angle_deg " << meshOpts_.minAngleDeg
           << " exceeds the supported maximum " << kMaxMinAngleGateDeg << " deg";
        err = os.str();
        return false;
    }
    return true;
}

bool FemEngine::setupPolar(std::string& err) {
    meshOpts_.polar = PolarLattice();
    const std::string coord = config_["coordinate_system"] ? config_["coordinate_system"].as<std::string>() : "cartesian";
    if (coord == "cartesian") return true;
    if (coord != "polar") { err = "FEM_UNSUPPORTED: coordinate_system '" + coord + "'"; return false; }
    if (!model_ || !model_->modelPolar()) {
        err = "FEM_UNSUPPORTED: polar coordinates need the configuration model, which could not be built";
        return false;
    }
    double rStart = 0.0, rEnd = 0.0, dr = 0.0, dtheta = 0.0, range = 0.0, offset = 0.0;
    bool rOnColumns = true;
    model_->modelPolarGeometry(rStart, rEnd, dr, dtheta, range, offset, rOnColumns);
    if (!(dr > 0.0) || !(dtheta > 0.0) || !std::isfinite(dr) || !std::isfinite(dtheta) || rStart < 0.0) {
        err = "FEM_UNSUPPORTED: invalid polar_domain";
        return false;
    }
    PolarLattice& P = meshOpts_.polar;
    P.enabled = true;
    P.rOnColumns = rOnColumns;
    P.rStart = rStart;
    P.dr = dr;
    P.dtheta = dtheta;
    P.thetaOffset = offset;
    dx_ = dy_ = dr;
    // The lattice sides take the polar conditions, as the FDM reads them.
    const YAML::Node pbc = config_["polar_boundary_conditions"];
    auto side = [&](const char* name) {
        YAML::Node n = (pbc && pbc[name]) ? YAML::Clone(pbc[name]) : YAML::Node(YAML::NodeType::Map);
        if (!n["type"]) n["type"] = "dirichlet";
        return n;
    };
    YAML::Node inner = side("inner"), outer = side("outer"), tmin = side("theta_min"), tmax = side("theta_max");
    const bool thetaPeriodic = tmin["type"].as<std::string>() == "periodic" && tmax["type"].as<std::string>() == "periodic";
    auto negative = [](const YAML::Node& n) {
        double v = 0.0;
        return n["value"] && readFiniteDouble(n["value"], v) && v < 0.0;
    };
    P.fullTurn = thetaPeriodic && std::fabs(range - kTwoPi) < kFullTurnTolerance;
    if (P.fullTurn && (negative(tmin) || negative(tmax))) {
        err = "FEM_UNSUPPORTED: anti-periodic theta over the full turn (theta_range = 2*pi)";
        return false;
    }
    YAML::Node bc(YAML::NodeType::Map);
    bc[rOnColumns ? "left" : "bottom"] = inner;
    bc[rOnColumns ? "right" : "top"] = outer;
    bc[rOnColumns ? "bottom" : "left"] = tmin;
    bc[rOnColumns ? "top" : "right"] = tmax;
    config_["boundary_conditions"] = bc;
    return true;
}

bool FemEngine::loadImage(std::string& err) {
    imageRaw_ = cv::imread(imagePath_, cv::IMREAD_COLOR);
    if (imageRaw_.empty()) { err = "FEM_UNSUPPORTED: cannot load image"; return false; }
    cv::cvtColor(imageRaw_, imageFlippedRgb_, cv::COLOR_BGR2RGB);
    cv::flip(imageFlippedRgb_, imageFlippedRgb_, 0);
    nx_ = imageFlippedRgb_.cols;
    ny_ = imageFlippedRgb_.rows;
    if (polar()) {
        // Angular index range of toLattice (the outside of a sector split
        // evenly, as the mesher), and the bounding box in metres.
        PolarLattice& P = meshOpts_.polar;
        const DomainRect L = domain();
        const double aLo = (P.rOnColumns ? L.x0 : L.y0) / dx_, aHi = (P.rOnColumns ? L.x1 : L.y1) / dx_;
        const double bLo = (P.rOnColumns ? L.y0 : L.x0) / dx_, bHi = (P.rOnColumns ? L.y1 : L.x1) / dx_;
        const double turn = 2.0 * M_PI / P.dtheta;
        P.branchLow = P.fullTurn ? bLo : bLo - 0.5 * (turn - (bHi - bLo));
        DomainRect box{1e300, -1e300, 1e300, -1e300};
        auto grow = [&](double a, double b) {
            const Point2D q = P.rOnColumns ? P.toPhysical(a, b) : P.toPhysical(b, a);
            box.x0 = std::min(box.x0, q.x); box.x1 = std::max(box.x1, q.x);
            box.y0 = std::min(box.y0, q.y); box.y1 = std::max(box.y1, q.y);
        };
        const double b0 = P.fullTurn ? 0.0 : bLo, b1 = P.fullTurn ? turn : bHi;
        const int samples = kPolarBoxSamples;
        for (int k = 0; k <= samples; ++k) {
            const double b = b0 + (b1 - b0) * k / samples;
            grow(aLo, b); grow(aHi, b);
        }
        for (int q = -8; q <= 8; ++q) { // the axis directions within the range
            const double b = (q * 0.5 * M_PI - P.thetaOffset) / P.dtheta;
            if (b >= b0 && b <= b1) { grow(aLo, b); grow(aHi, b); }
        }
        const double pad = kSideTolerance * dx_;
        polarBox_ = {box.x0 - pad, box.x1 + pad, box.y0 - pad, box.y1 + pad};
        if (model_ && (model_->modelMuMap().rows() != ny_ || model_->modelMuMap().cols() != nx_)) {
            err = "FEM_UNSUPPORTED: polar lattice does not match the image";
            return false;
        }
    }
    // materials_ for MeshBuilder (MaterialDesc)
    materials_.clear();
    for (const auto& md : matData_) {
        MaterialDesc m; m.name = md.name; m.rgb = md.rgb; m.antiAliasing = false;
        materials_.push_back(m);
    }
    if (materials_.empty()) { MaterialDesc m; m.name = "air"; m.rgb = {255,255,255}; materials_.push_back(m); }
    addAntialiasMaterials(imageRaw_);
    return true;
}

void FemEngine::addAntialiasMaterials(const cv::Mat& bgr) {
    if (!model_) return;
    const Eigen::MatrixXd& mu = model_->modelMuMap();
    if (mu.rows() != bgr.rows || mu.cols() != bgr.cols) return;
    auto key = [](int r, int g, int b) { return (r << 16) | (g << 8) | b; };
    std::set<int> known;
    for (const auto& m : materials_) known.insert(key(m.rgb[0], m.rgb[1], m.rgb[2]));
    std::set<int> added;
    for (int y = 0; y < bgr.rows; ++y)
        for (int x = 0; x < bgr.cols; ++x) {
            const cv::Vec3b p = bgr.at<cv::Vec3b>(y, x);
            const int k = key(p[2], p[1], p[0]);
            if (known.count(k) || added.count(k)) continue;
            const double muR = mu(bgr.rows - 1 - y, x) / kMu0; // mu_map rows run bottom-up
            if (!(std::fabs(muR - 1.0) > kUnityMuTolerance) || !std::isfinite(muR)) continue;
            added.insert(k);
            MatData md;
            md.name = "anti-aliased (" + std::to_string(p[2]) + "," + std::to_string(p[1]) + "," +
                      std::to_string(p[0]) + ")";
            md.rgb = {p[2], p[1], p[0]};
            md.mu_r = muR;
            md.antiAliased = true;
            matData_.push_back(md);
            MaterialDesc d; d.name = md.name; d.rgb = md.rgb; d.antiAliasing = false;
            materials_.push_back(d);
        }
}

bool FemEngine::buildMesh(std::string& err) {
    for (size_t m = 0; m < materials_.size() && m < matData_.size(); ++m) {
        materials_[m].body = matData_[m].isBody();
        materials_[m].maxSpacing = matData_[m].femMaxSpacing;
    }
    try {
        mesh_ = MeshBuilder::build(imageRaw_, materials_, dx_, dy_, meshOpts_, extraInteriorPoints_);
    } catch (const std::exception& e) { err = std::string("mesh build failed: ") + e.what(); return false; }
    if (!mesh_.quality.passed) {
        std::fprintf(stderr,
            "FEM mesh quality: minAngle=%.4f deg maxAngle=%.4f deg inverted=%d "
            "nonConforming=%d coverageError=%.3e triangles=%zu vertices=%zu reason=%s\n",
            mesh_.quality.minAngleDeg, mesh_.quality.maxAngleDeg, mesh_.quality.invertedCount,
            mesh_.quality.nonConformingCount, mesh_.quality.coverageError,
            mesh_.triangles.size(), mesh_.vertices.size(),
            mesh_.quality.failureReason.c_str());
        err = (mesh_.quality.tooLarge ? "FEM_MESH_TOO_LARGE: " : "FEM_MESH_FAILED: ") + mesh_.quality.failureReason;
        return false;
    }
    if (mesh_.vertices.size() > (size_t)meshOpts_.maxNodes) { err = "FEM_MESH_TOO_LARGE"; return false; }
    // mask and vertex incidence (shared by export, forces and refinement)
    mask_ = MeshBuilder::buildMask(imageFlippedRgb_, materials_);
    vertexTriangles_.assign(mesh_.vertices.size(), {});
    for (int ti = 0; ti < (int)mesh_.triangles.size(); ++ti) {
        for (int k = 0; k < 3; ++k)
            vertexTriangles_[mesh_.triangles[ti].v[k]].push_back(ti);
    }
    // Gauge node: among the nodes off every body, the one most edges away
    // from the bodies (node 0 when every node touches a body).
    {
        const int nV = (int)mesh_.vertices.size();
        std::vector<int> hops(nV, -1);
        std::vector<int> queue;
        for (int vi = 0; vi < nV; ++vi)
            for (int ti : vertexTriangles_[vi]) {
                const int mid = mesh_.triangles[ti].material;
                if (mid >= 0 && mid < (int)matData_.size() && matData_[mid].isBody()) { hops[vi] = 0; queue.push_back(vi); break; }
            }
        gaugeNode_ = 0;
        int best = 0;
        for (size_t q = 0; q < queue.size(); ++q) {
            const int u = queue[q];
            for (int ti : vertexTriangles_[u])
                for (int k = 0; k < 3; ++k) {
                    const int v = mesh_.triangles[ti].v[k];
                    if (hops[v] >= 0) continue;
                    hops[v] = hops[u] + 1;
                    if (hops[v] > best) { best = hops[v]; gaugeNode_ = v; }
                    queue.push_back(v);
                }
        }
        if (queue.empty()) gaugeNode_ = 0; // no bodies
    }
    buildTriangleIndex();
    computeElementMagnetization();
    return true;
}

bool FemEngine::exportEnabled(const char* field) const {
    if (exportFields_.empty()) return true;
    return std::find(exportFields_.begin(), exportFields_.end(), field) != exportFields_.end();
}

bool FemEngine::prepareStep(int step, std::string& err) {
    step_ = step;
    model_->modelPrepareStep(step);
    cv::Mat bgr;
    cv::cvtColor(model_->modelImage(), bgr, cv::COLOR_RGB2BGR);
    inputImageBgr_ = bgr.clone();
    matData_.resize(baseMaterials_);
    materials_.resize(std::min(materials_.size(), baseMaterials_));
    for (auto& md : matData_) {
        if (!md.jzOfStep) continue;
        md.jz = model_->modelMaterialJz(md.name, step);
        if (!std::isfinite(md.jz)) {
            std::ostringstream os;
            os << "FEM_UNSUPPORTED: jz of material '" << md.name << "' is not finite at step " << step + 1;
            err = os.str();
            return false;
        }
    }
    const cv::Mat& sign = model_->modelSlideSign();
    if (!sign.empty() && sign.rows == bgr.rows && sign.cols == bgr.cols) {
        auto key = [](int r, int g, int b) { return (r << 16) | (g << 8) | b; };
        std::map<int,int> byColour; // rgb -> base material
        for (size_t m = 0; m < baseMaterials_; ++m)
            byColour[key(matData_[m].rgb[0], matData_[m].rgb[1], matData_[m].rgb[2])] = (int)m;
        std::set<int> used;
        for (int y = 0; y < bgr.rows; ++y)
            for (int x = 0; x < bgr.cols; ++x) {
                const cv::Vec3b p = bgr.at<cv::Vec3b>(y, x);
                used.insert(key(p[2], p[1], p[0]));
            }
        for (const auto& kv : byColour) used.insert(kv.first);
        int next = 1;
        std::map<int,int> twinOf; // base material -> twin
        for (int y = 0; y < bgr.rows; ++y)
            for (int x = 0; x < bgr.cols; ++x) {
                if (sign.at<schar>(y, x) >= 0) continue;
                cv::Vec3b& p = bgr.at<cv::Vec3b>(y, x);
                const auto it = byColour.find(key(p[2], p[1], p[0]));
                if (it == byColour.end()) continue;
                const MatData& base = matData_[it->second];
                if (base.jz == 0.0 && !base.hasMagnetization) continue; // the sign changes nothing
                auto tw = twinOf.find(it->second);
                if (tw == twinOf.end()) {
                    while (used.count(next)) ++next;
                    if (next > 0xFFFFFF) { err = "FEM_UNSUPPORTED: no free colour for a sign-flipped material"; return false; }
                    used.insert(next);
                    MatData twin = base;
                    twin.jz = -base.jz; // the magnetization grid carries its own sign
                    twin.rgb = {(uint8_t)(next >> 16), (uint8_t)((next >> 8) & 0xFF), (uint8_t)(next & 0xFF)};
                    matData_.push_back(twin);
                    MaterialDesc d; d.name = twin.name; d.rgb = twin.rgb; d.antiAliasing = false;
                    materials_.push_back(d);
                    tw = twinOf.emplace(it->second, (int)matData_.size() - 1).first;
                }
                const auto& rgb = matData_[tw->second].rgb;
                p = cv::Vec3b(rgb[2], rgb[1], rgb[0]);
            }
    }
    addAntialiasMaterials(bgr);
    imageRaw_ = bgr;
    cv::cvtColor(imageRaw_, imageFlippedRgb_, cv::COLOR_BGR2RGB);
    cv::flip(imageFlippedRgb_, imageFlippedRgb_, 0);
    return true;
}

void FemEngine::computeElementMagnetization() {
    const int nT = (int)mesh_.triangles.size();
    elemMx_.assign(nT, 0.0);
    elemMy_.assign(nT, 0.0);
    const bool grid = model_ && model_->modelMx().rows() == ny_ && model_->modelMx().cols() == nx_ &&
                      (int)mask_.size() == nx_ * ny_;
    int unmatched = 0;
    for (int ti = 0; ti < nT; ++ti) {
        const auto& t = mesh_.triangles[ti];
        const int mid = t.material;
        if (mid < 0 || mid >= (int)matData_.size() || !matData_[mid].hasMagnetization) continue;
        if (!grid) {
            const double m = matData_[mid].Br / kMu0;
            elemMx_[ti] = m * std::cos(matData_[mid].magAngle);
            elemMy_[ti] = m * std::sin(matData_[mid].magAngle);
            continue;
        }
        // The grid point (i*dx, j*dy) of the element's own material nearest
        // to its centroid.
        const auto& p0 = mesh_.vertices[t.v[0]].p;
        const auto& p1 = mesh_.vertices[t.v[1]].p;
        const auto& p2 = mesh_.vertices[t.v[2]].p;
        const double cx = (p0.x + p1.x + p2.x) / 3.0, cy = (p0.y + p1.y + p2.y) / 3.0;
        const Point2D lc = latticeOf({cx, cy});
        const int i0 = std::max(0, std::min(nx_ - 1, (int)std::lround(lc.x)));
        const int j0 = std::max(0, std::min(ny_ - 1, (int)std::lround(lc.y)));
        int bi = -1, bj = -1;
        double best = std::numeric_limits<double>::infinity();
        for (int r = 0; r <= 3 && bi < 0; ++r)
            for (int j = std::max(0, j0 - r); j <= std::min(ny_ - 1, j0 + r); ++j)
                for (int i = std::max(0, i0 - r); i <= std::min(nx_ - 1, i0 + r); ++i) {
                    if (mask_[(size_t)j * nx_ + i] != mid) continue;
                    const double d = polar() ? std::hypot(i - lc.x, j - lc.y) : std::hypot(i * dx_ - cx, j * dy_ - cy);
                    if (d < best) { best = d; bi = i; bj = j; }
                }
        if (bi < 0) { ++unmatched; bi = i0; bj = j0; }
        elemMx_[ti] = model_->modelMx()(bj, bi);
        elemMy_[ti] = model_->modelMy()(bj, bi);
    }
    if (unmatched > 0)
        std::cerr << "[WARNING] FEM: " << unmatched << " magnet elements have no pixel of their material "
                     "within 3 pixels; their magnetization is taken at the nearest pixel" << std::endl;
}

void FemEngine::buildTriangleIndex() {
    const DomainRect d = physicalBox();
    const double Lx = d.x1 - d.x0, Ly = d.y1 - d.y0;
    triangleCell_ = std::max({meshOpts_.maxSpacing, dx_, dy_, kDegenerate});
    gridNx_ = std::max(1, (int)std::ceil(Lx / triangleCell_) + 1);
    gridNy_ = std::max(1, (int)std::ceil(Ly / triangleCell_) + 1);
    triangleGrid_.assign((size_t)gridNx_ * gridNy_, {});
    for (int ti = 0; ti < (int)mesh_.triangles.size(); ++ti) {
        const auto& t = mesh_.triangles[ti];
        double minx = 1e300, maxx = -1e300, miny = 1e300, maxy = -1e300;
        for (int k = 0; k < 3; ++k) {
            const auto& p = mesh_.vertices[t.v[k]].p;
            minx = std::min(minx, p.x); maxx = std::max(maxx, p.x);
            miny = std::min(miny, p.y); maxy = std::max(maxy, p.y);
        }
        const int ix0 = std::max(0, (int)std::floor((minx - d.x0) / triangleCell_));
        const int ix1 = std::min(gridNx_-1, (int)std::floor((maxx - d.x0) / triangleCell_));
        const int iy0 = std::max(0, (int)std::floor((miny - d.y0) / triangleCell_));
        const int iy1 = std::min(gridNy_-1, (int)std::floor((maxy - d.y0) / triangleCell_));
        for (int iy = iy0; iy <= iy1; ++iy)
            for (int ix = ix0; ix <= ix1; ++ix)
                triangleGrid_[(size_t)iy * gridNx_ + ix].push_back(ti);
    }
}

int FemEngine::findTriangle(double x, double y) const {
    const DomainRect d = physicalBox();
    // User coordinates (flux linkage) can be huge or NaN; both must be rejected
    // before the cast to a grid index below.
    if (!(x >= d.x0 - dx_ && x <= d.x1 + dx_ && y >= d.y0 - dy_ && y <= d.y1 + dy_)) return -1;
    if (!triangleGrid_.empty()) {
        const int ix = std::max(0, std::min(gridNx_-1, (int)std::floor((x - d.x0) / triangleCell_)));
        const int iy = std::max(0, std::min(gridNy_-1, (int)std::floor((y - d.y0) / triangleCell_)));
        for (int ti : triangleGrid_[(size_t)iy * gridNx_ + ix]) {
            double l0,l1,l2;
            if (pointInTri(x,y,mesh_,ti,l0,l1,l2)) return ti;
        }
    }
    // A point outside the domain rectangle cannot be inside any triangle.
    // Rejecting it here keeps force/flux sampling queries that probe just
    // beyond the boundary from degrading into an O(triangles) linear scan,
    // which dominated export postprocessing on large meshes.
    const double tol = kBarycentricTolerance * std::max({std::fabs(dx_), std::fabs(dy_), kDegenerate});
    if (x < d.x0 - tol || x > d.x1 + tol || y < d.y0 - tol || y > d.y1 + tol) return -1;
    return findTri(mesh_, x, y);
}

void FemEngine::periodicClasses(std::vector<int>& root, std::vector<int>& sign) const {
    const int N = (int)mesh_.vertices.size();
    root.resize(N);
    std::iota(root.begin(), root.end(), 0);
    sign.assign(N, 1);
    auto find = [&](int v) {
        int s = 1;
        while (root[v] != v) { s *= sign[v]; v = root[v]; }
        return std::make_pair(v, s);
    };
    for (size_t k = 0; k < periodicPairs_.size(); ++k) {
        // A_second = periodicSigns_ * A_first; the left/bottom node stays root.
        const auto a = find(periodicPairs_[k].first), b = find(periodicPairs_[k].second);
        if (a.first == b.first) continue;
        root[b.first] = a.first;
        sign[b.first] = a.second * periodicSigns_[k] * b.second;
    }
    for (int v = 0; v < N; ++v) {
        const auto r = find(v);
        root[v] = r.first;
        sign[v] = r.second;
    }
}

bool FemEngine::hasCurrentReturn() const {
    for (const char* side : {"left", "right", "bottom", "top"}) {
        std::string type = "dirichlet";
        if (config_["boundary_conditions"] && config_["boundary_conditions"][side]) {
            const auto& bc = config_["boundary_conditions"][side];
            if (bc["type"]) type = bc["type"].as<std::string>();
        }
        if (type == "dirichlet") return true;
    }
    for (int sign : periodicSigns_) if (sign < 0) return true;
    for (const auto& re : robinEdges_) if (re.alpha != 0.0) return true;
    return false;
}

// Without a return path the system only has a solution for zero net current;
// the gauge pin would otherwise take the whole current as a point sink.
bool FemEngine::checkNetCurrent(std::string& err) const {
    if (sourceFn_ || hasCurrentReturn()) return true;
    double net = 0.0, gross = 0.0;
    for (int y = 0; y < ny_; ++y)
        for (int x = 0; x < nx_; ++x) {
            const int m = mask_[(size_t)y * nx_ + x];
            if (m < 0 || m >= (int)matData_.size()) continue;
            const double current = matData_[m].jz * pixelCellArea(x, y);
            net += current;
            gross += std::fabs(current);
        }
    for (const auto& re : robinEdges_) { // alpha = 0 here: gamma is a source
        const auto& pi = mesh_.vertices[re.i].p;
        const auto& pj = mesh_.vertices[re.j].p;
        const auto [mx, my] = pixelOf({(pi.x+pj.x)*0.5, (pi.y+pj.y)*0.5});
        const double flux = evalNu(0.0, mask_[(size_t)my * nx_ + mx]) * (re.gamma / re.beta) *
                            std::hypot(pj.x-pi.x, pj.y-pi.y);
        net += flux;
        gross += std::fabs(flux);
    }
    if (std::fabs(net) <= kNetCurrentTolerance * gross) return true;
    std::ostringstream os;
    os << "FEM_UNSUPPORTED: net current " << net << " A has no return path (no Dirichlet, "
          "anti-periodic or Robin alpha != 0 boundary); balance the currents or add such a boundary";
    err = os.str();
    return false;
}

std::map<int,double> FemEngine::dirichletNodes() const {
    std::map<int,double> fixed;
    if (mesh_.vertices.empty()) return fixed;
    const DomainRect d = domain();
    const double tol = kSideTolerance * std::max({std::fabs(dx_), std::fabs(dy_), kBarycentricTolerance});
    auto onSide = [&](int vi, const std::string& side) {
        const Point2D p = sideCoord(mesh_.vertices[vi].p);
        if (side == "left")   return std::fabs(p.x - d.x0) < tol;
        if (side == "right")  return std::fabs(p.x - d.x1) < tol;
        if (side == "bottom") return std::fabs(p.y - d.y0) < tol;
        if (side == "top")    return std::fabs(p.y - d.y1) < tol;
        return false;
    };
    const char* sides[] = {"left", "right", "bottom", "top"};
    for (const char* side : sides) {
        std::string type = "dirichlet";
        double value = 0.0;
        if (config_["boundary_conditions"] && config_["boundary_conditions"][side]) {
            const auto& bc = config_["boundary_conditions"][side];
            type = bc["type"] ? bc["type"].as<std::string>() : "dirichlet";
            if (type == "dirichlet") value = configNumber(bc["value"], 0.0, std::string("boundary_conditions.") + side + ".value");
        }
        if (type != "dirichlet") continue;
        for (int vi = 0; vi < (int)mesh_.vertices.size(); ++vi)
            if (onSide(vi, side)) fixed[vi] = value;
    }
    // Gauge for pure Neumann / periodic domains, only where A -> A + C leaves
    // every condition unchanged. Anti-periodic pairs and Robin sides with
    // alpha != 0 already fix the level; pinning a node there would add a
    // constraint to the problem.
    bool constantFree = true;
    for (int sign : periodicSigns_) if (sign < 0) constantFree = false;
    for (const auto& re : robinEdges_) if (re.alpha != 0.0) constantFree = false;
    gaugePinned_ = fixed.empty() && constantFree;
    if (gaugePinned_) fixed[gaugeNode_] = 0.0;
    // A value on one periodic partner holds for the others; where two disagree,
    // the left/bottom node's wins.
    std::vector<int> root, sign;
    periodicClasses(root, sign);
    std::map<int,double> atRoot;
    for (const auto& kv : fixed) if (root[kv.first] == kv.first) atRoot[kv.first] = kv.second;
    for (const auto& kv : fixed) atRoot.emplace(root[kv.first], sign[kv.first] * kv.second);
    for (int vi = 0; vi < (int)mesh_.vertices.size(); ++vi) {
        const auto it = atRoot.find(root[vi]);
        if (it != atRoot.end()) fixed[vi] = sign[vi] * it->second;
    }
    return fixed;
}

std::vector<int> FemEngine::periodicDofRoots(const std::map<int,double>& fixed,
                                             std::vector<int>& freeNodes,
                                             std::vector<int>& signs) const {
    const int N = (int)mesh_.vertices.size();
    std::vector<int> root, sign;
    periodicClasses(root, sign);
    std::vector<int> roots(N, -1), dofOfRoot(N, -1);
    signs.assign(N, 0);
    freeNodes.clear(); // one representative node per unknown
    for (int vi = 0; vi < N; ++vi) {
        if (fixed.count(vi)) continue;
        int& dof = dofOfRoot[root[vi]];
        if (dof < 0) { dof = (int)freeNodes.size(); freeNodes.push_back(root[vi]); }
        roots[vi] = dof;
        signs[vi] = sign[vi];
    }
    return roots;
}

std::vector<double> FemEngine::currentScales() const {
    const bool exactCurrent = !hasCurrentReturn();
    std::vector<double> scales(matData_.size(), 1.0);
    std::vector<double> truePx(matData_.size(), 0.0);
    for (int y = 0; y < ny_; ++y)
        for (int x = 0; x < nx_; ++x) {
            int m = (x + y * nx_ < (int)mask_.size()) ? mask_[y * nx_ + x] : -1;
            // Pixel area inside the domain: edge pixels of a nonperiodic
            // direction are half cells.
            if (m >= 0 && m < (int)matData_.size() && matData_[m].jz != 0.0) truePx[m] += pixelCellArea(x, y) / (dx_ * dy_);
        }
    std::vector<double> meshPx(matData_.size(), 0.0);
    for (const auto& tri : mesh_.triangles) {
        const auto& p0 = mesh_.vertices[tri.v[0]].p;
        const auto& p1 = mesh_.vertices[tri.v[1]].p;
        const auto& p2 = mesh_.vertices[tri.v[2]].p;
        double a = (p1.x - p0.x) * (p2.y - p0.y) - (p2.x - p0.x) * (p1.y - p0.y);
        a = std::fabs(a) * 0.5;
        if (tri.material >= 0 && tri.material < (int)matData_.size())
            meshPx[tri.material] += a / (dx_ * dy_);
    }
    for (size_t m = 0; m < matData_.size(); ++m) {
        if (meshPx[m] > kBarycentricTolerance && truePx[m] > 0.0) {
            double sc = truePx[m] / meshPx[m];
            // Only correct significant inset (thin regions). Materials whose
            // mesh already covers their pixel area (e.g. background air)
            // keep scale 1 to avoid spurious amplitude drift.
            if (sc < 1.05 && !exactCurrent) sc = 1.0;
            scales[m] = sc;
        }
    }
    return scales;
}

void FemEngine::assemble() {
    const int N = (int)mesh_.vertices.size();
    K_.resize(N, N);
    std::vector<Eigen::Triplet<double>> trips;
    rhs_.setZero(N);
    elemMu_.clear();
    elemMu_.reserve(mesh_.triangles.size());

    // Per-material current-conservation scale: Jz * (pixel count) / (mesh area
    // in pixels). Interfaces run along pixel edges, so the mesh area equals the
    // pixel area up to contour simplification and the half cells clipped at the
    // domain boundary; the scale only engages for a deficit above 5 % (it
    // compensated the former pixel-centre contour inset of thin regions).
    // Without a current return path it is exact, so that balanced pixel
    // currents stay balanced on the mesh.
    jzScale_ = currentScales();

    // Element stiffness evaluated at the current A_z. For B-H materials this
    // makes K_ * A_ - rhs_ the actual nonlinear residual, not a linear surrogate.
    std::map<int, double> _jzAreaAccum;
    for (const auto& tri : mesh_.triangles) {
        const int vi[3] = {tri.v[0], tri.v[1], tri.v[2]};
        const auto& p0 = mesh_.vertices[vi[0]].p;
        const auto& p1 = mesh_.vertices[vi[1]].p;
        const auto& p2 = mesh_.vertices[vi[2]].p;
        double g[3][2], area = 0.0, signedArea = 0.0;
        triangleGradients(p0, p1, p2, g, area, signedArea);
        const int mid = tri.material;
        if (area < kDegenerate) { elemMu_.push_back(kMu0); continue; }

        double Bx, By;
        elementFluxDensity(A_, vi, g, Bx, By);
        const double Bmag = std::hypot(Bx, By);
        const double nu = evalNu(Bmag, mid);
        elemMu_.push_back(1.0 / nu);
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b)
                trips.push_back(Eigen::Triplet<double>(vi[a], vi[b],
                    nu * area * (g[a][0]*g[b][0] + g[a][1]*g[b][1])));

        double jz = appliedJz(mid);
        if (sourceFn_) {
            jz = sourceFn_((p0.x + p1.x + p2.x) / 3.0, (p0.y + p1.y + p2.y) / 3.0);
        }
        if (jz != 0.0) {
            for (int a = 0; a < 3; ++a) rhs_[vi[a]] += jz * area / 3.0;
            _jzAreaAccum[mid] += jz * area;
        }
    }

    // Prescribed permanent-magnet magnetization M (the FDM source convention:
    // M = Br/(mu0*mu_r) for a remanence Br, M = Hc for a coercivity Hc). Induced magnetization is represented by nu(|B|) above.
    // Weak form: integral M . (dv/dy, -dv/dx) over the magnet elements, exact
    // for the element-constant M. By the divergence theorem this equals the
    // surface-current integral of K = M x n on the magnet boundary, without
    // depending on a separate contour representation.
    if (elemMx_.size() != mesh_.triangles.size()) computeElementMagnetization();
    for (size_t ti = 0; ti < mesh_.triangles.size(); ++ti) {
        const auto& tri = mesh_.triangles[ti];
        const double Mx = elemMx_[ti], My = elemMy_[ti];
        if (Mx == 0.0 && My == 0.0) continue;
        double g[3][2], area = 0.0, signedArea = 0.0;
        triangleGradients(mesh_.vertices[tri.v[0]].p, mesh_.vertices[tri.v[1]].p, mesh_.vertices[tri.v[2]].p,
                          g, area, signedArea);
        if (area < kDegenerate) continue;
        for (int a = 0; a < 3; ++a) rhs_[tri.v[a]] += area * (Mx * g[a][1] - My * g[a][0]);
    }

    // Robin natural BC: P1 mass matrix len/6 * [[2,1],[1,2]], load len/2.
    appendRobinTriplets(trips);
    for (const auto& re : robinEdges_) {
        double len, nu;
        if (!robinEdge(re, len, nu)) continue;
        const double f = nu * (re.gamma / re.beta) * len * 0.5;
        rhs_[re.i] += f;
        rhs_[re.j] += f;
    }

    if (std::getenv("OMFDM_PROFILE")) {
        std::fprintf(stderr, "FEM_PROFILE jz_area_by_material:");
        for (const auto& kv : _jzAreaAccum)
            std::fprintf(stderr, " mid%d=%.6g", kv.first, kv.second);
        std::fprintf(stderr, " (total triangles=%zu)\n", mesh_.triangles.size());
    }
    K_.setFromTriplets(trips.begin(), trips.end());

    nodeMu_.assign(N, kMu0);
    for (int vi = 0; vi < N; ++vi) {
        double sum = 0.0;
        int count = 0;
        for (int ti : vertexTriangles_[vi]) {
            if (ti >= 0 && ti < (int)elemMu_.size()) { sum += elemMu_[ti]; ++count; }
        }
        if (count > 0) nodeMu_[vi] = sum / count;
    }
}

Eigen::VectorXd FemEngine::residualMatrixFree() const {
    Eigen::VectorXd r = -rhs_;
    for (const auto& tri : mesh_.triangles) {
        const int vi[3] = {tri.v[0], tri.v[1], tri.v[2]};
        double g[3][2], area = 0.0, signedArea = 0.0;
        triangleGradients(mesh_.vertices[vi[0]].p, mesh_.vertices[vi[1]].p, mesh_.vertices[vi[2]].p,
                          g, area, signedArea);
        if (area < kDegenerate) continue;
        double gx = 0.0, gy = 0.0; // grad A = (-By, Bx)
        for (int a = 0; a < 3; ++a) { gx += A_[vi[a]] * g[a][0]; gy += A_[vi[a]] * g[a][1]; }
        const double w = evalNu(std::hypot(gx, gy), tri.material) * area;
        for (int a = 0; a < 3; ++a) r[vi[a]] += w * (g[a][0] * gx + g[a][1] * gy);
    }
    // Robin edges, as in assemble().
    for (const auto& re : robinEdges_) {
        double len, nu;
        if (!robinEdge(re, len, nu)) continue;
        const double c = nu * (re.alpha / re.beta) * len / 6.0;
        r[re.i] += c * (2.0 * A_[re.i] + A_[re.j]);
        r[re.j] += c * (A_[re.i] + 2.0 * A_[re.j]);
    }
    return r;
}

double FemEngine::residualAgreement() {
    assemble();
    const Eigen::VectorXd assembled = K_ * A_ - rhs_;
    const Eigen::VectorXd free = residualMatrixFree();
    return (assembled - free).cwiseAbs().maxCoeff() / std::max(assembled.cwiseAbs().maxCoeff(), kTinyNorm);
}

bool FemEngine::solveLinear() {
    const auto fixed = dirichletNodes();
    std::vector<int> freeNodes, signs;
    const std::vector<int> roots = periodicDofRoots(fixed, freeNodes, signs);
    if (freeNodes.empty()) {
        A_.setZero(K_.rows());
        for (const auto& kv : fixed) A_[kv.first] = kv.second;
        lastResidual_ = 0.0;
        return true;
    }
    Eigen::SparseMatrix<double> Kff(freeNodes.size(), freeNodes.size());
    std::vector<Eigen::Triplet<double>> trips;
    for (int k = 0; k < K_.outerSize(); ++k) {
        for (Eigen::SparseMatrix<double,Eigen::RowMajor>::InnerIterator it(K_, k); it; ++it) {
            const int r = roots[it.row()], c = roots[it.col()];
            if (r >= 0 && c >= 0)
                trips.push_back(Eigen::Triplet<double>(r, c, it.value() * signs[it.row()] * signs[it.col()]));
        }
    }
    Kff.setFromTriplets(trips.begin(), trips.end());
    A_.setZero(K_.rows());
    for (const auto& kv : fixed) A_[kv.first] = kv.second;
    const Eigen::VectorXd r0 = K_*A_ - rhs_;
    Eigen::VectorXd rf = Eigen::VectorXd::Zero(freeNodes.size());
    for (int vi = 0; vi < (int)roots.size(); ++vi)
        if (roots[vi] >= 0) rf[roots[vi]] -= signs[vi] * r0[vi];

    Eigen::VectorXd af;
    const size_t nFree = freeNodes.size();
    if (nFree > 30000) {
        // AMGCL smoothed-aggregation AMG + CG for large systems (E1).
        typedef amgcl::make_solver<
            amgcl::amg<
                amgcl::backend::builtin<double>,
                amgcl::coarsening::smoothed_aggregation,
                amgcl::relaxation::spai0
            >,
            amgcl::solver::cg<amgcl::backend::builtin<double>>
        > AMGSolver;
        std::vector<double> rhs_vec(rf.data(), rf.data() + rf.size());
        std::vector<double> x_vec(rf.size(), 0.0);
        AMGSolver::params params;
        params.solver.tol = kAmgTolerance;
        params.solver.maxiter = kAmgMaxIterations;
        bool ok = true;
        try {
            // AMGCL's Eigen adapter reads the outer index as the row.
            const Eigen::SparseMatrix<double,Eigen::RowMajor> byRow(Kff);
            AMGSolver amg(byRow, params);
            amg(rhs_vec, x_vec);
            // Accept only what the residual check below will accept too.
            const Eigen::Map<const Eigen::VectorXd> x(x_vec.data(), x_vec.size());
            ok = (Kff * x - rf).norm() <= kSolveResidualTolerance * rf.norm();
        } catch (...) { ok = false; }
        if (!ok) {
            std::cerr << "[WARNING] FEM: AMG did not converge; solving with SparseLU" << std::endl;
            Eigen::SparseLU<Eigen::SparseMatrix<double>> fb;
            fb.compute(Kff);
            if (fb.info() != Eigen::Success) { A_.setZero(K_.rows()); return false; }
            Eigen::VectorXd x = fb.solve(rf);
            if (fb.info() != Eigen::Success) { A_.setZero(K_.rows()); return false; }
            af = x;
        } else {
            af = Eigen::Map<Eigen::VectorXd>(x_vec.data(), x_vec.size());
        }
    } else if (!solveSymmetric(Kff, rf, af)) {
        std::cerr << "FEM: factorization or solve failed" << std::endl;
        A_.setZero(K_.rows());
        return false;
    }
    A_.setZero(K_.rows());
    for (const auto& kv : fixed) A_[kv.first] = kv.second;
    for (int vi = 0; vi < (int)roots.size(); ++vi)
        if (roots[vi] >= 0) A_[vi] = signs[vi] * af[roots[vi]];
    const Eigen::VectorXd residual = K_*A_ - rhs_;
    Eigen::VectorXd reducedResidual = Eigen::VectorXd::Zero(freeNodes.size());
    Eigen::VectorXd reducedR0 = Eigen::VectorXd::Zero(freeNodes.size());
    for (int vi = 0; vi < (int)roots.size(); ++vi) {
        if (roots[vi] < 0) continue;
        reducedResidual[roots[vi]] += signs[vi] * residual[vi];
        reducedR0[roots[vi]] += signs[vi] * r0[vi];
    }
    lastResidual_ = reducedResidual.norm() / std::max(reducedR0.norm(), kDegenerate);
    return lastResidual_ < kLinearConvergenceTolerance;
}

void FemEngine::exportMeshArtifacts(const std::string& outDir, int missingSamples) const {
    const fs::path meshDir = fs::path(outDir) / "Mesh";
    fs::create_directories(meshDir);
    const int nTri = (int)mesh_.triangles.size();
    auto materialName = [&](int mid) {
        return (mid >= 0 && mid < (int)matData_.size()) ? matData_[mid].name : std::string("air");
    };
    auto triAngles = [&](const MeshTriangle& t, double& minA, double& area) {
        const Point2D* p[3] = {&mesh_.vertices[t.v[0]].p, &mesh_.vertices[t.v[1]].p, &mesh_.vertices[t.v[2]].p};
        minA = 180.0;
        for (int k = 0; k < 3; ++k) {
            const Point2D& a = *p[k]; const Point2D& b = *p[(k+1)%3]; const Point2D& c = *p[(k+2)%3];
            const double ux = b.x - a.x, uy = b.y - a.y, vx = c.x - a.x, vy = c.y - a.y;
            const double lu = std::hypot(ux, uy), lv = std::hypot(vx, vy);
            if (lu < kTinyNorm || lv < kTinyNorm) { minA = 0.0; continue; }
            const double cs = std::max(-1.0, std::min(1.0, (ux*vx + uy*vy) / (lu*lv)));
            minA = std::min(minA, std::acos(cs) * 180.0 / M_PI);
        }
        area = 0.5 * std::fabs((p[1]->x - p[0]->x) * (p[2]->y - p[0]->y) - (p[2]->x - p[0]->x) * (p[1]->y - p[0]->y));
    };
    std::vector<double> triMinAngle(nTri, 0.0), triArea(nTri, 0.0);
    for (int ti = 0; ti < nTri; ++ti) triAngles(mesh_.triangles[ti], triMinAngle[ti], triArea[ti]);

    // Geometry: physical coordinates [m], y up (pixel (i, j) of the flipped
    // image is the point (i*dx, j*dy)).
    {
        std::string buf = "x_m,y_m\n";
        char tmp[64];
        for (const auto& v : mesh_.vertices) {
            std::snprintf(tmp, sizeof(tmp), "%.12e,%.12e\n", v.p.x, v.p.y);
            buf += tmp;
        }
        std::ofstream nf(meshDir / "nodes.csv", std::ios::binary);
        nf.write(buf.data(), (std::streamsize)buf.size());
        closeChecked(nf, meshDir / "nodes.csv");
    }
    {
        std::string buf = "v0,v1,v2,material,min_angle_deg,area_m2\n";
        char tmp[160];
        for (int ti = 0; ti < nTri; ++ti) {
            const auto& t = mesh_.triangles[ti];
            std::snprintf(tmp, sizeof(tmp), "%d,%d,%d,", t.v[0], t.v[1], t.v[2]);
            buf += tmp;
            buf += materialName(t.material);
            std::snprintf(tmp, sizeof(tmp), ",%.6f,%.6e\n", triMinAngle[ti], triArea[ti]);
            buf += tmp;
        }
        std::ofstream tf(meshDir / "triangles.csv", std::ios::binary);
        tf.write(buf.data(), (std::streamsize)buf.size());
        closeChecked(tf, meshDir / "triangles.csv");
    }

    // Interface edges: edges between triangles of different materials, and
    // edges of one triangle only (the domain boundary).
    std::vector<std::pair<uint64_t,int>> edges;
    edges.reserve((size_t)nTri * 3);
    for (int ti = 0; ti < nTri; ++ti)
        for (int k = 0; k < 3; ++k) {
            int a = mesh_.triangles[ti].v[k], b = mesh_.triangles[ti].v[(k+1)%3];
            if (a > b) std::swap(a, b);
            edges.push_back({((uint64_t)(uint32_t)a << 32) | (uint32_t)b, ti});
        }
    std::sort(edges.begin(), edges.end());
    std::vector<std::pair<int,int>> interfaceEdges;
    for (size_t i = 0; i < edges.size(); ) {
        size_t j = i;
        while (j < edges.size() && edges[j].first == edges[i].first) ++j;
        bool differ = (j - i) == 1;
        for (size_t k = i + 1; k < j; ++k)
            if (mesh_.triangles[edges[k].second].material != mesh_.triangles[edges[i].second].material) differ = true;
        if (differ) interfaceEdges.push_back({(int)(edges[i].first >> 32), (int)(uint32_t)edges[i].first});
        i = j;
    }

    // Overlay image: the input image (lightened), every triangle edge in
    // gray, interfaces and the domain boundary in red, and triangles below
    // the minimum-angle gate filled orange.
    const double flagAngle = meshOpts_.minAngleDeg; // triangles violating the quality gate
    const int scale = std::max(1, std::min(kMeshImageMaxScale, (int)std::ceil(kMeshImageTargetPx / std::max(1, std::max(nx_, ny_)))));
    // Polar: drawn in metres over the bounding box, triangles filled with
    // their material colour (the input image is the (r, theta) lattice).
    const DomainRect box = physicalBox();
    const double polarPxPerM = polar() ? kMeshImageTargetPx / std::max(box.x1 - box.x0, box.y1 - box.y0) : 0.0;
    if (!imageRaw_.empty() && nTri > 0) {
        cv::Mat img;
        constexpr int kShift = kMeshImageShift;
        std::function<cv::Point(const Point2D&)> P = [&](const Point2D& p) {
            const double X = (p.x / dx_ + 0.5) * scale, Y = ((ny_ - 0.5) - p.y / dy_) * scale;
            return cv::Point((int)std::lround(X * (1 << kShift)), (int)std::lround(Y * (1 << kShift)));
        };
        if (polar()) {
            P = [&](const Point2D& p) {
                const double X = (p.x - box.x0) * polarPxPerM, Y = (box.y1 - p.y) * polarPxPerM;
                return cv::Point((int)std::lround(X * (1 << kShift)), (int)std::lround(Y * (1 << kShift)));
            };
            img = cv::Mat(std::max(1, (int)std::ceil((box.y1 - box.y0) * polarPxPerM)),
                          std::max(1, (int)std::ceil((box.x1 - box.x0) * polarPxPerM)), CV_8UC3, cv::Scalar(255, 255, 255));
            for (int ti = 0; ti < nTri; ++ti) {
                const auto& t = mesh_.triangles[ti];
                const int mid = t.material;
                const auto rgb = (mid >= 0 && mid < (int)materials_.size()) ? materials_[mid].rgb : std::array<uint8_t,3>{255, 255, 255};
                const cv::Point pts[3] = {P(mesh_.vertices[t.v[0]].p), P(mesh_.vertices[t.v[1]].p), P(mesh_.vertices[t.v[2]].p)};
                cv::fillConvexPoly(img, pts, 3, cv::Scalar(rgb[2], rgb[1], rgb[0]), cv::LINE_8, kShift);
            }
        } else {
            cv::resize(imageRaw_, img, cv::Size(nx_ * scale, ny_ * scale), 0, 0, cv::INTER_NEAREST);
        }
        img.convertTo(img, -1, kMeshImageAlpha, kMeshImageBeta);
        cv::Mat flagged = img.clone();
        bool anyFlagged = false;
        for (int ti = 0; ti < nTri; ++ti) {
            if (triMinAngle[ti] >= flagAngle) continue;
            const auto& t = mesh_.triangles[ti];
            const cv::Point pts[3] = {P(mesh_.vertices[t.v[0]].p), P(mesh_.vertices[t.v[1]].p), P(mesh_.vertices[t.v[2]].p)};
            cv::fillConvexPoly(flagged, pts, 3, cv::Scalar(0, 140, 255), cv::LINE_AA, kShift);
            anyFlagged = true;
        }
        if (anyFlagged) cv::addWeighted(flagged, 0.6, img, 0.4, 0.0, img);
        for (const auto& e : edges) {
            int a = (int)(e.first >> 32), b = (int)(uint32_t)e.first;
            cv::line(img, P(mesh_.vertices[a].p), P(mesh_.vertices[b].p), cv::Scalar(90, 90, 90), 1, cv::LINE_AA, kShift);
        }
        for (const auto& e : interfaceEdges)
            cv::line(img, P(mesh_.vertices[e.first].p), P(mesh_.vertices[e.second].p),
                     cv::Scalar(0, 0, 220), scale >= 3 ? 2 : 1, cv::LINE_AA, kShift);
        writeImageChecked((meshDir / "mesh.png").string(), img);
    }

    // Logical checks per material: mesh area against the pixel area (edge
    // pixels of a nonperiodic side are half cells), and the current the
    // solver applies (J_z times the conservation scale times the mesh area)
    // against the pixel current.
    std::vector<int> mask = mask_;
    if (mask.empty() && !imageFlippedRgb_.empty()) mask = MeshBuilder::buildMask(imageFlippedRgb_, materials_);
    const size_t nMat = matData_.size();
    std::vector<double> pixelArea(nMat + 1, 0.0), meshArea(nMat + 1, 0.0);
    std::vector<int> triCount(nMat + 1, 0);
    auto slot = [&](int mid) { return (mid >= 0 && mid < (int)nMat) ? (size_t)mid : nMat; };
    for (int y = 0; y < ny_; ++y)
        for (int x = 0; x < nx_; ++x) {
            const int m = (x + y * nx_ < (int)mask.size()) ? mask[y * nx_ + x] : -1;
            pixelArea[slot(m)] += pixelCellArea(x, y);
        }
    // Element size per material: the longest triangle edge, the area-weighted
    // mean edge (the size over the region, not dominated by the many small
    // triangles at the interfaces), and the smallest angle.
    std::vector<double> edgeMax(nMat + 1, 0.0), edgeSum(nMat + 1, 0.0), matMinAngle(nMat + 1, 180.0);
    for (int ti = 0; ti < nTri; ++ti) {
        const auto& t = mesh_.triangles[ti];
        const size_t sl = slot(t.material);
        meshArea[sl] += triArea[ti];
        ++triCount[sl];
        matMinAngle[sl] = std::min(matMinAngle[sl], triMinAngle[ti]);
        for (int k = 0; k < 3; ++k) {
            const auto& a = mesh_.vertices[t.v[k]].p;
            const auto& b = mesh_.vertices[t.v[(k + 1) % 3]].p;
            const double len = std::hypot(b.x - a.x, b.y - a.y);
            edgeMax[sl] = std::max(edgeMax[sl], len);
            edgeSum[sl] += triArea[ti] * len / 3.0;
        }
    }
    std::vector<double> scales = jzScale_.size() == nMat ? jzScale_ : currentScales();
    std::vector<std::string> issues;
    std::ostringstream mats;
    double netMeshCurrent = 0.0, netPixelCurrent = 0.0, grossPixelCurrent = 0.0;
    for (size_t m = 0; m <= nMat; ++m) {
        if (m == nMat && pixelArea[m] <= 0.0 && meshArea[m] <= 0.0) continue; // no implicit air
        const std::string name = m < nMat ? matData_[m].name : "air (unregistered colours)";
        const double jz = m < nMat ? matData_[m].jz : 0.0;
        const double sc = m < nMat && m < scales.size() ? scales[m] : 1.0;
        const double areaDiff = pixelArea[m] > 0.0 ? (meshArea[m] - pixelArea[m]) / pixelArea[m] : (meshArea[m] > 0.0 ? 1.0 : 0.0);
        const double meshCurrent = jz * sc * meshArea[m], pixelCurrent = jz * pixelArea[m];
        netMeshCurrent += meshCurrent; netPixelCurrent += pixelCurrent; grossPixelCurrent += std::fabs(pixelCurrent);
        if (mats.tellp() > 0) mats << ",";
        mats << "{\"name\":" << jsonString(name) << ",\"triangles\":" << triCount[m]
             << ",\"mesh_area_m2\":" << jsonNumber(meshArea[m]) << ",\"pixel_area_m2\":" << jsonNumber(pixelArea[m])
             << ",\"area_rel_diff\":" << jsonNumber(areaDiff);
        if (triCount[m] > 0)
            mats << ",\"min_angle_deg\":" << jsonNumber(matMinAngle[m]) << ",\"max_edge_m\":" << jsonNumber(edgeMax[m])
                 << ",\"mean_edge_m\":" << jsonNumber(meshArea[m] > 0.0 ? edgeSum[m] / meshArea[m] : 0.0);
        if (m < nMat && matData_[m].femMaxSpacing > 0.0) {
            mats << ",\"fem_max_spacing_m\":" << jsonNumber(matData_[m].femMaxSpacing);
            const double meanEdge = meshArea[m] > 0.0 ? edgeSum[m] / meshArea[m] : 0.0;
            if (meanEdge > kSizeCheckFactor * matData_[m].femMaxSpacing) {
                std::ostringstream os;
                os << "material '" << name << "': mean element edge " << meanEdge << " m is above "
                   << kSizeCheckFactor << " x fem_max_spacing (" << matData_[m].femMaxSpacing << " m)";
                issues.push_back(os.str());
            }
        }
        if (jz != 0.0)
            mats << ",\"jz_A_per_m2\":" << jsonNumber(jz) << ",\"current_scale\":" << jsonNumber(sc)
                 << ",\"mesh_current_A\":" << jsonNumber(meshCurrent) << ",\"pixel_current_A\":" << jsonNumber(pixelCurrent);
        mats << "}";
        if (pixelArea[m] > 0.0 && meshArea[m] <= 0.0)
            issues.push_back("material '" + name + "' has pixels but no mesh area");
        else if (std::fabs(areaDiff) > 0.05 && pixelArea[m] > 4.0 * pixelCellArea(nx_ / 2, ny_ / 2)) {
            std::ostringstream os; os.precision(3);
            os << "material '" << name << "': mesh area differs from pixel area by " << 100.0 * areaDiff << " %";
            issues.push_back(os.str());
        }
        if (jz != 0.0 && std::fabs(meshCurrent - pixelCurrent) > 0.01 * std::fabs(pixelCurrent)) {
            std::ostringstream os; os.precision(3);
            os << "material '" << name << "': applied current differs from pixel current by "
               << 100.0 * (meshCurrent - pixelCurrent) / pixelCurrent << " %";
            issues.push_back(os.str());
        }
    }
    // Minimum-angle histogram (degrees).
    const double* binEdges = kAngleHistogramEdges;
    int bins[kAngleHistogramBins] = {0};
    int flaggedCount = 0;
    for (int ti = 0; ti < nTri; ++ti) {
        for (int b = 0; b < kAngleHistogramBins; ++b)
            if (triMinAngle[ti] < binEdges[b + 1] || b == kAngleHistogramBins - 1) { ++bins[b]; break; }
        if (triMinAngle[ti] < flagAngle) ++flaggedCount;
    }
    if (!mesh_.quality.passed) issues.insert(issues.begin(), "mesh quality gate failed: " + mesh_.quality.failureReason);
    if (missingSamples > 0) issues.push_back(std::to_string(missingSamples) + " output pixels are outside every triangle");

    reportMesh_ = {true, step_ + 1, (int)mesh_.vertices.size(), nTri, mesh_.quality.passed, mesh_.quality.minAngleDeg};
    std::ofstream mf(meshDir / "mesh.json");
    mf.precision(12);
    mf << "{\"nodes\":" << mesh_.vertices.size()
       << ",\"triangles\":" << nTri
       << ",\"step\":" << step_ + 1
       << ",\"remeshed_each_step\":" << (transient_ ? "true" : "false")
       << ",\"hash\":\"" << mesh_.hash() << "\""
       << ",\"bounds\":{\"xmin\":" << physicalBox().x0 << ",\"xmax\":" << physicalBox().x1
       << ",\"ymin\":" << physicalBox().y0 << ",\"ymax\":" << physicalBox().y1 << "}"
       << ",\"coordinates\":\"" << (polar() ? "polar-lattice-metres" : "pixel-point-y-up") << "\"";
    if (polar()) {
        const auto& Pl = meshOpts_.polar;
        mf << ",\"polar\":{\"r_start\":" << Pl.rStart << ",\"dr\":" << Pl.dr << ",\"dtheta\":" << Pl.dtheta
           << ",\"theta_offset\":" << Pl.thetaOffset << ",\"r_orientation\":\""
           << (Pl.rOnColumns ? "horizontal" : "vertical") << "\",\"full_turn\":" << (Pl.fullTurn ? "true" : "false") << "}";
    }
    mf
       << ",\"grid\":{\"nx\":" << nx_ << ",\"ny\":" << ny_ << ",\"dx\":" << dx_ << ",\"dy\":" << dy_ << "}"
       << ",\"missing_samples\":" << missingSamples
       << ",\"size_control\":{\"min_spacing_m\":" << jsonNumber(meshOpts_.minSpacing)
       << ",\"max_spacing_m\":" << jsonNumber(meshOpts_.maxSpacing)
       << ",\"max_growth_ratio\":" << (meshOpts_.maxGrowthRatio > 1.0 ? jsonNumber(meshOpts_.maxGrowthRatio) : std::string("null"))
       << ",\"max_nodes\":" << meshOpts_.maxNodes << ",\"gap_layers\":" << meshOpts_.gapLayers << "}"
       << ",\"quality\":{\"passed\":" << (mesh_.quality.passed ? "true" : "false")
       << ",\"failure_reason\":" << jsonString(mesh_.quality.failureReason)
       << ",\"min_angle_deg\":" << jsonNumber(mesh_.quality.minAngleDeg)
       << ",\"max_angle_deg\":" << jsonNumber(mesh_.quality.maxAngleDeg)
       << ",\"min_angle_gate_deg\":" << meshOpts_.minAngleDeg
       << ",\"inverted\":" << mesh_.quality.invertedCount
       << ",\"nonconforming_edges\":" << mesh_.quality.nonConformingCount
       << ",\"coverage_error\":" << jsonNumber(mesh_.quality.coverageError) << "}"
       << ",\"checks\":{\"materials\":[" << mats.str() << "]"
       << ",\"net_current_A\":{\"mesh\":" << jsonNumber(netMeshCurrent) << ",\"pixels\":" << jsonNumber(netPixelCurrent)
       << ",\"pixels_gross\":" << jsonNumber(grossPixelCurrent) << "}"
       << ",\"current_return_path\":" << (hasCurrentReturn() ? "true" : "false")
       << ",\"min_angle_histogram\":{\"edges_deg\":[0,5,10,15,20,25,30,40,50,60],\"counts\":[";
    for (int b = 0; b < kAngleHistogramBins; ++b) mf << (b ? "," : "") << bins[b];
    mf << "]},\"flag_angle_deg\":" << flagAngle << ",\"flagged_triangles\":" << flaggedCount
       << ",\"interface_edges\":" << interfaceEdges.size()
       << ",\"periodic\":{\"x\":" << (meshOpts_.periodicX ? "true" : "false")
       << ",\"y\":" << (meshOpts_.periodicY ? "true" : "false")
       << ",\"node_pairs\":" << periodicPairs_.size() << "}}"
       << ",\"issues\":[";
    for (size_t i = 0; i < issues.size(); ++i) mf << (i ? "," : "") << jsonString(issues[i]);
    mf << "],\"files\":{\"nodes\":\"Mesh/nodes.csv\",\"triangles\":\"Mesh/triangles.csv\""
       << (!imageRaw_.empty() && nTri > 0 ? ",\"image\":\"Mesh/mesh.png\"" : "") << "}"
       << ",\"image\":{\"scale_px_per_pixel\":" << scale
       << ",\"extent_m\":{\"xmin\":" << (polar() ? box.x0 : -0.5 * dx_)
       << ",\"xmax\":" << (polar() ? box.x0 + std::ceil((box.x1 - box.x0) * polarPxPerM) / polarPxPerM : (nx_ - 0.5) * dx_)
       << ",\"ymin\":" << (polar() ? box.y1 - std::ceil((box.y1 - box.y0) * polarPxPerM) / polarPxPerM : -0.5 * dy_)
       << ",\"ymax\":" << (polar() ? box.y1 : (ny_ - 0.5) * dy_) << "}"
       << ",\"legend\":{\"gray\":\"triangle edges\",\"red\":\"material interfaces and domain boundary\","
       << "\"orange\":\"triangles with minimum angle below flag_angle_deg\"}}}";
    closeChecked(mf, meshDir / "mesh.json");
}

void FemEngine::writeReport(const std::string& outDir, const std::string& status,
                            const std::string& error, int exitCode) const {
    std::error_code ec;
    fs::create_directories(outDir, ec);
    std::ofstream rf(fs::path(outDir) / "fem_report.json");
    rf.precision(12);
    rf << "{\"engine\":\"fem\",\"status\":" << jsonString(status) << ",\"exit_code\":" << exitCode
       << ",\"error\":" << jsonString(error);
    // The mesh of Mesh/mesh.json (a transient run remeshes every step:
    // fem_steps.csv has each step's size).
    if (reportMesh_.valid)
        rf << ",\"mesh\":{\"step\":" << reportMesh_.step << ",\"nodes\":" << reportMesh_.nodes
           << ",\"triangles\":" << reportMesh_.triangles
           << ",\"quality_passed\":" << (reportMesh_.passed ? "true" : "false")
           << ",\"min_angle_deg\":" << jsonNumber(reportMesh_.minAngle)
           << ",\"remeshed_each_step\":" << (transient_ ? "true" : "false")
           << ",\"details\":\"Mesh/mesh.json\"}";
    else if (!mesh_.triangles.empty())
        rf << ",\"mesh\":{\"step\":" << step_ + 1 << ",\"nodes\":" << mesh_.vertices.size() << ",\"triangles\":" << mesh_.triangles.size()
           << ",\"quality_passed\":" << (mesh_.quality.passed ? "true" : "false")
           << ",\"min_angle_deg\":" << jsonNumber(mesh_.quality.minAngleDeg)
           << ",\"remeshed_each_step\":" << (transient_ ? "true" : "false") << "}";
    // Solver statistics over all solved steps: converged in every step, the
    // largest iteration count and residual.
    bool converged = lastConverged_;
    int iterations = lastIterations_;
    double residual = lastResidual_;
    if (!stepStatus_.empty()) {
        converged = true; iterations = 0; residual = 0.0;
        for (const auto& st : stepStatus_) {
            converged = converged && st.converged;
            iterations = std::max(iterations, st.iterations);
            residual = std::max(residual, st.residual);
        }
    }
    if (status != "mesh_only" && status != "mesh_failed" && status != "config_error") {
        rf << ",\"solver\":{\"nonlinear\":" << (anyNonlinear() && nonlinearEnabled_ ? "true" : "false")
           << ",\"converged\":" << (converged ? "true" : "false")
           << ",\"iterations\":" << iterations
           << ",\"residual\":" << jsonNumber(residual)
           << ",\"fixed_point_steps\":" << lastFixedPointSteps_
           << ",\"fixed_point_contraction\":" << jsonNumber(fixedPointContraction_)
           << ",\"refinement\":" << (refinementEnabled_ ? "\"Mesh/refinement.json\"" : "null");
        if (refinementEnabled_) {
            // The goal and the outcome: the first step's (fem_steps.csv has each step's).
            const StepStatus* first = stepStatus_.empty() ? nullptr : &stepStatus_.front();
            // The goal the steps used: force (measured), energy (ZZ target),
            // or none (automatic force refinement skipped: no body to measure).
            bool anyForce = false, anyEnergy = false;
            for (const auto& st : stepStatus_) {
                if (st.forceGoal) anyForce = true;
                else if (!st.refinement.empty() && st.refinement != "no_force_bodies") anyEnergy = true;
            }
            const char* goal = stepStatus_.empty() ? (forceRefinement_ ? "force" : "energy")
                             : anyForce ? (anyEnergy ? "force+energy" : "force") : anyEnergy ? "energy" : "none";
            rf << ",\"refinement_goal\":\"" << goal << "\"";
            if (forceRefinement_)
                rf << ",\"force_tolerance\":" << jsonNumber(forceTolerance_)
                   << ",\"force_refinement_auto\":" << (forceRefinementAuto_ ? "true" : "false");
            if (first) {
                rf << ",\"refinement_status\":" << jsonString(first->refinement) << ",\"refinement_rounds\":" << first->rounds;
                if (first->forceChange >= 0.0) rf << ",\"force_change\":" << jsonNumber(first->forceChange);
            }
            if (forceRefinement_) {
                int notConverged = 0;
                for (const auto& st : stepStatus_) if (st.forceGoal && st.refinement != "force_converged") ++notConverged;
                rf << ",\"force_not_converged_steps\":" << notConverged;
            }
        }
        rf << "}";
    }
    if (transient_) {
        // Per-step history in fem_steps.csv (a long sweep would make this
        // file large).
        int convergedSteps = 0, minNodes = 0, maxNodes = 0;
        for (size_t k = 0; k < stepStatus_.size(); ++k) {
            const auto& st = stepStatus_[k];
            convergedSteps += st.converged ? 1 : 0;
            minNodes = k ? std::min(minNodes, st.nodes) : st.nodes;
            maxNodes = std::max(maxNodes, st.nodes);
        }
        rf << ",\"transient\":{\"total_steps\":" << totalSteps_ << ",\"steps_solved\":" << stepStatus_.size()
           << ",\"steps_converged\":" << convergedSteps << ",\"min_nodes\":" << minNodes << ",\"max_nodes\":" << maxNodes
           << ",\"details\":\"fem_steps.csv\"}";
        std::ofstream sf(fs::path(outDir) / "fem_steps.csv");
        sf << "step,converged,iterations,residual,nodes,triangles,refinement,refinement_rounds,force_change\n";
        sf.precision(10);
        for (const auto& st : stepStatus_) {
            sf << st.step + 1 << "," << (st.converged ? 1 : 0) << "," << st.iterations << "," << st.residual << ","
               << st.nodes << "," << st.triangles << "," << st.refinement << "," << st.rounds << ",";
            if (st.forceChange >= 0.0) sf << st.forceChange;
            sf << "\n";
        }
    }
    rf << "}";
    rf.close();
}

void FemEngine::exportResults(const std::string& outDir) {
    const bool profile = std::getenv("OMFDM_PROFILE") != nullptr;
    auto clk = std::chrono::steady_clock::now();
    auto mark = [&](const char* phase) {
        if (!profile) return;
        const auto now = std::chrono::steady_clock::now();
        std::fprintf(stderr, "FEM_PROFILE export_%s %.3f s\n", phase,
                     std::chrono::duration<double>(now - clk).count());
        clk = now;
    };
    fs::create_directories(outDir);
    // create subdirs
    for (const char* d : {"Az","Mu","H","Jz","EnergyDensity","Forces","FluxLinkage","BoundaryImg","InputImg","Mesh"}) {
        fs::create_directories(fs::path(outDir) / d);
    }
    char stepBuf[32];
    std::snprintf(stepBuf, sizeof stepBuf, "step_%04d", step_ + 1);
    const std::string stepName = stepBuf;
    int nx = nx_, ny = ny_;
    Eigen::MatrixXd Az(nx, ny), Mu(nx, ny), Hmag(nx, ny), Jz(nx, ny), Ed(nx, ny);
    Az.setZero(); Mu.setZero(); Hmag.setZero(); Jz.setZero(); Ed.setZero();
    int missingSamples = 0;
    const double missing = std::numeric_limits<double>::quiet_NaN();

    // FDM/WebUI point lattice: pixel (i,j) is the physical point (i*dx,j*dy).
    // Rows are independent (read-only mesh lookups), so they run in parallel.
    #pragma omp parallel for schedule(dynamic, 8) reduction(+:missingSamples)
    for (int iy = 0; iy < ny; ++iy) {
        for (int ix = 0; ix < nx; ++ix) {
            const Point2D pp = pixelPoint(ix, iy);
            const double x = pp.x, y = pp.y;
            int ti = findTriangle(x, y);
            if (ti < 0 && polar()) {
                // A pixel point on the outer arc lies beyond the boundary
                // chord by its sagitta: the nearest triangle, extrapolated.
                const DomainRect d = physicalBox();
                const int cx = std::max(0, std::min(gridNx_-1, (int)std::floor((x - d.x0) / triangleCell_)));
                const int cy = std::max(0, std::min(gridNy_-1, (int)std::floor((y - d.y0) / triangleCell_)));
                double best = -std::numeric_limits<double>::infinity();
                for (int gy = std::max(0, cy - 1); gy <= std::min(gridNy_-1, cy + 1); ++gy)
                    for (int gx = std::max(0, cx - 1); gx <= std::min(gridNx_-1, cx + 1); ++gx)
                        for (int cand : triangleGrid_[(size_t)gy * gridNx_ + gx]) {
                            // pointInTri leaves the coordinates of a degenerate
                            // triangle unset: it is never the nearest.
                            double m0 = -std::numeric_limits<double>::infinity(), m1 = m0, m2 = m0;
                            pointInTri(x, y, mesh_, cand, m0, m1, m2);
                            const double worst = std::min({m0, m1, m2});
                            if (!std::isfinite(worst)) continue;
                            if (worst > best) { best = worst; ti = cand; }
                        }
                if (best < -0.5) ti = -1; // not next to the boundary
            }
            if (ti < 0) {
                Az(ix, iy) = Mu(ix, iy) = Hmag(ix, iy) = Jz(ix, iy) = Ed(ix, iy) = missing;
                ++missingSamples;
                continue;
            }
            double l0,l1,l2;
            pointInTri(x,y,mesh_,ti,l0,l1,l2);
            const auto& t = mesh_.triangles[ti];
            Az(ix, iy) = l0*A_[t.v[0]] + l1*A_[t.v[1]] + l2*A_[t.v[2]];
            const auto& p0 = mesh_.vertices[t.v[0]].p;
            const auto& p1 = mesh_.vertices[t.v[1]].p;
            const auto& p2 = mesh_.vertices[t.v[2]].p;
            double g[3][2], area = 0.0, signedArea = 0.0;
            triangleGradients(p0, p1, p2, g, area, signedArea);
            double Bx, By;
            elementFluxDensity(A_, t.v, g, Bx, By);
            const double Bmag = std::hypot(Bx, By);
            const double mu = elemMu_[ti];
            Hmag(ix, iy) = Bmag / mu;
            Mu(ix, iy) = mu;
            // The current density the system was assembled with.
            const int mid = t.material;
            Jz(ix, iy) = appliedJz(mid);
            Ed(ix, iy) = coEnergyDensity(Bmag, t.material);
        }
    }

    // FDM writes row-major with rows=y, cols=x? Eigen matrix (rows,cols). writeMatrixCSV expects (rows,cols).
    // FDM Az is ny rows x nx cols. Our Az is (nx,ny) currently (cols,rows). Transpose.
    Eigen::MatrixXd AzT = Az.transpose();   // ny x nx
    Eigen::MatrixXd MuT = Mu.transpose();
    Eigen::MatrixXd Ht = Hmag.transpose();
    Eigen::MatrixXd Jt = Jz.transpose();
    Eigen::MatrixXd Et = Ed.transpose();
    mark("sample_lattice");

    MagneticFieldAnalyzer::ExportConfig opts;
    bool writeCsv = false, writeTiff = true;
    if (config_["export"]) {
        const std::string fmt = config_["export"]["format"].as<std::string>("tiff");
        // Anything but "csv" or "tiff" writes both, as in the FDM.
        writeCsv = fmt != "tiff";
        writeTiff = fmt != "csv";
        if (fmt != "csv" && fmt != "tiff" && fmt != "both")
            std::cerr << "[WARNING] unknown export.format '" << fmt << "'; writing csv and tiff" << std::endl;
        const std::string prec = config_["export"]["precision"].as<std::string>("double");
        opts.precision = (prec == "float") ? MagneticFieldAnalyzer::ExportConfig::Precision::F32
                                           : MagneticFieldAnalyzer::ExportConfig::Precision::F64;
    }
    // Each field file is formatted and written independently, so the writes
    // run concurrently; get() rethrows the first write error.
    {
        const std::pair<const Eigen::MatrixXd*, const char*> fields[] = {
            {&AzT, "Az"}, {&MuT, "Mu"}, {&Ht, "H"}, {&Jt, "Jz"}, {&Et, "EnergyDensity"}};
        std::vector<std::future<void>> writes;
        for (const auto& fld : fields) {
            if (!exportEnabled(fld.second)) continue;
            const Eigen::MatrixXd* m = fld.first;
            const std::string base = outDir + "/" + fld.second + "/" + stepName;
            if (writeCsv)
                writes.push_back(std::async(std::launch::async, [m, base]() {
                    MagneticFieldAnalyzer::writeMatrixCSV(*m, base + ".csv"); }));
            if (writeTiff)
                writes.push_back(std::async(std::launch::async, [m, base, opts]() {
                    MagneticFieldAnalyzer::writeMatrixTIFF(*m, base + ".tiff", opts); }));
        }
        for (auto& w : writes) w.wait();
        for (auto& w : writes) w.get();
    }

    prevAz_ = Az; // initial guess of the next step
    // the input image of this step (slid in a transient analysis)
    if (exportEnabled("InputImg")) {
        cv::Mat inp = inputImageBgr_.empty() ? cv::imread(imagePath_, cv::IMREAD_COLOR) : inputImageBgr_;
        if (!inp.empty()) writeImageChecked(outDir + "/InputImg/" + stepName + ".png", inp);
    }
    mark("write_fields");

    if (step_ == 0) exportMeshArtifacts(outDir, missingSamples);
    mark("mesh_artifacts");

    // Direct FemEngine users do not go through MagFDMsolver's conditions
    // exporter. Create a minimal file only when it is absent; never overwrite
    // the full FDM/WebUI metadata written by the CLI.
    const fs::path conditionsPath = fs::path(outDir) / "conditions.json";
    if (!chunkWorker_ && !fs::exists(conditionsPath)) {
        std::ofstream cf(conditionsPath);
        cf << "{\"solver\":{\"engine\":\"fem\"},\"coordinate_system\":\"" << (polar() ? "polar" : "cartesian") << "\""
           << ",\"image_width\":" << nx_ << ",\"image_height\":" << ny_
           << ",\"dx\":" << dx_ << ",\"dy\":" << dy_
           << ",\"mesh\":{\"nodes\":" << mesh_.vertices.size()
           << ",\"triangles\":" << mesh_.triangles.size() << "}}";
        closeChecked(cf, conditionsPath);
    }

    // Forces/ and Energy.txt (the total co-energy, an FEM output also given
    // as the _SYSTEM_TOTAL row) follow export_fields: Forces.
    if (!exportEnabled("Forces")) {
        updateFluxLinkage(Az, outDir);
        mark("postprocess");
        return;
    }
    const std::vector<ForceRow> rows = computeBodyForces();
    // Total co-energy, consistent with the nonlinear B-H constitutive law.
    double E = 0.0;
    for (const auto& t : mesh_.triangles) {
        const auto& p0 = mesh_.vertices[t.v[0]].p;
        const auto& p1 = mesh_.vertices[t.v[1]].p;
        const auto& p2 = mesh_.vertices[t.v[2]].p;
        double g[3][2], area = 0.0, signedArea = 0.0;
        triangleGradients(p0, p1, p2, g, area, signedArea);
        if (area < kDegenerate) continue;
        double Bx, By;
        elementFluxDensity(A_, t.v, g, Bx, By);
        E += coEnergyDensity(std::hypot(Bx, By), t.material) * area;
    }
    if (!chunked_ || step_ == totalSteps_ - 1) { // the last step's
        std::ofstream ef(outDir + "/Energy.txt");
        ef << std::setprecision(15) << E << std::endl;
        closeChecked(ef, outDir + "/Energy.txt");
    }

    // Keep the long-standing FDM/WebUI Forces CSV contract.
    const std::string forcesPath = outDir + "/Forces/" + stepName + ".csv";
    std::ofstream ff(forcesPath);
    ff << "Material,RGB_R,RGB_G,RGB_B,Force_X[N/m],Force_Y[N/m],Force_Magnitude[N/m],Force_Radial[N/m],Torque_Origin[N*m/m],Torque_Center[N*m/m],Magnetic_Energy[J/m],Boundary_Pixels\n";
    ff << "# Note: Forces and energies are per unit depth (2D analysis)\n";
    ff << "# Torque_Origin: torque about coordinate origin; multiply by axial depth [m] for N*m\n";
    ff << "# Torque_Center: Cartesian nodal-grid midpoint, or polar origin\n";
    ff << "# Force_Radial: legacy column, equal to Force_Magnitude\n";
    ff << "# _SYSTEM_TOTAL: Existing co-energy diagnostic; derivatives require fixed excitation and consistent PM energy\n";
    ff << "# Boundary_Pixels: FEM: number of material triangles (legacy column name)\n";
    ff << "# FEM: a calc_force material that is a body of its own (touching no other body or wall) gets the virtual work of the field around it (partition of unity; all bodies and walls balance exactly)\n";
    ff << "# _GROUP:a+b: touching bodies with a calc_force member, as one rigid body (virtual work; on a wall the sum of its Amperian rows)\n";
    ff << "# Rows of touching materials: Amperian, F_X = integral (J_X + curl M_X) x (B - B_X), B_X the open-space field of X's own currents, mutual forces antisymmetrized; an additive source decomposition, not contact tractions\n";
    ff << "# Rows starting with _ are not bodies of their own: do not add them to the material rows\n";
    ff << "# Per-material Magnetic_Energy is not evaluated (legacy zero placeholder); use _SYSTEM_TOTAL only\n";
    ff << std::scientific << std::setprecision(15);
    // Polar: about the origin, as the FDM.
    const double centerX = polar() ? 0.0 : 0.5*(nx_-1)*dx_, centerY = polar() ? 0.0 : 0.5*(ny_-1)*dy_;
    for (const auto& row : rows) {
        const auto& r = row.f;
        const double fmag = std::hypot(r.fx, r.fy);
        const double tqCenter = r.tq - (centerX*r.fy - centerY*r.fx);
        ff << row.name << "," << (int)row.rgb[0] << "," << (int)row.rgb[1] << "," << (int)row.rgb[2] << ","
           << r.fx << "," << r.fy << "," << fmag << "," << fmag << ","
           << r.tq << "," << tqCenter << ",0," << r.count << "\n";
    }
    ff << "_SYSTEM_TOTAL,0,0,0,0,0,0,0,0,0," << E << ",0\n";
    closeChecked(ff, forcesPath);
    mark("forces");

    updateFluxLinkage(Az, outDir);
    mark("postprocess");
}

int FemEngine::baseMaterialOf(int mid) const {
    if (mid < 0 || mid >= (int)matData_.size() || matData_[mid].antiAliased) return -1;
    if (mid < (int)baseMaterials_) return mid;
    for (int m = 0; m < (int)baseMaterials_ && m < (int)matData_.size(); ++m)
        if (matData_[m].name == matData_[mid].name) return m; // a sign twin
    return -1;
}

std::vector<char> FemEngine::wallNodeFlags() const {
    const int nVert = (int)mesh_.vertices.size();
    std::vector<char> wall(nVert, 0);
    const DomainRect dom = domain();
    const bool perX = meshOpts_.periodicX, perY = meshOpts_.periodicY;
    const double tol = kSideTolerance * std::max({std::fabs(dx_), std::fabs(dy_), kBarycentricTolerance});
    const bool apex = polar() && meshOpts_.polar.rStart <= 0.0;
    for (int vi = 0; vi < nVert; ++vi) {
        const Point2D& q = mesh_.vertices[vi].p;
        if (apex && std::hypot(q.x, q.y) < tol) continue; // the origin is no side
        const Point2D p = sideCoord(q);
        const bool onX = std::fabs(p.x - dom.x0) < tol || std::fabs(p.x - dom.x1) < tol;
        const bool onY = std::fabs(p.y - dom.y0) < tol || std::fabs(p.y - dom.y1) < tol;
        if ((onX && !perX) || (onY && !perY)) wall[vi] = 1;
    }
    return wall;
}

FemEngine::ForceClusters FemEngine::forceClusters() const {
    ForceClusters fc;
    const int nVert = (int)mesh_.vertices.size();
    const int nTri = (int)mesh_.triangles.size();
    std::vector<int> sign;
    periodicClasses(fc.root, sign);
    const std::vector<char> wallV = wallNodeFlags();
    fc.wall.assign(nVert, 0);
    for (int vi = 0; vi < nVert; ++vi)
        if (wallV[vi]) fc.wall[fc.root[vi]] = 1;
    auto isBodyTri = [&](int ti) {
        const int mid = mesh_.triangles[ti].material;
        return mid >= 0 && mid < (int)matData_.size() && matData_[mid].isBody();
    };
    std::vector<int> uf(nVert);
    std::iota(uf.begin(), uf.end(), 0);
    auto find = [&](int i) {
        while (uf[i] != i) { uf[i] = uf[uf[i]]; i = uf[i]; }
        return i;
    };
    for (int ti = 0; ti < nTri; ++ti) {
        if (!isBodyTri(ti)) continue;
        const auto& t = mesh_.triangles[ti];
        const int r0 = find(fc.root[t.v[0]]);
        for (int a = 1; a < 3; ++a) {
            const int ra = find(fc.root[t.v[a]]);
            if (ra != r0) uf[ra] = r0;
        }
    }
    fc.nodeCluster.assign(nVert, -1);
    std::map<int,int> idOf;
    for (int ti = 0; ti < nTri; ++ti) {
        if (!isBodyTri(ti)) continue;
        const auto& t = mesh_.triangles[ti];
        const auto ins = idOf.emplace(find(fc.root[t.v[0]]), (int)fc.clusters.size());
        if (ins.second) fc.clusters.emplace_back();
        const int id = ins.first->second;
        auto& cl = fc.clusters[id];
        ++cl.triangles;
        const int base = baseMaterialOf(t.material);
        if (base >= 0) cl.names.push_back(base);
        for (int a = 0; a < 3; ++a) {
            const int r = fc.root[t.v[a]];
            fc.nodeCluster[r] = id;
            if (fc.wall[r]) cl.wall = true;
        }
    }
    for (auto& cl : fc.clusters) {
        std::sort(cl.names.begin(), cl.names.end());
        cl.names.erase(std::unique(cl.names.begin(), cl.names.end()), cl.names.end());
        for (int n : cl.names) cl.force = cl.force || matData_[n].calcForce;
    }
    return fc;
}

std::vector<FemEngine::BodyForce> FemEngine::virtualWorkForces(const ForceClusters& fc) const {
    // Virtual work of a rigid motion of cluster C: move every node with the
    // weight g_C (1 on C, 0 on the other bodies and the walls) and take the
    // change of the field energy at fixed flux. Only air elements deform, so
    //   F_C = -sum over air elements of area * T(B) grad g_C,
    //   T = (B B - |B|^2 I / 2) / mu0,
    // and the torque is the sum of c x dF at element centroids (T is constant
    // on an element). g_C = (1/d_C) / sum_D (1/d_D) with d_D the graph
    // distance from body D, a partition of unity: the forces of all bodies
    // and the walls ("rest", everything that is not a calc_force cluster)
    // add up to zero exactly, and a lone body (g = 1) feels no force.
    const int nC = (int)fc.clusters.size();
    std::vector<BodyForce> out(nC);
    const int nVert = (int)mesh_.vertices.size();
    const int nTri = (int)mesh_.triangles.size();
    std::vector<int> seedOf(nC, -1);
    int nSeeds = 0;
    for (int c = 0; c < nC; ++c)
        if (fc.clusters[c].force && !fc.clusters[c].wall) seedOf[c] = nSeeds++;
    if (nSeeds == 0) return out;
    const int rest = nSeeds;
    std::vector<int> nodeSeed(nVert, -1);
    bool anyRest = false;
    for (int vi = 0; vi < nVert; ++vi) {
        if (fc.root[vi] != vi) continue;
        const int c = fc.nodeCluster[vi];
        if (c >= 0 && seedOf[c] >= 0) nodeSeed[vi] = seedOf[c];
        else if (c >= 0 || fc.wall[vi]) { nodeSeed[vi] = rest; anyRest = true; }
    }
    const int nS = nSeeds + (anyRest ? 1 : 0);
    if (nS < 2) return out;
    std::vector<std::vector<std::pair<int,double>>> adj(nVert);
    for (const auto& t : mesh_.triangles)
        for (int k = 0; k < 3; ++k) {
            const int a = fc.root[t.v[k]], b = fc.root[t.v[(k+1)%3]];
            const auto& pa = mesh_.vertices[t.v[k]].p;
            const auto& pb = mesh_.vertices[t.v[(k+1)%3]].p;
            const double l = std::hypot(pa.x - pb.x, pa.y - pb.y);
            adj[a].push_back({b, l});
            adj[b].push_back({a, l});
        }
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<std::vector<double>> dist(nS, std::vector<double>(nVert, inf));
    #pragma omp parallel for schedule(dynamic, 1)
    for (int s = 0; s < nS; ++s) {
        auto& d = dist[s];
        std::priority_queue<std::pair<double,int>, std::vector<std::pair<double,int>>, std::greater<>> pq;
        for (int vi = 0; vi < nVert; ++vi)
            if (nodeSeed[vi] == s) { d[vi] = 0.0; pq.push({0.0, vi}); }
        while (!pq.empty()) {
            const auto [du, u] = pq.top();
            pq.pop();
            if (du > d[u]) continue;
            for (const auto& [v, l] : adj[u])
                if (du + l < d[v]) { d[v] = du + l; pq.push({du + l, v}); }
        }
    }
    auto weight = [&](int s, int node) {
        const int n = fc.root[node];
        if (nodeSeed[n] >= 0) return nodeSeed[n] == s ? 1.0 : 0.0;
        double sum = 0.0;
        for (int d = 0; d < nS; ++d) sum += 1.0 / dist[d][n];
        return sum > 0.0 ? (1.0 / dist[s][n]) / sum : 0.0;
    };
    for (int ti = 0; ti < nTri; ++ti) {
        const auto& t = mesh_.triangles[ti];
        if (t.material >= 0 && t.material < (int)matData_.size() && matData_[t.material].isBody()) continue;
        double g[3][2], area = 0.0, signedArea = 0.0;
        const auto& p0 = mesh_.vertices[t.v[0]].p;
        const auto& p1 = mesh_.vertices[t.v[1]].p;
        const auto& p2 = mesh_.vertices[t.v[2]].p;
        triangleGradients(p0, p1, p2, g, area, signedArea);
        if (area < kDegenerate) continue;
        double bx = 0.0, by = 0.0;
        elementFluxDensity(A_, t.v, g, bx, by);
        const double b2 = 0.5 * (bx*bx + by*by);
        const double Txx = (bx*bx - b2) / kMu0, Tyy = (by*by - b2) / kMu0, Txy = bx*by / kMu0;
        const double cx = (p0.x + p1.x + p2.x) / 3.0, cy = (p0.y + p1.y + p2.y) / 3.0;
        for (int c = 0; c < nC; ++c) {
            const int s = seedOf[c];
            if (s < 0) continue;
            const double w[3] = {weight(s, t.v[0]), weight(s, t.v[1]), weight(s, t.v[2])};
            if (w[0] == w[1] && w[1] == w[2]) continue;
            const double gx = w[0]*g[0][0] + w[1]*g[1][0] + w[2]*g[2][0];
            const double gy = w[0]*g[0][1] + w[1]*g[1][1] + w[2]*g[2][1];
            const double fx = -(Txx*gx + Txy*gy) * area, fy = -(Txy*gx + Tyy*gy) * area;
            out[c].fx += fx; out[c].fy += fy; out[c].tq += cx*fy - cy*fx;
        }
    }
    return out;
}

// Forces rows of the current field state.
//
// A calc_force material that forms bodies of its own (contact clusters of
// that material alone, off the walls) gets the partition-of-unity virtual
// work of its clusters (virtualWorkForces): it is evaluated in the air
// around the body only, balances exactly against all other bodies and the
// walls, and converges with the field. A group of touching bodies with a
// calc_force member gets a "_GROUP:a+b" row, the virtual work of the group.
//
// Inside a group, and on a wall, there is no air around a single material,
// and the per-material rows are the Amperian decomposition (below; the FDM
// contract): body X carries its free current J_X and its magnetization
// M_X = (nu0 - nu(|B|)) B + M_source (zero outside X), i.e. the equivalent
// currents J_X + curl M_X, and
//   F_X = integral (J_X + curl M_X) x (B - B_X),
// B_X the field of X's own currents. Everything comes from the current field
// state; nothing is differenced between steps or positions. Its rows of
// touching materials are a source decomposition, not contact tractions, and
// converge slowly with the mesh; the group row is the reliable quantity.
std::vector<FemEngine::ForceRow> FemEngine::computeBodyForces() {
    // Two discrete errors of the Amperian decomposition are removed by
    // construction.
    // 1. Self force. A rigid body exerts no net force on itself, but on an
    //    unstructured mesh X's large self field does not cancel exactly (a
    //    lone magnet got a force of first order in h). The field splits
    //    exactly: with M_ind = (nu0 - nu) B per element, K(nu) A = f_src + f_bc
    //    is identical to K0 A = f_src + f[M_ind] + f_bc, K0 = K(nu0), so
    //    B = sum_Y B_Y + W, B_Y = K0^{-1} f_Y the field of body Y in open
    //    space (below) and W the field of the walls and boundary data. The
    //    discretization of B_X matches that of B, so its subtraction is exact.
    // 2. Unbalanced mutual forces. F_{X<-Y} (X's currents in B_Y) and
    //    F_{Y<-X} are equal and opposite in the continuum but not on the mesh:
    //    for bodies in contact (a magnet in a rotor core) the induced currents
    //    of the iron make the two differ by several percent of a contact force
    //    that is large next to the net force or torque of the assembly. Each
    //    pair therefore enters as (F_{X<-Y} - F_{Y<-X}) / 2:
    //      F_X = F_X[W] + sum_{Y != X} (F_{X<-Y} - F_{Y<-X}) / 2.
    //    Internal forces of an assembly cancel exactly; the force of the
    //    walls (W, X's own images included) is kept.
    // The bodies of the decomposition are the materials that need it (the
    // "atoms") and one body of all other sources: the other sources act on
    // the atoms through their field only, so they need one solve, not one
    // each (an anti-aliased rim has a colour per shade).
    //
    // Discrete currents: J_X per element, and on each edge the sheet current
    // K = M_X x n of the element(s) of X beside it, against the mean field of
    // the two elements. Source-free materials (mu_r = 1, no current, no
    // magnetization) and implicit air carry no current and get no force.
    using ForceAccum = BodyForce;
    const ForceClusters fc = forceClusters();
    const std::vector<BodyForce> vw = virtualWorkForces(fc);
    // Atoms: calc_force materials in a group, and every material of a
    // calc_force cluster on a wall (no air separates it from the wall).
    std::vector<char> atomFlag(baseMaterials_, 0);
    for (const auto& cl : fc.clusters) {
        if (!cl.force) continue;
        for (int n : cl.names)
            if (n < (int)baseMaterials_ && (cl.wall || (cl.names.size() > 1 && matData_[n].calcForce))) atomFlag[n] = 1;
    }
    std::vector<int> atoms;
    for (int n = 0; n < (int)baseMaterials_; ++n) if (atomFlag[n]) atoms.push_back(n);
    const int nTri = (int)mesh_.triangles.size();
    const int nVert = (int)mesh_.vertices.size();
    const double nu0 = 1.0 / kMu0;
    auto isSourceMaterial = [&](int mid) {
        if (mid < 0 || mid >= (int)matData_.size()) return false;
        const auto& md = matData_[mid];
        return md.jz != 0.0 || md.isMagnetic();
    };
    std::vector<double> triBx(nTri, 0.0), triBy(nTri, 0.0), triMx(nTri, 0.0), triMy(nTri, 0.0);
    std::vector<double> triArea(nTri, 0.0);
    std::vector<std::array<double,6>> triGrad(nTri);
    for (int ti = 0; ti < nTri; ++ti) {
        const auto& t = mesh_.triangles[ti];
        double g[3][2], area = 0.0, signedArea = 0.0;
        triangleGradients(mesh_.vertices[t.v[0]].p, mesh_.vertices[t.v[1]].p, mesh_.vertices[t.v[2]].p,
                          g, area, signedArea);
        triGrad[ti] = {g[0][0], g[0][1], g[1][0], g[1][1], g[2][0], g[2][1]};
        if (area < kDegenerate) continue;
        triArea[ti] = area;
        double bx, by;
        elementFluxDensity(A_, t.v, g, bx, by);
        triBx[ti] = bx; triBy[ti] = by;
        const int mid = t.material;
        if (mid < 0 || mid >= (int)matData_.size()) continue; // implicit air: M = 0
        const double chiTerm = nu0 - evalNu(std::hypot(bx, by), mid);
        triMx[ti] = chiTerm * bx; triMy[ti] = chiTerm * by;
        triMx[ti] += elemMx_[ti];
        triMy[ti] += elemMy_[ti];
    }
    // Edges keyed by periodic roots, so the two sides of a seam are one edge.
    // Value: first triangle, second triangle (-1 on the domain boundary), the
    // first one's own edge nodes.
    std::vector<int> same, nodeSign;
    periodicClasses(same, nodeSign);
    std::map<std::pair<int,int>, std::array<int,4>> edgeTris;
    for (int ti = 0; ti < nTri; ++ti) {
        const auto& t = mesh_.triangles[ti];
        for (int k = 0; k < 3; ++k) {
            const int a = t.v[k], b = t.v[(k+1)%3];
            const auto e = std::minmax(same[a], same[b]);
            auto it = edgeTris.find({e.first, e.second});
            if (it == edgeTris.end()) edgeTris[{e.first, e.second}] = {ti, -1, a, b};
            else it->second[1] = ti;
        }
    }
    // Outward unit normal of triangle ti on its edge (va, vb), and the length.
    auto outwardNormal = [&](int ti, int va, int vb, double& nx, double& ny, double& len) {
        const auto& t = mesh_.triangles[ti];
        const auto& p0 = mesh_.vertices[t.v[0]].p;
        const auto& p1 = mesh_.vertices[t.v[1]].p;
        const auto& p2 = mesh_.vertices[t.v[2]].p;
        const double signed2 = (p1.x-p0.x)*(p2.y-p0.y) - (p2.x-p0.x)*(p1.y-p0.y);
        // Walk the edge in the triangle's own order so that, for a CCW
        // triangle, the outward normal is on the right.
        int a = va, b = vb;
        for (int k = 0; k < 3; ++k)
            if (t.v[k] == vb && t.v[(k+1)%3] == va) { a = vb; b = va; }
        const auto& pa = mesh_.vertices[a].p;
        const auto& pb = mesh_.vertices[b].p;
        const double ex = pb.x - pa.x, ey = pb.y - pa.y;
        len = std::hypot(ex, ey);
        const double orient = signed2 > 0.0 ? 1.0 : -1.0;
        nx = len > 0.0 ? orient * ey / len : 0.0;
        ny = len > 0.0 ? -orient * ex / len : 0.0;
    };
    // rc, rs: rotation taking t1's vectors to t0's side of a polar seam
    // (a theta-periodic sector repeats by rotation); identity otherwise.
    struct EdgeInfo { int t0, t1; double s1, nx, ny, len, mx, my, rc = 1.0, rs = 0.0; };
    std::vector<EdgeInfo> edges;
    edges.reserve(edgeTris.size());
    for (const auto& kv : edgeTris) {
        const int va = kv.second[2], vb = kv.second[3], t0 = kv.second[0], t1 = kv.second[1];
        EdgeInfo e{t0, t1, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        outwardNormal(t0, va, vb, e.nx, e.ny, e.len);
        if (e.len < kDegenerate) continue;
        if (t1 >= 0) {
            // Across an antiperiodic seam the neighbour is the negated image.
            int partner = va, partnerB = vb; // t1's copies of va, vb
            for (int k = 0; k < 3; ++k) {
                if (same[mesh_.triangles[t1].v[k]] == same[va]) partner = mesh_.triangles[t1].v[k];
                if (same[mesh_.triangles[t1].v[k]] == same[vb]) partnerB = mesh_.triangles[t1].v[k];
            }
            e.s1 = nodeSign[va] * nodeSign[partner];
            if (polar() && (partner != va || partnerB != vb)) {
                const auto& qa = mesh_.vertices[partner].p;
                const auto& qb = mesh_.vertices[partnerB].p;
                const auto& pa0 = mesh_.vertices[va].p;
                const auto& pb0 = mesh_.vertices[vb].p;
                double phi = std::atan2(pa0.y + pb0.y, pa0.x + pb0.x) - std::atan2(qa.y + qb.y, qa.x + qb.x);
                phi -= 2.0 * M_PI * std::round(phi / (2.0 * M_PI));
                e.rc = std::cos(phi); e.rs = std::sin(phi);
            }
        }
        const auto& pa = mesh_.vertices[va].p;
        const auto& pb = mesh_.vertices[vb].p;
        e.mx = 0.5*(pa.x + pb.x); e.my = 0.5*(pa.y + pb.y);
        edges.push_back(e);
    }

    // B_Y in open space: the field solve repeated for Y's currents alone
    // (nu0 everywhere), with every nonperiodic side a Dirichlet side holding
    // the free-space potential of those currents (Biot-Savart, the periodic
    // lattice kernel along a periodic direction; periodic seams merged as in
    // the field solve). One factorization serves all bodies. A doubly
    // periodic domain has no wall: there B_Y is the field solve itself
    // (homogeneous data, gauge pin), and a net current is balanced by a
    // uniform background (the backgrounds of all bodies cancel).
    // Known limit: the torque of X's own periodic images on X is removed with
    // B_X (their net force is zero, their torque is not).
    const DomainRect dom = domain();
    const bool perX = meshOpts_.periodicX, perY = meshOpts_.periodicY;
    auto antiSide = [&](const char* side) {
        const auto& bcs = config_["boundary_conditions"];
        return bcs && bcs[side] && configNumber(bcs[side]["value"], 0.0, std::string("boundary_conditions.") + side + ".value") < 0.0;
    };
    const bool antiX = perX && (antiSide("left") || antiSide("right"));
    const bool antiY = perY && (antiSide("bottom") || antiSide("top"));
    std::map<int,double> openFixed; // nodes of the nonperiodic sides
    {
        const double tol = kSideTolerance * std::max({std::fabs(dx_), std::fabs(dy_), kBarycentricTolerance});
        for (int vi = 0; vi < nVert; ++vi) {
            const Point2D p = sideCoord(mesh_.vertices[vi].p);
            const bool onX = std::fabs(p.x - dom.x0) < tol || std::fabs(p.x - dom.x1) < tol;
            const bool onY = std::fabs(p.y - dom.y0) < tol || std::fabs(p.y - dom.y1) < tol;
            if ((onX && !perX) || (onY && !perY)) openFixed[vi] = 0.0;
        }
    }
    const bool openSpace = !openFixed.empty();
    // Free-space kernel A = integral J G: G = -(mu0/2pi) ln r, or its lattice
    // sum along the periodic direction (period L, alternating signs when
    // anti-periodic), written with cosh t - cos u = 2 sinh^2(t/2) + 2 sin^2(u/2).
    // Polar: the theta seam of a full turn is no boundary (free kernel); a
    // periodic sector of 2 pi/N repeats by rotation (kDir 3, N copies, or
    // N/2 with alternating signs when anti-periodic).
    const bool thetaPer = polar() && (meshOpts_.polar.rOnColumns ? perY : perX);
    int kDir = perX ? 1 : (perY ? 2 : 0);
    const double kL = perX ? dom.x1 - dom.x0 : (perY ? dom.y1 - dom.y0 : 0.0);
    const bool kAnti = perX ? antiX : antiY;
    double rotTheta = 0.0; // sector angle
    int rotN = 0;          // copies over the turn (of the doubled sector when anti-periodic)
    if (polar()) {
        kDir = 0;
        if (thetaPer && !polarFullTurn()) {
            rotTheta = (meshOpts_.polar.rOnColumns ? dom.y1 - dom.y0 : dom.x1 - dom.x0) / dx_ * meshOpts_.polar.dtheta;
            const double copies = 2.0 * M_PI / (kAnti ? 2.0 * rotTheta : rotTheta);
            if (std::fabs(copies - std::round(copies)) < kSectorCountTolerance && std::round(copies) >= 1.0) {
                kDir = 3;
                rotN = (int)std::round(copies);
            } else {
                std::cerr << "[WARNING] FEM forces: the periodic sector is not 2*pi/N"
                          << (kAnti ? " (anti-periodic: 2*pi/(2N))" : "")
                          << "; the open-space field of a body uses its nearest copy only" << std::endl;
            }
        }
    }
    const double rotR = polar() ? meshOpts_.polar.rStart + ((meshOpts_.polar.rOnColumns ? nx_ : ny_) - 1) * meshOpts_.polar.dr : 1.0;
    const double PI = kPi;
    const double gc = kMu0 / (4.0 * PI);
    auto logSinh2 = [](double a, double s2) { // ln(2 sinh^2 a + 2 s2)
        a = std::fabs(a);
        if (a > 30.0) return 2.0 * a - std::log(2.0) + std::log1p(4.0 * s2 * std::exp(-2.0 * a));
        const double sh = std::sinh(a);
        return std::log(2.0 * sh * sh + 2.0 * s2);
    };
    // ln|z^n - s z0^n|^2 - 2n ln rotR (s = +-1), stable for large n.
    auto logPow = [&](double px, double py, double sx, double sy, int n, double sgn) {
        double rp = std::hypot(px, py) / rotR, rs = std::hypot(sx, sy) / rotR;
        double psi = n * (std::atan2(sy, sx) - std::atan2(py, px)) + (sgn < 0.0 ? M_PI : 0.0);
        if (rp < rs) std::swap(rp, rs); // ln|z^n - w^n| is symmetric
        const double big = 2.0 * n * std::log(rp);
        const double rho = rp > 0.0 ? std::exp(n * (std::log(rs) - std::log(rp))) : 0.0;
        const double sh = std::sin(0.5 * psi);
        return big + std::log((1.0 - rho) * (1.0 - rho) + 4.0 * rho * sh * sh);
    };
    auto kernel = [&](double px, double py, double sx, double sy) {
        const double rx = px - sx, ry = py - sy;
        if (kDir == 3) {
            if (!kAnti) return -gc * logPow(px, py, sx, sy, rotN, 1.0);
            return -gc * (logPow(px, py, sx, sy, rotN, 1.0) - logPow(px, py, sx, sy, rotN, -1.0));
        }
        if (kDir == 0) return -gc * std::log(rx*rx + ry*ry);
        const double u = kDir == 1 ? rx : ry, t = kDir == 1 ? ry : rx;
        if (!kAnti) {
            const double s = std::sin(PI * u / kL);
            return -gc * logSinh2(PI * t / kL, s*s);
        }
        const double s = std::sin(0.5 * PI * u / kL), c = std::cos(0.5 * PI * u / kL);
        return -gc * (logSinh2(0.5 * PI * t / kL, s*s) - logSinh2(0.5 * PI * t / kL, c*c));
    };
    // Displacement (rx, ry) of (px, py) from the nearest image of the
    // source point (cx, cy), and the image's sign.
    auto nearestImage = [&](double px, double py, double cx, double cy, double& rx, double& ry) {
        rx = px - cx; ry = py - cy;
        if (kDir == 3) {
            // Rotate p back by k sector angles to the copy nearest to c.
            double dphi = std::atan2(py, px) - std::atan2(cy, cx);
            dphi -= 2.0 * M_PI * std::round(dphi / (2.0 * M_PI));
            const double k = std::round(dphi / rotTheta);
            const double c = std::cos(-k * rotTheta), s = std::sin(-k * rotTheta);
            rx = c * px - s * py - cx; ry = s * px + c * py - cy;
            return (kAnti && std::fmod(std::fabs(k), 2.0) == 1.0) ? -1.0 : 1.0;
        }
        if (kDir == 0) return 1.0;
        double& u = kDir == 1 ? rx : ry;
        const double n = std::round(u / kL);
        u -= n * kL;
        return (kAnti && std::fmod(std::fabs(n), 2.0) == 1.0) ? -1.0 : 1.0;
    };
    // integral of -(mu0/2pi) ln|p - s| over the segment a-b, exact.
    auto segmentLog = [&](double px, double py, double ax, double ay, double bx, double by) {
        const double ex = bx - ax, ey = by - ay, len = std::hypot(ex, ey);
        if (len <= 0.0) return 0.0;
        const double tx = ex / len, ty = ey / len;
        const double z1 = (ax - px) * tx + (ay - py) * ty, z2 = z1 + len;
        const double h = std::fabs((ax - px) * ty - (ay - py) * tx);
        auto F = [&](double z) {
            const double r2 = z*z + h*h;
            double v = (r2 > 0.0 ? 0.5 * z * std::log(r2) : 0.0) - z;
            if (h > 0.0) v += h * std::atan(z / h);
            return v;
        };
        return -2.0 * gc * (F(z2) - F(z1));
    };
    // Potential at (px, py) of a uniform sheet current k [A/m] on a-b: the
    // nearest-image log part exactly, the smooth rest by 4-point Gauss.
    auto sheetPotential = [&](double px, double py, double ax, double ay, double bx, double by, double k) {
        const double cx = 0.5*(ax+bx), cy = 0.5*(ay+by);
        double rx, ry;
        const double sigma = nearestImage(px, py, cx, cy, rx, ry);
        const double ox = (px - cx) - rx, oy = (py - cy) - ry; // image shift
        double v = sigma * segmentLog(px - ox, py - oy, ax, ay, bx, by);
        if (kDir != 0) {
            const double* gx = kGauss4Nodes;
            const double* gw = kGauss4Weights;
            const double len = std::hypot(bx-ax, by-ay);
            for (int q = 0; q < kGauss4Points; ++q) {
                const double sx = cx + 0.5*gx[q]*(bx-ax), sy = cy + 0.5*gx[q]*(by-ay);
                const double dxs = px - sx, dys = py - sy;
                v += 0.5 * len * gw[q] * (kernel(px, py, sx, sy) + sigma * gc * std::log((dxs-ox)*(dxs-ox) + (dys-oy)*(dys-oy)));
            }
        }
        return k * v;
    };
    // Potential at (px, py) of a uniform current density j on a triangle:
    // degree-5 Dunavant rule, split near the point.
    std::function<double(double,double,const double*,const double*,const double*,int)> triPotential =
        [&](double px, double py, const double* a, const double* b, const double* c, int depth) {
        const double cx = (a[0]+b[0]+c[0])/3.0, cy = (a[1]+b[1]+c[1])/3.0;
        const double area = 0.5 * std::fabs((b[0]-a[0])*(c[1]-a[1]) - (c[0]-a[0])*(b[1]-a[1]));
        const double diam = std::max({std::hypot(b[0]-a[0], b[1]-a[1]), std::hypot(c[0]-b[0], c[1]-b[1]),
                                      std::hypot(a[0]-c[0], a[1]-c[1])});
        double rx, ry;
        nearestImage(px, py, cx, cy, rx, ry);
        const double dist = std::hypot(rx, ry);
        if (dist > kFarFieldDiameters * diam) return area * kernel(px, py, cx, cy);
        if (dist < kNearFieldDiameters * diam && depth < kMaxSubdivision) {
            const double ab[2] = {0.5*(a[0]+b[0]), 0.5*(a[1]+b[1])};
            const double bc[2] = {0.5*(b[0]+c[0]), 0.5*(b[1]+c[1])};
            const double ca[2] = {0.5*(c[0]+a[0]), 0.5*(c[1]+a[1])};
            return triPotential(px, py, a, ab, ca, depth+1) + triPotential(px, py, ab, b, bc, depth+1) +
                   triPotential(px, py, ca, bc, c, depth+1) + triPotential(px, py, ab, bc, ca, depth+1);
        }
        const double* w = kDunavant5Weights;
        const auto& l = kDunavant5Barycentric;
        double v = 0.0;
        for (int q = 0; q < kDunavant5Points; ++q) {
            const double qx = l[q][0]*a[0] + l[q][1]*b[0] + l[q][2]*c[0];
            const double qy = l[q][0]*a[1] + l[q][1]*b[1] + l[q][2]*c[1];
            v += w[q] * kernel(px, py, qx, qy);
        }
        return area * v;
    };

    // The force bodies of the Amperian decomposition ("atoms": calc_force
    // materials whose cluster has other bodies or touches a wall, and every
    // material of a calc_force cluster on a wall) and, as one more body, all
    // other sources together: the wall field W needs every source's open-space
    // field removed, and the other sources only act as one field.
    std::vector<char> present(matData_.size(), 0);
    for (const auto& t : mesh_.triangles)
        if (t.material >= 0 && t.material < (int)matData_.size()) present[t.material] = 1;
    std::vector<std::vector<char>> bodies; // material membership
    std::vector<int> atomBase;             // base material of each atom
    for (int n : atoms) {
        std::vector<char> member(matData_.size(), 0);
        bool any = false;
        for (int mid = 0; mid < (int)matData_.size(); ++mid)
            if (baseMaterialOf(mid) == n && present[mid] && isSourceMaterial(mid)) member[mid] = 1, any = true;
        if (!any) continue; // no source in this step: no force
        bodies.push_back(member);
        atomBase.push_back(n);
    }
    const int nAtoms = (int)bodies.size();
    {
        std::vector<char> rest(matData_.size(), 0);
        bool any = false;
        for (int mid = 0; mid < (int)matData_.size(); ++mid) {
            bool inAtom = false;
            for (const auto& b : bodies) inAtom = inAtom || b[mid];
            if (!inAtom && present[mid] && isSourceMaterial(mid)) { rest[mid] = 1; any = true; }
        }
        if (any) bodies.push_back(rest);
    }
    auto inBody = [&](const std::vector<char>& member, int mid) {
        return mid >= 0 && mid < (int)member.size() && member[mid];
    };

    // K0 = K(nu0) on the unknowns of the self solve, factorized once.
    const auto fixedNodes = openSpace ? openFixed : dirichletNodes();
    std::vector<int> freeNodes, dofSigns;
    const std::vector<int> roots = periodicDofRoots(fixedNodes, freeNodes, dofSigns);
    const int nFree = (int)freeNodes.size();
    const bool returnPath = openSpace || hasCurrentReturn();
    SpMat K0ff;
    Eigen::SimplicialLDLT<SpMat> k0ldlt;
    // Couplings of unknowns to fixed nodes, for the Dirichlet lift.
    std::vector<std::tuple<int,int,double>> lift;
    if (nAtoms > 0 && nFree > 0) {
        std::vector<Eigen::Triplet<double>> trips;
        trips.reserve((size_t)nTri * 9);
        for (int ti = 0; ti < nTri; ++ti) {
            if (triArea[ti] <= 0.0) continue;
            const auto& t = mesh_.triangles[ti];
            const auto& g = triGrad[ti];
            for (int a = 0; a < 3; ++a) {
                const int ra = roots[t.v[a]];
                if (ra < 0) continue;
                for (int b = 0; b < 3; ++b) {
                    const double kab = nu0 * triArea[ti] * (g[2*a]*g[2*b] + g[2*a+1]*g[2*b+1]) * dofSigns[t.v[a]];
                    const int rb = roots[t.v[b]];
                    if (rb >= 0) trips.push_back({ra, rb, kab * dofSigns[t.v[b]]});
                    else if (openSpace) lift.emplace_back(ra, t.v[b], kab);
                }
            }
        }
        if (!openSpace) {
            std::vector<Eigen::Triplet<double>> robin;
            appendRobinTriplets(robin);
            for (const auto& r : robin) {
                const int ra = roots[r.row()], rb = roots[r.col()];
                if (ra >= 0 && rb >= 0) trips.push_back({ra, rb, r.value() * dofSigns[r.row()] * dofSigns[r.col()]});
            }
        }
        K0ff.resize(nFree, nFree);
        K0ff.setFromTriplets(trips.begin(), trips.end());
        k0ldlt.compute(K0ff);
    }
    // Lumped area of each unknown, for the uniform balancing current.
    Eigen::VectorXd lumped = Eigen::VectorXd::Zero(nFree);
    if (!returnPath)
        for (int ti = 0; ti < nTri; ++ti)
            for (int a = 0; a < 3; ++a) {
                const int r = roots[mesh_.triangles[ti].v[a]];
                if (r >= 0) lumped[r] += triArea[ti] / 3.0;
            }
    // Sheet current of a body on edge e: K = M x n of the body's side(s).
    auto sheetCurrent = [&](const EdgeInfo& e, const std::vector<char>& member) {
        const bool in0 = inBody(member, mesh_.triangles[e.t0].material);
        const bool in1 = e.t1 >= 0 && inBody(member, mesh_.triangles[e.t1].material);
        double k = 0.0;
        if (in0) k += triMx[e.t0]*e.ny - triMy[e.t0]*e.nx;
        if (in1) {
            if (polar()) { // t1's magnetization turned to t0's side
                const double mx1 = e.rc * triMx[e.t1] - e.rs * triMy[e.t1];
                const double my1 = e.rs * triMx[e.t1] + e.rc * triMy[e.t1];
                k -= e.s1 * (mx1*e.ny - my1*e.nx);
            } else k -= e.s1 * (triMx[e.t1]*e.ny - triMy[e.t1]*e.nx); // n_1 = -n_0
        }
        return k;
    };
    // Field of the currents of a body, per triangle (see above).
    bool selfFieldOk = true;
    auto bodyField = [&](const std::vector<char>& member, std::vector<double>& fx, std::vector<double>& fy) {
        Eigen::VectorXd rf = Eigen::VectorXd::Zero(nFree);
        double netLoad = 0.0; // over every node, fixed ones included
        for (int ti = 0; ti < nTri; ++ti) {
            const auto& t = mesh_.triangles[ti];
            if (!inBody(member, t.material) || triArea[ti] <= 0.0) continue;
            const double jz = appliedJz(t.material);
            const auto& g = triGrad[ti];
            for (int a = 0; a < 3; ++a) {
                const double load = jz * triArea[ti] / 3.0 +
                                    triArea[ti] * (triMx[ti] * g[2*a+1] - triMy[ti] * g[2*a]);
                netLoad += load;
                const int r = roots[t.v[a]];
                if (r >= 0) rf[r] += dofSigns[t.v[a]] * load;
            }
        }
        // Without a return path the net current of the body (zero for a
        // magnetization) is balanced by a uniform background. It is summed
        // over all nodes: a fixed (gauge) node's load is part of it too.
        if (!returnPath && lumped.sum() > 0.0) rf -= (netLoad / lumped.sum()) * lumped;
        std::map<int,double> wall; // free-space potential of the body on the walls
        if (openSpace) {
            // Sources: sheet segments and current-carrying elements, binned
            // in cells. A cell far from a wall node (free kernel) acts by its
            // multipole expansion, exact to ~1e-7; near cells, and all cells
            // under the periodic kernel, are summed directly.
            struct Item { double ax, ay, bx, by, cx, cy, q; int tri; }; // tri < 0: sheet
            std::vector<Item> items;
            for (const auto& e : edges) {
                const double k = sheetCurrent(e, member);
                if (k == 0.0) continue;
                const double hx = 0.5 * e.len * e.ny, hy = -0.5 * e.len * e.nx; // half tangent
                items.push_back({e.mx - hx, e.my - hy, e.mx + hx, e.my + hy, 0.0, 0.0, k, -1});
            }
            for (int ti = 0; ti < nTri; ++ti) {
                const int mid = mesh_.triangles[ti].material;
                if (!inBody(member, mid) || triArea[ti] <= 0.0) continue;
                const double jz = appliedJz(mid);
                if (jz != 0.0) items.push_back({0.0, 0.0, 0.0, 0.0, 0.0, 0.0, jz, ti});
            }
            const int nc = kForceCells;
            const DomainRect cbox = physicalBox();
            const double cw = (cbox.x1 - cbox.x0) / nc, ch = (cbox.y1 - cbox.y0) / nc;
            std::vector<std::vector<int>> cellItems((size_t)nc * nc);
            for (int i = 0; i < (int)items.size(); ++i) {
                auto& it = items[i];
                if (it.tri >= 0) {
                    const auto& t = mesh_.triangles[it.tri];
                    it.cx = (mesh_.vertices[t.v[0]].p.x + mesh_.vertices[t.v[1]].p.x + mesh_.vertices[t.v[2]].p.x) / 3.0;
                    it.cy = (mesh_.vertices[t.v[0]].p.y + mesh_.vertices[t.v[1]].p.y + mesh_.vertices[t.v[2]].p.y) / 3.0;
                } else { it.cx = 0.5*(it.ax + it.bx); it.cy = 0.5*(it.ay + it.by); }
                const int cx = std::max(0, std::min(nc-1, (int)std::floor((it.cx - cbox.x0) / cw)));
                const int cy = std::max(0, std::min(nc-1, (int)std::floor((it.cy - cbox.y0) / ch)));
                cellItems[(size_t)cy * nc + cx].push_back(i);
            }
            constexpr int P = kMultipoleOrder;
            struct Cell { std::complex<double> zc; double radius = 0.0; std::array<std::complex<double>, P+1> Q{}; };
            std::vector<Cell> cells;
            std::vector<const std::vector<int>*> cellList;
            const double* dw = kDunavant5Weights;
            const auto& dl = kDunavant5Barycentric;
            for (int c = 0; c < nc * nc; ++c) {
                if (cellItems[c].empty()) continue;
                Cell cell;
                cell.zc = {cbox.x0 + (c % nc + 0.5) * cw, cbox.y0 + (c / nc + 0.5) * ch};
                for (int i : cellItems[c]) {
                    const auto& it = items[i];
                    if (it.tri < 0) {
                        const std::complex<double> a(it.ax, it.ay), b(it.bx, it.by);
                        cell.radius = std::max({cell.radius, std::abs(a - cell.zc), std::abs(b - cell.zc)});
                        // integral over the segment of (z - zc)^k |dz|
                        const std::complex<double> scale = std::abs(b - a) / (b - a);
                        std::complex<double> pa = a - cell.zc, pb = b - cell.zc;
                        for (int k = 0; k <= P; ++k) {
                            cell.Q[k] += it.q * scale * (pb - pa) / double(k + 1);
                            pa *= a - cell.zc; pb *= b - cell.zc;
                        }
                    } else {
                        const auto& t = mesh_.triangles[it.tri];
                        std::complex<double> v[3];
                        for (int a = 0; a < 3; ++a) {
                            v[a] = {mesh_.vertices[t.v[a]].p.x, mesh_.vertices[t.v[a]].p.y};
                            cell.radius = std::max(cell.radius, std::abs(v[a] - cell.zc));
                        }
                        for (int q = 0; q < kDunavant5Points; ++q) {
                            const std::complex<double> d = dl[q][0]*v[0] + dl[q][1]*v[1] + dl[q][2]*v[2] - cell.zc;
                            std::complex<double> pw = 1.0;
                            for (int k = 0; k <= P; ++k) { cell.Q[k] += it.q * triArea[it.tri] * dw[q] * pw; pw *= d; }
                        }
                    }
                }
                cells.push_back(cell);
                cellList.push_back(&cellItems[c]);
            }
            std::vector<int> wallNodes;
            for (const auto& kv : openFixed) wallNodes.push_back(kv.first);
            std::vector<double> wallValue(wallNodes.size(), 0.0);
            #pragma omp parallel for schedule(dynamic, 16)
            for (int w = 0; w < (int)wallNodes.size(); ++w) {
                const auto& p = mesh_.vertices[wallNodes[w]].p;
                const std::complex<double> z(p.x, p.y);
                double v = 0.0;
                for (size_t c = 0; c < cells.size(); ++c) {
                    const auto& cell = cells[c];
                    const std::complex<double> d = z - cell.zc;
                    if (kDir == 0 && std::abs(d) > kMultipoleRadiusRatio * cell.radius) {
                        std::complex<double> s = cell.Q[0] * std::log(d), inv = 1.0 / d, pw = inv;
                        for (int k = 1; k <= P; ++k) { s -= cell.Q[k] * pw / double(k); pw *= inv; }
                        v += -2.0 * gc * s.real();
                        continue;
                    }
                    for (int i : *cellList[c]) {
                        const auto& it = items[i];
                        if (it.tri < 0) { v += sheetPotential(p.x, p.y, it.ax, it.ay, it.bx, it.by, it.q); continue; }
                        const auto& t = mesh_.triangles[it.tri];
                        const auto& q0 = mesh_.vertices[t.v[0]].p;
                        const auto& q1 = mesh_.vertices[t.v[1]].p;
                        const auto& q2 = mesh_.vertices[t.v[2]].p;
                        const double a[2] = {q0.x, q0.y}, b[2] = {q1.x, q1.y}, cc[2] = {q2.x, q2.y};
                        v += it.q * triPotential(p.x, p.y, a, b, cc, 0);
                    }
                }
                wallValue[w] = v;
            }
            for (size_t w = 0; w < wallNodes.size(); ++w) wall[wallNodes[w]] = wallValue[w];
            for (const auto& l : lift) rf[std::get<0>(l)] -= std::get<2>(l) * wall[std::get<1>(l)];
        }
        Eigen::VectorXd af;
        if (nFree > 0 && !(ldltSolveChecked(k0ldlt, K0ff, rf, af) || luSolve(K0ff, rf, af))) {
            selfFieldOk = false;
            af = Eigen::VectorXd::Zero(nFree);
        }
        fx.assign(nTri, 0.0); fy.assign(nTri, 0.0);
        for (int ti = 0; ti < nTri; ++ti) {
            const auto& t = mesh_.triangles[ti];
            const auto& g = triGrad[ti];
            for (int a = 0; a < 3; ++a) {
                const int r = roots[t.v[a]];
                double av = 0.0;
                if (r >= 0) av = dofSigns[t.v[a]] * af[r];
                else if (openSpace) av = wall[t.v[a]];
                fx[ti] += av * g[2*a+1]; fy[ti] += -av * g[2*a];
            }
        }
    };
    // Force and torque of the currents of a body in the field (fx, fy):
    // J x B at element centroids, and the sheet currents against the mean
    // field of the two elements of each edge.
    auto forceIn = [&](const std::vector<char>& member, const std::vector<double>& fx, const std::vector<double>& fy) {
        ForceAccum acc;
        auto add = [&](double gx, double gy, double px, double py) {
            acc.fx += gx; acc.fy += gy; acc.tq += px*gy - py*gx;
        };
        for (int ti = 0; ti < nTri; ++ti) {
            const auto& t = mesh_.triangles[ti];
            if (!inBody(member, t.material) || triArea[ti] <= 0.0) continue;
            const double jz = appliedJz(t.material);
            if (jz == 0.0) continue;
            const auto& p0 = mesh_.vertices[t.v[0]].p;
            const auto& p1 = mesh_.vertices[t.v[1]].p;
            const auto& p2 = mesh_.vertices[t.v[2]].p;
            const double I = jz * triArea[ti];
            add(-I * fy[ti], I * fx[ti], (p0.x+p1.x+p2.x)/3.0, (p0.y+p1.y+p2.y)/3.0);
        }
        for (const auto& e : edges) {
            const double k = sheetCurrent(e, member);
            if (k == 0.0) continue;
            double bx = fx[e.t0], by = fy[e.t0];
            if (e.t1 >= 0) {
                const double fx1 = polar() ? e.rc * fx[e.t1] - e.rs * fy[e.t1] : fx[e.t1];
                const double fy1 = polar() ? e.rs * fx[e.t1] + e.rc * fy[e.t1] : fy[e.t1];
                bx = 0.5*(bx + e.s1*fx1); by = 0.5*(by + e.s1*fy1);
            }
            add(-k * e.len * by, k * e.len * bx, e.mx, e.my);
        }
        return acc;
    };
    // Pair forces P[Z][Y] (Z in the field of Y) for every pair with an atom,
    // and the wall field W = B - sum_Y B_Y.
    const int nBodies = (int)bodies.size();
    std::vector<std::vector<ForceAccum>> pair(nBodies, std::vector<ForceAccum>(nBodies));
    std::vector<double> wallBx = triBx, wallBy = triBy, fx, fy;
    std::vector<ForceAccum> atomForce(nAtoms);
    if (nAtoms > 0) {
        for (int y = 0; y < nBodies; ++y) {
            bodyField(bodies[y], fx, fy);
            for (int ti = 0; ti < nTri; ++ti) { wallBx[ti] -= fx[ti]; wallBy[ti] -= fy[ti]; }
            for (int z = 0; z < nBodies; ++z)
                if (z != y && (z < nAtoms || y < nAtoms)) pair[z][y] = forceIn(bodies[z], fx, fy);
        }
        if (!selfFieldOk)
            std::cerr << "[WARNING] FEM forces: a body-field solve failed; forces include its self term" << std::endl;
        for (int x = 0; x < nAtoms; ++x) {
            ForceAccum f = forceIn(bodies[x], wallBx, wallBy);
            for (int y = 0; y < nBodies; ++y) {
                if (y == x) continue;
                f.fx += 0.5 * (pair[x][y].fx - pair[y][x].fx);
                f.fy += 0.5 * (pair[x][y].fy - pair[y][x].fy);
                f.tq += 0.5 * (pair[x][y].tq - pair[y][x].tq);
            }
            atomForce[x] = f;
        }
    }
    auto atomOf = [&](int base) {
        for (int x = 0; x < nAtoms; ++x) if (atomBase[x] == base) return x;
        return -1;
    };

    // Rows: every calc_force material in configuration order, then the groups.
    std::vector<ForceRow> rows;
    for (int m = 0; m < (int)baseMaterials_ && m < (int)matData_.size(); ++m) {
        const auto& md = matData_[m];
        if (!md.calcForce || md.antiAliased) continue;
        ForceRow row;
        row.name = md.name;
        row.rgb = md.rgb;
        row.group = false;
        for (int ti = 0; ti < nTri; ++ti)
            if (baseMaterialOf(mesh_.triangles[ti].material) == m) ++row.f.count;
        if (atomFlag[m]) {
            const int x = atomOf(m);
            if (x >= 0) { row.f.fx = atomForce[x].fx; row.f.fy = atomForce[x].fy; row.f.tq = atomForce[x].tq; }
        } else {
            for (size_t c = 0; c < fc.clusters.size(); ++c) {
                const auto& cl = fc.clusters[c];
                if (cl.names.size() == 1 && cl.names[0] == m && cl.force && !cl.wall) {
                    row.f.fx += vw[c].fx; row.f.fy += vw[c].fy; row.f.tq += vw[c].tq;
                }
            }
        }
        rows.push_back(row);
    }
    // Groups: touching bodies with a calc_force material, keyed by their
    // materials (clusters of the same materials add up), in configuration
    // order of their materials.
    std::map<std::vector<int>, size_t> groupRow;
    for (const auto& cl : fc.clusters)
        if (cl.force && cl.names.size() >= 2) groupRow.emplace(cl.names, 0);
    for (auto& kv : groupRow) {
        ForceRow row;
        row.name = "_GROUP:";
        for (size_t k = 0; k < kv.first.size(); ++k)
            row.name += (k ? "+" : "") + matData_[kv.first[k]].name;
        row.group = true;
        for (int n : kv.first)
            if (matData_[n].calcForce) { row.rgb = matData_[n].rgb; break; }
        kv.second = rows.size();
        rows.push_back(row);
    }
    for (size_t c = 0; c < fc.clusters.size(); ++c) {
        const auto& cl = fc.clusters[c];
        if (!cl.force || cl.names.size() < 2) continue;
        BodyForce& f = rows[groupRow.at(cl.names)].f;
        f.count += cl.triangles;
        if (!cl.wall) { f.fx += vw[c].fx; f.fy += vw[c].fy; f.tq += vw[c].tq; }
    }
    // A group on a wall: the sum of its materials' Amperian forces (their
    // mutual forces cancel exactly), once per group.
    for (const auto& kv : groupRow) {
        bool onWall = false;
        for (const auto& cl : fc.clusters) onWall = onWall || (cl.names == kv.first && cl.force && cl.wall);
        if (!onWall) continue;
        // Known limit: the Amperian force of a material covers all of its
        // elements, so a member material that also lies outside this group
        // (another body) adds that body's force to the row.
        int outside = 0;
        for (const auto& cl : fc.clusters) {
            if (cl.names == kv.first) continue;
            for (int n : kv.first)
                if (std::find(cl.names.begin(), cl.names.end(), n) != cl.names.end()) { ++outside; break; }
        }
        if (outside > 0 && !chunkWorker_ && !std::exchange(groupWallWarned_, true))
            std::cerr << "[WARNING] FEM forces: " << rows[kv.second].name << " touches a wall, so its row is the sum "
                      << "of its materials' forces, which also include " << outside << " other bod"
                      << (outside == 1 ? "y" : "ies") << " of the same materials" << std::endl;
        BodyForce& f = rows[kv.second].f;
        f.fx = f.fy = f.tq = 0.0;
        for (int n : kv.first) {
            const int x = atomOf(n);
            if (x < 0) continue;
            f.fx += atomForce[x].fx; f.fy += atomForce[x].fy; f.tq += atomForce[x].tq;
        }
    }
    return rows;
}

// Flux linkage of the configured paths (material-pair averages or
// start-end differences of Az) for this step; Az is the exported
// pixel-lattice potential.
void FemEngine::updateFluxLinkage(const Eigen::MatrixXd& Az, const std::string& outDir) {
    if (!config_["flux_linkage"]) return;
    auto sampleAz = [&](double x, double y, double& value) {
        const int ti = findTriangle(x, y);
        if (ti < 0) return false;
        double l0,l1,l2;
        if (!pointInTri(x,y,mesh_,ti,l0,l1,l2)) return false;
        const auto& t = mesh_.triangles[ti];
        value = l0*A_[t.v[0]] + l1*A_[t.v[1]] + l2*A_[t.v[2]];
        return true;
    };
    std::vector<std::string> names;
    std::vector<double> values;
    for (const auto& p : config_["flux_linkage"]) {
        names.push_back(p["name"] ? p["name"].as<std::string>() : "path");
        const bool hasA = (bool)p["material_a"], hasB = (bool)p["material_b"];
        const bool useMat = hasA || hasB || (p["use_material"] && p["use_material"].as<bool>());
        double phi = std::numeric_limits<double>::quiet_NaN();
        if (useMat) {
            const std::string ma = hasA ? p["material_a"].as<std::string>() : "";
            const std::string mb = hasB ? p["material_b"].as<std::string>() : "";
            double sa = 0.0, sb = 0.0, wa = 0.0, wb = 0.0;
            int ca = 0, cb = 0;
            for (int iy = 0; iy < ny_; ++iy) {
                for (int ix = 0; ix < nx_; ++ix) {
                    const int midx = mask_[iy*nx_+ix];
                    const std::string mname = (midx >= 0 && midx < (int)matData_.size()) ? matData_[midx].name : "air";
                    if ((!hasA || mname != ma) && (!hasB || mname != mb)) continue;
                    const double a = Az(ix, iy);
                    if (!std::isfinite(a)) continue;
                    // Polar: weight r (the cell Jacobian), as the FDM.
                    const double w = polar() ? meshOpts_.polar.rStart +
                        (meshOpts_.polar.rOnColumns ? ix : iy) * meshOpts_.polar.dr : 1.0;
                    if (hasA && mname == ma) { sa += w * a; wa += w; ++ca; }
                    if (hasB && mname == mb) { sb += w * a; wb += w; ++cb; }
                }
            }
            if ((!hasA || ca > 0) && (!hasB || cb > 0))
                phi = (wa > 0.0 ? sa/wa : 0.0) - (wb > 0.0 ? sb/wb : 0.0);
        } else if (p["start"] && p["end"]) {
            const auto s = p["start"].as<std::vector<double>>();
            const auto e = p["end"].as<std::vector<double>>();
            double a0 = 0.0, a1 = 0.0;
            if (s.size() >= 2 && e.size() >= 2 && sampleAz(s[0], s[1], a0) && sampleAz(e[0], e[1], a1))
                phi = a1 - a0;
        }
        values.push_back(phi);
    }
    // All steps so far, rewritten after every step (as the FDM).
    if (step_ == 0) fluxRows_.clear();
    fluxNames_ = names;
    if ((int)fluxRows_.size() < step_ + 1) fluxRows_.resize(step_ + 1);
    fluxRows_[step_] = values;
    // Chunks of a parallel sweep leave the shared files to the merge (run()).
    if (!chunked_) writeFluxFiles(outDir);
}

void FemEngine::writeFluxFiles(const std::string& outDir) const {
    if (fluxNames_.empty()) return;
    fs::create_directories(fs::path(outDir) / "FluxLinkage");
    std::ofstream fl(outDir + "/FluxLinkage/flux_linkage.csv");
    fl << "step";
    for (const auto& name : fluxNames_) fl << "," << name;
    fl << "\n";
    for (size_t k = 0; k < fluxRows_.size(); ++k) {
        fl << k << std::scientific << std::setprecision(10); // 0-based, as the FDM
        for (double value : fluxRows_[k]) fl << "," << value;
        fl << std::defaultfloat << "\n";
    }
    closeChecked(fl, outDir + "/FluxLinkage/flux_linkage.csv");

    std::ofstream statusFile(outDir + "/FluxLinkage/flux_linkage_status.csv");
    statusFile << "step,nonlinear,strict_converged,state_reusable,iterations,residual\n";
    const bool nonlinear = anyNonlinear() && nonlinearEnabled_;
    for (const auto& st : stepStatus_) {
        statusFile << st.step << "," << (nonlinear ? 1 : 0) << ","
           << (st.converged ? 1 : 0) << "," << (st.converged ? 1 : 0) << ","
           << st.iterations << ",";
        if (nonlinear) statusFile << std::scientific << std::setprecision(10) << st.residual << std::defaultfloat;
        statusFile << "\n";
    }
    closeChecked(statusFile, outDir + "/FluxLinkage/flux_linkage_status.csv");
}

// ---- Phase 2 helpers ----
void FemEngine::parseNonlinearConfig() {
    nonlinearEnabled_ = true; nonlinearMaxIter_ = kDefaultNonlinearMaxIterations;
    nonlinearTol_ = kDefaultNonlinearTolerance; relaxation_ = kDefaultRelaxation;
    jacobianMode_ = "tangent"; lineSearchC_ = kDefaultLineSearchC; lineSearchRho_ = kDefaultLineSearchRho;
    lineSearchMax_ = kDefaultLineSearchTrials;
    if (config_["nonlinear_solver"]) {
        const auto& n = config_["nonlinear_solver"];
        if (n["enabled"]) nonlinearEnabled_ = n["enabled"].as<bool>();
        if (n["max_iterations"]) nonlinearMaxIter_ = n["max_iterations"].as<int>();
        nonlinearTol_ = configNumber(n["tolerance"], nonlinearTol_, "nonlinear_solver.tolerance");
        relaxation_ = configNumber(n["relaxation"], relaxation_, "nonlinear_solver.relaxation");
        lineSearchC_ = configNumber(n["line_search_c"], lineSearchC_, "nonlinear_solver.line_search_c");
        lineSearchRho_ = configNumber(n["line_search_rho"], lineSearchRho_, "nonlinear_solver.line_search_rho");
        if (n["line_search_max_trials"]) lineSearchMax_ = n["line_search_max_trials"].as<int>();
        if (n["jacobian"]) jacobianMode_ = n["jacobian"].as<std::string>();
    }
}

bool FemEngine::parseRobinPeriodic(std::string& err) {
    robinEdges_.clear(); periodicPairs_.clear(); periodicSigns_.clear();
    if (!config_["boundary_conditions"]) return true;
    const auto& bc = config_["boundary_conditions"];
    const DomainRect d = domain();
    std::map<std::pair<int,int>,int> edgeCount;
    for (const auto& t : mesh_.triangles) {
        int v[3]={t.v[0],t.v[1],t.v[2]};
        for (int k=0;k<3;++k){int a=v[k],b=v[(k+1)%3]; if(a>b) std::swap(a,b); edgeCount[{a,b}]++;}
    }
    for (const auto& kv : edgeCount) {
        if (kv.second != 1) continue;
        int i=kv.first.first, j=kv.first.second;
        std::string side;
        if (polar()) {
            // Both ends on the side (the midpoint of a chord is off the arc).
            const Point2D pi = sideCoord(mesh_.vertices[i].p), pj = sideCoord(mesh_.vertices[j].p);
            const double t = kSideTolerance * dx_;
            auto both = [&](double a, double b, double v) { return std::fabs(a - v) < t && std::fabs(b - v) < t; };
            if (both(pi.y, pj.y, d.y0)) side = "bottom";
            else if (both(pi.y, pj.y, d.y1)) side = "top";
            else if (both(pi.x, pj.x, d.x0)) side = "left";
            else if (both(pi.x, pj.x, d.x1)) side = "right";
        } else {
        const auto& pi = mesh_.vertices[i].p; const auto& pj = mesh_.vertices[j].p;
        double mx=(pi.x+pj.x)/2, my=(pi.y+pj.y)/2;
        if (std::fabs(my-d.y0) < kSideToleranceAbs) side="bottom";
        else if (std::fabs(my-d.y1) < kSideToleranceAbs) side="top";
        else if (std::fabs(mx-d.x0) < kSideToleranceAbs) side="left";
        else if (std::fabs(mx-d.x1) < kSideToleranceAbs) side="right";
        }
        if (side.empty() || !bc[side]) continue;
        std::string type = bc[side]["type"].as<std::string>("dirichlet");
        if (type == "robin") {
            const std::string key = "boundary_conditions." + side;
            double alpha = configNumber(bc[side]["alpha"], 1.0, key + ".alpha");
            double beta = configNumber(bc[side]["beta"], 0.0, key + ".beta");
            double gamma = configNumber(bc[side]["gamma"], 0.0, key + ".gamma");
            if (std::fabs(beta) > kDegenerate) robinEdges_.push_back({i,j,alpha,beta,gamma});
        }
    }
    // periodic pairs
    auto isPeriodic = [&](const std::string& side) {
        if (!bc[side]) return false;
        return bc[side]["type"].as<std::string>("") == "periodic";
    };
    // The mesher gives opposite periodic sides the same node positions; a
    // mismatch would leave part of the condition unapplied, so it is an error.
    const double tol = kPeriodicMatchTolerance * std::min(dx_, dy_);
    auto pairSides = [&](std::vector<int> a, std::vector<int> b, bool alongY, int sign) {
        auto coord = [&](int vi) { const Point2D q = sideCoord(mesh_.vertices[vi].p); return alongY ? q.y : q.x; };
        std::sort(a.begin(), a.end(), [&](int x,int y){return coord(x)<coord(y);});
        std::sort(b.begin(), b.end(), [&](int x,int y){return coord(x)<coord(y);});
        if (a.size() != b.size()) return false;
        for (size_t k = 0; k < a.size(); ++k) {
            if (std::fabs(coord(a[k]) - coord(b[k])) > tol) return false;
            periodicPairs_.push_back({a[k], b[k]});
            periodicSigns_.push_back(sign);
        }
        return true;
    };
    // Anti-periodic for any negative value, as in the FDM.
    auto negative = [&](const char* side) {
        return configNumber(bc[side]["value"], 0.0, std::string("boundary_conditions.") + side + ".value") < 0.0;
    };
    bool matched = true;
    // A full polar turn has no theta sides: the mesh shares the seam nodes.
    const bool seamX = polarFullTurn() && !meshOpts_.polar.rOnColumns;
    const bool seamY = polarFullTurn() && meshOpts_.polar.rOnColumns;
    const double sideTol = polar() ? kSideTolerance * dx_ : kSideToleranceAbs;
    if (!seamX && isPeriodic("left") && isPeriodic("right")) {
        std::vector<int> ls, rs;
        for (int vi=0; vi<(int)mesh_.vertices.size(); ++vi) {
            const Point2D q = sideCoord(mesh_.vertices[vi].p);
            if (std::fabs(q.x - d.x0) < sideTol) ls.push_back(vi);
            if (std::fabs(q.x - d.x1) < sideTol) rs.push_back(vi);
        }
        matched = pairSides(ls, rs, true, negative("left") || negative("right") ? -1 : 1);
    }
    if (matched && !seamY && isPeriodic("bottom") && isPeriodic("top")) {
        std::vector<int> bs, ts;
        for (int vi=0; vi<(int)mesh_.vertices.size(); ++vi) {
            const Point2D q = sideCoord(mesh_.vertices[vi].p);
            if (std::fabs(q.y - d.y0) < sideTol) bs.push_back(vi);
            if (std::fabs(q.y - d.y1) < sideTol) ts.push_back(vi);
        }
        matched = pairSides(bs, ts, false, negative("bottom") || negative("top") ? -1 : 1);
    }
    if (!matched) err = "FEM_MESH_FAILED: periodic boundary nodes do not match";
    return matched;
}

std::array<double,2> FemEngine::remanentMagnetization(int materialIndex) const {
    if (materialIndex < 0 || materialIndex >= (int)matData_.size()) return {0.0, 0.0};
    const auto& md = matData_[materialIndex];
    if (!md.hasMagnetization) return {0.0, 0.0};
    const double m = md.Br / kMu0;
    return {m * std::cos(md.magAngle), m * std::sin(md.magAngle)};
}

bool FemEngine::anyNonlinear() const {
    for (const auto& md : matData_) if (md.hasBH()) return true;
    return false;
}

double FemEngine::evalNu(double Bmag, int mid) const {
    if (mid < 0 || mid >= (int)matData_.size()) return 1.0 / kMu0;
    const auto& md = matData_[mid];
    if (!md.hasBH()) return 1.0 / (kMu0 * (md.mu_r > 0 ? md.mu_r : 1.0));
    const auto& H = md.bhH;
    const auto& B = md.bhB;
    const double b = std::max(0.0, Bmag);
    const double eps = kDegenerate;
    if (b <= B.front()) {
        const double slope = (H[1] - H[0]) / (B[1] - B[0]);
        const double h = H[0] + slope * (b - B[0]);
        return b > eps ? h / b : slope;
    }
    if (b >= B.back()) {
        const double slope = 1.0 / kMu0; // saturating extension: M -> 0
        return (H.back() + slope * (b - B.back())) / b;
    }
    const size_t i = (size_t)(std::upper_bound(B.begin(), B.end(), b) - B.begin() - 1);
    const double t = (b - B[i]) / (B[i+1] - B[i]);
    return (H[i] + t * (H[i+1] - H[i])) / b;
}

namespace {
// Range [lo, hi] of the differential reluctivity of a normalized B-H table.
// H(B) is piecewise linear with slope s_i on each table segment (the first
// slope also below the table) and 1/mu0 above it. Since H(0) = 0, the secant
// nu(B) = H/B is an average of these slopes, so both eigenvalues of dH/dB
// (nu across B, s along B) lie in [lo, hi].
void bhReluctivityRange(const std::vector<double>& H, const std::vector<double>& B,
                        double nu0, double& lo, double& hi) {
    lo = hi = nu0;
    for (size_t i = 0; i + 1 < B.size(); ++i) {
        const double s = (H[i+1] - H[i]) / (B[i+1] - B[i]);
        lo = std::min(lo, s);
        hi = std::max(hi, s);
    }
}
} // namespace

double FemEngine::fixedPointNu(int mid) const {
    if (mid < 0 || mid >= (int)matData_.size() || !matData_[mid].hasBH()) return evalNu(0.0, mid);
    double lo = 0.0, hi = 0.0;
    bhReluctivityRange(matData_[mid].bhH, matData_[mid].bhB, 1.0 / kMu0, lo, hi);
    // Mid-range choice minimizes the contraction factor max|1 - lambda/nu_FP|.
    return 0.5 * (lo + hi);
}

double FemEngine::evalDnu(double Bmag, int mid) const {
    if (mid < 0 || mid >= (int)matData_.size() || !matData_[mid].hasBH()) return 0.0;
    const auto& md = matData_[mid];
    const auto& H = md.bhH;
    const auto& B = md.bhB;
    const double b = std::max(0.0, Bmag);
    if (b <= kDegenerate) return 0.0;
    size_t i = 0;
    double slope = 0.0, h = 0.0;
    if (b <= B.front()) {
        i = 0;
        slope = (H[1] - H[0]) / (B[1] - B[0]);
        h = H[0] + slope * (b - B[0]);
    } else if (b >= B.back()) {
        i = B.size() - 2;
        slope = 1.0 / kMu0;
        h = H.back() + slope * (b - B.back());
    } else {
        i = (size_t)(std::upper_bound(B.begin(), B.end(), b) - B.begin() - 1);
        slope = (H[i+1] - H[i]) / (B[i+1] - B[i]);
        h = H[i] + slope * (b - B[i]);
    }
    return (slope * b - h) / (b * b);
}

double FemEngine::coEnergyDensity(double Bmag, int mid) const {
    const double b = std::max(0.0, Bmag);
    if (mid < 0 || mid >= (int)matData_.size()) return b*b / (2.0*kMu0);
    const auto& md = matData_[mid];
    if (!md.hasBH()) {
        const double mu = kMu0 * (md.mu_r > 0 ? md.mu_r : 1.0);
        return b*b / (2.0*mu);
    }
    if (b <= kDegenerate) return 0.0;
    const auto& H = md.bhH;
    const auto& B = md.bhB;
    const double h = evalNu(b, mid) * b;
    const double slope0 = (H[1] - H[0]) / (B[1] - B[0]);
    const double slopeN = 1.0 / kMu0;
    double integral = 0.0; // integral_0^b H(db) dB
    if (b <= B.front()) {
        const double h0 = H[0] - slope0 * B[0];
        integral = 0.5 * (h0 + h) * b;
    } else {
        double x = 0.0, hx = H[0] - slope0 * B[0];
        if (B.front() > 0.0) {
            integral += 0.5 * (hx + H[0]) * B.front();
            x = B.front(); hx = H[0];
        }
        for (size_t i = 0; i + 1 < B.size() && x < b; ++i) {
            const double xe = std::min(b, B[i+1]);
            const double slope = (H[i+1] - H[i]) / (B[i+1] - B[i]);
            const double he = H[i] + slope * (xe - B[i]);
            integral += 0.5 * (hx + he) * (xe - x);
            x = xe; hx = he;
        }
        if (x < b) {
            const double he = hx + slopeN * (b - x);
            integral += 0.5 * (hx + he) * (b - x);
        }
    }
    return std::max(0.0, b*h - integral); // co-energy density: integral B dH
}

void FemEngine::assembleJacobian(Eigen::SparseMatrix<double,Eigen::RowMajor>& J) const {
    const int N = (int)mesh_.vertices.size();
    J.resize(N, N);
    std::vector<Eigen::Triplet<double>> trips;
    for (const auto& tri : mesh_.triangles) {
        const int vi[3] = {tri.v[0], tri.v[1], tri.v[2]};
        const auto& p0 = mesh_.vertices[vi[0]].p;
        const auto& p1 = mesh_.vertices[vi[1]].p;
        const auto& p2 = mesh_.vertices[vi[2]].p;
        double g[3][2], area = 0.0, signedArea = 0.0;
        triangleGradients(p0, p1, p2, g, area, signedArea);
        if (area < kDegenerate) continue;
        double Bx, By;
        elementFluxDensity(A_, vi, g, Bx, By);
        const double Bmag = std::hypot(Bx, By);
        const double nu = evalNu(Bmag, tri.material);
        const double dnu = evalDnu(Bmag, tri.material);
        for (int a = 0; a < 3; ++a) {
            for (int c = 0; c < 3; ++c) {
                double value = nu * area * (g[a][0]*g[c][0] + g[a][1]*g[c][1]);
                if (Bmag > kZeroField && dnu != 0.0) {
                    // B . B_c = g_c . grad(A) = g_c.y*Bx - g_c.x*By.
                    const double gcGradA = g[c][1]*Bx - g[c][0]*By;
                    const double gaGradA = g[a][1]*Bx - g[a][0]*By;
                    value += (dnu / Bmag) * area * gcGradA * gaGradA;
                }
                trips.push_back(Eigen::Triplet<double>(vi[a], vi[c], value));
            }
        }
    }
    appendRobinTriplets(trips);
    J.setFromTriplets(trips.begin(), trips.end());
}

// Length and boundary reluctivity (of the material at the edge midpoint)
// of a Robin edge; false for a degenerate edge, which carries no term.
bool FemEngine::robinEdge(const RobinEdge& re, double& len, double& nu) const {
    const auto& pi = mesh_.vertices[re.i].p;
    const auto& pj = mesh_.vertices[re.j].p;
    len = std::hypot(pj.x-pi.x, pj.y-pi.y);
    if (len < kDegenerate || std::fabs(re.beta) < kDegenerate) return false;
    const auto [mx, my] = pixelOf({(pi.x+pj.x)*0.5, (pi.y+pj.y)*0.5});
    const int mid = (mx + my*nx_ < (int)mask_.size()) ? mask_[my*nx_+mx] : -1;
    nu = evalNu(0.0, mid);
    return true;
}

// The current density a material is assembled with: its jz, scaled by the
// thin-region conservation factor; zero for implicit air.
double FemEngine::appliedJz(int mid) const {
    if (mid < 0 || mid >= (int)matData_.size()) return 0.0;
    return matData_[mid].jz * (mid < (int)jzScale_.size() ? jzScale_[mid] : 1.0);
}

// Matrix part of the Robin terms (assemble() adds the load).
void FemEngine::appendRobinTriplets(std::vector<Eigen::Triplet<double>>& trips) const {
    for (const auto& re : robinEdges_) {
        double len, nu;
        if (!robinEdge(re, len, nu)) continue;
        const double c = nu * (re.alpha / re.beta) * len / 6.0;
        trips.push_back(Eigen::Triplet<double>(re.i, re.i, 2.0*c));
        trips.push_back(Eigen::Triplet<double>(re.j, re.j, 2.0*c));
        trips.push_back(Eigen::Triplet<double>(re.i, re.j, c));
        trips.push_back(Eigen::Triplet<double>(re.j, re.i, c));
    }
}

void FemEngine::assembleFixedPointMatrix(Eigen::SparseMatrix<double,Eigen::RowMajor>& K) const {
    const int N = (int)mesh_.vertices.size();
    K.resize(N, N);
    std::vector<double> nuFP(matData_.size() + 1, 1.0 / kMu0); // last slot: implicit air
    for (int m = 0; m < (int)matData_.size(); ++m) nuFP[m] = fixedPointNu(m);
    std::vector<Eigen::Triplet<double>> trips;
    for (const auto& tri : mesh_.triangles) {
        const int vi[3] = {tri.v[0], tri.v[1], tri.v[2]};
        double g[3][2], area = 0.0, signedArea = 0.0;
        triangleGradients(mesh_.vertices[vi[0]].p, mesh_.vertices[vi[1]].p, mesh_.vertices[vi[2]].p,
                          g, area, signedArea);
        if (area < kDegenerate) continue;
        const int mid = tri.material;
        const double nu = (mid >= 0 && mid < (int)matData_.size()) ? nuFP[mid] : nuFP.back();
        for (int a = 0; a < 3; ++a)
            for (int c = 0; c < 3; ++c)
                trips.push_back(Eigen::Triplet<double>(vi[a], vi[c],
                    nu * area * (g[a][0]*g[c][0] + g[a][1]*g[c][1])));
    }
    appendRobinTriplets(trips);
    K.setFromTriplets(trips.begin(), trips.end());
}

int FemEngine::solve() {
    const int rc = solveField();
    // The level of a gauge-pinned potential is arbitrary; keep A = 0 at
    // node 0, as the exported fields had it before the pin left the bodies.
    if (gaugePinned_ && rc != 1 && A_.size() > 0) {
        const double a0 = A_[0];
        A_.array() -= a0;
    }
    return rc;
}

int FemEngine::solveField() {
    const int N = (int)mesh_.vertices.size();
    // Keep a caller-provided initial guess (e.g. the solution interpolated
    // from the previous adaptive mesh) as the Newton starting point; it only
    // affects the nonlinear path, the linear path is a direct solve.
    if (A_.size() != N || !A_.allFinite()) A_.setZero(N);
    const auto fixed = dirichletNodes();
    for (const auto& kv : fixed) A_[kv.first] = kv.second;
    std::vector<int> freeNodes, signs;
    const std::vector<int> roots = periodicDofRoots(fixed, freeNodes, signs);
    // Newton steps are periodic; so must be the starting point.
    for (int vi = 0; vi < N; ++vi)
        if (roots[vi] >= 0) A_[vi] = signs[vi] * A_[freeNodes[roots[vi]]];

    if (!anyNonlinear() || !nonlinearEnabled_) {
        lastFixedPointSteps_ = 0;
        assemble();
        const bool ok = solveLinear();
        lastIterations_ = 1;
        lastConverged_ = ok;
        return ok ? 0 : 1;
    }

    lastConverged_ = false;
    lastIterations_ = 0;
    lastResidual_ = 0.0;
    lastFixedPointSteps_ = 0;
    fixedPointContraction_ = 0.0;
    for (const auto& md : matData_) {
        if (!md.hasBH()) continue;
        double lo = 0.0, hi = 0.0;
        bhReluctivityRange(md.bhH, md.bhB, 1.0 / kMu0, lo, hi);
        fixedPointContraction_ = std::max(fixedPointContraction_, (hi - lo) / (hi + lo));
    }
    double rhsNorm = 0.0;
    // Full residual R(A_) = K(A_) A_ - rhs with fixed DOFs zeroed (assembles at A_).
    auto fullResidual = [&]() {
        assemble();
        Eigen::VectorXd Rn = K_ * A_ - rhs_;
        for (const auto& kv : fixed) Rn[kv.first] = 0.0;
        return Rn;
    };
    auto reduceVector = [&](const Eigen::VectorXd& full) {
        Eigen::VectorXd r = Eigen::VectorXd::Zero(freeNodes.size());
        for (int vi = 0; vi < N; ++vi)
            if (roots[vi] >= 0) r[roots[vi]] += signs[vi] * full[vi];
        return r;
    };
    auto expandVector = [&](const Eigen::VectorXd& x) {
        Eigen::VectorXd full = Eigen::VectorXd::Zero(N);
        for (int vi = 0; vi < N; ++vi)
            if (roots[vi] >= 0) full[vi] = signs[vi] * x[roots[vi]];
        return full;
    };
    auto reduceMatrix = [&](const Eigen::SparseMatrix<double,Eigen::RowMajor>& matrix) {
        Eigen::SparseMatrix<double> reduced(freeNodes.size(), freeNodes.size());
        std::vector<Eigen::Triplet<double>> trips;
        for (int k = 0; k < matrix.outerSize(); ++k) {
            for (Eigen::SparseMatrix<double,Eigen::RowMajor>::InnerIterator it(matrix, k); it; ++it) {
                const int r = roots[it.row()], c = roots[it.col()];
                if (r >= 0 && c >= 0)
                    trips.push_back(Eigen::Triplet<double>(r, c, it.value() * signs[it.row()] * signs[it.col()]));
            }
        }
        reduced.setFromTriplets(trips.begin(), trips.end());
        return reduced;
    };
    // Residual without assembling K (line search and fixed-point steps); the
    // Newton iteration itself still assembles, so K_ and the exported
    // element permeabilities always belong to the accepted state.
    auto fastResidual = [&]() {
        Eigen::VectorXd Rn = residualMatrixFree();
        for (const auto& kv : fixed) Rn[kv.first] = 0.0;
        return Rn;
    };
    // ||R(A_)|| over the free (periodic-reduced) DOFs.
    auto reducedResidualNorm = [&]() { return reduceVector(fastResidual()).norm(); };

    // Fixed-point (polarization) matrix K_FP: constant and SPD, so it is
    // assembled and factorized once per solve() and only on the first
    // line-search failure.
    Eigen::SimplicialLDLT<SpMat> fpLDLT;
    SpMat fpMatrix;
    // The tangent keeps its sparsity pattern, so its symbolic analysis
    // (fill-reducing ordering) is done once per solve().
    Eigen::SimplicialLDLT<SpMat> tangentLDLT;
    Eigen::Index tangentNnz = -1;
    bool fpReady = false;
    const int fpBudget = kFixedPointBudgetFactor * nonlinearMaxIter_;

    // Convergence scale: the source norm. A problem driven only by Dirichlet
    // values has none, so it uses their load K u_D with the reluctivity at B = 0.
    // (Not the cold-start residual: the jump to u_D across one element
    // saturates the material there and would loosen the test by far.)
    assemble();
    rhsNorm = reduceVector(rhs_).norm();
    if (rhsNorm <= kDegenerate) {
        const Eigen::VectorXd initial = A_;
        A_.setZero(N);
        assemble();
        for (const auto& kv : fixed) A_[kv.first] = kv.second;
        rhsNorm = reduceVector(K_ * A_).norm();
        A_ = initial;
    }
    const double scale = rhsNorm > kDegenerate ? rhsNorm : 1.0;

    const bool profileIters = std::getenv("OMFDM_PROFILE") != nullptr;
    using ProfClock = std::chrono::steady_clock;
    auto since = [](ProfClock::time_point t) {
        return std::chrono::duration<double>(ProfClock::now() - t).count();
    };
    for (int iter = 0; iter < nonlinearMaxIter_; ++iter) {
        auto tPhase = ProfClock::now();
        Eigen::VectorXd R = fullResidual();
        const Eigen::VectorXd reducedR = reduceVector(R);
        const double rrel = reducedR.norm() / scale;
        const double residualSec = since(tPhase);
        if (profileIters)
            std::fprintf(stderr, "FEM_PROFILE newton iter=%d rrel=%.3e fixed_point_steps=%d residual_s=%.3f\n",
                         iter, rrel, lastFixedPointSteps_, residualSec);
        if (rrel < nonlinearTol_) {
            lastIterations_ = iter + 1;
            lastResidual_ = rrel;
            lastConverged_ = true;
            return 0;
        }

        tPhase = ProfClock::now();
        Eigen::SparseMatrix<double,Eigen::RowMajor> J;
        assembleJacobian(J);
        const double jacobianSec = since(tPhase);
        tPhase = ProfClock::now();
        auto solveReduced = [&](const Eigen::SparseMatrix<double,Eigen::RowMajor>& matrix,
                                const Eigen::VectorXd& fullRhs, Eigen::VectorXd& result, bool tangent) {
            result.setZero(N);
            if (freeNodes.empty()) return true;
            const SpMat M = reduceMatrix(matrix);
            const Eigen::VectorXd b = reduceVector(fullRhs);
            Eigen::VectorXd x;
            bool ok = false;
            if (tangent) {
                if (M.nonZeros() != tangentNnz) {
                    tangentLDLT.analyzePattern(M);
                    tangentNnz = M.nonZeros();
                }
                tangentLDLT.factorize(M);
                ok = ldltSolveChecked(tangentLDLT, M, b, x) || luSolve(M, b, x);
            } else {
                ok = solveSymmetric(M, b, x);
            }
            if (!ok) return false;
            result = expandVector(x);
            return true;
        };
        Eigen::VectorXd dA;
        if (!solveReduced(J, -R, dA, true) && !solveReduced(K_, -R, dA, false)) return 1;
        const double linearSec = since(tPhase);
        tPhase = ProfClock::now();

        const Eigen::VectorXd A0 = A_;
        const double R0 = reducedR.norm();
        double alpha = 1.0;
        bool accepted = false;
        for (int ls = 0; ls < lineSearchMax_; ++ls) {
            A_ = A0 + alpha * dA;
            for (const auto& kv : fixed) A_[kv.first] = kv.second;
            const double rn = reducedResidualNorm();
            if (rn <= (1.0 - lineSearchC_ * alpha) * R0 || rn / scale < nonlinearTol_) {
                accepted = true;
                break;
            }
            alpha *= lineSearchRho_;
        }
        if (profileIters)
            std::fprintf(stderr, "FEM_PROFILE newton_phases iter=%d jacobian_s=%.3f linear_s=%.3f line_search_s=%.3f alpha=%.3g\n",
                         iter, jacobianSec, linearSec, since(tPhase), alpha);
        if (!accepted) {
            // On Newton line-search failure switch to the
            // fixed-point (polarization) iteration, a stationary linear
            // iteration with the constant SPD matrix K_FP:
            //   A <- A - K_FP^{-1} R(A),
            // which is A <- K_FP^{-1}(f + G(nu_FP B - H(B))). Element
            // reluctivity nu_FP is the mid-range of the B-H slopes, so for a
            // monotone B-H table the map is a contraction with factor
            // q = (hi-lo)/(hi+lo) in the K_FP energy norm, and the residual
            // in the K_FP^{-1} norm (= the step length) shrinks by at least q
            // every step. No step length or relaxation is chosen. Steps
            // continue until the Euclidean residual meets the Armijo decrease
            // of the failed Newton point, then Newton resumes. If the
            // fixed-point budget runs out first, the best state is kept and
            // the solve exits 2 (non-converged).
            A_ = A0;
            if (!fpReady) {
                if (freeNodes.empty()) return 1;
                Eigen::SparseMatrix<double,Eigen::RowMajor> Kfp;
                assembleFixedPointMatrix(Kfp);
                fpMatrix = reduceMatrix(Kfp);
                fpLDLT.compute(fpMatrix);
                if (fpLDLT.info() != Eigen::Success) return 1;
                fpReady = true;
            }
            Eigen::VectorXd bestA = A0;
            double bestR = R0;
            Eigen::VectorXd Rk = R; // residual at A0
            bool resumed = false;
            while (lastFixedPointSteps_ < fpBudget) {
                const Eigen::VectorXd rk = reduceVector(Rk);
                Eigen::VectorXd x;
                if (!ldltSolveChecked(fpLDLT, fpMatrix, rk, x)) return 1;
                if (std::getenv("OMFDM_PROFILE")) // ||R||_{K_FP^-1}: must decrease every step
                    std::fprintf(stderr, "FEM_PROFILE fixed_point step=%d dual_residual=%.6e\n",
                                 lastFixedPointSteps_, std::sqrt(std::max(0.0, rk.dot(x))));
                A_ -= expandVector(x);
                for (const auto& kv : fixed) A_[kv.first] = kv.second;
                ++lastFixedPointSteps_;
                Rk = fastResidual();
                const double rn = reduceVector(Rk).norm();
                if (rn < bestR) { bestR = rn; bestA = A_; }
                if (rn / scale < nonlinearTol_ || rn <= (1.0 - lineSearchC_) * R0) { resumed = true; break; }
            }
            if (!resumed) {
                A_ = bestA;
                assemble();
                lastIterations_ = iter + 1;
                lastResidual_ = bestR / scale;
                lastConverged_ = false;
                return 2;
            }
        }
    }

    const Eigen::VectorXd reducedR = reduceVector(fullResidual());
    lastIterations_ = nonlinearMaxIter_;
    lastResidual_ = reducedR.norm() / scale;
    lastConverged_ = lastResidual_ < nonlinearTol_;
    return lastConverged_ ? 0 : 2;
}

int FemEngine::refine(const std::string& outDir, std::string& err) {
    std::vector<Point2D> extra = extraInteriorPoints_;
    std::ostringstream records;
    records << "{\"rounds\":[";
    bool firstRecord = true;
    // refinement.status: rounds_exhausted | target_reached | force_converged |
    // no_new_points | solve_failed | remesh_failed | rollback_failed
    std::string stopReason = "rounds_exhausted";
    std::string stopMessage;
    int rc = 0;
    int rounds = 0;
    bool solved = false; // true when A_ is the solution on the current mesh_
    // Force goal: the virtual-work forces and torques of the calc_force
    // bodies, as (Fx R, Fy R, T) with R the largest body radius about the
    // origin (forces and torques on one scale), keyed by the bodies' materials.
    std::map<std::vector<int>, std::array<double,3>> lastForces;
    double forceChange = -1.0;
    auto bodyForces = [&]() {
        std::map<std::vector<int>, std::array<double,3>> q;
        const ForceClusters fc = forceClusters();
        const std::vector<BodyForce> vw = virtualWorkForces(fc);
        double R = 0.0;
        for (int vi = 0; vi < (int)mesh_.vertices.size(); ++vi) {
            const int c = fc.nodeCluster[fc.root[vi]];
            if (c >= 0 && fc.clusters[c].force && !fc.clusters[c].wall)
                R = std::max(R, std::hypot(mesh_.vertices[vi].p.x, mesh_.vertices[vi].p.y));
        }
        for (size_t c = 0; c < fc.clusters.size(); ++c) {
            const auto& cl = fc.clusters[c];
            if (!cl.force || cl.wall) continue;
            auto& v = q[cl.names];
            v[0] += vw[c].fx * R; v[1] += vw[c].fy * R; v[2] += vw[c].tq;
        }
        return q;
    };
    auto relativeChange = [](const std::map<std::vector<int>, std::array<double,3>>& a,
                             const std::map<std::vector<int>, std::array<double,3>>& b) {
        // Scale: the largest value of either round (a force that drops to
        // zero is a change, not convergence).
        double scale = 0.0, diff = 0.0;
        for (const auto* m : {&a, &b})
            for (const auto& kv : *m) for (double v : kv.second) scale = std::max(scale, std::fabs(v));
        for (const auto& kv : a) {
            const auto it = b.find(kv.first);
            for (int k = 0; k < 3; ++k)
                diff = std::max(diff, std::fabs(kv.second[k] - (it == b.end() ? 0.0 : it->second[k])));
        }
        for (const auto& kv : b)
            if (!a.count(kv.first)) for (double v : kv.second) diff = std::max(diff, std::fabs(v));
        return scale > 0.0 ? diff / scale : 0.0;
    };
    auto writeRecords = [&]() {
        refineForceGoal_ = !lastForces.empty();
        refineStatus_ = stopReason;
        refineRounds_ = rounds;
        refineForceChange_ = forceChange;
        std::string msg;
        for (char ch : stopMessage) {
            if (ch == '"' || ch == '\\') msg += '\\';
            if (ch == '\n' || ch == '\r' || ch == '\t') { msg += ' '; continue; }
            msg += ch;
        }
        records << "],\"status\":\"" << stopReason << "\"";
        if (!msg.empty()) records << ",\"message\":\"" << msg << "\"";
        records << "}";
        if (forceRefinement_ && !lastForces.empty() && stopReason != "force_converged") {
            // Measured once or more without converging (one measurement:
            // max_rounds 0, or the refinement stopped after round 0).
            std::ostringstream os;
            os << "[WARNING] FEM forces: not converged to force_tolerance " << forceTolerance_;
            if (transient_) os << " in step " << step_ + 1;
            os << " (refinement " << stopReason;
            if (forceChange >= 0.0) os << ", last change " << forceChange;
            os << "); refine the mesh (solver.fem.refinement.max_rounds, solver.fem.mesh.max_nodes) for accurate forces";
            std::cerr << os.str() << std::endl;
        } else if (stopReason == "rounds_exhausted" && lastForces.empty()) {
            std::cerr << "[WARNING] FEM refinement: max_rounds exhausted before target_relative_error" << std::endl;
        }
        // One file per run: the first step's (a transient run refines every
        // step; fem_report.json lists each step's outcome). Chunk workers
        // never write it.
        if (chunkWorker_ || step_ != 0) return;
        fs::create_directories(fs::path(outDir) / "Mesh");
        std::ofstream rf(fs::path(outDir) / "Mesh" / "refinement.json");
        rf << records.str();
        closeChecked(rf, fs::path(outDir) / "Mesh" / "refinement.json");
    };
    for (int round = 0; round < refinementMaxRounds_; ++round) {
        rc = solve();
        solved = true;
        rounds = round + 1;
        if (rc != 0) { stopReason = "solve_failed"; break; }
        // The force goal (when there are bodies to measure; else the
        // energy-norm target below).
        bool forceGoal = false, forceDone = false;
        if (forceRefinement_) {
            auto q = bodyForces();
            forceGoal = !q.empty();
            if (forceGoal && !lastForces.empty()) {
                forceChange = relativeChange(q, lastForces);
                forceDone = forceChange < forceTolerance_;
            }
            if (forceGoal) lastForces = std::move(q);
            if (!forceGoal && round == 0) {
                // Every calc_force body touches a nonperiodic side: no body
                // has air all around it, so there is no virtual work to
                // converge (its rows are Amperian only).
                if (forceRefinementAuto_) {
                    if (!std::exchange(noForceBodiesWarned_, true))
                        std::cerr << "[WARNING] FEM forces: every calc_force body touches a nonperiodic side; the "
                                     "automatic force refinement is skipped (its rows are Amperian only; set "
                                     "solver.fem.refinement to refine the mesh)" << std::endl;
                    stopReason = "no_force_bodies";
                    break;
                }
                if (!std::exchange(noForceBodiesWarned_, true))
                    std::cerr << "[WARNING] FEM forces: every calc_force body touches a nonperiodic side; "
                                 "force_tolerance cannot be measured, refining to target_relative_error" << std::endl;
            }
        }
        const int ne = (int)mesh_.triangles.size();
        const int N = (int)mesh_.vertices.size();
        std::vector<double> eta(ne, 0.0);
        std::vector<double> gradX(ne,0.0), gradY(ne,0.0), elemArea(ne,0.0), elemNu(ne,0.0);

        // ZZ recovery per (vertex, material). B_t jumps across a material
        // interface (H_t is continuous), so recovering one gradient per vertex
        // across materials turns the physical jump into an "error" that does
        // not decrease with h. Each material's patch is recovered separately.
        struct Rec { int material; double gx, gy, w; };
        std::vector<std::vector<Rec>> rec(N);
        auto recFor = [&](int vi, int mid) -> Rec& {
            for (auto& r : rec[vi]) if (r.material == mid) return r;
            rec[vi].push_back({mid, 0.0, 0.0, 0.0});
            return rec[vi].back();
        };
        for (int ti = 0; ti < ne; ++ti) {
            const auto& t = mesh_.triangles[ti];
            double g[3][2], area = 0.0, signedArea = 0.0;
            triangleGradients(mesh_.vertices[t.v[0]].p, mesh_.vertices[t.v[1]].p, mesh_.vertices[t.v[2]].p,
                              g, area, signedArea);
            if (area < kDegenerate) continue;
            double ax = 0.0, ay = 0.0;
            for (int a = 0; a < 3; ++a) { ax += A_[t.v[a]]*g[a][0]; ay += A_[t.v[a]]*g[a][1]; }
            gradX[ti] = ax; gradY[ti] = ay; elemArea[ti] = area;
            elemNu[ti] = evalNu(std::hypot(ax, ay), t.material);
            for (int a = 0; a < 3; ++a) {
                Rec& r = recFor(t.v[a], t.material);
                r.gx += ax*area; r.gy += ay*area; r.w += area;
            }
        }
        for (auto& list : rec) for (auto& r : list) if (r.w > 0.0) { r.gx /= r.w; r.gy /= r.w; }

        // Energy-norm indicator: eta_T^2 = integral_T nu |B_rec - B_h|^2
        // (vertex quadrature of the linear recovered field), relative
        // to the energy norm integral nu |B_h|^2 of the discrete solution.
        double total = 0.0, energyNorm2 = 0.0;
        for (int ti = 0; ti < ne; ++ti) {
            if (elemArea[ti] <= 0.0) continue;
            const auto& t = mesh_.triangles[ti];
            double e = 0.0;
            for (int a = 0; a < 3; ++a) {
                const Rec& r = recFor(t.v[a], t.material);
                const double dxg = gradX[ti] - r.gx;
                const double dyg = gradY[ti] - r.gy;
                e += dxg*dxg + dyg*dyg;
            }
            eta[ti] = elemNu[ti] * elemArea[ti] * e / 3.0;
            total += eta[ti];
            energyNorm2 += elemNu[ti] * elemArea[ti] * (gradX[ti]*gradX[ti] + gradY[ti]*gradY[ti]);
        }
        const double etaRel = std::sqrt(total / std::max(energyNorm2, kTinyNorm));
        if (!firstRecord) records << ",";
        firstRecord = false;
        records << "{\"round\":" << round << ",\"nodes\":" << N << ",\"elements\":" << ne
                << ",\"eta\":" << std::sqrt(total) << ",\"eta_rel\":" << etaRel;
        if (forceGoal && round > 0) records << ",\"force_change\":" << forceChange;
        records << "}";
        if (forceDone) { stopReason = "force_converged"; break; }
        if (!forceGoal && (etaRel <= refinementTarget_ || total < kTinyNorm)) { stopReason = "target_reached"; break; }

        std::vector<int> order(ne);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) { return eta[a] > eta[b] || (eta[a] == eta[b] && a < b); });
        double cumulative = 0.0;
        const double target = refinementTheta_ * total;
        std::vector<char> marked(ne, 0);
        for (int ti : order) {
            if (cumulative >= target) break;
            marked[ti] = 1;
            cumulative += eta[ti];
        }

        // Ruppert-consistent insertion. Constrained edges are the material
        // interfaces and the domain boundary (exactly the CDT constraints).
        // A marked triangle's circumcentre is inserted unless it encroaches a
        // constrained edge of its Delaunay cavity (lies inside the edge's
        // diametral circle) or lies beyond one; then the encroached edge is
        // split at its midpoint instead. Inserting a circumcentre next to an
        // interface, as before, created vertices the next Ruppert pass cannot
        // remove and broke the min-angle gate.
        const DomainRect d = domain();
        const double minDist = kDuplicatePointTolerance * std::min(dx_, dy_);
        std::map<std::pair<int,int>, std::array<int,2>> edgeTris;
        for (int ti = 0; ti < ne; ++ti) {
            const auto& t = mesh_.triangles[ti];
            for (int k = 0; k < 3; ++k) {
                const auto e = std::minmax(t.v[k], t.v[(k+1)%3]);
                auto it = edgeTris.find({e.first, e.second});
                if (it == edgeTris.end()) edgeTris[{e.first, e.second}] = {ti, -1};
                else it->second[1] = ti;
            }
        }
        auto isConstrained = [&](const std::array<int,2>& tt) {
            return tt[1] < 0 || mesh_.triangles[tt[0]].material != mesh_.triangles[tt[1]].material;
        };
        std::vector<Point2D> newPts;
        auto addPoint = [&](double px, double py) {
            if (polar()) {
                // Within a quarter pixel of the lattice domain (chord
                // midpoints of the inner arc lie just outside it).
                const Point2D q = sideCoord({px, py});
                const double t = 0.25 * dx_;
                const bool aIn = meshOpts_.polar.rOnColumns ? (q.x >= d.x0 - t && q.x <= d.x1 + t) : (q.y >= d.y0 - t && q.y <= d.y1 + t);
                const bool bIn = polarFullTurn() ||
                    (meshOpts_.polar.rOnColumns ? (q.y >= d.y0 - kSideTolerance * dx_ && q.y <= d.y1 + kSideTolerance * dx_)
                                                : (q.x >= d.x0 - kSideTolerance * dx_ && q.x <= d.x1 + kSideTolerance * dx_));
                if (!aIn || !bIn) return;
            } else if (px < d.x0 || px > d.x1 || py < d.y0 || py > d.y1) return;
            for (const auto& p : extra) if (std::hypot(p.x-px, p.y-py) < minDist) return;
            for (const auto& p : newPts) if (std::hypot(p.x-px, p.y-py) < minDist) return;
            newPts.push_back({px, py});
        };
        auto addBoundaryMidpoint = [&](double px, double py) {
            addPoint(px, py);
            if (polar()) return; // the mesher mirrors theta-side nodes itself
            // Keep periodic sides node-matched.
            const double at = kBarycentricTolerance;
            const bool atX0 = std::fabs(px - d.x0) < at, atY0 = std::fabs(py - d.y0) < at;
            if (meshOpts_.periodicX && (atX0 || std::fabs(px - d.x1) < at)) addPoint(atX0 ? d.x1 : d.x0, py);
            if (meshOpts_.periodicY && (atY0 || std::fabs(py - d.y1) < at)) addPoint(px, atY0 ? d.y1 : d.y0);
        };
        for (int ti = 0; ti < ne; ++ti) {
            if (!marked[ti]) continue;
            const auto& t = mesh_.triangles[ti];
            const auto& p0 = mesh_.vertices[t.v[0]].p;
            const auto& p1 = mesh_.vertices[t.v[1]].p;
            const auto& p2 = mesh_.vertices[t.v[2]].p;
            const double D = 2.0*(p0.x*(p1.y-p2.y)+p1.x*(p2.y-p0.y)+p2.x*(p0.y-p1.y));
            if (std::fabs(D) < kDegenerate) continue;
            const double ux = ((p0.x*p0.x+p0.y*p0.y)*(p1.y-p2.y)+(p1.x*p1.x+p1.y*p1.y)*(p2.y-p0.y)+(p2.x*p2.x+p2.y*p2.y)*(p0.y-p1.y))/D;
            const double uy = ((p0.x*p0.x+p0.y*p0.y)*(p2.x-p1.x)+(p1.x*p1.x+p1.y*p1.y)*(p0.x-p2.x)+(p2.x*p2.x+p2.y*p2.y)*(p1.x-p0.x))/D;
            // Delaunay cavity of the circumcentre, walked from the marked
            // triangle through unconstrained edges.
            std::vector<int> stack = {ti};
            std::set<int> cavity = {ti};
            std::vector<std::pair<int,int>> encroached;
            bool inside = false;
            while (!stack.empty()) {
                const int ci = stack.back(); stack.pop_back();
                double l0, l1, l2;
                if (pointInTri(ux, uy, mesh_, ci, l0, l1, l2)) inside = true;
                const auto& ct = mesh_.triangles[ci];
                for (int k = 0; k < 3; ++k) {
                    const auto e = std::minmax(ct.v[k], ct.v[(k+1)%3]);
                    const auto& tt = edgeTris.at({e.first, e.second});
                    const auto& pa = mesh_.vertices[e.first].p;
                    const auto& pb = mesh_.vertices[e.second].p;
                    if (isConstrained(tt)) {
                        // Encroached: the point sees the edge at an angle > 90 deg.
                        if ((ux-pa.x)*(ux-pb.x) + (uy-pa.y)*(uy-pb.y) < 0.0)
                            encroached.push_back({e.first, e.second});
                        continue;
                    }
                    const int nb = tt[0] == ci ? tt[1] : tt[0];
                    if (nb < 0 || cavity.count(nb)) continue;
                    // Neighbour joins the cavity if its circumcircle holds the point.
                    const auto& nt = mesh_.triangles[nb];
                    const auto& q0 = mesh_.vertices[nt.v[0]].p;
                    const auto& q1 = mesh_.vertices[nt.v[1]].p;
                    const auto& q2 = mesh_.vertices[nt.v[2]].p;
                    const double Dn = 2.0*(q0.x*(q1.y-q2.y)+q1.x*(q2.y-q0.y)+q2.x*(q0.y-q1.y));
                    if (std::fabs(Dn) < kDegenerate) continue;
                    const double cx = ((q0.x*q0.x+q0.y*q0.y)*(q1.y-q2.y)+(q1.x*q1.x+q1.y*q1.y)*(q2.y-q0.y)+(q2.x*q2.x+q2.y*q2.y)*(q0.y-q1.y))/Dn;
                    const double cy = ((q0.x*q0.x+q0.y*q0.y)*(q2.x-q1.x)+(q1.x*q1.x+q1.y*q1.y)*(q0.x-q2.x)+(q2.x*q2.x+q2.y*q2.y)*(q1.x-q0.x))/Dn;
                    const double r2 = (q0.x-cx)*(q0.x-cx) + (q0.y-cy)*(q0.y-cy);
                    if ((ux-cx)*(ux-cx) + (uy-cy)*(uy-cy) < r2 * (1.0 - kBarycentricTolerance)) {
                        cavity.insert(nb);
                        stack.push_back(nb);
                    }
                }
            }
            if (!encroached.empty()) {
                std::sort(encroached.begin(), encroached.end());
                encroached.erase(std::unique(encroached.begin(), encroached.end()), encroached.end());
                for (const auto& e : encroached) {
                    const auto& pa = mesh_.vertices[e.first].p;
                    const auto& pb = mesh_.vertices[e.second].p;
                    addBoundaryMidpoint(0.5*(pa.x+pb.x), 0.5*(pa.y+pb.y));
                }
            } else if (inside) {
                addPoint(ux, uy);
            } else {
                // Circumcentre beyond a constraint without encroaching a cavity
                // edge (rare): fall back to the centroid, which is interior.
                addPoint((p0.x+p1.x+p2.x)/3.0, (p0.y+p1.y+p2.y)/3.0);
            }
        }
        if (newPts.empty()) { stopReason = "no_new_points"; break; }
        const std::vector<Point2D> prevExtra = extraInteriorPoints_;
        extra.insert(extra.end(), newPts.begin(), newPts.end());
        extraInteriorPoints_ = extra;

        // Snapshot the old mesh and its point-location grid for interpolation.
        const FemMesh oldMesh = mesh_;
        const Eigen::VectorXd oldA = A_;
        const std::vector<std::vector<int>> oldGrid = triangleGrid_;
        const double oldCell = triangleCell_;
        const int oldGnx = gridNx_, oldGny = gridNy_;
        std::string meshErr;
        if (!buildMesh(meshErr)) {
            // Roll back to the previous valid mesh. Rebuilding it from the
            // previous point set is deterministic and restores every derived
            // index (vertex incidence, triangle grid, Robin/periodic pairs)
            // consistently, instead of patching them piecemeal.
            std::cerr << "FEM refinement: remesh in round " << round << " failed (" << meshErr
                      << "); keeping the previous mesh" << std::endl;
            stopReason = "remesh_failed";
            stopMessage = meshErr;
            extraInteriorPoints_ = prevExtra;
            extra = prevExtra;
            std::string rebuildErr;
            if (!buildMesh(rebuildErr)) {
                err = "FEM_MESH_FAILED: refinement rollback could not rebuild the previous mesh: " + rebuildErr;
                stopReason = "rollback_failed";
                stopMessage = err;
                writeRecords();
                return 3;
            }
            if (!parseRobinPeriodic(err)) { stopReason = "rollback_failed"; stopMessage = err; writeRecords(); return 3; }
            if ((int)oldMesh.vertices.size() != (int)mesh_.vertices.size() || oldMesh.hash() != mesh_.hash()) {
                err = "FEM_MESH_FAILED: refinement rollback rebuilt a different mesh";
                stopReason = "rollback_failed";
                stopMessage = err;
                writeRecords();
                return 3;
            }
            A_ = oldA;
            break; // `solved` stays true: A_ is the solution on this mesh
        }
        if (!parseRobinPeriodic(err)) { stopReason = "periodic_mismatch"; stopMessage = err; writeRecords(); return 3; }
        const DomainRect oldBox = physicalBox();
        auto locateOld = [&](double x, double y) -> int {
            const int ix = std::max(0, std::min(oldGnx-1, (int)std::floor((x - oldBox.x0) / oldCell)));
            const int iy = std::max(0, std::min(oldGny-1, (int)std::floor((y - oldBox.y0) / oldCell)));
            for (int ti : oldGrid[(size_t)iy * oldGnx + ix]) {
                double l0,l1,l2;
                if (pointInTri(x,y,oldMesh,ti,l0,l1,l2)) return ti;
            }
            return -1;
        };
        Eigen::VectorXd warm = Eigen::VectorXd::Zero(mesh_.vertices.size());
        for (int vi = 0; vi < (int)mesh_.vertices.size(); ++vi) {
            const auto& p = mesh_.vertices[vi].p;
            int ti = locateOld(p.x, p.y);
            if (ti < 0) ti = findTri(oldMesh, p.x, p.y); // tolerance edge cases only
            if (ti < 0) continue;
            double l0,l1,l2;
            if (!pointInTri(p.x,p.y,oldMesh,ti,l0,l1,l2)) continue;
            const auto& t = oldMesh.triangles[ti];
            warm[vi] = l0*oldA[t.v[0]] + l1*oldA[t.v[1]] + l2*oldA[t.v[2]];
        }
        A_ = warm; // initial guess for the next solve()
        solved = false;
    }
    // The last remesh (max_rounds reached) has not been solved yet.
    if (!solved) {
        rc = solve();
        rounds = refinementMaxRounds_ + 1;
        if (rc == 0 && forceRefinement_) {
            auto q = bodyForces();
            if (!q.empty() && !lastForces.empty()) {
                forceChange = relativeChange(q, lastForces);
                if (forceChange < forceTolerance_) stopReason = "force_converged";
            }
            // max_rounds 0: one measurement, not converged.
            if (!q.empty()) lastForces = std::move(q);
        }
    }
    writeRecords();
    return rc;
}

// FDM contract (AmperianForce.h): a calc_force body with magnetization
// (mu_r != 1, B-H or permanent) must not touch a nonperiodic domain side; the
// force on it would need the field outside the domain. Rejected before the
// solve, with a warning, like the FDM run fails. Bodies with free current only
// are accepted (their J x B needs no exterior field).
bool FemEngine::checkForceBodies(std::string& err) const {
    const DomainRect d = domain();
    const double tol = kSideTolerance * std::min(dx_, dy_);
    for (const auto& t : mesh_.triangles) {
        const int mid = t.material;
        if (mid < 0 || mid >= (int)matData_.size()) continue;
        const auto& md = matData_[mid];
        if (!md.calcForce) continue;
        if (!md.isMagnetic()) continue;
        for (int a = 0; a < 3; ++a) {
            const Point2D p = sideCoord(mesh_.vertices[t.v[a]].p);
            if (polar() && std::hypot(mesh_.vertices[t.v[a]].p.x, mesh_.vertices[t.v[a]].p.y) < kBarycentricTolerance) continue; // the axis
            const bool onX = !meshOpts_.periodicX && (p.x < d.x0 + tol || p.x > d.x1 - tol);
            const bool onY = !meshOpts_.periodicY && (p.y < d.y0 + tol || p.y > d.y1 - tol);
            if (onX || onY) {
                std::cerr << "[WARNING] FEM forces: calc_force material '" << md.name
                          << "' is magnetized and touches a nonperiodic domain boundary" << std::endl;
                err = "FEM_UNSUPPORTED: Amperian force requires the magnetized body '" + md.name +
                      "' to be inside the physical domain; enlarge the domain or select an interior body";
                return false;
            }
        }
    }
    return true;
}

int FemEngine::run(const std::string& outDir, FemEngineResult* info) {    FemEngineResult res;
    std::string err;
    const bool profile = std::getenv("OMFDM_PROFILE") != nullptr;
    auto clk = std::chrono::steady_clock::now();
    auto mark = [&](const char* phase) {
        if (!profile) return;
        const auto now = std::chrono::steady_clock::now();
        std::fprintf(stderr, "FEM_PROFILE %s %.3f s\n", phase,
                     std::chrono::duration<double>(now - clk).count());
        clk = now;
    };
    bool parsed = false;
    // yaml-cpp throws on a value of the wrong type.
    try { parsed = parseConfig(err); }
    catch (const std::exception& e) { err = std::string("FEM_UNSUPPORTED: invalid configuration value: ") + e.what(); }
#ifdef _OPENMP
    // parseConfig builds the model, whose constructor sets this thread's
    // OpenMP team size from omp.threads / the core count: a chunk worker
    // takes its share of the threads back afterwards.
    if (chunkOmpThreads_ > 0) omp_set_num_threads(chunkOmpThreads_);
#endif
    // transient.parallel_chunks = K > 1, as the FDM: K contiguous chunks of
    // the sweep run concurrently on independent engines (each with its own
    // model); this engine runs the first one. Each chunk's first step starts
    // from zero instead of the previous step's field.
    std::vector<std::unique_ptr<FemEngine>> workers;
    std::vector<FemEngineResult> workerInfo;
    std::vector<int> workerRc;
    std::vector<std::thread> threads;
    // Every exit (early returns included) joins the chunk threads and
    // restores the OpenMP thread count.
    struct JoinChunks {
        std::vector<std::thread>& threads;
        int ompThreadsBefore = 0;
        void finish() {
            for (auto& t : threads) if (t.joinable()) t.join();
#ifdef _OPENMP
            if (ompThreadsBefore > 0) omp_set_num_threads(ompThreadsBefore);
#endif
            ompThreadsBefore = 0;
        }
        ~JoinChunks() { finish(); }
    } joinChunks{threads};
    // Every exit writes fem_report.json; once a mesh exists, its inspection
    // artifacts are written too (also when it failed the quality gate). A
    // failure stops the other chunks of a parallel sweep (they check the
    // shared flag between steps) and waits for them, so that no chunk writes
    // results after the report.
    auto failWith = [&](const std::string& status, bool withMesh) {
        if (cancel_) cancel_->store(true);
        joinChunks.finish();
        // A chunk worker leaves the shared files (Mesh/, the report) to the
        // first chunk's engine, which reports the worker's status.
        if (withMesh && !chunkWorker_ && !mesh_.triangles.empty()) {
            try { exportMeshArtifacts(outDir, 0); }
            catch (const std::exception& e) { std::cerr << "[WARNING] FEM: mesh artifacts not written: " << e.what() << std::endl; }
        }
        if (!chunkWorker_) try { writeReport(outDir, status, err, 1); } catch (...) {}
        res.exitCode = 1; res.status = status; res.error = err; if (info) *info = res;
        std::cerr << err << std::endl;
        return 1;
    };
    if (!parsed) return failWith("config_error", false);
    mark("parse_config");
    if (!loadImage(err)) return failWith("config_error", false);
    mark("load_image");
    // One step, or every step of a transient analysis: the model slides the
    // image (after each step, as the FDM), the mesh is rebuilt for the new
    // image and the previous step's field is the initial guess.
    const int steps = transient_ ? totalSteps_ : 1;
    stepStatus_.clear();
    bool nonconverged = false;
    int rc = 0;
    if (transient_ && !meshOnly_ && !chunked_ && model_ && std::min(model_->modelParallelChunks(), steps) > 1) {
        const int K = std::min(model_->modelParallelChunks(), steps);
        std::vector<int> bounds(K + 1);
        for (int k = 0; k <= K; ++k) bounds[k] = (int)((long long)steps * k / K);
        std::cout << "FEM transient sweep: " << K << " parallel chunk(s) over " << steps << " steps" << std::endl;
        for (int k = 1; k < K; ++k) {
            auto w = std::make_unique<FemEngine>(configPath_, imagePath_);
            w->chunked_ = w->chunkWorker_ = true;
            w->chunkBegin_ = bounds[k]; w->chunkEnd_ = bounds[k + 1];
            workers.push_back(std::move(w));
        }
        cancel_ = std::make_shared<std::atomic<bool>>(false);
        for (auto& w : workers) w->cancel_ = cancel_;
        chunked_ = true; chunkBegin_ = 0; chunkEnd_ = bounds[1];
        workerInfo.resize(workers.size());
        workerRc.assign(workers.size(), 0);
#ifdef _OPENMP
        const int chunkThreads = std::max(1, omp_get_max_threads() / K);
        joinChunks.ompThreadsBefore = omp_get_max_threads();
        omp_set_num_threads(chunkThreads);
#else
        const int chunkThreads = 1;
#endif
        for (auto& w : workers) w->chunkOmpThreads_ = chunkThreads;
        for (size_t i = 0; i < workers.size(); ++i)
            threads.emplace_back([&, i, chunkThreads]() {
#ifdef _OPENMP
                omp_set_num_threads(chunkThreads);
#endif
                (void)chunkThreads;
                try { workerRc[i] = workers[i]->run(outDir, &workerInfo[i]); }
                catch (const std::exception& e) {
                    workerRc[i] = 1; workerInfo[i].error = e.what(); workerInfo[i].status = "solve_failed";
                    if (cancel_) cancel_->store(true);
                }
            });
    }
    const int firstStep = chunked_ ? chunkBegin_ : 0;
    const int endStep = chunked_ ? std::min(chunkEnd_, steps) : steps;
    // A chunk starts mid-sweep: slide to its first step (the loop applies the last slide).
    if (transient_ && model_->modelSliding())
        for (int s = 1; s < firstStep; ++s) model_->modelAdvanceSlide();
    bool cancelled = false;
    // An error thrown inside a step (the model's step setup, the solve or
    // the post-processing) ends the run like a reported failure: report,
    // and stop the other chunks.
    try {
    for (int step = firstStep; step < endStep; ++step) {
        if (cancel_ && cancel_->load()) { cancelled = true; break; } // another chunk failed
        step_ = step;
        if (transient_) {
            // Same header as the FDM: the WebUI reads it for progress.
            std::cout << "\n--- Step " << step + 1 << " / " << steps << " ---" << std::endl;
            if (step > 0 && model_->modelSliding()) model_->modelAdvanceSlide();
            if (!prepareStep(step, err)) return failWith("config_error", step > 0);
            // Refinement points belong to the previous step's geometry: each
            // step refines its own mesh from the image again.
            extraInteriorPoints_.clear();
        }
        if (!buildMesh(err)) return failWith("mesh_failed", true);
        mark("build_mesh");
        if (!parseRobinPeriodic(err)) return failWith("rejected", true);
        if (!checkForceBodies(err)) return failWith("rejected", true);
        if (!checkNetCurrent(err)) return failWith("rejected", true);
        if (meshOnly_) {
            res.nodes = (int)mesh_.vertices.size();
            res.triangles = (int)mesh_.triangles.size();
            try {
                exportMeshArtifacts(outDir, 0);
                fs::create_directories(fs::path(outDir) / "InputImg");
                cv::Mat inp = inputImageBgr_.empty() ? cv::imread(imagePath_, cv::IMREAD_COLOR) : inputImageBgr_;
                if (!inp.empty()) writeImageChecked(outDir + "/InputImg/step_0001.png", inp);
                writeReport(outDir, "mesh_only", "", 0);
            } catch (const std::exception& e) {
                err = std::string("FEM_EXPORT_FAILED: ") + e.what();
                return failWith("export_failed", false);
            }
            res.status = "mesh_only";
            if (info) *info = res;
            std::cout << "FEM mesh generated (mesh_only, no solve). nodes=" << res.nodes
                      << " triangles=" << res.triangles << std::endl;
            return 0;
        }
        // Initial guess: the previous step's Az lattice at the new nodes.
        A_.resize(0);
        if (step > 0 && prevAz_.rows() == nx_ && prevAz_.cols() == ny_) {
            A_.resize((int)mesh_.vertices.size());
            for (int v = 0; v < (int)mesh_.vertices.size(); ++v) {
                const Point2D lv = latticeOf(mesh_.vertices[v].p);
                const double fx = std::max(0.0, std::min(nx_ - 1.0, lv.x));
                const double fy = std::max(0.0, std::min(ny_ - 1.0, lv.y));
                // Bilinear on the cell (i0, j0)-(i1, j1); a lattice one pixel
                // wide has a single column (row).
                const int i0 = std::max(0, std::min(nx_ - 2, (int)fx)), j0 = std::max(0, std::min(ny_ - 2, (int)fy));
                const int i1 = std::min(nx_ - 1, i0 + 1), j1 = std::min(ny_ - 1, j0 + 1);
                const double tx = i1 > i0 ? fx - i0 : 0.0, ty = j1 > j0 ? fy - j0 : 0.0;
                const double a = (1-tx)*(1-ty)*prevAz_(i0, j0) + tx*(1-ty)*prevAz_(i1, j0) +
                                 (1-tx)*ty*prevAz_(i0, j1) + tx*ty*prevAz_(i1, j1);
                A_[v] = std::isfinite(a) ? a : 0.0;
            }
        }
        int src = 0;
        refineStatus_.clear(); refineRounds_ = 0; refineForceChange_ = -1.0; refineForceGoal_ = false;
        if (refinementEnabled_) {
            // refine() leaves A_ solved on the final mesh (no extra solve here).
            try {
                src = refine(outDir, err);
            } catch (const std::exception& e) {
                err = std::string("FEM_REFINEMENT_FAILED: ") + e.what();
                src = 3;
            }
            mark("refine+solve");
            if (src == 3) return failWith("refinement_failed", false); // mesh state is not trustworthy: do not export
        } else {
            src = solve();
            mark("solve");
        }
        res.nodes = (int)mesh_.vertices.size();
        res.triangles = (int)mesh_.triangles.size();
        stepStatus_.push_back({step, anyNonlinear() && nonlinearEnabled_, src == 0, lastIterations_,
                               lastResidual_, res.nodes, res.triangles,
                               refineStatus_, refineRounds_, refineForceChange_, refineForceGoal_});
        if (src == 2) nonconverged = true;
        try {
            exportResults(outDir);
        } catch (const std::exception& e) {
            err = std::string("FEM_EXPORT_FAILED: ") + e.what();
            return failWith("export_failed", false);
        }
        mark("export");
        if (transient_)
            std::cout << "FEM step " << step + 1 << "/" << steps << ": nodes=" << res.nodes
                      << (src == 0 ? " converged" : src == 2 ? " NOT converged" : " solve failed") << std::endl;
        if (src == 1) { // a failed solve leaves no state to continue from
            rc = 1;
            if (cancel_) cancel_->store(true);
            break;
        }
    }
    } catch (const std::exception& e) {
        err = "FEM_STEP_FAILED: step " + std::to_string(step_ + 1) + ": " + e.what();
        return failWith("solve_failed", !mesh_.triangles.empty());
    }
    if (cancelled && chunkWorker_) {
        res.exitCode = 1;
        res.status = "cancelled";
        res.error = "FEM: chunk stopped after another chunk failed";
        if (info) *info = res;
        return 1;
    }
    if (!workers.empty()) {
        joinChunks.finish();
        bool workerFailed = false;
        std::string workerStatus;
        for (size_t i = 0; i < workers.size(); ++i) {
            const FemEngine& w = *workers[i];
            if (workerRc[i] == 1 && rc != 1 && !workerFailed && workerInfo[i].status != "cancelled") {
                workerFailed = true;
                err = workerInfo[i].error;
                workerStatus = workerInfo[i].status.empty() ? "solve_failed" : workerInfo[i].status;
            }
            if (workerRc[i] == 2) nonconverged = true;
            stepStatus_.insert(stepStatus_.end(), w.stepStatus_.begin(), w.stepStatus_.end());
            if (fluxNames_.empty()) fluxNames_ = w.fluxNames_;
            if (fluxRows_.size() < w.fluxRows_.size()) fluxRows_.resize(w.fluxRows_.size());
            for (size_t k = (size_t)w.chunkBegin_; k < w.fluxRows_.size(); ++k) fluxRows_[k] = w.fluxRows_[k];
        }
        std::sort(stepStatus_.begin(), stepStatus_.end(),
                  [](const StepStatus& a, const StepStatus& b) { return a.step < b.step; });
        try { writeFluxFiles(outDir); }
        catch (const std::exception& e) {
            err = std::string("FEM_EXPORT_FAILED: ") + e.what();
            return failWith("export_failed", false);
        }
        if (workerFailed) return failWith(workerStatus, false);
    }
    if (rc == 0 && nonconverged) rc = 2;
    res.exitCode = rc;
    res.status = rc == 0 ? "completed" : rc == 2 ? "nonconverged" : "solve_failed";
    if (rc == 1) res.error = "FEM_SOLVE_FAILED: factorization or solve failure";
    else if (rc == 2) res.error = transient_ ? "FEM_NONCONVERGED: the nonlinear solver did not reach tolerance in at least one step"
                                             : "FEM_NONCONVERGED: nonlinear solver did not reach tolerance";
    if (!chunkWorker_) try {
        writeReport(outDir, res.status, res.error, rc);
    } catch (...) {}
    if (info) *info = res;
    if (rc == 0)
        std::cout << "FEM analysis completed. nodes=" << res.nodes << " triangles=" << res.triangles << std::endl;
    else
        std::cerr << res.error << std::endl;
    return rc;
}

} // namespace fem
} // namespace omfdm
