#include "FemEngine.h"
#include "json.hpp"
#include <opencv2/opencv.hpp>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

using namespace omfdm::fem;
static int fail(const std::string& msg) { std::cerr << "FAIL: " << msg << std::endl; return 1; }
namespace fs = std::filesystem;
using json = nlohmann::json;

static json readJson(const fs::path& p) {
    std::ifstream in(p);
    if (!in) throw std::runtime_error("missing " + p.string());
    return json::parse(in);
}
static size_t lineCount(const fs::path& p) {
    std::ifstream in(p);
    size_t n = 0;
    for (std::string line; std::getline(in, line);) ++n;
    return n;
}

// Mesh inspection artifacts (Mesh/nodes.csv, triangles.csv, mesh.png,
// mesh.json checks), fem_report.json, solver.fem.mesh_only, and the
// artifacts of a mesh that fails the quality gate.
static int meshArtifacts(const fs::path& dir, double dx) {
    const int n = 24;
    cv::Mat img(n, n, CV_8UC3, cv::Scalar(255,255,255));
    cv::rectangle(img, cv::Rect(4, 6, 5, 9), cv::Scalar(0,0,255), cv::FILLED);   // coil: rgb [255,0,0]
    cv::rectangle(img, cv::Rect(14, 6, 5, 9), cv::Scalar(0,128,255), cv::FILLED); // ret: rgb [255,128,0]
    cv::imwrite((dir / "coils.png").string(), img);
    auto config = [&](const fs::path& p, const std::string& fem) {
        std::ofstream c(p);
        c << "mesh: { dx: " << dx << ", dy: " << dx << " }\n"
          << "materials:\n  air: { rgb: [255,255,255], mu_r: 1.0 }\n"
          << "  coil: { rgb: [255,0,0], mu_r: 1.0, jz: 1.0e6 }\n  ret: { rgb: [255,128,0], mu_r: 1.0, jz: -1.0e6 }\n"
          << "boundary_conditions:\n  left: { type: dirichlet, value: 0.0 }\n  right: { type: dirichlet, value: 0.0 }\n"
          << "  bottom: { type: dirichlet, value: 0.0 }\n  top: { type: dirichlet, value: 0.0 }\n"
          << "solver:\n  engine: fem\n  fem:\n" << fem
          << "export: { format: tiff, async: false }\n";
    };
    // mesh_only: mesh and checks, no solve.
    config(dir / "mesh_only.yaml", "    mesh_only: true\n");
    fs::remove_all(dir / "out_mesh_only");
    FemEngine eng((dir / "mesh_only.yaml").string(), (dir / "coils.png").string());
    if (eng.run((dir / "out_mesh_only").string()) != 0) return fail("mesh_only: run failed");
    const fs::path m = dir / "out_mesh_only" / "Mesh";
    if (fs::exists(dir / "out_mesh_only" / "Az")) return fail("mesh_only: a field was solved and exported");
    const json mesh = readJson(m / "mesh.json");
    const json report = readJson(dir / "out_mesh_only" / "fem_report.json");
    if (report["status"] != "mesh_only" || report["exit_code"] != 0) return fail("mesh_only: report status " + report.dump());
    if (!fs::exists(m / "mesh.png")) return fail("mesh_only: no mesh.png");
    {
        // The WebUI places mesh.png by image.extent_m: image pixel i covers [(i-0.5)dx, (i+0.5)dx].
        const cv::Mat png = cv::imread((m / "mesh.png").string());
        const int s = mesh["image"]["scale_px_per_pixel"].get<int>();
        const json& g = mesh["grid"];
        const json& e = mesh["image"]["extent_m"];
        // The config writes dx with 6 significant digits; extents are checked against the parsed dx.
        const double gdx = g["dx"].get<double>();
        if (g["nx"] != n || g["ny"] != n || std::fabs(gdx - dx) > 1e-5 * dx) return fail("mesh_only: grid " + g.dump());
        if (png.cols != n * s || png.rows != n * s) return fail("mesh_only: mesh.png size does not match grid * scale");
        if (std::fabs(e["xmin"].get<double>() + 0.5 * gdx) > 1e-9 * gdx || std::fabs(e["ymax"].get<double>() - (n - 0.5) * gdx) > 1e-9 * gdx)
            return fail("mesh_only: image extent " + e.dump());
    }
    if (lineCount(m / "nodes.csv") != mesh["nodes"].get<size_t>() + 1) return fail("mesh_only: nodes.csv row count");
    if (lineCount(m / "triangles.csv") != mesh["triangles"].get<size_t>() + 1) return fail("mesh_only: triangles.csv row count");
    if (!mesh["quality"]["passed"].get<bool>() || !mesh["issues"].empty()) return fail("mesh_only: unexpected issues " + mesh["issues"].dump());
    int withCurrent = 0;
    for (const auto& mat : mesh["checks"]["materials"]) {
        if (std::fabs(mat["area_rel_diff"].get<double>()) > 1e-9) return fail("mesh_only: area of " + mat["name"].get<std::string>() + " not conserved");
        if (!mat.contains("mesh_current_A")) continue;
        ++withCurrent;
        const double mc = mat["mesh_current_A"], pc = mat["pixel_current_A"];
        if (std::fabs(mc - pc) > 1e-9 * std::fabs(pc)) return fail("mesh_only: current of " + mat["name"].get<std::string>() + " not conserved");
    }
    if (withCurrent != 2) return fail("mesh_only: expected two current-carrying materials");

    // A mesh failing the quality gate still leaves its artifacts for inspection.
    config(dir / "mesh_fail.yaml", "    mesh: { min_angle_deg: 30, max_nodes: 200 }\n");
    fs::remove_all(dir / "out_mesh_fail");
    FemEngine bad((dir / "mesh_fail.yaml").string(), (dir / "coils.png").string());
    if (bad.run((dir / "out_mesh_fail").string()) != 1) return fail("mesh_fail: expected exit 1");
    const json badReport = readJson(dir / "out_mesh_fail" / "fem_report.json");
    if (badReport["status"] != "mesh_failed") return fail("mesh_fail: report status " + badReport.dump());
    const json badMesh = readJson(dir / "out_mesh_fail" / "Mesh" / "mesh.json");
    if (badMesh["quality"]["passed"].get<bool>() || badMesh["issues"].empty() || badMesh["checks"]["flagged_triangles"].get<int>() < 1)
        return fail("mesh_fail: failure not visible in mesh.json");
    if (!fs::exists(dir / "out_mesh_fail" / "Mesh" / "mesh.png")) return fail("mesh_fail: no mesh.png");
    return 0;
}

int main() {
    try {
        int n = 16;
        fs::path dir = fs::temp_directory_path() / "omfdm_fem_export_compat";
        fs::create_directories(dir);
        cv::Mat img(n, n, CV_8UC3, cv::Scalar(255,255,255));
        cv::imwrite((dir / "model.png").string(), img);
        double dx = 0.01 / (n - 1);
        std::ofstream c(dir / "config.yaml");
        c << "coordinate_system: cartesian\n";
        c << "mesh: { dx: " << dx << ", dy: " << dx << " }\n";
        c << "materials:\n  air: { rgb: [255,255,255], mu_r: 1.0, jz: 0.0 }\n";
        c << "boundary_conditions:\n  left: { type: dirichlet, value: 0.0 }\n  right: { type: dirichlet, value: 0.0 }\n";
        c << "  bottom: { type: dirichlet, value: 0.0 }\n  top: { type: dirichlet, value: 0.0 }\n";
        c << "solver:\n  engine: fem\n";
        c << "  fem:\n    mesh: { min_spacing: " << dx << ", max_spacing: " << (dx*3) << ", min_angle_deg: 10 }\n";
        c << "export: { format: csv, async: false }\n";
        c.close(); // flush before the engine reads the file
        // A fresh output folder: files of an earlier run must not pass the checks.
        fs::remove_all(dir / "out");
        FemEngine eng((dir / "config.yaml").string(), (dir / "model.png").string());
        FemEngineResult info;
        int rc = eng.run((dir / "out").string(), &info);
        if (rc != 0) return fail("export_compat: engine failed");
        // Expected export files, in the configured format (csv)
        for (const char* sub : {"Az", "Mu", "H", "Jz", "EnergyDensity"}) {
            if (!fs::exists(dir / "out" / sub / "step_0001.csv")) return fail(std::string("export_compat: missing ") + sub + " csv");
            if (fs::exists(dir / "out" / sub / "step_0001.tiff")) return fail(std::string("export_compat: ") + sub + " tiff written for format csv");
        }
        if (!fs::exists(dir / "out" / "Forces" / "step_0001.csv")) return fail("export_compat: missing forces csv");
        if (!fs::exists(dir / "out" / "conditions.json")) return fail("export_compat: missing conditions.json");
        const json report = readJson(dir / "out" / "fem_report.json");
        if (report["status"] != "completed" || !report["solver"]["converged"].get<bool>())
            return fail("export_compat: fem_report " + report.dump());
        for (const char* f : {"mesh.json", "nodes.csv", "triangles.csv", "mesh.png"})
            if (!fs::exists(dir / "out" / "Mesh" / f)) return fail(std::string("export_compat: missing Mesh/") + f);
        if (int rcMesh = meshArtifacts(dir, dx)) return rcMesh;
        std::cout << "All fem_export_compat checks passed." << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "EXCEPTION: " << e.what() << std::endl;
        return 1;
    }
}