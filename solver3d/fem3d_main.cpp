// MagFEM3D: a rotating machine from an analysis YAML with dimension: 3 (machine_case.h, docs/CONFIGURATION_3D.md).
#include "inspect.h"
#include "machine_case.h"
#include "sysinfo.h"
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>
#ifdef OMFDM3D_HAVE_OPENCV
#include <opencv2/imgcodecs.hpp>
#endif
#ifdef OMFDM3D_HAVE_CAD
#include "tools/voxelizer/section.h"
#include "tools/voxelizer/stl.h"
#endif

using namespace omfdm::d3;

namespace {
const char* kUsage =
    "MagFEM3D " OMFDM3D_VERSION " - rotating machines in 3D\n"
    "  MagFEM3D CONFIG.yaml --output FOLDER [--mesh-only]\n"
    "    CONFIG.yaml  analysis with dimension: 3 (docs/CONFIGURATION_3D.md)\n"
    "    --output     result folder (new or empty)\n"
    "    --mesh-only  build and check the mesh, no solve\n"
    "  exit code: 0 done, 2 a step did not converge, 1 error (fem_report.json in the folder)\n"
    "  MagFEM3D --check CONFIG.yaml      read the case and its files, no run\n"
    "  MagFEM3D --inspect MODEL          the parts of a polygon section (.json), the solids of a CAD file (.step, .iges,\n"
    "                                    .brep; needs Gmsh) or the groups of a Gmsh mesh (.msh)\n"
    "  MagFEM3D --preview MODEL --output FILE.vtu\n"
    "                                    the same files as triangles or tetrahedra by part, for a picture\n"
    "  MagFEM3D --capabilities           the version and what this build reads\n"
    "  MagFEM3D --version\n"
    "  all but --version print JSON with \"ok\"; exit code 0 when it is true, else 1\n";

// Prints a query's JSON; an error is {"ok": false, "error"}.
int printQuery(const std::function<Json()>& query) {
    Json j;
    try {
        j = query();
        j["ok"] = !j.contains("problems") || j["problems"].empty();
    } catch (const std::exception& e) {
        j = {{"ok", false}, {"error", e.what()}};
    }
    // messages of the system may not be UTF-8
    std::cout << j.dump(2, ' ', false, Json::error_handler_t::replace) << '\n';
    return j["ok"].get<bool>() ? 0 : 1;
}

Json capabilities(const CaseHooks& h) {
    const fs::path gmsh = findGmsh();
    return {{"solver", "MagFEM3D"},
            {"version", OMFDM3D_VERSION},
            {"image_sections", bool(h.readImage)},
            {"cad_sections", bool(h.cadSection)},
            {"gmsh", gmsh.empty() ? Json(nullptr) : Json(gmsh.u8string())}};
}

CaseHooks hooks() {
    CaseHooks h;
#ifdef OMFDM3D_HAVE_OPENCV
    h.readImage = [](const fs::path& path, int& width, int& height) {
        std::ifstream in(path, std::ios::binary);
        require(bool(in), "Cannot read the image " + path.u8string());
        const std::vector<unsigned char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const cv::Mat bgr = cv::imdecode(bytes, cv::IMREAD_COLOR);
        require(!bgr.empty() && bgr.depth() == CV_8U, "Cannot decode the image " + path.u8string() + " (8-bit colour images)");
        width = bgr.cols;
        height = bgr.rows;
        std::vector<unsigned char> rgb(size_t(width) * size_t(height) * 3);
        for (int j = 0; j < height; ++j)
            for (int i = 0; i < width; ++i) {
                const cv::Vec3b& p = bgr.at<cv::Vec3b>(j, i);
                unsigned char* q = &rgb[3 * (size_t(j) * size_t(width) + size_t(i))];
                q[0] = p[2];
                q[1] = p[1];
                q[2] = p[0];
            }
        return rgb;
    };
#endif
#ifdef OMFDM3D_HAVE_CAD
    h.cadSection = [](const MachineCase& c) {
        namespace vx = omfdm::voxel;
        const vx::Model model = vx::isStlPath(c.sectionFile) ? vx::readStl(c.sectionFile, c.stlUnit * 1e3) : vx::readStep(c.sectionFile);
        vx::SectionOptions o;
        o.zMm = c.cadZ * 1e3;
        o.deflectionMm = c.deflection * 1e3;
        o.fitToleranceMm = c.fitTolerance * 1e3;
        o.cornerDeg = c.cornerDeg;
        if (c.hasBox) {
            o.hasBox = true;
            for (size_t k = 0; k < 4; ++k) o.boxMm[k] = c.box[k] * 1e3;
        }
        const Json partData = c.partData.empty() ? Json(nullptr) : readJson(c.partData);
        vx::SectionSummary summary;
        Json j = vx::sectionJson(model, o, partData, &summary);
        std::cout << "CAD section at z = " << c.cadZ << " m: " << summary.parts << " parts, " << summary.loops << " loops, " << summary.circles << " circles; "
                  << summary.lines << " lines, " << summary.arcs << " arcs, " << summary.polylines << " other curves as polylines\n";
        return j;
    };
#endif
    return h;
}

// args: the command line's words after the program, in UTF-8
int run(const std::vector<std::string>& args) {
    std::cout << std::unitbuf; // the steps' lines reach a program that reads them through a pipe as they come
    endChildrenWithProcess();
    try {
        if (args.size() == 1 && args[0] == "--version") {
            std::cout << "MagFEM3D " OMFDM3D_VERSION "\n";
            return 0;
        }
        if (args.size() == 1 && args[0] == "--capabilities") return printQuery([] { return capabilities(hooks()); });
        if (args.size() == 2 && args[0] == "--check") return printQuery([&] { return checkMachineCase(fs::u8path(args[1]), hooks()); });
        if (args.size() == 2 && args[0] == "--inspect") return printQuery([&] { return inspectModel(fs::u8path(args[1])); });
        if (args.size() == 4 && args[0] == "--preview" && args[2] == "--output")
            return printQuery([&] { return previewModel(fs::u8path(args[1]), fs::u8path(args[3])); });
        fs::path config, output;
        bool meshOnly = false;
        for (size_t i = 0; i < args.size(); ++i) {
            const std::string& a = args[i];
            if (a == "--help" || a == "-h") {
                std::cout << kUsage;
                return 0;
            }
            if (a == "--mesh-only") {
                meshOnly = true;
            } else if (a == "--output") {
                require(i + 1 < args.size() && output.empty(), "--output needs one folder");
                output = fs::u8path(args[++i]);
            } else {
                require(a.rfind("--", 0) != 0, "Unknown option " + a);
                require(config.empty(), "One configuration file only");
                config = fs::u8path(a);
            }
        }
        if (config.empty() || output.empty()) {
            std::cerr << kUsage;
            return 1;
        }
        return runMachineCase(config, output, hooks(), meshOnly, std::cout);
    } catch (const std::exception& e) {
        std::cerr << "MagFEM3D: " << e.what() << '\n';
        return 1;
    }
}
} // namespace

#ifdef _WIN32
// the narrow command line loses every character outside the ANSI code page
int wmain(int argc, wchar_t** argv) {
    std::vector<std::string> args;
    for (int i = 1; i < argc; ++i) args.push_back(fs::path(argv[i]).u8string());
    return run(args);
}
#else
int main(int argc, char** argv) { return run(std::vector<std::string>(argv + 1, argv + argc)); }
#endif
