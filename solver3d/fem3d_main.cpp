// MagFEM3D: a rotating machine on the prism mesh from an analysis YAML with dimension: 3 (machine_case.h,
// docs/CONFIGURATION_3D.md).
#include "machine_case.h"
#include <fstream>
#include <iostream>
#include <iterator>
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
    "MagFEM3D 0.1.0 - rotating machines on the 3D prism mesh\n"
    "  MagFEM3D CONFIG.yaml --output FOLDER [--mesh-only]\n"
    "    CONFIG.yaml  analysis with dimension: 3 (docs/CONFIGURATION_3D.md)\n"
    "    --output     result folder (new or empty)\n"
    "    --mesh-only  build and check the section mesh, no solve\n"
    "  exit code: 0 done, 2 a step did not converge, 1 error (fem_report.json in the folder)\n";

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
} // namespace

int main(int argc, char** argv) {
    try {
        fs::path config, output;
        bool meshOnly = false;
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--help" || a == "-h") {
                std::cout << kUsage;
                return 0;
            }
            if (a == "--mesh-only") {
                meshOnly = true;
            } else if (a == "--output") {
                require(i + 1 < argc && output.empty(), "--output needs one folder");
                output = argv[++i];
            } else {
                require(a.rfind("--", 0) != 0, "Unknown option " + a);
                require(config.empty(), "One configuration file only");
                config = a;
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
