#include "section.h"
#include "stl.h"
#include "voxelizer.h"
#include <Standard_Failure.hxx>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using namespace omfdm::voxel;
namespace fs = std::filesystem;
namespace {
void help() {
    std::cout <<
"MagVoxelizer " OMFDM_VOXELIZER_VERSION R"( - STEP solid to Cartesian voxel grid

  MagVoxelizer --input model.step --output NEW_DIRECTORY --pitch-mm 0.5
  MagVoxelizer --input model.stp --output NEW_DIRECTORY --spacing-mm 0.5 0.5 1
  MagVoxelizer --input model.step --inspect
  MagVoxelizer --input model.step --section-z 30 --output NEW_FILE.json
  MagVoxelizer --input model.stl --section-z 30 --output NEW_FILE.json

Options:
  --input PATH              STEP (.step/.stp), with closed solid bodies; or STL (.stl, closed
                            triangle meshes) for --inspect and --section-z only
  --output PATH             New directory; existing paths are never overwritten
  --pitch-mm N              Isotropic cell size in millimeters (required for conversion)
  --spacing-mm DX DY DZ     Alternative anisotropic sizes in millimeters
  --padding N               Air padding cells on each side (default 1)
  --bounds-mm X0 Y0 Z0 X1 Y1 Z1
                            Explicit grid box in mm (whole number of cells per axis);
                            replaces model bounds + padding, solids are clipped to it
  --material-map PATH       JSON: {"solid_material_ids":[1,2,...]}; 0 reserved for air
  --max-cells N             Allocation guard (default 20000000, about 180 MB grid arrays)
  --max-surface-faces N     Surface output guard (default 2000000)
  --no-surface              Write volume only, omit exterior quad surface
  --subsample NX NY NZ      Partial volumes: sample interface cells on an NX x NY x NZ lattice
                            (writes mix_solid_id, mix_fraction, mix_normal; 1 on an extruded axis)
  --inspect                 Print solid IDs, bounds, centroids and CAD volumes as JSON; no output files
  --section-z Z             Cut the solids with the plane z = Z mm and write the section as a
                            polygon section JSON to --output (a new file), for the 3D section mesher
  --section-box X0 Y0 X1 Y1 Domain box of the section in mm (default: model x-y bounds + 5 %)
  --section-deflection N    Chord deflection in mm for curves that are neither lines nor circles
                            (default 0.0002)
  --part-data PATH          JSON array, one object per solid: keys copied into its section part
  --section-fit-tol N       STL: largest distance in mm of a section point from its fitted line
                            or arc (default 0.0001)
  --section-corner-deg N    STL: a turn between chords above N degrees is a corner (default 20)
  --stl-unit-mm N           STL: millimetres per STL unit (default 1)
  --help                    Show this help
  --version                 Show tool version

Output: model.vti (material_id + solid_id), surface.vtp (exterior quads),
        manifest.json (units, grid, per-solid volume errors, warnings).
All output coordinates are METERS. Input STEP length units are converted automatically.
Sections are in MILLIMETERS: lines and circular arcs exact (arcs as DXF bulges), one part per cut solid.
An STL splits into closed shells (one solid each); its section chords are fitted with lines and arcs.
Cell-center sampling can miss thin features. Sampled solid interior overlaps are errors.
)";
}
double real(const std::string& text) {
    std::size_t end = 0;
    const double value = std::stod(text, &end);
    if (end != text.size() || !std::isfinite(value) || value <= 0)
        throw std::runtime_error("Expected a positive finite number: " + text);
    return value;
}
double number(const std::string& text) {
    std::size_t end = 0;
    const double value = std::stod(text, &end);
    if (end != text.size() || !std::isfinite(value))
        throw std::runtime_error("Expected a finite number: " + text);
    return value;
}
std::uint64_t integer(const std::string& text) {
    if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos)
        throw std::runtime_error("Expected a non-negative integer: " + text);
    std::size_t end = 0;
    const auto n = std::stoull(text, &end);
    if (end != text.size()) throw std::runtime_error("Invalid integer: " + text);
    return n;
}

int run(const std::vector<std::string>& args) {
    Options options;
    fs::path input, output, map, partDataPath;
    bool inspect = false, spacing = false, section = false;
    double stlUnit = 1;
    SectionOptions sectionOptions;
    std::set<std::string> seen;
    for (std::size_t i = 0; i < args.size(); ++i) {
        const auto key = args[i];
        if (!seen.insert(key).second) throw std::runtime_error("Duplicate option: " + key);
        auto next = [&]() -> const std::string& {
            if (++i >= args.size()) throw std::runtime_error("Missing value for " + key);
            return args[i];
        };
        if (key == "--help") { help(); return 0; }
        if (key == "--version") { std::cout << "MagVoxelizer " OMFDM_VOXELIZER_VERSION "\n"; return 0; }
        if (key == "--input") input = fs::u8path(next());
        else if (key == "--output") output = fs::u8path(next());
        else if (key == "--material-map") map = fs::u8path(next());
        else if (key == "--pitch-mm" || key == "--spacing-mm") {
            if (spacing) throw std::runtime_error("Use either --pitch-mm or --spacing-mm, not both");
            spacing = true;
            options.spacingMm[0] = real(next());
            options.spacingMm[1] = key == "--pitch-mm" ? options.spacingMm[0] : real(next());
            options.spacingMm[2] = key == "--pitch-mm" ? options.spacingMm[0] : real(next());
        } else if (key == "--bounds-mm") {
            options.hasDomain = true;
            for (int a = 0; a < 3; ++a) options.domainMinMm[a] = number(next());
            for (int a = 0; a < 3; ++a) options.domainMaxMm[a] = number(next());
        } else if (key == "--padding") options.padding = integer(next());
        else if (key == "--max-cells") options.maxCells = integer(next());
        else if (key == "--max-surface-faces") options.maxSurfaceFaces = integer(next());
        else if (key == "--no-surface") options.surface = false;
        else if (key == "--subsample") {
            for (int a = 0; a < 3; ++a) {
                const auto v = integer(next());
                if (v < 1 || v > 64) throw std::runtime_error("--subsample counts must be in [1, 64]");
                options.subsample[a] = int(v);
            }
        }
        else if (key == "--inspect") inspect = true;
        else if (key == "--section-z") { section = true; sectionOptions.zMm = number(next()); }
        else if (key == "--section-box") {
            sectionOptions.hasBox = true;
            for (auto& v : sectionOptions.boxMm) v = number(next());
        } else if (key == "--section-deflection") sectionOptions.deflectionMm = real(next());
        else if (key == "--section-fit-tol") sectionOptions.fitToleranceMm = real(next());
        else if (key == "--section-corner-deg") sectionOptions.cornerDeg = real(next());
        else if (key == "--stl-unit-mm") stlUnit = real(next());
        else if (key == "--part-data") partDataPath = fs::u8path(next());
        else throw std::runtime_error("Unknown option: " + key);
    }
    if (input.empty()) throw std::runtime_error("--input is required; see --help");
    const bool stl = isStlPath(input);
    if (stl && !inspect && !section) throw std::runtime_error("STL input supports --inspect and --section-z only");
    for (const char* k : {"--section-fit-tol", "--section-corner-deg", "--stl-unit-mm"})
        if (!stl && seen.count(k)) throw std::runtime_error(std::string(k) + " applies to STL input only");
    if (stl && seen.count("--section-deflection")) throw std::runtime_error("--section-deflection applies to STEP input only");
    if (!section && (seen.count("--section-fit-tol") || seen.count("--section-corner-deg")))
        throw std::runtime_error("--section-fit-tol and --section-corner-deg need --section-z");
    const auto readModel = [&] {
        std::cerr << (stl ? "Reading STL shells...\n" : "Reading STEP solids...\n");
        return stl ? readStl(input, stlUnit) : readStep(input);
    };
    if (!section && (seen.count("--section-box") || seen.count("--section-deflection") || seen.count("--part-data")))
        throw std::runtime_error("--section-box, --section-deflection and --part-data need --section-z");
    if (section) {
        for (const char* k : {"--inspect", "--pitch-mm", "--spacing-mm", "--padding", "--bounds-mm", "--max-cells",
                              "--max-surface-faces", "--no-surface", "--subsample"})
            if (seen.count(k)) throw std::runtime_error(std::string("--section-z does not accept ") + k);
        if (output.empty()) throw std::runtime_error("--section-z requires --output (a new JSON file)");
        if (fs::exists(output)) throw std::runtime_error("Output path already exists; choose a new file");
        nlohmann::json partData;
        if (!partDataPath.empty()) {
            std::ifstream in(partDataPath, std::ios::binary);
            if (!in) throw std::runtime_error("Cannot open the --part-data file");
            partData = nlohmann::json::parse(in);
            if (!partData.is_array()) throw std::runtime_error("--part-data must hold a JSON array");
        }
        auto model = readModel();
        if (!map.empty()) applyMaterialMap(model, map);
        SectionSummary sum;
        auto doc = sectionJson(model, sectionOptions, partData, &sum);
        doc["source_file"] = fs::absolute(input).u8string();
        // Created exclusively (fails when the path exists, also when it appears meanwhile); a failed write removes it.
        const std::string text = doc.dump(1) + "\n";
#ifdef _WIN32
        std::FILE* file = _wfopen(output.c_str(), L"wbx");
#else
        std::FILE* file = std::fopen(output.c_str(), "wbx");
#endif
        if (!file) throw std::runtime_error("Cannot create the output file (it must be new): " + output.u8string());
        const bool written = std::fwrite(text.data(), 1, text.size(), file) == text.size();
        if (std::fclose(file) != 0 || !written) {
            std::error_code ignored;
            fs::remove(output, ignored);
            throw std::runtime_error("Could not write " + output.u8string());
        }
        std::cout << "Created " << output.u8string() << "\n"
                  << "Section z = " << sectionOptions.zMm << " mm: " << sum.parts << " parts, " << sum.loops << " loops, "
                  << sum.circles << " circles; edges: " << sum.lines << " lines, " << sum.arcs << " arcs, "
                  << sum.polylines << " other curves as polylines\n";
        return 0;
    }
    if (!inspect && (output.empty() || !spacing))
        throw std::runtime_error("Conversion requires --output and --pitch-mm or --spacing-mm");
    if (options.hasDomain && seen.count("--padding"))
        throw std::runtime_error("--bounds-mm and --padding are mutually exclusive");
    if (inspect && (spacing || !output.empty() || seen.count("--padding") || seen.count("--bounds-mm") ||
        seen.count("--max-cells") || seen.count("--no-surface") || seen.count("--max-surface-faces") || seen.count("--subsample")))
        throw std::runtime_error("--inspect accepts only --input and optional --material-map");
    if (!inspect && fs::exists(output))
        throw std::runtime_error("Output path already exists; choose a new directory");
    const auto start = std::chrono::steady_clock::now();
    auto model = readModel();
    if (!map.empty()) applyMaterialMap(model, map);
    if (inspect) {
        std::cout << describeModel(model).dump(2) << "\n";
        return 0;
    }
    const auto grid = voxelize(model, options, [](auto done, auto total) {
        std::cerr << "Classified solid " << done << "/" << total << "\n";
    });
    const auto faces = options.surface ? surfaceFaceCount(grid) : 0;
    if (faces > options.maxSurfaceFaces)
        throw std::runtime_error("Surface exceeds --max-surface-faces; use --no-surface or increase limit");
    auto manifest = describeGrid(model, grid, options);
    manifest["source_file"] = fs::absolute(input).u8string();
    manifest["surface_faces"] = faces;
    manifest["surface_payload_bytes"] = faces * 144;
    // Create only after validation/classification. Directory creation is exclusive.
    // manifest.json is the completion marker, written last; failed I/O leaves no valid marker.
    if (!fs::create_directory(output))
        throw std::runtime_error("Could not create a new output directory");
    writeVti(output / "model.vti", grid);
    if (options.surface) writeVtp(output / "surface.vtp", grid, faces);
    manifest["elapsed_seconds"] =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    const auto temporaryManifest = output / "manifest.json.tmp";
    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open(temporaryManifest, std::ios::binary);
    out << manifest.dump(2) << "\n";
    out.close();
    fs::rename(temporaryManifest, output / "manifest.json");
    std::cout << "Created " << output.u8string() << "\n"
              << "Grid: " << grid.size[0] << " x " << grid.size[1] << " x " << grid.size[2]
              << "; occupied cells: " << manifest["occupied_cells"]
              << "; exterior quads: " << faces << "\n";
    for (const auto& warning : manifest["warnings"])
        std::cerr << "Warning: " << warning.get<std::string>() << "\n";
    return 0;
}
int guarded(const std::vector<std::string>& args) {
    try { return run(args); }
    catch (const Standard_Failure& e) {
        std::cerr << "CAD error: " << e.GetMessageString() << "\n";
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
    }
    return 1;
}
} // namespace

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) {
    std::vector<std::string> args;
    for (int i = 1; i < argc; ++i) args.push_back(fs::path(argv[i]).u8string());
    return guarded(args);
}
#else
int main(int argc, char** argv) {
    return guarded(std::vector<std::string>(argv + 1, argv + argc));
}
#endif
