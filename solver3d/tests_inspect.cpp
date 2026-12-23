// Gates for the queries round a case (MagFEM3D --inspect and --check): the parts and free annuli of a polygon section and
// the groups of a Gmsh mesh against known extents, areas and volumes, the refused files, and the case check's problems.
// With a gmsh executable also the solids of a CAD file.
#include <sstream>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include "inspect.h"
#include "machine_case.h"
#include "test_gmsh.h"

using namespace omfdm::d3;

namespace {
int failures = 0;
constexpr double kPi = 3.14159265358979323846;

void check(bool ok, const std::string& what) {
    std::cout << (ok ? "  ok   " : "  FAIL ") << what << '\n';
    if (!ok) ++failures;
}
bool near(const Json& v, double expected, double tolerance = 1e-12) {
    const bool ok = std::abs(v.get<double>() - expected) <= tolerance;
    if (!ok) std::cout << "    " << v << " instead of " << expected << '\n';
    return ok;
}
void write(const fs::path& path, const std::string& text) {
    std::ofstream f(path, std::ios::binary);
    f << text;
    require(bool(f), "Cannot write " + path.string());
}
template <class F>
void refuses(F&& f, const std::string& expect, const std::string& what) {
    std::string message = "accepted";
    try {
        f();
    } catch (const std::exception& e) {
        message = e.what();
        if (message.find(expect) != std::string::npos) return check(true, what);
    }
    check(false, what + " (" + message + ")");
}

// millimetres: a stator ring r 11..20, a shaft disk r 5 off nothing, a flat magnet x 6..8, |y| <= 3 and a pole shoe of
// r 8..9.5 over +-45 deg with arcs as bulges
Json section() {
    const double t = std::tan(kPi / 8), c = std::sqrt(.5); // a quarter turn's bulge
    const Json ring = {{"role", "stator"}, {"circles", {{{"center", {0, 0}}, {"radius", 20}}, {{"center", {0, 0}}, {"radius", 11}}}}};
    const Json shaft = {{"role", "shaft"}, {"circles", Json::array({{{"center", {0, 0}}, {"radius", 5}}})}};
    const Json magnet = {{"role", "magnet"}, {"pole", 1}, {"loops", Json::array({{{6, -3}, {8, -3}, {8, 3}, {6, 3}}})}};
    const Json shoe = {{"role", "shoe"},
                       {"loops", Json::array({{{-8 * c, -8 * c}, {-9.5 * c, -9.5 * c, -t}, {-9.5 * c, 9.5 * c}, {-8 * c, 8 * c, t}}})}};
    return {{"units", "mm"}, {"domain", {{"circle", {{"center", {0, 0}}, {"radius", 30}}}}}, {"parts", {ring, shaft, magnet, shoe}}};
}

// The areas of a preview's triangles by part, from the raw arrays of its file.
std::map<int, double> partAreas(const fs::path& vtu) {
    std::ifstream in(vtu, std::ios::binary);
    std::string data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    size_t at = data.find('_', data.find("<AppendedData")) + 1;
    const auto block = [&] {
        uint64_t n = 0;
        std::memcpy(&n, &data.at(at), 8);
        const std::string bytes = data.substr(at + 8, size_t(n));
        at += 8 + size_t(n);
        return bytes;
    };
    const std::string points = block(), corners = block();
    block();
    block();
    const std::string part = block();
    std::map<int, double> area;
    for (size_t t = 0; t < part.size() / 4; ++t) {
        int32_t p = 0;
        std::memcpy(&p, &part[4 * t], 4);
        double x[3][3];
        for (size_t k = 0; k < 3; ++k) {
            int64_t node = 0;
            std::memcpy(&node, &corners[8 * (3 * t + k)], 8);
            std::memcpy(x[k], &points.at(24 * size_t(node)), 24);
        }
        double u[3], v[3];
        for (size_t i = 0; i < 3; ++i) u[i] = x[1][i] - x[0][i], v[i] = x[2][i] - x[0][i];
        area[p] += .5 * std::hypot(u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]);
    }
    return area;
}

void polygons(const fs::path& dir) {
    std::cout << "polygon section\n";
    writeJson(dir / "section.json", section());
    const Json j = inspectModel(dir / "section.json");
    const Json& p = j["parts"];
    const Json shown = previewModel(dir / "section.json", dir / "section.vtu");
    const auto area = partAreas(dir / "section.vtu");
    check(shown["cells"] == "triangles" && shown["parts"][2]["name"] == "2 magnet 1" && area.size() == 5, "the preview: four parts and the air");
    double sum = 0;
    for (const auto& [part, value] : area) sum += value;
    check(near(area.at(0), kPi * 279e-6, 1e-6) && near(area.at(2), p[2]["area_m2"].get<double>(), 1e-12) && near(sum, kPi * 900e-6, 1e-6), "their areas");
    check(j["kind"] == "polygons" && p.size() == 4 && p[2]["role"] == "magnet" && p[2]["pole"] == 1 && !p[2].contains("loops"), "the parts with their data");
    check(near(p[0]["r_min"], .011) && near(p[0]["r_max"], .02) && near(p[0]["area_m2"], kPi * (4e-4 - 1.21e-4), 1e-14), "a ring: radii and area");
    check(near(p[1]["r_min"], 0) && near(p[1]["r_max"], .005), "a disk round the axis starts at r = 0");
    check(near(p[2]["r_min"], .006) && near(p[2]["r_max"], std::hypot(.008, .003)), "a flat side is nearest at the foot of the perpendicular");
    check(near(p[3]["r_min"], .008) && near(p[3]["r_max"], .0095) && near(p[3]["min"][0], -.0095) && near(p[3]["max"][1], .0095 * std::sqrt(.5)),
          "arcs: radii and the extent at the axis");
    const Json& a = j["free_annuli_m"];
    check(a.size() == 2 && near(a[0][0], .005) && near(a[0][1], .006) && near(a[1][0], .0095) && near(a[1][1], .011), "the annuli between the parts");
    check(near(j["domain"]["min"][0], -.03) && near(j["domain"]["max"][1], .03), "the domain");

    // one part of two separate squares: the radii between them are free
    Json two = section();
    two["parts"] = Json::array({{{"role", "bars"}, {"loops", {{{5, -.5}, {6, -.5}, {6, .5}, {5, .5}}, {{10, -.5}, {11, -.5}, {11, .5}, {10, .5}}}}}});
    writeJson(dir / "two-bodies.json", two);
    const Json f = inspectModel(dir / "two-bodies.json")["free_annuli_m"];
    check(f.size() == 2 && near(f[0][1], .005) && near(f[1][0], std::hypot(.006, .0005)) && near(f[1][1], .010), "a gap between the bodies of one part");
}

void mesh(const fs::path& dir) {
    std::cout << "Gmsh mesh\n";
    // two tetrahedra: `core` round the z axis, `side` beside it, and one named triangle
    write(dir / "two.msh", "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$PhysicalNames\n3\n3 1 \"core\"\n3 2 \"side\"\n2 3 \"face\"\n$EndPhysicalNames\n"
                           "$Nodes\n5\n1 -1 -1 0\n2 2 -1 0\n3 -1 2 0\n4 0 0 1\n5 3 3 0\n$EndNodes\n"
                           "$Elements\n3\n1 4 2 1 1 1 2 3 4\n2 4 2 2 2 2 5 3 4\n3 2 2 3 3 2 3 4\n$EndElements\n");
    const Json j = inspectModel(dir / "two.msh");
    check(j["kind"] == "msh" && j["nodes"] == 5 && j["tetrahedra"] == 2 && j["volumes"].size() == 2 && j["surfaces"].size() == 1, "nodes, elements, groups");
    const Json &core = j["volumes"][0], &side = j["volumes"][1], &face = j["surfaces"][0];
    check(core["name"] == "core" && near(core["volume_m3"], 1.5) && near(core["r_min"], 0) && near(core["r_max"], std::sqrt(5.)),
          "a volume round the axis: r from 0 although no vertex is there");
    check(side["name"] == "side" && near(side["volume_m3"], 2.5) && near(side["max"][0], 3) && side["tetrahedra"] == 1, "the other volume");
    check(face["name"] == "face" && face["triangles"] == 1 && near(face["r_max"], std::sqrt(5.)), "the named surface");
    const Json shown = previewModel(dir / "two.msh", dir / "two.vtu");
    check(shown["cells"] == "tetrahedra" && shown["parts"].size() == 2 && shown["parts"][0]["name"] == "core" && fs::file_size(dir / "two.vtu") > 0, "its preview");

    // the side x = 1 of this tetrahedron is nearer to the axis than any of its vertices
    write(dir / "side.msh", "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$PhysicalNames\n2\n3 1 \"wedge\"\n2 2 \"base\"\n$EndPhysicalNames\n"
                            "$Nodes\n4\n1 1 -1 0\n2 2 0 0\n3 1 1 0\n4 1.5 0 1\n$EndNodes\n"
                            "$Elements\n2\n1 4 2 1 1 1 2 3 4\n2 2 2 2 2 1 2 3\n$EndElements\n");
    const Json w = inspectModel(dir / "side.msh");
    check(near(w["volumes"][0]["r_min"], 1) && near(w["surfaces"][0]["r_min"], 1), "r_min on a side between two vertices");

    // faces on radial planes, seen edge-on: the rounding of their projections must not put the axis inside them
    std::ostringstream nodes, elements;
    nodes.precision(17);
    const int planes = 40;
    for (int i = 0; i < planes; ++i) {
        const double t = .1 + .15 * i, c = std::cos(t), s = std::sin(t);
        const double r[3] = {1 + .013 * i, 1.37 + .007 * i, 1.91 - .003 * i};
        for (int k = 0; k < 3; ++k) nodes << 4 * i + k + 1 << ' ' << r[k] * c << ' ' << r[k] * s << ' ' << k % 2 << '\n';
        nodes << 4 * i + 4 << ' ' << 1.5 * std::cos(t + .05) << ' ' << 1.5 * std::sin(t + .05) << " .5\n"; // the face's tetrahedron
        elements << 2 * i + 1 << " 4 2 2 1 " << 4 * i + 1 << ' ' << 4 * i + 2 << ' ' << 4 * i + 3 << ' ' << 4 * i + 4 << '\n';
        elements << 2 * i + 2 << " 2 2 1 1 " << 4 * i + 1 << ' ' << 4 * i + 2 << ' ' << 4 * i + 3 << '\n';
    }
    write(dir / "radial.msh", "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$PhysicalNames\n2\n2 1 \"sides\"\n3 2 \"wedges\"\n$EndPhysicalNames\n$Nodes\n" +
                                  std::to_string(4 * planes) + "\n" + nodes.str() + "$EndNodes\n$Elements\n" + std::to_string(2 * planes) + "\n" +
                                  elements.str() + "$EndElements\n");
    const Json q = inspectModel(dir / "radial.msh");
    check(near(q["surfaces"][0]["r_min"], 1) && near(q["volumes"][0]["r_min"], 1), "r_min of faces on radial planes");
}

void cad(const fs::path& dir) {
    const fs::path gmsh = testGmsh();
    if (gmsh.empty()) {
        std::cout << "CAD file: skipped (no gmsh)\n";
        return;
    }
    std::cout << "CAD file\n";
    // a tube r 5..8 mm and a block beside it, millimetres as CAD files have them
    write(dir / "make.geo", "SetFactory(\"OpenCASCADE\");\nCylinder(1) = {0, 0, 0, 0, 0, 10, 8};\nCylinder(2) = {0, 0, 0, 0, 0, 10, 5};\n"
                            "BooleanDifference(3) = { Volume{1}; Delete; }{ Volume{2}; Delete; };\nBox(4) = {9, -1, 2, 2, 2, 4};\nSave \"parts.step\";\n");
    runGmsh(gmsh, dir, {"make.geo", "-parse_and_exit"}, "make.log");
    const Json j = inspectModel(dir / "parts.step");
    const Json& s = j["solids"];
    check(j["kind"] == "cad" && s.size() == 2 && s[0]["solid"] == 1 && s[1]["solid"] == 2, "two solids");
    check(near(s[0]["volume_m3"], kPi * 39e-8, 1e-12) && near(s[0]["centroid"][2], .005, 1e-9) && near(s[0]["max"][0], .008, 1e-6), "the tube's volume, centroid and extent");
    check(near(s[0]["vertex_r_min"], .005, 1e-9) && near(s[0]["vertex_r_max"], .008, 1e-9), "the tube's radii");
    check(near(s[1]["volume_m3"], 16e-9, 1e-14) && near(s[1]["centroid"][0], .01, 1e-9), "the block");
    // an extension in mixed case: Gmsh alone does not know the format
    std::error_code none;
    fs::permissions(dir / "Mixed.Step", fs::perms::owner_write, fs::perm_options::add, none); // an earlier run's
    fs::copy_file(dir / "parts.step", dir / "Mixed.Step", fs::copy_options::overwrite_existing);
    fs::permissions(dir / "Mixed.Step", fs::perms::owner_write | fs::perms::group_write | fs::perms::others_write, fs::perm_options::remove);
    check(inspectModel(dir / "Mixed.Step")["solids"].size() == 2 && previewModel(dir / "Mixed.Step", dir / "mixed.vtu")["parts"].size() == 2, "a read-only file named .Step");
    const Json shown = previewModel(dir / "parts.step", dir / "parts.vtu");
    check(shown["cells"] == "triangles" && shown["parts"].size() == 2 && shown["parts"][1]["solid"] == 2, "its preview: a part per solid");
    const auto area = partAreas(dir / "parts.vtu");
    check(area.size() == 2 && near(area.at(0), 2 * kPi * (13e-3 * 10e-3 + 39e-6), 5e-6) && near(area.at(1), 40e-6, 1e-12), "the areas of the solids' surfaces");
}

void refused(const fs::path& dir) {
    std::cout << "refused files\n";
    refuses([&] { previewModel(dir / "script.stl", dir / "no.vtu"); }, "No such file", "a preview of a missing file");
    refuses([&] { inspectModel(dir / "none.json"); }, "No such file", "a missing file");
    write(dir / "script.geo", "SystemCall \"echo no > geo-was-run.txt\";\n");
    refuses([&] { inspectModel(dir / "script.geo"); }, "Cannot inspect script.geo", "a .geo script");
    check(!fs::exists(dir / "geo-was-run.txt") && !fs::exists("geo-was-run.txt"), "and nothing of it was run");
    write(dir / "other.json", "{\"a\": 1}\n");
    refuses([&] { inspectModel(dir / "other.json"); }, "Not a polygon section", "a JSON file that is no section");
    write(dir / "broken.msh", "$MeshFormat\n3.0 0 8\n$EndMeshFormat\n");
    refuses([&] { inspectModel(dir / "broken.msh"); }, "not supported", "a mesh format that is not read");
}

void cases(const fs::path& dir) {
    std::cout << "case check\n";
    auto yaml = [](const std::string& file, const std::string& rules) {
        return "dimension: 3\nsection:\n  polygons: " + file + "\n  parts:\n" + rules +
               "gap_band: {r_inner: 0.0098, r_outer: 0.0107, sectors: 360}\nstack: {z0: 0, z1: 0.01, layers: 2}\n"
               "materials:\n  iron: {mu_r: 1000}\n  magnet: {mu_r: 1.05, magnetization: {Br: 1.0, pattern: parallel, angle: 0}}\n  spare: {mu_r: 50}\n";
    };
    const std::string iron = "    - {match: {role: stator}, material: iron}\n    - {match: {role: shaft}, material: iron}\n    - {match: {role: shoe}, material: iron}\n";
    const std::string all = iron + "    - {match: {role: magnet}, material: magnet}\n";
    write(dir / "good.yaml", yaml("section.json", all));
    const Json good = checkMachineCase(dir / "good.yaml", {});
    check(good["problems"].empty() && good["model"] == "section" && good["source"] == "polygons" && good["steps"] == 1 && good["nonlinear"] == false, "a good case");
    std::map<std::string, Json> materials;
    for (const auto& m : good["materials"]) materials[m["name"].get<std::string>()] = m;
    check(materials["iron"]["parts"] == 3 && materials["iron"]["kind"] == "iron" && materials["magnet"]["kind"] == "magnet" && materials["magnet"]["parts"] == 1,
          "its materials and their parts");
    check(good["warnings"].dump().find("materials.spare: no part uses it") != std::string::npos, "a material no part uses: a warning");
    write(dir / "unmapped.yaml", yaml("section.json", iron));
    check(checkMachineCase(dir / "unmapped.yaml", {})["problems"].dump().find("No material for section part 2") != std::string::npos, "a part without a material");
    write(dir / "missing.yaml", yaml("none.json", all));
    const Json missing = checkMachineCase(dir / "missing.yaml", {});
    check(missing["problems"].dump().find("section.polygons: no such file") != std::string::npos && missing["files"][0]["exists"] == false, "a missing section file");
    write(dir / "group.yaml", "dimension: 3\nmesh_3d: {msh: two.msh, rotor: [core], sliding_surface: {name: face}}\nmaterials:\n  core: {mu_r: 1000}\n");
    check(checkMachineCase(dir / "group.yaml", {})["problems"].dump().find("physical volume side has no material") != std::string::npos,
          "a mesh's volume without a material");
    write(dir / "typo.yaml", yaml("section.json", all) + "stak: 1\n");
    refuses([&] { checkMachineCase(dir / "typo.yaml", {}); }, "Unknown key stak", "an unknown key");
}
} // namespace

int main(int argc, char** argv) {
    try {
        const fs::path dir = fs::path(argc > 1 ? argv[1] : "test-artifacts") / "inspect";
        fs::create_directories(dir);
        polygons(dir);
        mesh(dir);
        cad(dir);
        refused(dir);
        cases(dir);
    } catch (const std::exception& e) {
        std::cout << "  FAIL exception: " << e.what() << '\n';
        ++failures;
    }
    std::cout << (failures ? "FAILED " : "all passed ") << failures << '\n';
    return failures ? 1 : 0;
}
