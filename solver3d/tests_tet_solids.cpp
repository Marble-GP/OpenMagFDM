// Whole 3D models without a rotor (mesh_3d with neither rotor nor sliding_surface), from the YAML to the results.
//   reader   the keys of such models and their refusals
//   still    a finished mesh and one from Gmsh at several currents: the linkage against the co-energy, warm starts
//   moving   one magnet moved past another: the force against the closed form of two charged-sheet pairs,
//            parts that run into each other
//   symmetry an eighth of that model on three symmetry planes, one of them natural, the magnetisation moving with its part
#include "machine_case.h"
#include "test_gmsh.h"
#include "tet_mesh.h"
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>

using namespace omfdm::d3;
namespace {
int failures = 0;
constexpr double pi = 3.14159265358979323846, mu0 = 4e-7 * pi;
void check(bool ok, const std::string& what, double value = NAN, double limit = NAN) {
    std::cout << (ok ? "  ok   " : "  FAIL ") << what;
    if (!std::isnan(value)) std::cout << "  value=" << value;
    if (!std::isnan(limit)) std::cout << "  limit=" << limit;
    std::cout << '\n';
    if (!ok) ++failures;
}
void write(const fs::path& path, const std::string& text) {
    std::ofstream f(path, std::ios::binary);
    f << text;
}
std::vector<std::map<std::string, std::string>> table(const fs::path& path) {
    std::ifstream f(path);
    std::string line, cell;
    std::getline(f, line);
    std::vector<std::string> names;
    for (std::stringstream s(line); std::getline(s, cell, ',');) names.push_back(cell);
    std::vector<std::map<std::string, std::string>> rows;
    while (std::getline(f, line)) {
        std::map<std::string, std::string> row;
        size_t k = 0;
        for (std::stringstream s(line); std::getline(s, cell, ',') && k < names.size();) row[names[k++]] = cell;
        rows.push_back(row);
    }
    return rows;
}
void refuses(const std::string& what, const std::function<void()>& run, const std::string& expect) {
    try {
        run();
        check(false, what + " (accepted)");
    } catch (const std::exception& e) {
        const bool ok = std::string(e.what()).find(expect) != std::string::npos;
        check(ok, what + (ok ? "" : std::string(": ") + e.what()));
    }
}

void reader(const fs::path& dir) {
    write(dir / "model.geo", "// solids");
    const auto yaml = [&](const std::string& mesh, const std::string& more = "") {
        return "dimension: 3\nmesh_3d: {cad: model.geo, parts: {yoke: 1, plunger: 2, coil: 3}" + mesh +
               "}\nmaterials:\n  air: {mu_r: 1}\n  yoke: {mu_r: 900}\n  plunger: {mu_r: 900, calc_force: true}\n  coil: {jz: 1e6}\n" + more;
    };
    const auto read = [&](const std::string& text) {
        write(dir / "reader.yaml", text);
        return readMachineCase(dir / "reader.yaml");
    };
    const auto no = [&](const std::string& what, const std::string& text, const std::string& expect) { refuses(what, [&] { read(text); }, expect); };
    const std::string steps = "transient: {enabled: true, total_steps: 4, slides: [";
    {
        const MachineCase c = read(yaml(""));
        check(c.tet.rotor.empty() && c.tet.slides.empty() && !c.tet.mesher.hasSliding() && c.tet.mesher.airBox && c.totalSteps == 1, "neither rotor nor sliding surface: the parts stand still in an air box");
        const GmshMachineSpec g = read(yaml(", air: {x0: 0, y1: 0.2, padding: 0.05}, natural: [x0, z1]")).tet.mesher;
        check(g.airX0 == 0 && std::isnan(g.airX1) && g.airY1 == .2 && g.padding == .05 && g.sides == std::vector<std::string>{"x0", "z1"}, "air: a box's sides one by one, natural ones by name");
        check(!read(yaml(", air: {radius: 0.1}, natural: [z0]")).tet.mesher.airBox, "air.radius: a cylinder");
        const MachineCase m = read(yaml(", sizes: {refine: [{box: [0, 0, 0, 0.01, 0.01, '0.01 + 0.001*$step'], size: 0.0005}]}",
                                        steps + "{name: stroke, kind: linear, parts: [plunger], displacement: [0, 0, '-0.001*$step']}]}\n"));
        check(m.tet.slides.size() == 1 && m.tet.slides[0].name == "stroke" && std::abs(linearOffset(m, m.tet.slides[0], 3)[2] + .003) < 1e-15, "a linear slide, its displacement by the step");
        check(std::abs(refineBox(m, 0, 2).hi[2] - .012) < 1e-15 && refineBox(m, 0, 2).size == .0005, "a refinement box that follows the step");
        check(read(yaml("", "transient: {enabled: true, total_steps: 4, enable_sliding: false, slides: [{kind: linear, parts: plunger, displacement: [0, 0, 1]}]}\n")).tet.slides.empty(),
              "enable_sliding: false leaves the parts where they are");
    }
    no("a sliding surface without a rotor", yaml(", sliding_surface: {radius: 0.02}"), "only for a rotor");
    no("torque radii without a rotor", yaml(", torque_radii: [0.01, 0.02]"), "only for a rotor");
    no("a rotor without a sliding surface", yaml(", rotor: [plunger]"), "sliding_surface is required");
    no("a rotor in an air box", yaml(", rotor: [plunger], sliding_surface: {radius: 0.02}, air: {x0: 0}"), "is a cylinder");
    no("both a cylinder and a box", yaml(", air: {radius: 0.1, x0: 0}"), "give one of them");
    no("a box the wrong way round", yaml(", air: {x0: 0.1, x1: 0}"), "x0 < x1");
    no("an unknown side", yaml(", natural: [front]"), "no flat side");
    no("a cylinder's x0", yaml(", air: {radius: 0.1}, natural: [x0]"), "no flat side");
    no("sizes.gap without a rotor", yaml(", sizes: {gap: 0.001}"), "sizes.refine");
    no("a refinement box of four numbers", yaml(", sizes: {refine: [{box: [0, 0, 1, 1], size: 0.1}]}"), "[x0, y0, z0, x1, y1, z1]");
    no("an empty refinement box", yaml(", sizes: {refine: [{box: [0, 0, 0, 0, 1, 1], size: 0.1}]}"), "x0 < x1");
    no("a turning slide without a rotor", yaml("", steps + "{kind: band, angle_deg: 1}]}\n"), "linear in a model without a rotor");
    no("a linear slide with a rotor", yaml(", rotor: [plunger], sliding_surface: {radius: 0.02}", steps + "{kind: linear, parts: [plunger], displacement: [0, 0, 1]}]}\n"), "without a rotor");
    no("a slide of an unknown part", yaml("", steps + "{kind: linear, parts: [lid], displacement: [0, 0, 1]}]}\n"), "lid is not in mesh_3d.parts");
    no("a part in two slides", yaml("", steps + "{kind: linear, parts: [plunger], displacement: [0, 0, 1]}, {kind: linear, parts: [yoke, plunger], displacement: [0, 0, 1]}]}\n"), "moves twice");
    no("a displacement along one axis", yaml("", steps + "{kind: linear, parts: [plunger], displacement: 0.001}]}\n"), "[x, y, z]");
    no("a displacement that cannot be read", yaml("", steps + "{kind: linear, parts: [plunger], displacement: [0, 0, '1/($step-2)']}]}\n"), "displacement");
    no("a finished mesh whose parts move", "dimension: 3\nmesh_3d: {msh: model.msh}\nmaterials: {iron: {mu_r: 900}}\n" + steps + "{kind: linear, parts: [iron], displacement: [0, 0, 1]}]}\n", "need mesh_3d.cad");
}

struct Outcome {
    Json report;
    fs::path folder;
    std::vector<std::map<std::string, std::string>> steps, forces;
    double force(int step, const std::string& body, const char* axis) const {
        for (const auto& r : forces)
            if (r.at("step") == std::to_string(step) && r.at("body") == body) return std::stod(r.at(std::string("force_") + axis + "_N"));
        throw std::runtime_error("no force on " + body);
    }
};
Outcome runCase(const fs::path& dir, const std::string& name, const std::string& yaml, bool meshOnly = false) {
    Outcome out;
    out.folder = dir / ("out-" + name);
    fs::remove_all(out.folder);
    write(dir / (name + ".yaml"), yaml);
    std::ostringstream log;
    const int code = runMachineCase(dir / (name + ".yaml"), out.folder, {}, meshOnly, log);
    out.report = readJson(out.folder / "fem_report.json");
    if (code != 0) throw std::runtime_error(name + ": " + (out.report["error"].is_string() ? out.report["error"].get<std::string>() : log.str()));
    if (meshOnly) return out;
    out.steps = table(out.folder / "Steps" / "steps.csv");
    if (fs::exists(out.folder / "Forces")) out.forces = table(out.folder / "Forces" / "forces.csv");
    return out;
}

// A coil round an iron core, at several currents: from Gmsh, then from the mesh it left.
void still(const fs::path& dir) {
    write(dir / "core.geo", "Cylinder(1) = {0, 0, -0.01, 0, 0, 0.02, 0.005};\nCylinder(3) = {0, 0, -0.006, 0, 0, 0.012, 0.012};\nCylinder(4) = {0, 0, -0.006, 0, 0, 0.012, 0.007};\n"
                            "BooleanDifference(2) = { Volume{3}; Delete; }{ Volume{4}; Delete; };\n");
    const std::string rest = "materials:\n  air: {mu_r: 1}\n  core: {B-H: [[0, 500, 2000, 10000, 100000], [0, 1.0, 1.5, 1.8, 2.2]], calc_force: true}\n  coil: {jz: '(4 + $step)*2.5e6'}\n"
                             "transient: {enabled: true, total_steps: 3}\nflux_linkage: [{name: coil, material_a: coil}]\nsolver_3d: {newton: {tolerance: 1.0e-8}}\n";
    const Outcome r = runCase(dir, "still", "dimension: 3\nmesh_3d: {cad: core.geo, parts: {core: 1, coil: 2}}\n" + rest);
    check(r.report["motion"]["kind"] == "none" && r.steps.size() == 3 && r.report["steps"]["details"] == "Steps/steps.csv" && !fs::exists(r.folder / "Torque"), "still: Steps/steps.csv instead of a torque");
    check(r.report["coils"]["coil"]["conductors"][0]["kind"] == "loop", "still: the ring is a coil");
    // dW' = psi dJ: the co-energy's difference over two steps against Simpson's rule
    const auto links = table(r.folder / "FluxLinkage" / "winding_linkage.csv");
    const auto psi = [&](size_t k) { return std::stod(links[k].at("psi_coil_Wb_m2")); };
    const double rise = std::stod(r.steps[2].at("coenergy_J")) - std::stod(r.steps[0].at("coenergy_J")), simpson = 2.5e6 / 3 * (psi(0) + 4 * psi(1) + psi(2));
    check(std::abs(rise / simpson - 1) < 1e-3, "still: the co-energy rises with the linkage", rise / simpson - 1, 1e-3);
    check(std::abs(r.force(2, "core", "z")) < .02 * std::stod(r.steps[2].at("coenergy_J")) / .01, "still: no net force along the axis by symmetry", r.force(2, "core", "z"));
    const fs::path mesh = dir / "core.msh";
    fs::copy_file(r.folder / "Mesh" / "machine.msh", mesh, fs::copy_options::overwrite_existing);
    const Outcome m = runCase(dir, "still-msh", "dimension: 3\nmesh_3d: {msh: core.msh}\n" + rest);
    check(m.report["mesh"]["file"] == ".inputs/mesh.msh" && std::abs(std::stod(m.steps[2].at("coenergy_J")) / std::stod(r.steps[2].at("coenergy_J")) - 1) < 1e-9, "still: the same from the finished mesh");
}

// Bz [T] of a rectangle |x| < a, |y| < a at z = 0 that carries the magnetic charge M per area, seen from height z
double sheetB(double M, double a, double x, double y, double z) {
    double s = 0;
    for (int i : {-1, 1})
        for (int j : {-1, 1}) {
            const double u = x - i * a, v = y - j * a;
            s += i * j * std::atan(u * v / (z * std::sqrt(u * u + v * v + z * z)));
        }
    return mu0 * M / (4 * pi) * s;
}
// The force along z on a square magnet of half side a and height h magnetised along z, `gap` above and `dx` beside an equal one.
double magnetForce(double M, double a, double h, double gap, double dx) {
    const int n = 80;
    double f = 0;
    for (int top2 : {0, 1})
        for (int top1 : {0, 1}) {
            const double z = gap + top2 * h + (1 - top1) * h;
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j) f += (top1 == top2 ? 1 : -1) * sheetB(M, a, dx - a + (i + .5) * 2 * a / n, -a + (j + .5) * 2 * a / n, z);
        }
    return f * M * 4 * a * a / (n * n);
}

// The magnetic moment along x of the currents in a field file: 1/2 int (y Jz - z Jy) dV.
double momentX(const fs::path& path) {
    std::ifstream f(path, std::ios::binary);
    const std::string data((std::istreambuf_iterator<char>(f)), {}), start = "<AppendedData encoding=\"raw\">\n_";
    const size_t raw = data.find(start) + start.size();
    const auto read = [&](const std::string& name, auto& out) {
        const size_t tag = data.find("Name=\"" + name + "\""), at = data.find("offset=\"", tag);
        require(tag != std::string::npos && at != std::string::npos, "No " + name + " in " + path.u8string());
        const size_t begin = raw + std::stoull(data.substr(at + 8, 24));
        uint64_t bytes = 0;
        std::memcpy(&bytes, data.data() + begin, 8);
        out.resize(bytes / sizeof(out[0]));
        std::memcpy(out.data(), data.data() + begin + 8, bytes);
    };
    std::vector<double> x, J;
    std::vector<int64_t> nodes;
    read("Points", x);
    read("connectivity", nodes);
    read("J", J);
    double moment = 0;
    for (size_t t = 0; 4 * t < nodes.size(); ++t) {
        const double* p[4];
        for (size_t k = 0; k < 4; ++k) p[k] = &x[3 * size_t(nodes[4 * t + k])];
        double e[3][3];
        for (size_t k = 0; k < 3; ++k)
            for (size_t i = 0; i < 3; ++i) e[k][i] = p[k + 1][i] - p[0][i];
        const double volume = std::abs(e[0][0] * (e[1][1] * e[2][2] - e[1][2] * e[2][1]) - e[0][1] * (e[1][0] * e[2][2] - e[1][2] * e[2][0]) +
                                       e[0][2] * (e[1][0] * e[2][1] - e[1][1] * e[2][0])) / 6;
        const double y = (p[0][1] + p[1][1] + p[2][1] + p[3][1]) / 4, z = (p[0][2] + p[1][2] + p[2][2] + p[3][2]) / 4;
        moment += .5 * volume * (y * J[3 * t + 2] - z * J[3 * t + 1]);
    }
    return moment;
}

void moving(const fs::path& dir) {
    // two magnets of 10 x 10 x 5 mm, 3 mm apart; the upper one goes up to 5 mm, then 4 mm aside
    write(dir / "magnets.geo", "Box(1) = {-0.005, -0.005, -0.0065, 0.01, 0.01, 0.005};\nBox(2) = {-0.005, -0.005, 0.0015, 0.01, 0.01, 0.005};\n");
    const double M = 1.2 / mu0;
    const auto yaml = [&](const std::string& mesh, const std::string& displacement, int steps, const std::string& pattern = "pattern: axial, Br: 1.2") {
        return "dimension: 3\nmesh_3d:\n  cad: magnets.geo\n" + mesh + "materials:\n  air: {mu_r: 1}\n  lower: {mu_r: 1, magnetization: {pattern: axial, Br: 1.2}, calc_force: true}\n"
               "  upper: {mu_r: 1, magnetization: {" + pattern + "}, calc_force: true}\ntransient: {enabled: true, total_steps: " + std::to_string(steps) +
               ", slides: [{name: upper, kind: linear, parts: [upper], displacement: " + displacement + "}]}\nsolver_3d: {linear: {tolerance: 1.0e-9}}\n";
    };
    const std::string whole = "  parts: {lower: {solids: 1, max_size: 0.0011}, upper: {solids: 2, max_size: 0.0011}}\n"
                              "  sizes: {max: 0.01, refine: [{box: [-0.0065, -0.0065, -0.0025, 'if($step == 2, 0.0105, 0.0065)', 0.0065, 'if($step == 0, 0.0025, 0.0045)'], size: 0.0007}]}\n  air: {padding: 0.03}\n";
    const Outcome r = runCase(dir, "moving", yaml(whole, "['if($step == 2, 0.004, 0)', 0, 'if($step == 0, 0, 0.002)']", 3));
    check(r.report["motion"]["kind"] == "linear" && r.report["motion"]["meshes"] == 3 && r.report["steps"]["converged"] == 3 && !fs::exists(r.folder / "Mesh" / "step"), "moving: a mesh per position");
    check(std::abs(std::stod(r.steps[2].at("upper_x_m")) - .004) < 1e-15 && std::abs(std::stod(r.steps[1].at("upper_z_m")) - .002) < 1e-15, "moving: the positions in steps.csv");
    const double gaps[3] = {.003, .005, .005}, aside[3] = {0, 0, .004};
    double exact[3];
    for (int k = 0; k < 3; ++k) {
        exact[k] = magnetForce(M, .005, .005, gaps[k], aside[k]);
        const double fz = r.force(k, "upper", "z");
        check(std::abs(fz / exact[k] - 1) < .02, "moving: step " + std::to_string(k) + ", the pull against the closed form (" + std::to_string(exact[k]) + " N)", fz / exact[k] - 1, .02);
        check(std::abs(fz + r.force(k, "lower", "z")) < .02 * std::abs(fz), "moving: the lower magnet's pull is the opposite", (fz + r.force(k, "lower", "z")) / fz, .02);
    }
    check(r.force(2, "upper", "x") < -.05 * std::abs(exact[2]), "moving: beside the lower magnet it is drawn back", r.force(2, "upper", "x"));
    // the upper magnet pushed into the lower one at the third position
    const std::string into = yaml(whole, "[0, 0, '-0.002*$step']", 3);
    refuses("moving: parts that run into each other", [&] { runCase(dir, "overlap", into, true); }, "step 2: gmsh failed");
    const Outcome checked = runCase(dir, "positions", yaml(whole, "[0, 0, '-0.001*$step']", 3), true);
    {
        // a refinement box that is small at first and fills the air at the last step
        const std::string grows = "  parts: {lower: {solids: 1, max_size: 0.0025}, upper: {solids: 2, max_size: 0.0025}}\n"
                                  "  sizes: {max: 0.01, refine: [{box: [-0.001, -0.001, -0.001, 'if($step == 2, 1, 0.001)', 'if($step == 2, 1, 0.001)', 'if($step == 2, 1, 0.001)'], size: 0.0005}]}\n  air: {padding: 0.03}\n";
        const ScopedEnvironment most("OMFDM_MAX_ELEMENTS", "100000");
        refuses("moving: a later step's mesh that is far too large stops the run before the first", [&] { runCase(dir, "grows", yaml(grows, "[0, 0, 0]", 3)); }, "step 2: FEM3D_TOO_LARGE");
        check(!fs::exists(dir / "out-grows" / "Mesh" / "machine.msh"), "moving: before anything is meshed");
    }
    {
        // a ring coil about the x axis that goes through the z axis: its outward radius turns from -x to +x, its current stays
        write(dir / "ring.geo", "Cylinder(3) = {-0.002, 0, 0, 0.004, 0, 0, 0.012};\nCylinder(4) = {-0.002, 0, 0, 0.004, 0, 0, 0.007};\n"
                                "BooleanDifference(1) = { Volume{3}; Delete; }{ Volume{4}; Delete; };\n");
        const Outcome ring = runCase(dir, "ring", "dimension: 3\nmesh_3d: {cad: ring.geo, parts: {coil: {solids: 1, max_size: 0.002}}, air: {x0: -0.05, x1: 0.05, padding: 0.03}, sizes: {max: 0.01}}\n"
                                                  "materials: {air: {mu_r: 1}, coil: {jz: 1.0e6}}\nexport: {fields: [B, J]}\n"
                                                  "transient: {enabled: true, total_steps: 3, slides: [{name: coil, kind: linear, parts: coil, displacement: ['0.006*($step - 1)', 0, 0]}]}\n");
        double moment[3];
        for (int k = 0; k < 3; ++k) moment[k] = momentX(ring.folder / "Fields" / ("step_000" + std::to_string(k) + ".vtu"));
        for (int k : {1, 2}) check(std::abs(moment[k] / moment[0] - 1) < .02, "moving: a coil that crosses the z axis keeps its current's sense, step " + std::to_string(k), moment[k] / moment[0] - 1, .02);
    }
    check(checked.report["motion"]["positions_checked"] == 3 && checked.report["status"] == "mesh_only", "moving: a mesh-only run looks at every position");
}

void symmetry(const fs::path& dir) {
    const double M = 1.2 / mu0;
    // a quarter of the upper magnet over the symmetry plane z = 0 (flux normal to it): the force of the pair's quarter; its
    // magnetisation is given by the place in the part as drawn: below z = 1.5 mm it would point down
    write(dir / "quarter.geo", "Box(1) = {0, 0, 0.0015, 0.005, 0.005, 0.005};\n");
    const std::string quarter = "dimension: 3\nmesh_3d:\n  cad: quarter.geo\n  parts: {upper: {solids: 1, max_size: 0.0008}}\n"
                                "  sizes: {max: 0.01, refine: [{box: [0, 0, 0, 0.006, 0.006, 0.0017], size: 0.0003}]}\n  air: {x0: 0, y0: 0, z0: 0, padding: 0.03}\n"
                                "  natural: [z0]\nmaterials:\n  air: {mu_r: 1}\n  upper: {mu_r: 1, calc_force: true, magnetization: {pattern: custom, Br: 1.2, Mx: 0, My: 0, Mz: 'if(z > 0.0015, 1, -1)*Hc'}}\n"
                                "transient: {enabled: true, total_steps: 2, slides: [{kind: linear, parts: upper, displacement: [0, 0, '-0.0007*$step']}]}\nsolver_3d: {linear: {tolerance: 1.0e-9}}\n";
    const Outcome q = runCase(dir, "quarter", quarter);
    for (int k : {0, 1}) {
        const double want = magnetForce(M, .005, .005, .003 - .0014 * k, 0) / 4, fz = q.force(k, "upper", "z");
        check(std::abs(fz / want - 1) < .02, "symmetry: a quarter over a symmetry plane, " + std::string(k ? "moved with its magnetisation" : "as drawn"), fz / want - 1, .02);
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        const std::string which = argc > 2 ? argv[2] : "all";
        const fs::path dir = fs::path(argc > 1 ? argv[1] : "test-artifacts") / ("tet_solids_" + which);
        fs::create_directories(dir);
        if (which == "reader" || which == "all") reader(dir);
        if (which != "reader") {
            if (testGmsh().empty()) {
                std::cout << "  gmsh not found (OMFDM_GMSH, PATH, FreeCAD): the models skipped\n";
            } else {
                if (which == "still" || which == "all") still(dir);
                if (which == "moving" || which == "all") moving(dir);
                if (which == "symmetry" || which == "all") symmetry(dir);
            }
        }
    } catch (const std::exception& e) {
        std::cout << "  FAIL exception: " << e.what() << '\n';
        ++failures;
    }
    std::cout << (failures ? "FAILED: " : "all passed: ") << failures << " failure(s)\n";
    return failures ? 1 : 0;
}
