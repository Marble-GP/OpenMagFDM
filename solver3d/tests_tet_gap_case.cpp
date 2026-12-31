// Machines with air gaps of other shapes than the radial one, from the YAML to the results (mesh_3d with cad): the solids
// as a .geo script, meshed by Gmsh round a sliding surface given by z or by a profile.
//   reader   the YAML keys of the sliding surface, of magnets along z and of sheets stacked otherwise, and their refusals
//   axial    a rotor disc below a stator with teeth, the sliding plane running through the axis
//   conical  the same turned by 45 deg
//   double   a rotor on a shaft between two stators, the sliding surface round it on three sides
// The torque is held against the derivative of the co-energy between the steps next to it, a quantity of the whole field.
#include "machine_case.h"
#include "test_gmsh.h"
#include <cmath>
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
// rows of a CSV file by column name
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

// .geo commands for rings and ring sectors: a rectangle of n (across the gap) and s (along it) [mm] in the (r, z) plane,
// turned by alpha about r = R0 (r = R0 + n cos - s sin, z = s cos + n sin), swept about z.
class Solids {
public:
    Solids(double alphaDeg, double R0) {
        text_ << "SetFactory(\"OpenCASCADE\");\nal = " << alphaDeg << " * Pi / 180;\nR0 = " << R0 << ";\nmm = 1e-3;\n"
              << R"(Macro Piece
  p = newp;
  ca = Cos(al);
  sa = Sin(al);
  Point(p) = {(R0 + n0 * ca - s0 * sa) * mm, 0, (s0 * ca + n0 * sa) * mm};
  Point(p+1) = {(R0 + n1 * ca - s0 * sa) * mm, 0, (s0 * ca + n1 * sa) * mm};
  Point(p+2) = {(R0 + n1 * ca - s1 * sa) * mm, 0, (s1 * ca + n1 * sa) * mm};
  Point(p+3) = {(R0 + n0 * ca - s1 * sa) * mm, 0, (s1 * ca + n0 * sa) * mm};
  l = newl;
  Line(l) = {p, p+1};
  Line(l+1) = {p+1, p+2};
  Line(l+2) = {p+2, p+3};
  Line(l+3) = {p+3, p};
  c = newll;
  Curve Loop(c) = {l, l+1, l+2, l+3};
  s = news;
  Plane Surface(s) = {c};
  Rotate {{0, 0, 1}, {0, 0, 0}, t0} { Surface{s}; }
  out() = Extrude {{0, 0, 1}, {0, 0, 0}, dt} { Surface{s}; };
  Recursive Delete { Surface{s}; }
Return
)";
    }
    // from the angle t0 over dt, in quarter turns (dt 4: a full ring)
    void add(double n0, double n1, double s0, double s1, double t0 = 0, double dt = 4) {
        text_ << "n0 = " << n0 << "; n1 = " << n1 << "; s0 = " << s0 << "; s1 = " << s1 << "; t0 = " << t0 << " * Pi / 2; dt = " << dt << " * Pi / 2;\nCall Piece;\n";
    }
    std::string text() const { return text_.str(); }

private:
    std::ostringstream text_;
};
// the one-sided machine, 4 poles against 4 teeth: rotor yoke (solid 1), magnets (2-5), teeth (6-9), stator yoke (10)
std::string oneSided(double alphaDeg) {
    Solids g(alphaDeg, 20);
    g.add(-5.5, -2.5, -3, 3);
    for (int k = 0; k < 4; ++k) g.add(-2.5, -.5, -3, 3, k + .1, .8);
    for (int k = 0; k < 4; ++k) g.add(.5, 3.5, -3, 3, k + .3, .4);
    g.add(3.5, 6.5, -3, 3);
    return g.text();
}
std::string caseYaml(const std::string& name, const std::string& parts, const std::string& rotor, const std::string& sliding, const std::string& magnet,
                     const std::string& lamination, int sectors) {
    std::ostringstream y;
    y << "dimension: 3\n"
      << "mesh_3d:\n"
      << "  cad: " << name << ".geo\n"
      << "  parts: {" << parts << "}\n"
      << "  rotor: [" << rotor << "]\n"
      << "  sliding_surface: {" << sliding << ", sectors: " << sectors << ", ring_size: 0.001}\n"
      << "materials:\n"
      << "  air: {mu_r: 1}\n"
      << "  rotor_iron: {mu_r: 900, calc_force: true}\n"
      << "  stator_iron: {mu_r: 900, calc_force: true" << lamination << "}\n"
      << "  magnet: {mu_r: 1.05, calc_force: true, magnetization: {Br: 1.1, " << magnet << "}}\n"
      << "transient: {enabled: true, total_steps: 3, slides: [{angle_deg: " << 360. / sectors << ", initial_angle_deg: 24}]}\n"
      << "solver_3d: {linear: {tolerance: 1.0e-9}}\n";
    return y.str();
}

struct Outcome {
    double torque = 0, rotorPull = 0, statorPull = 0;
    Json report;
};
// Runs a machine's three steps: the middle one's torque against the co-energy's derivative, the forces' balance.
Outcome runMachine(const fs::path& dir, const std::string& name, const std::string& geo, const std::string& yaml) {
    fs::remove_all(dir / ("out-" + name));
    write(dir / (name + ".geo"), geo);
    write(dir / (name + ".yaml"), yaml);
    std::ostringstream log;
    const int code = runMachineCase(dir / (name + ".yaml"), dir / ("out-" + name), {}, false, log);
    check(code == 0, name + ": the case runs");
    if (code != 0) throw std::runtime_error(log.str());
    Outcome out;
    out.report = readJson(dir / ("out-" + name) / "fem_report.json");
    const auto torque = table(dir / ("out-" + name) / "Torque" / "torque.csv");
    require(torque.size() == 3, "test: three steps");
    const auto value = [&](size_t row, const char* column) { return std::stod(torque[row].at(column)); };
    out.torque = value(1, "torque_Nm");
    const double derivative = (value(2, "coenergy_J") - value(0, "coenergy_J")) / ((value(2, "rotor_angle_deg") - value(0, "rotor_angle_deg")) * pi / 180);
    std::cout << "    " << out.report["mesh"]["tetrahedra"] << " tetrahedra, torque " << out.torque << " N*m, the co-energy's derivative " << derivative << '\n';
    check(std::abs(derivative / out.torque - 1) < 2e-2, name + ": torque against the co-energy's derivative", derivative / out.torque - 1, 2e-2);
    const double spread = std::abs(value(1, "gap_rotor_side_Nm") - value(1, "gap_stator_side_Nm")) / std::abs(out.torque);
    check(spread < 5e-2, name + ": the same torque on the sliding surface's two sides", spread, 5e-2);
    double sum = 0, rotor = 0, magnitude = 0;
    for (const auto& row : table(dir / ("out-" + name) / "Forces" / "forces.csv")) {
        if (row.at("step") != "1") continue;
        const double fz = std::stod(row.at("force_z_N")), tz = std::stod(row.at("torque_z_Nm"));
        const std::string body = row.at("body");
        sum += fz;
        magnitude = std::max(magnitude, std::abs(fz));
        if (body == "rotor_iron" || body == "magnet") {
            out.rotorPull += fz;
            rotor += tz;
        }
        if (body == "stator_iron") out.statorPull = fz;
    }
    check(std::abs(rotor / out.torque - 1) < 5e-2, name + ": the rotor's rows add up to the torque", rotor / out.torque - 1, 5e-2);
    check(std::abs(sum) < 1e-9 * magnitude, name + ": the forces along the axis balance (/ largest)", sum / magnitude, 1e-9);
    return out;
}

void axialMachine(const fs::path& dir) {
    // sheets wound round the axis, as in the stators of axial machines
    const Outcome r = runMachine(dir, "axial", oneSided(90),
                                 caseYaml("axial", "rotor_iron: 1, magnet: 2-5, stator_iron: 6-10", "rotor_iron, magnet", "z: 0", "pattern: axial_array, p: 4",
                                          ", lamination: {stacking_factor: 0.95, normal: radial}", 180));
    const Json& gap = r.report["mesh"]["air_gap"];
    check(std::abs(gap["gap_m"].get<double>() - 1e-3) < 1e-9 && std::abs(gap["radius_m"].get<double>() - .023) < 1e-9, "axial: the gap between the discs, up to their edge");
    check(!r.report["torque"].contains("r1_m") && std::abs(r.report["torque"]["weight_from_m"].get<double>() + 5e-4) < 1e-9, "axial: the torque's weight across the gap");
    // the gap's pull: the magnets' field through the teeth, tens of newtons
    check(r.rotorPull > 20 && r.statorPull < -20, "axial: rotor and stator pull each other", r.rotorPull);
    // discs 2 mm apart and a shaft that comes much nearer to the sliding surface: the check of the step takes the discs' edge
    write(dir / "shaft.geo", "Cylinder(1) = {0, 0, -0.006, 0, 0, 0.005, 0.02};\nCylinder(3) = {0, 0, -0.001, 0, 0, 0.009, 0.004};\n"
                             "Cylinder(4) = {0, 0, 0.001, 0, 0, 0.005, 0.02};\nCylinder(5) = {0, 0, 0, 0, 0, 0.008, 0.005};\n"
                             "BooleanDifference(2) = { Volume{4}; Delete; }{ Volume{5}; Delete; };\n");
    write(dir / "shaft.yaml", caseYaml("shaft", "rotor_iron: [1, 3], stator_iron: 2", "rotor_iron", "profile: [[0.0041, 0.004], [0.0041, 0], [0.02, 0]]",
                                       "pattern: axial", "", 40));
    fs::remove_all(dir / "out-shaft");
    std::ostringstream log;
    check(runMachineCase(dir / "shaft.yaml", dir / "out-shaft", {}, true, log) == 0, "a shaft near the sliding surface: the mesh");
    const Json report = readJson(dir / "out-shaft" / "fem_report.json"), &edge = report["mesh"]["air_gap"];
    check(std::abs(edge["gap_m"].get<double>() - 2e-3) < 1e-9 && std::abs(edge["radius_m"].get<double>() - .02) < 1e-9 &&
              report["warnings"].dump().find("times the air gap") != std::string::npos,
          "a shaft near the sliding surface: the step is checked where the discs' gap needs it", edge["element_per_gap"].get<double>());
}

void conicalMachine(const fs::path& dir) {
    const Outcome r = runMachine(dir, "conical", oneSided(45),
                                 caseYaml("conical", "rotor_iron: 1, magnet: 2-5, stator_iron: 6-10", "rotor_iron, magnet", "profile: [[0.021, -0.001], [0.019, 0.001]]",
                                          "pattern: radial_array, p: 4, elevation: 45", "", 180));
    check(std::abs(r.report["mesh"]["air_gap"]["gap_m"].get<double>() - 1e-3) < 1e-9, "conical: the gap across the cone");
    check(r.rotorPull > 10, "conical: the cone's axial pull", r.rotorPull);
}

void doubleMachine(const fs::path& dir) {
    // alpha 90 deg at R0 = 0: r = -s, z = n
    Solids g(90, 0);
    g.add(-8, 8, -3, 0);
    for (int k = 0; k < 4; ++k) g.add(-1, 1, -16, -8, k + .1, .8);
    for (int side : {1, -1}) {
        for (int k = 0; k < 4; ++k) g.add(side > 0 ? 1.7 : -3, side > 0 ? 3 : -1.7, -16, -8, k + .3, .4);
        g.add(side > 0 ? 3 : -5, side > 0 ? 5 : -3, -16, -8);
    }
    const Outcome r = runMachine(dir, "double", g.text(),
                                 caseYaml("double", "rotor_iron: 1, magnet: 2-5, stator_iron: 6-15", "rotor_iron, magnet",
                                          "profile: [[0.005, -0.004], [0.005, -0.00135], [0.018, -0.00135], [0.018, 0.00135], [0.005, 0.00135], [0.005, 0.004]]",
                                          "pattern: axial_array, p: 4", "", 180));
    check(std::abs(r.report["mesh"]["air_gap"]["radius_m"].get<double>() - .016) < 1e-9, "double: the gaps' largest radius");
    check(std::abs(r.rotorPull) < .5, "double: the two stators' pulls cancel", r.rotorPull, .5);
}

void reader(const fs::path& dir) {
    write(dir / "machine.geo", "// solids");
    const auto yaml = [&](const std::string& mesh, const std::string& magnet = "pattern: axial_array, p: 4", const std::string& iron = "") {
        return "dimension: 3\nmesh_3d: {cad: machine.geo, parts: {rotor_iron: 1, magnet: 2, stator_iron: 3}, rotor: [rotor_iron, magnet], " + mesh +
               "}\nmaterials:\n  air: {mu_r: 1}\n  rotor_iron: {mu_r: 900}\n  stator_iron: {mu_r: 900" + iron + "}\n  magnet: {mu_r: 1.05, magnetization: {Hc: 1000, " +
               magnet + "}}\n";
    };
    const auto read = [&](const std::string& text) {
        write(dir / "reader.yaml", text);
        return readMachineCase(dir / "reader.yaml");
    };
    const auto refuses = [&](const std::string& what, const std::string& text, const std::string& expect) {
        try {
            read(text);
            check(false, what + " (accepted)");
        } catch (const std::exception& e) {
            const bool ok = std::string(e.what()).find(expect) != std::string::npos;
            check(ok, what + (ok ? "" : std::string(": ") + e.what()));
        }
    };
    const std::string plane = "sliding_surface: {z: 0}";
    {
        const GmshMachineSpec z = read(yaml("sliding_surface: {z: -0.002, sectors: 240, ring_size: 0.001}")).tet.mesher;
        check(z.slidingZ == -.002 && z.slidingRadius == 0 && z.slidingProfile.empty() && z.sectors == 240 && z.ringSize == .001, "sliding_surface.z: a plane");
        const GmshMachineSpec p = read(yaml("sliding_surface: {profile: [[0.01, 0], [0.02, 0.005], [0.03, 0.005]]}")).tet.mesher;
        check(std::isnan(p.slidingZ) && p.slidingProfile == std::vector<ProfilePoint>{{.01, 0}, {.02, .005}, {.03, .005}}, "sliding_surface.profile: its points");
        check(read(yaml("sliding_surface: {radius: 0.02, axial_size: 0.003}")).tet.mesher.ringSize == .003, "sliding_surface.axial_size: ring_size's older name");
    }
    refuses("a sliding surface with a radius and a z", yaml("sliding_surface: {radius: 0.02, z: 0}"), "exactly one of radius");
    refuses("a sliding surface with neither", yaml("sliding_surface: {sectors: 360}"), "exactly one of radius");
    refuses("a profile of one point", yaml("sliding_surface: {profile: [[0.01, 0]]}"), "two points [r, z] or more");
    refuses("a profile beyond the axis", yaml("sliding_surface: {profile: [[-0.01, 0], [0.01, 0]]}"), "r >= 0");
    refuses("both names of the ring size", yaml("sliding_surface: {z: 0, ring_size: 0.001, axial_size: 0.001}"), "give one");
    refuses("torque_radii with a plane", yaml(plane + ", torque_radii: [0.01, 0.02]"), "with sliding_surface.radius only");

    const auto magnetAt = [&](const std::string& pattern, const Vec& x) {
        const MachineCase c = read(yaml(plane, pattern));
        return c.materials[size_t(c.material("magnet"))].magnetization(x);
    };
    const auto near = [](const Vec& a, const Vec& b) { return std::abs(a[0] - b[0]) + std::abs(a[1] - b[1]) + std::abs(a[2] - b[2]) < 1e-9 * 1000; };
    const double h = 1000 * std::sqrt(.5);
    check(near(magnetAt("pattern: axial", {.01, .01, 0}), {0, 0, 1000}) && near(magnetAt("pattern: axial, direction: -z", {.01, .01, 0}), {0, 0, -1000}),
          "axial: along +z, or -z");
    check(near(magnetAt("pattern: axial_array, p: 4", {.01, .01, 0}), {0, 0, 1000}) && near(magnetAt("pattern: axial_array, p: 4", {-.01, .01, 0}), {0, 0, -1000}) &&
              near(magnetAt("pattern: axial_array, p: 4, direction: -z", {.01, .01, 0}), {0, 0, -1000}) &&
              near(magnetAt("pattern: axial_array, p: 4, orientation_offset: 50", {.01, .01, 0}), {0, 0, -1000}),
          "axial_array: poles in turn, the first from orientation_offset");
    check(near(magnetAt("pattern: parallel, angle: 90, elevation: 45", {.01, 0, 0}), {0, h, h}) &&
              near(magnetAt("pattern: radial, elevation: 45, direction: inward", {.01, 0, 0}), {-h, 0, -h}) &&
              near(magnetAt("pattern: radial_array, p: 2, elevation: -45", {0, -.01, 0}), {0, h, h}),
          "elevation: out of the section, the reverse of it for a reversed pole");
    check(near(magnetAt("pattern: custom, Mx: 0, My: 0, Mz: 'Hc*z/0.002*cos(2*theta)'", {0, .01, .001}), {0, 0, -500}), "custom: Mz, with z");
    // the first pole from 0 to 90 deg: outward at its middle, there along the field; round the ring M turns forwards
    // against the radius for a field inside, backwards for one outside
    check(near(magnetAt("pattern: halbach_continuous, p: 4", {.01, .01, 0}), {h, h, 0}) &&
              near(magnetAt("pattern: halbach_continuous, p: 4", {0, .01, 0}), {-1000, 0, 0}) &&
              near(magnetAt("pattern: halbach_continuous, p: 4, field_side: outside", {.01, .01, 0}), {h, h, 0}) &&
              near(magnetAt("pattern: halbach_continuous, p: 4, field_side: outside", {0, .01, 0}), {1000, 0, 0}) &&
              near(magnetAt("pattern: halbach_continuous, p: 4, orientation_offset: -45, direction: inward", {.01, 0, 0}), {-1000, 0, 0}),
          "halbach_continuous: p poles, the field inside or outside");
    refuses("an unknown field side", yaml(plane, "pattern: halbach_continuous, p: 4, field_side: outward"), "field_side: inside or outside");
    refuses("elevation on a Halbach array", yaml(plane, "pattern: halbach_continuous, p: 4, elevation: 45"), "elevation: with parallel");
    refuses("Mz without the custom pattern", yaml(plane, "pattern: radial, Mz: 1"), "with the custom pattern only");
    refuses("an axial pattern pointing outward", yaml(plane, "pattern: axial, direction: outward"), "+z or -z");

    const auto stator = [&](const std::string& normal) {
        const MachineCase c = read(yaml(plane, "pattern: axial", ", lamination: {stacking_factor: 0.95" + normal + "}"));
        return c.materials[size_t(c.material("stator_iron"))];
    };
    check(stator("").sheets == CaseMaterial::Sheets::Flat && near(stator("").sheetNormal, {0, 0, 1}) && near(stator(", normal: z").sheetNormal, {0, 0, 1}), "sheets along z by default");
    check(stator(", normal: radial").sheets == CaseMaterial::Sheets::Radial, "sheets wound round the axis");
    check(near(stator(", normal: [3, 0, 4]").sheetNormal, {.6, 0, .8}), "sheets across any direction, made a unit vector");
    refuses("sheets of an unknown direction", yaml(plane, "pattern: axial", ", lamination: {stacking_factor: 0.95, normal: x}"), "lamination.normal");
    refuses("sheets without a direction", yaml(plane, "pattern: axial", ", lamination: {stacking_factor: 0.95, normal: [0, 0, 0]}"), "must not be zero");

    // an extruded machine has its magnets in the section and its sheets along z
    const auto extruded = [&](const std::string& magnet, const std::string& iron) {
        return "dimension: 3\nsection: {polygons: section.json}\ngap_band: {r_inner: 0.01, r_outer: 0.0105}\nstack: {z0: 0, z1: 0.01, layers: 2}\n"
               "materials:\n  air: {mu_r: 1}\n  iron: {mu_r: 900" + iron + "}\n  magnet: {mu_r: 1.05, magnetization: {Br: 1, " + magnet + "}}\n";
    };
    write(dir / "section.json", "{}");
    refuses("an axial magnet in an extruded machine", extruded("pattern: axial", ""), "needs a whole 3D model (mesh_3d)");
    refuses("elevation in an extruded machine", extruded("pattern: radial, elevation: 10", ""), "needs a whole 3D model (mesh_3d)");
    refuses("wound sheets in an extruded machine", extruded("pattern: radial", ", lamination: {stacking_factor: 0.95, normal: radial}"), "needs a whole 3D model (mesh_3d)");
}
} // namespace

int main(int argc, char** argv) {
    try {
        const std::string which = argc > 2 ? argv[2] : "all";
        const fs::path dir = fs::path(argc > 1 ? argv[1] : "test-artifacts") / ("tet_gap_case_" + which);
        fs::create_directories(dir);
        if (which == "reader" || which == "all") reader(dir);
        if (which != "reader") {
            if (testGmsh().empty()) {
                std::cout << "  gmsh not found (OMFDM_GMSH, PATH, FreeCAD): the machines skipped\n";
            } else {
                if (which == "axial" || which == "all") axialMachine(dir);
                if (which == "conical" || which == "all") conicalMachine(dir);
                if (which == "double" || which == "all") doubleMachine(dir);
            }
        }
    } catch (const std::exception& e) {
        std::cout << "  FAIL exception: " << e.what() << '\n';
        ++failures;
    }
    std::cout << (failures ? "FAILED: " : "all passed: ") << failures << " failure(s)\n";
    return failures ? 1 : 0;
}
