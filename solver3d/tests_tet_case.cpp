// The YAML front end for whole 3D models (mesh_3d, tet_case.h): the test machine (test_machine_model.h) as tetrahedra
// split from its prisms, written as a Gmsh mesh (writeGmsh, read back unchanged) and run from a YAML against the prism
// path at the same states and against the tetrahedral model built by hand; the result folder, the mesh-only run and the
// refusals. With a gmsh executable also the CAD route: the machine's solids as a .geo script, meshed by Gmsh, its cogging
// torque against the prisms'.
#include "machine_case.h"
#include "tet_machine.h"
#include "test_gmsh.h"
#include "test_machine_model.h"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>

using namespace omfdm::d3;
using namespace omfdm::d3::testmodel;

namespace {
int failures = 0;
void check(bool ok, const std::string& what, double value = NAN, double limit = NAN) {
    std::cout << (ok ? "  ok   " : "  FAIL ") << what;
    if (!std::isnan(value)) std::cout << " (" << value << (std::isnan(limit) ? "" : " vs " + std::to_string(limit)) << ")";
    std::cout << '\n';
    if (!ok) ++failures;
}
void write(const fs::path& path, const std::string& text) {
    std::ofstream f(path, std::ios::binary);
    f << text;
}
std::string read(const fs::path& path) {
    std::ifstream f(path, std::ios::binary);
    std::ostringstream s;
    s << f.rdbuf();
    return s.str();
}
std::vector<std::vector<double>> csv(const fs::path& path) {
    std::ifstream f(path);
    std::string line;
    std::getline(f, line);
    std::vector<std::vector<double>> rows;
    while (std::getline(f, line)) {
        std::vector<double> row;
        std::stringstream s(line);
        std::string cell;
        while (std::getline(s, cell, ',')) row.push_back(std::stod(cell));
        rows.push_back(row);
    }
    return rows;
}
std::string header(const fs::path& path) {
    std::ifstream f(path);
    std::string line;
    std::getline(f, line);
    return line;
}
// runs a case; on a failure prints its log
int run(const fs::path& yaml, const fs::path& out, bool meshOnly = false, std::string* log = nullptr) {
    std::ostringstream s;
    int code = 1;
    try {
        code = runMachineCase(yaml, out, {}, meshOnly, s);
    } catch (const std::exception& e) {
        s << "exception: " << e.what() << '\n';
    }
    if (log) *log = s.str();
    else if (code != 0) std::cout << s.str();
    return code;
}
// a case that must fail: exit 1 (or an exception before the folder exists) with `expect` in the message
void refuses(const fs::path& yaml, const fs::path& out, const std::string& what, const std::string& expect) {
    std::string log;
    const int code = run(yaml, out, false, &log);
    const bool ok = code == 1 && log.find(expect) != std::string::npos;
    check(ok, what + (ok ? "" : " (exit " + std::to_string(code) + ": " + log + ")"));
}

constexpr double kMu0 = 4e-7 * pi;
constexpr int kSliding = 900;
// the section's regions (test_machine_model.h) by physical volume name
const char* kRegionName[14] = {"rotor_iron", "air",    "iron",       "coil_A_pos", "coil_C_neg", "coil_B_pos", "coil_A_neg",
                               "coil_C_pos", "coil_B_neg", "air", "magnet",     "magnet",     "air",        "air"};

// the test machine's prisms (360 sectors, levels 0, 5, 10 mm) split into tetrahedra; one physical volume per name
TetMesh machineTets(const SectionMesh& sm, const std::vector<double>& levels) {
    const int S = 360;
    std::vector<int> base;
    const TriMesh2D section = rotatedSection(sm, 0, &base);
    std::vector<int> slideAngle(section.nodes.size(), -1), stepOf(sm.mesh.nodes.size(), -1);
    for (int j = 0; j < S; ++j) stepOf[size_t(sm.slideStator[size_t(j)])] = (sm.firstStep + j) % S;
    for (size_t n = 0; n < section.nodes.size(); ++n) slideAngle[n] = stepOf[size_t(base[n])];
    TetMesh m = tetsFromPrisms(PrismMesh(section, levels), slideAngle, S, kSliding);
    std::map<std::string, int> tag;
    m.volumeGroups.clear();
    for (int r = 0; r < 14; ++r) {
        const auto it = tag.emplace(kRegionName[r], int(tag.size()) + 1).first;
        m.volumeGroups[r + 1] = {it->second};
        m.volumeNames[it->second] = it->first;
    }
    m.surfaceNames[kSliding] = "sliding";
    return m;
}

std::string caseYaml(const std::string& model, int steps, const std::string& slide = "angle_deg: 7", const std::string& extra = "",
                     bool stator = true) {
    const std::string te = "$te0 + 2*pi/360*7*$step";
    std::ostringstream y;
    y << "dimension: 3\n"
      << "variables: {Je: 5.0e6, te0: 0.4, A_slot: \"10*pi/180*(0.014^2 - 0.0105^2)\"}\n"
      << model << "materials:\n"
      << "  air: {mu_r: 1}\n"
      << (stator ? "  iron: {mu_r: 1000, calc_force: true}\n" : "") << "  rotor_iron: {mu_r: 1000}\n"
      << "  magnet: {mu_r: 1.05, magnetization: {Br: 1.0, pattern: parallel, angle: 0}, calc_force: true}\n"
      << "  coil_A_pos: {jz: \"$Je*cos(" << te << ")\", calc_force: true}\n"
      << "  coil_A_neg: {jz: \"-$Je*cos(" << te << ")\"}\n"
      << "  coil_B_pos: {jz: \"$Je*cos(" << te << " - 2*pi/3)\"}\n"
      << "  coil_B_neg: {jz: \"-$Je*cos(" << te << " - 2*pi/3)\"}\n"
      << "  coil_C_pos: {jz: \"$Je*cos(" << te << " + 2*pi/3)*$A/$A_slot\"}\n"
      << "  coil_C_neg: {jz: \"-$Je*cos(" << te << " + 2*pi/3)\"}\n"
      << "flux_linkage:\n"
      << "  - {name: Phi_A, material_a: coil_A_pos, material_b: coil_A_neg}\n"
      << "  - {name: Phi_B, material_a: coil_B_pos, material_b: coil_B_neg}\n"
      << "  - {name: Phi_C, material_a: coil_C_pos, material_b: coil_C_neg}\n"
      << "transient: {enabled: true, total_steps: " << steps << ", slides: [{" << slide << "}]}\n"
      << "solver_3d: {linear: {tolerance: 1.0e-9}}\n" // CG's floor on these thin gap tetrahedra: near 5e-10
      << extra;
    return y.str();
}
const std::string kMsh = "mesh_3d: {msh: machine.msh, rotor: [rotor_iron, magnet]}\n";

// the solids of the test machine (tests_gmsh_machine.cpp): rotor iron 1, magnets 2 and 3, stator 4, coils 5..10
const char* kTestMachine = R"(mm = 1e-3;
L = 10 * mm;
Cylinder(1) = {0, 0, 0, 0, 0, L, 8 * mm};
For k In {0:1}
  Cylinder(100 + k) = {0, 0, 0, 0, 0, L, 10 * mm, 2 * Pi / 3};
  Cylinder(110 + k) = {0, 0, 0, 0, 0, L, 8 * mm, 2 * Pi / 3};
  BooleanDifference(2 + k) = { Volume{100 + k}; Delete; }{ Volume{110 + k}; Delete; };
  Rotate {{0, 0, 1}, {0, 0, 0}, -Pi / 3 + k * Pi} { Volume{2 + k}; }
EndFor
Cylinder(120) = {0, 0, 0, 0, 0, L, 20 * mm};
Cylinder(121) = {0, 0, 0, 0, 0, L, 10.5 * mm};
BooleanDifference(130) = { Volume{120}; Delete; }{ Volume{121}; Delete; };
For k In {0:5}
  Cylinder(140 + k) = {0, 0, 0, 0, 0, L, 14 * mm, Pi / 9};
  Cylinder(150 + k) = {0, 0, 0, 0, 0, L, 10.5 * mm, Pi / 9};
  BooleanDifference(5 + k) = { Volume{140 + k}; Delete; }{ Volume{150 + k}; Delete; };
  Rotate {{0, 0, 1}, {0, 0, 0}, (20 + 60 * k) * Pi / 180} { Volume{5 + k}; }
EndFor
BooleanDifference(4) = { Volume{130}; Delete; }{ Volume{5:10}; };
)";
} // namespace

int main(int argc, char** argv) {
    try {
        const fs::path dir = fs::path(argc > 1 ? argv[1] : "test-artifacts") / "tet_case";
        fs::remove_all(dir);
        fs::create_directories(dir);
        BandSpec band;
        band.rInner = 10e-3;
        band.rOuter = 10.5e-3;
        band.layers = 4;
        band.sectors = 360;
        SectionMeshOptions so;
        so.maxSize = 2e-3;
        const SectionMesh sm = buildSectionMesh(machineSection(), band, so);
        const std::vector<double> levels{0, .005, .01};

        // the mesh file: written and read back
        const TetMesh tets = machineTets(sm, levels);
        writeGmsh(dir / "machine.msh", tets);
        const TetMesh back = readGmsh(dir / "machine.msh");
        {
            // elements come back grouped by entity: compare them as sorted lists
            auto volumes = [](const TetMesh& m) {
                std::vector<std::pair<std::array<int, 4>, int>> v;
                for (size_t t = 0; t < m.tetrahedra(); ++t) v.push_back({m.tets[t], m.tetEntity[t]});
                std::sort(v.begin(), v.end());
                return v;
            };
            auto faces = [](const TetMesh& m) {
                std::vector<std::pair<std::array<int, 3>, int>> v;
                for (size_t f = 0; f < m.faces.size(); ++f) v.push_back({m.faces[f], m.faceEntity[f]});
                std::sort(v.begin(), v.end());
                return v;
            };
            double dx = 0;
            for (size_t i = 0; i < std::min(tets.nodes.size(), back.nodes.size()); ++i)
                for (size_t a = 0; a < 3; ++a) dx = std::max(dx, std::abs(tets.nodes[i][a] - back.nodes[i][a]));
            check(back.nodes.size() == tets.nodes.size() && dx < 1e-17, "writeGmsh: nodes read back exactly", dx);
            check(volumes(back) == volumes(tets) && faces(back) == faces(tets), "writeGmsh: tetrahedra and faces with their entities");
            check(back.volumeGroups == tets.volumeGroups && back.surfaceGroups == tets.surfaceGroups && back.volumeNames == tets.volumeNames &&
                      back.surfaceNames == tets.surfaceNames,
                  "writeGmsh: physical groups and names");
            std::cout << "  test machine: " << tets.nodes.size() << " nodes, " << tets.tetrahedra() << " tetrahedra\n";
        }

        // the case: three steps of 7 deg, against the prisms at the same states
        write(dir / "case.yaml", caseYaml(kMsh, 3));
        const int code = run(dir / "case.yaml", dir / "out");
        check(code == 0, "the msh case runs", code);
        const auto rows = csv(dir / "out" / "Torque" / "torque.csv");
        const auto flux = csv(dir / "out" / "FluxLinkage" / "flux_linkage.csv");
        check(rows.size() == 3 && flux.size() == 3, "three steps in torque.csv and flux_linkage.csv", double(rows.size()));
        const Json report = readJson(dir / "out" / "fem_report.json");
        {
            // the outer part as the rotor: the reaction of the same field
            std::string y = caseYaml(kMsh, 1);
            const std::string inner = "rotor: [rotor_iron, magnet]";
            y.replace(y.find(inner), inner.size(), "rotor: [iron, coil_A_pos, coil_A_neg, coil_B_pos, coil_B_neg, coil_C_pos, coil_C_neg]");
            write(dir / "outer.yaml", y);
            check(run(dir / "outer.yaml", dir / "out-outer") == 0 && readJson(dir / "out-outer" / "fem_report.json")["torque"]["outer_rotor"] == true, "an outer rotor runs");
            const auto outer = csv(dir / "out-outer" / "Torque" / "torque.csv");
            const size_t last = outer.at(0).size() - 2; // gap_rotor_side_Nm, gap_stator_side_Nm
            double d = 0; // the sides of the sliding surface change places
            for (const auto& [a, b] : {std::pair{size_t(2), size_t(2)}, std::pair{last - 1, last}, std::pair{last, last - 1}})
                d = std::max(d, std::abs(outer[0][a] + rows.at(0)[b]) / std::abs(rows[0][b]));
            check(d < 1e-6, "outer rotor: the inner rotor's torque with the other sign, also on either side of the sliding surface", d, 1e-6);
        }
        {
            // torque_radii at the very radii of the parts: the default ramp, whatever the rounding of the nodes' radii
            write(dir / "radii.yaml", caseYaml("mesh_3d: {msh: machine.msh, rotor: [rotor_iron, magnet], torque_radii: [0.01, 0.0105]}\n", 1));
            check(run(dir / "radii.yaml", dir / "out-radii") == 0, "torque_radii at the parts' radii runs");
            const double same = csv(dir / "out-radii" / "Torque" / "torque.csv").at(0)[2] / rows.at(0)[2] - 1;
            check(std::abs(same) < 1e-9, "torque_radii at the parts' radii: the default's torque", same, 1e-9);
        }
        if (rows.size() == 3 && flux.size() == 3) {
            MagnetoOptions opt;
            opt.tolerance = 1e-11;
            QuasiStaticMachine prisms(MachineModel{&sm, materials(1), levels}, opt);
            const double aC = report["coils"]["coil_C_pos"]["section_m2"].get<double>(), aSlot = 10 * pi / 180 * (0.014 * 0.014 - 0.0105 * 0.0105);
            double worstT = 0, scaleT = 0, worstPhi = 0, scalePhi = 0;
            for (int i = 0; i < 3; ++i) {
                // (the YAML's C+ carries A/A_slot times the density, A the tetrahedral section: 1 within the check below)
                const MachineSolution r = prisms.solve(state(7 * i, 360, 5e6, .4, 1));
                check(std::abs(rows[size_t(i)][1] - 7 * i) < 1e-9, "rotor angle of step " + std::to_string(i), rows[size_t(i)][1]);
                worstT = std::max(worstT, std::abs(rows[size_t(i)][2] - r.torque.total));
                scaleT = std::max(scaleT, std::abs(r.torque.total));
                for (size_t k = 0; k < 3; ++k) {
                    worstPhi = std::max(worstPhi, std::abs(flux[size_t(i)][k + 1] - r.fluxLinkage[k]));
                    scalePhi = std::max(scalePhi, std::abs(r.fluxLinkage[k]));
                }
                std::cout << "    step " << i << ": tetrahedra " << rows[size_t(i)][2] << " N*m, prisms " << r.torque.total << " N*m; Phi_A "
                          << flux[size_t(i)][1] << " | " << r.fluxLinkage[0] << " Wb\n";
            }
            check(std::abs(aC / aSlot - 1) < 2e-3, "coil section from the conductor ($A)", aC / aSlot - 1, 2e-3);
            check(worstT < 3e-2 * scaleT, "torque against the prisms (/ largest)", worstT / scaleT, 3e-2);
            check(worstPhi < 2e-2 * scalePhi, "flux linkage against the prisms (/ largest)", worstPhi / scalePhi, 2e-2);

            // step 1 by hand: the same mesh, materials by name, magnets turned with the rotor, J = jz e_z
            const MachineMesh mm = machineMesh(readGmsh(dir / "machine.msh"), back.surfaceGroup("sliding"),
                                               {back.volumeGroup("rotor_iron"), back.volumeGroup("magnet")});
            const int steps = 7;
            const TetMesh turned = rotatedMesh(mm, steps);
            const double angle = steps * mm.sliding.step(), te = .4 + angle;
            const std::map<std::string, double> jz = {{"coil_A_pos", 5e6 * std::cos(te)},
                                                      {"coil_A_neg", -5e6 * std::cos(te)},
                                                      {"coil_B_pos", 5e6 * std::cos(te - 2 * pi / 3)},
                                                      {"coil_B_neg", -5e6 * std::cos(te - 2 * pi / 3)},
                                                      {"coil_C_pos", 5e6 * std::cos(te + 2 * pi / 3) * aC / aSlot},
                                                      {"coil_C_neg", -5e6 * std::cos(te + 2 * pi / 3)}};
            TetModel model;
            model.mesh = &turned;
            const size_t T = turned.tetrahedra();
            model.nu.assign(T, 1 / kMu0);
            model.magnetization.assign(T, Vec{0, 0, 0});
            model.current.assign(T, Vec{0, 0, 0});
            for (size_t t = 0; t < T; ++t) {
                const std::string& name = turned.volumeNames.at(turned.groupsOfTet(t)[0]);
                if (name == "iron" || name == "rotor_iron") model.nu[t] = 1 / (kMu0 * 1000);
                if (name == "magnet") {
                    model.nu[t] = 1 / (kMu0 * 1.05);
                    const double m0 = 1 / (kMu0 * 1.05);
                    model.magnetization[t] = {m0 * std::cos(angle), m0 * std::sin(angle), 0};
                }
                if (jz.count(name)) model.current[t] = {0, 0, jz.at(name)};
            }
            MagnetoOptions o;
            o.tolerance = 1e-9;
            const TetResult r = solveTet(model, o);
            const double tq = virtualWorkTorque(model, r.B, radialWeight(turned, band.rInner, band.rOuter));
            std::cout << "    step 1 by hand: " << tq << " N*m, co-energy " << r.coenergy << " J (YAML " << rows[1][2] << ", " << rows[1][3] << ")\n";
            check(std::abs(tq - rows[1][2]) < 1e-5 * scaleT, "torque as the tetrahedral model built by hand (/ largest)", std::abs(tq - rows[1][2]) / scaleT, 1e-5);
            check(std::abs(r.coenergy / rows[1][3] - 1) < 1e-6, "co-energy as the model built by hand", r.coenergy / rows[1][3] - 1, 1e-6);
        }
        { // the calc_force materials' rows: magnet, iron and one coil side; the rest and the boundary in _other
            const Json& forces = report["forces"];
            check(forces["bodies"] == Json({"iron", "magnet", "coil_A_pos"}) && forces["other_bodies"].size() == 6 &&
                      report["warnings"].dump().find("calc_force") == std::string::npos,
                  "fem_report: the calc_force materials are the bodies, without a warning about them");
            check(header(dir / "out" / "Forces" / "forces.csv") ==
                      "step,rotor_angle_deg,body,force_x_N,force_y_N,force_z_N,torque_x_Nm,torque_y_Nm,torque_z_Nm",
                  "forces.csv columns");
            std::ifstream f(dir / "out" / "Forces" / "forces.csv");
            std::string line;
            std::getline(f, line);
            std::vector<std::string> order;
            std::vector<double> magnet, sum(3, 0.0);
            while (std::getline(f, line)) {
                std::vector<std::string> cell;
                std::stringstream s(line);
                for (std::string v; std::getline(s, v, ',');) cell.push_back(v);
                order.push_back(cell.at(0) + cell.at(2));
                const double tz = std::stod(cell.at(8));
                if (cell[2] == "magnet") magnet.push_back(tz);
                sum.at(size_t(std::stoi(cell[0]))) += tz;
            }
            check(order == std::vector<std::string>{"0iron", "0magnet", "0coil_A_pos", "0_other", "1iron", "1magnet", "1coil_A_pos", "1_other", "2iron", "2magnet",
                                                    "2coil_A_pos", "2_other"},
                  "forces.csv: a row per body and step", double(order.size()));
            double worst = 0, balance = 0, scale = 0;
            for (size_t i = 0; i < std::min(rows.size(), magnet.size()); ++i) {
                worst = std::max(worst, std::abs(magnet[i] - rows[i][2]));
                balance = std::max(balance, std::abs(sum[i]));
                scale = std::max(scale, std::abs(rows[i][2]));
            }
            // (a smooth core under the magnets takes almost no torque: the magnets' is the rotor's)
            check(magnet.size() == 3 && worst < 3e-2 * scale, "the magnets' torque is the rotor's (/ largest)", worst / scale, 3e-2);
            check(balance < 1e-9 * scale, "every step's torques add up to zero (/ largest)", balance / scale, 1e-9);
        }
        {
            check(report["status"] == "ok" && report["exit_code"] == 0 && report["dimension"] == 3, "fem_report: ok, dimension 3");
            check(report["steps"]["sliding_steps_per_step"] == 7 && report["steps"]["solved"] == 3, "fem_report: steps");
            check(report["mesh"]["sliding_surface"]["sectors"] == 360 && report["mesh"]["tetrahedra"] == tets.tetrahedra(), "fem_report: mesh");
            check(std::abs(report["torque"]["r1_m"].get<double>() - .010) < 1e-12 && std::abs(report["torque"]["r2_m"].get<double>() - .0105) < 1e-12 &&
                      report["torque"]["outer_rotor"] == false,
                  "torque weight across the air gap (magnets' and stator's radii)");
            const Json& coils = report["coils"];
            check(coils["coil_A_pos"]["conductors"].size() == 1 && coils["coil_A_pos"]["conductors"][0]["kind"] == "terminals" &&
                      std::abs(coils["coil_A_pos"]["conductors"][0]["length_m"].get<double>() - .01) < 1e-9,
                  "fem_report: a slot is one conductor between the stack's ends (terminals)");
            const Json inputs = readJson(dir / "out" / "run-inputs.json");
            check(inputs["files"].size() == 2 && fs::exists(dir / "out" / ".inputs" / "config.yaml") && fs::exists(dir / "out" / ".inputs" / "mesh.msh") &&
                      read(dir / "out" / ".inputs" / "config.yaml").find("msh: mesh.msh") != std::string::npos,
                  "input snapshot: the YAML (pointing at its copy of the mesh) and the mesh");
            for (const char* f : {"Mesh/mesh_check.json", "Mesh/mesh.vtu", "Fields/step_0000.vtu", "Fields/step_0002.vtu", "FluxLinkage/winding_linkage.csv"})
                check(fs::exists(dir / "out" / f), std::string("writes ") + f);
            check(header(dir / "out" / "FluxLinkage" / "flux_linkage.csv") == "step,Phi_A,Phi_B,Phi_C", "flux_linkage.csv columns");
            check(header(dir / "out" / "Torque" / "torque.csv") ==
                      "step,rotor_angle_deg,torque_Nm,coenergy_J,energy_J,converged,newton_iterations,cg_iterations,residual,preconditioner_builds,seconds,"
                      "gap_rotor_side_Nm,gap_stator_side_Nm,step_splits",
                  "torque.csv columns");
            // the ramp's two halves average to the whole ramp's torque (the sliding surface lies in the gap's middle)
            const auto t0 = csv(dir / "out" / "Torque" / "torque.csv")[0];
            check(std::abs(.5 * (t0[11] + t0[12]) / t0[2] - 1) < 1e-9, "the torques on the sliding surface's two sides average to the torque",
                  .5 * (t0[11] + t0[12]) / t0[2] - 1, 1e-9);
            const std::string vtu = read(dir / "out" / "Fields" / "step_0001.vtu");
            bool all = true;
            for (const char* a : {"B", "B_magnitude", "material", "H", "A", "J", "M", "mu_r", "energy_density"})
                all = all && vtu.find(std::string("Name=\"") + a + "\"") != std::string::npos;
            check(all, "field arrays B, H, A, J, M, mu_r, energy_density");
            // the rerun from the snapshot gives the same torque
            check(run(dir / "out" / ".inputs" / "config.yaml", dir / "out-rerun") == 0 &&
                      csv(dir / "out-rerun" / "Torque" / "torque.csv")[2][2] == rows[2][2],
                  "the snapshot reruns to the same torque");
        }

        // a step that does not converge: the states on the way, and saturated iron with the current switched on at once.
        // Newton is limited to 10 iterations (the cold start with weak magnets takes 8, this step 15, each half about 6):
        // in halves it comes to the torque of a run without the limit
        {
            const auto way = substeps({4, {0, 6e6}}, {6, {2e6, 0}}, 4);
            check(way.size() == 4 && way[0].steps == 5 && way[1].steps == 5 && way[2].steps == 6 && way[3].steps == 6 &&
                      way[0].phaseCurrentDensity == std::vector<double>({5e5, 4.5e6}) && way[3].phaseCurrentDensity == std::vector<double>({2e6, 0}) &&
                      substeps({4, {1e6}}, {5, {1e6}}, 2).size() == 1,
                  "substeps: the turn in whole steps, the currents linear; one step at fixed currents has none on the way", double(way.size()));
            const auto saturated = [&](int steps, const std::string& density, const std::string& newton) {
                std::ostringstream y;
                y << "dimension: 3\n" << kMsh
                  << "material_presets:\n  pure:\n    B-H: \"($H/(40 + 0.52*$H) + 4*pi*1e-7*$H) * (1.0/(1.0 + exp(-0.1*($H - 40))))\"\n"
                  << "materials:\n  air: {mu_r: 1}\n  iron: {preset: pure}\n  rotor_iron: {preset: pure}\n"
                  << "  magnet: {mu_r: 1.05, magnetization: {Br: 0.4, pattern: parallel, angle: 0}}\n";
                for (const char* name : {"A_pos", "A_neg", "B_pos", "B_neg", "C_pos", "C_neg"})
                    y << "  coil_" << name << ": {jz: \"" << (name[2] == 'n' ? "-" : "") << (name[0] == 'A' ? "1.0" : "(-0.5)") << "*" << density << "\"}\n";
                y << "transient: {enabled: true, total_steps: " << steps << "}\n"
                  << "solver_3d: {linear: {tolerance: 1.0e-9}, newton: " << newton << "}\nexport: {fields: [B]}\n";
                return y.str();
            };
            write(dir / "split.yaml", saturated(2, "5.0e7*$step", "{max_iterations: 10}"));
            write(dir / "whole.yaml", saturated(1, "5.0e7", "{max_iterations: 60}"));
            const bool ran = run(dir / "split.yaml", dir / "out-split") == 0 && run(dir / "whole.yaml", dir / "out-whole") == 0;
            check(ran, "a step in halves converges");
            if (ran) {
                const auto halves = csv(dir / "out-split" / "Torque" / "torque.csv").at(1), whole = csv(dir / "out-whole" / "Torque" / "torque.csv").at(0);
                check(halves.back() == 1 && halves.at(6) > 10 && readJson(dir / "out-split" / "fem_report.json")["steps"]["split"] == 1,
                      "torque.csv and fem_report: one halving, the iterations of all its solves", halves[6]);
                check(std::abs(halves[2] / whole.at(2) - 1) < 1e-5, "in halves: the torque of the step itself", halves[2] / whole[2] - 1, 1e-5);
            }
        }

        // the size estimate and its limit (an estimate above it stops before the solve; --mesh-only warns)
        {
            const Json est = readJson(dir / "out" / "fem_report.json")["estimate"];
            const double peak = readJson(dir / "out" / "fem_report.json")["peak_memory_gb"].get<double>();
            std::cout << "    estimate " << est["memory_low_gb"] << " to " << est["memory_gb"] << " GB, measured peak " << peak << " GB\n";
            check(est["unknowns"] == readJson(dir / "out" / "fem_report.json")["mesh"]["edges"] && est["memory_gb"].get<double>() > 0 && est["memory_limit_gb"].is_null(),
                  "fem_report.json: the size estimate");
            const std::string limited = "solver_3d: {linear: {tolerance: 1.0e-9}, memory_limit_gb: 0.001}\n";
            std::string y = caseYaml(kMsh, 1);
            y.replace(y.find("solver_3d:"), y.find('\n', y.find("solver_3d:")) + 1 - y.find("solver_3d:"), limited);
            write(dir / "limit.yaml", y);
            refuses(dir / "limit.yaml", dir / "out-limit", "an estimate above solver_3d.memory_limit_gb", "FEM3D_TOO_LARGE");
            check(!fs::exists(dir / "out-limit" / "Torque"), "the refusal comes before the solve");
            check(run(dir / "limit.yaml", dir / "out-limit-mesh", true) == 0 &&
                      readJson(dir / "out-limit-mesh" / "fem_report.json")["warnings"].dump().find("FEM3D_TOO_LARGE") != std::string::npos,
                  "--mesh-only: the limit warns");
        }

        // a mesh-only run
        check(run(dir / "case.yaml", dir / "out-mesh", true) == 0 && readJson(dir / "out-mesh" / "fem_report.json")["status"] == "mesh_only" &&
                  fs::exists(dir / "out-mesh" / "Mesh" / "mesh_check.json") && !fs::exists(dir / "out-mesh" / "Torque"),
              "--mesh-only: the mesh and its check, no steps");
        {
            const Json mc = readJson(dir / "out-mesh" / "Mesh" / "mesh_check.json");
            const double slot = 10 * pi / 180 * (0.014 * 0.014 - 0.0105 * 0.0105) * .01;
            check(std::abs(mc["materials"]["coil_B_neg"]["volume_m3"].get<double>() / slot - 1) < 2e-3, "mesh check: a slot's volume",
                  mc["materials"]["coil_B_neg"]["volume_m3"].get<double>() / slot - 1, 2e-3);
        }

        // refusals
        write(dir / "bad1.yaml", caseYaml(kMsh, 1, "angle_deg: 7", "", false));
        refuses(dir / "bad1.yaml", dir / "out-bad1", "a physical volume without a material", "physical volume iron has no material");
        write(dir / "bad2.yaml", caseYaml(kMsh, 2, "angle_deg: 7.5"));
        refuses(dir / "bad2.yaml", dir / "out-bad2", "a step that is not a whole number of sliding steps", "not a whole number of the sliding surface's steps");
        write(dir / "bad3.yaml", caseYaml(kMsh + "stack: {z0: 0, z1: 0.01, layers: 2}\n", 1));
        refuses(dir / "bad3.yaml", dir / "out-bad3", "mesh_3d with a stack", "replaces stack");
        write(dir / "machine.geo", kTestMachine);
        write(dir / "bad4.yaml", caseYaml("mesh_3d: {cad: machine.geo, rotor: [rotor_iron, magnet], sliding_surface: {radius: 0.01025}}\n", 1));
        refuses(dir / "bad4.yaml", dir / "out-bad4", "cad without parts", "mesh_3d.parts");
        write(dir / "bad5.yaml", caseYaml("mesh_3d: {msh: machine.msh, rotor: [rotor_iron, magnet], sizes: {max: 0.002}}\n", 1));
        refuses(dir / "bad5.yaml", dir / "out-bad5", "a mesh with Gmsh's sizes", "with cad only");
        write(dir / "bad6.yaml", caseYaml("mesh_3d: {msh: machine.msh, rotor: [rotor]}\n", 1));
        refuses(dir / "bad6.yaml", dir / "out-bad6", "a rotor part the mesh does not have", "no physical volume rotor");
        write(dir / "bad7.yaml", caseYaml("mesh_3d: {msh: machine.msh, rotor: [rotor_iron], sliding_surface: {name: gap}}\n", 1));
        refuses(dir / "bad7.yaml", dir / "out-bad7", "a sliding surface the mesh does not have", "no physical surface gap");
        write(dir / "bad8.yaml", caseYaml("mesh_3d: {msh: machine.msh, rotor: [rotor_iron], torque_radii: [0.009, 0.0105]}\n", 1));
        refuses(dir / "bad8.yaml", dir / "out-bad8", "a torque weight ramp through the magnets", "the torque weight must be 1 on the rotor's parts");
        // the cad route's names and sectors are checked by the reader: before Gmsh and before any output
        const std::string cadParts = "parts: {rotor_iron: 1, magnet: 2-3, iron: 4, coil_A_pos: 5-10}";
        write(dir / "bad9.yaml", caseYaml("mesh_3d: {cad: machine.geo, " + cadParts +
                                              ", rotor: [rotor_iron, magnet], sliding_surface: {radius: 0.01025, sectors: 90}}\n", 1));
        refuses(dir / "bad9.yaml", dir / "out-bad9", "sliding sectors not a multiple of 4", "sectors a multiple of 4");
        write(dir / "bad10.yaml", caseYaml("mesh_3d: {cad: machine.geo, parts: {rotor_iron: 1, magnet: 2-3, iron: 4, shaft: 5-10}, "
                                           "rotor: [rotor_iron, magnet], sliding_surface: {radius: 0.01025}}\n", 1));
        refuses(dir / "bad10.yaml", dir / "out-bad10", "a part without a material", "mesh_3d.parts.shaft has no material");
        write(dir / "bad11.yaml", caseYaml("mesh_3d: {cad: machine.geo, " + cadParts + ", rotor: [rotor_cor, magnet], sliding_surface: {radius: 0.01025}}\n", 1));
        refuses(dir / "bad11.yaml", dir / "out-bad11", "a rotor name that is no part", "mesh_3d.rotor: rotor_cor is not in mesh_3d.parts");
        check(!fs::exists(dir / "out-bad9") && !fs::exists(dir / "out-bad10") && !fs::exists(dir / "out-bad11"), "the reader's refusals leave no output");

        // the CAD route: the solids as a .geo script, Gmsh at 180 sectors, cogging at 20 deg against the prisms
        const fs::path gmsh = testGmsh();
        if (gmsh.empty()) {
            std::cout << "  gmsh not found (OMFDM_GMSH, PATH, FreeCAD): the CAD route skipped\n";
        } else {
            // gmsh named relative to the case (the run reads the snapshot in .inputs/: it must hold the absolute path)
            std::error_code ec;
            const fs::path gmshRelative = fs::relative(gmsh, dir, ec);
            std::ostringstream y;
            y << "dimension: 3\n"
              << "mesh_3d:\n"
              << "  cad: machine.geo\n"
              << (ec || gmshRelative.empty() ? "" : "  gmsh: \"" + gmshRelative.generic_u8string() + "\"\n")
              << "  parts: {rotor_iron: 1, magnet: 2-3, iron: [4], copper: {solids: 5-10}}\n"
              << "  rotor: [rotor_iron, magnet]\n"
              << "  sliding_surface: {radius: 0.01025, sectors: 180}\n"
              << "  air: {radius: 0.03, z0: 0, z1: 0.01}\n"
              << "materials:\n"
              << "  air: {mu_r: 1}\n"
              << "  iron: {mu_r: 1000}\n"
              << "  rotor_iron: {mu_r: 1000}\n"
              << "  copper: {mu_r: 1}\n"
              << "  magnet: {mu_r: 1.05, magnetization: {Br: 1.0, pattern: parallel, angle: 0}}\n"
              << "transient: {enabled: true, total_steps: 1, slides: [{angle_deg: 2, initial_angle_deg: 20}]}\n"
              << "solver_3d: {linear: {tolerance: 1.0e-9}}\n";
            write(dir / "cad.yaml", y.str());
            {
                // far above a server's limits: refused before the mesh is made, also by --mesh-only
                const auto stopped = [&](const std::string& what, const char* yaml, const char* name, const char* value, const char* out, bool meshOnly, const char* expect) {
                    const ScopedEnvironment limit(name, value);
                    std::string log;
                    const int code = run(dir / yaml, dir / out, meshOnly, &log);
                    const bool meshed = fs::exists(dir / out / "Mesh" / "machine.msh");
                    const bool ok = code == 1 && log.find("FEM3D_TOO_LARGE: the element sizes ask for") != std::string::npos && log.find(expect) != std::string::npos && !meshed;
                    check(ok, what + (ok ? "" : " (exit " + std::to_string(code) + (meshed ? ", meshed: " : ": ") + log + ")"));
                };
                stopped("cad: far too many elements stop before meshing", "cad.yaml", "OMFDM_MAX_ELEMENTS", "10000", "out-cad-elements", true, "10000 elements this server allows");
                // the memory limit also holds for Gmsh, which reads the solids first: a finer mesh (about 1.5 GB) leaves room for
                // a limit well above what Gmsh needs to start
                std::string fine = y.str();
                fine.replace(fine.find("sectors: 180"), 12, "sectors: 720");
                write(dir / "cad-fine.yaml", fine);
                stopped("cad: far too much memory stops before meshing", "cad-fine.yaml", "OMFDM_MAX_MEMORY_GB", "0.5", "out-cad-memory", false, "0.5 GB this server allows");
            }
            check(run(dir / "cad.yaml", dir / "out-cad") == 0, "the cad case runs");
            MagnetoOptions opt;
            opt.tolerance = 1e-11;
            QuasiStaticMachine prisms(MachineModel{&sm, materials(1), levels}, opt);
            const double reference = prisms.solve(state(20, 360, 0, 0, 1)).torque.total;
            const auto cad = csv(dir / "out-cad" / "Torque" / "torque.csv");
            const Json rep = readJson(dir / "out-cad" / "fem_report.json");
            if (cad.size() == 1) {
                // tests_gmsh_machine.cpp measured +3.2 % for this mesh
                std::cout << "    cad route, 20 deg: " << cad[0][2] << " N*m, prisms " << reference << " N*m\n";
                check(std::abs(cad[0][1] - 20) < 1e-9 && std::abs(cad[0][2] / reference - 1) < 6e-2, "cogging at 20 deg against the prisms", cad[0][2] / reference - 1, 6e-2);
            }
            check(rep["mesh"]["solids"] == 10 && rep["mesh"]["file"] == "Mesh/machine.msh" && fs::exists(dir / "out-cad" / "Mesh" / "machine.msh") &&
                      fs::exists(dir / "out-cad" / ".inputs" / "model.geo"),
                  "cad: the solids, Gmsh's mesh and the script's copy");
            const auto hasWarning = [](const Json& r, const char* text) { return r["warnings"].dump().find(text) != std::string::npos; };
            check(!hasWarning(rep, "air gap") && !hasWarning(rep, "badly shaped") && !hasWarning(rep, "differ by"), "180 sectors: no coarse-mesh warning");
            check(rep["mesh"]["netgen"].get<bool>() != hasWarning(rep, "Netgen optimiser"), "a gmsh without the Netgen optimiser is told");
            // too few sectors (the step 1.8 times the gap: 12 % off), rings far apart (flat tetrahedra: 20 % off)
            std::string coarse = y.str(), flat = y.str();
            coarse.replace(coarse.find("sectors: 180"), 12, "sectors: 72");
            coarse.replace(coarse.find("angle_deg: 2,"), 13, "angle_deg: 5,");
            flat.replace(flat.find("sectors: 180"), 12, "sectors: 180, ring_size: 0.005");
            write(dir / "coarse.yaml", coarse);
            write(dir / "flat.yaml", flat);
            check(run(dir / "coarse.yaml", dir / "out-coarse", true) == 0 && hasWarning(readJson(dir / "out-coarse" / "fem_report.json"), "times the air gap"),
                  "72 sectors: --mesh-only warns of the elements in the air gap");
            check(run(dir / "flat.yaml", dir / "out-flat") == 0, "a sliding surface with rings far apart runs");
            const Json flatReport = readJson(dir / "out-flat" / "fem_report.json");
            std::cout << "    rings 5 mm apart: torque " << csv(dir / "out-flat" / "Torque" / "torque.csv")[0][2] << " N*m, spread "
                      << flatReport["torque"]["relative_gap_spread"] << '\n';
            // the spread depends on the gmsh's mesh (37 % with gmsh 4.15 and Netgen's optimiser, 4.7 % with Ubuntu's 4.14, which
            // has none): its warning comes above 5 %, and only then
            check(hasWarning(flatReport, "badly shaped"), "rings far apart: warns of the shapes");
            check(hasWarning(flatReport, "side of the sliding surface differ by") == (flatReport["torque"]["relative_gap_spread"].get<double>() > .05),
                  "the torque's spread is told above 5 %, and only then");
            if (!ec && !gmshRelative.empty()) {
                std::ifstream f(dir / "out-cad" / ".inputs" / "config.yaml");
                std::string line, value;
                while (std::getline(f, line))
                    if (const size_t k = line.find("gmsh:"); k != std::string::npos) value = line.substr(k + 5);
                const size_t first = value.find_first_not_of(" \"'"), last = value.find_last_not_of(" \"'\r");
                value = first == std::string::npos ? "" : value.substr(first, last - first + 1);
                check(!value.empty() && fs::u8path(value).is_absolute(), "cad: the snapshot names gmsh absolutely (" + value + ")");
            }
        }
    } catch (const std::exception& e) {
        std::cout << "  FAIL exception: " << e.what() << '\n';
        ++failures;
    }
    std::cout << (failures ? "FAILED: " : "all passed: ") << failures << " failure(s)\n";
    return failures ? 1 : 0;
}
