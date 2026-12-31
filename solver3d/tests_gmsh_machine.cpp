// The Gmsh route for whole 3D machines (gmsh_machine.h): the script generator's checks and ring levels always; with a
// gmsh executable (findGmsh: OMFDM_GMSH, PATH, FreeCAD) also the prism test machine (test_machine_model.h) built from
// solids, meshed by Gmsh at two sliding steps, its sliding surface read back and the cogging torque converging to the
// prism path's.
#include "gmsh_machine.h"
#include "sysinfo.h"
#include "tet_machine.h"
#include "test_gmsh.h"
#include "test_machine_model.h"
#include <cmath>
#include <fstream>
#include <iostream>

using namespace omfdm::d3;
using namespace omfdm::d3::testmodel;
namespace {
int failures = 0;
void check(bool ok, const std::string& what, double value = NAN, double limit = NAN) {
    std::cout << (ok ? "  ok   " : "  FAIL ") << what;
    if (!std::isnan(value)) std::cout << "  value=" << value;
    if (!std::isnan(limit)) std::cout << "  limit=" << limit;
    std::cout << '\n';
    if (!ok) ++failures;
}
template <class F>
void refuses(const std::string& what, const std::string& expect, F&& f) {
    try {
        f();
    } catch (const std::exception& e) {
        const bool ok = std::string(e.what()).find(expect) != std::string::npos;
        check(ok, what + (ok ? "" : std::string(" (message: ") + e.what() + ")"));
        return;
    }
    check(false, what + " (accepted)");
}
bool contains(const std::string& s, const std::string& x) { return s.find(x) != std::string::npos; }

constexpr double kMu0 = 4e-7 * pi;

// the test machine's solids (metres): rotor iron 1, magnets 2 and 3 (r 8..10 mm, +-60 deg about 0 and 180 deg),
// stator 4 (r 10.5..20 mm without the slots), coils 5..10 (the slots r 10.5..14 mm, +-10 deg about 30 + 60 k deg)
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

// cogging torque of the meshed test machine at a step (magnets along +x at angle 0, iron mu_r 1000)
double cogging(const MachineMesh& mm, int steps, int* iterations) {
    const TetMesh mesh = rotatedMesh(mm, steps);
    const double angle = steps * mm.sliding.step();
    TetModel model;
    model.mesh = &mesh;
    const size_t T = mesh.tetrahedra();
    model.nu.assign(T, 1 / kMu0);
    model.magnetization.assign(T, Vec{0, 0, 0});
    const int rotor = mesh.volumeGroup("rotor"), stator = mesh.volumeGroup("stator");
    const int magnets[2] = {mesh.volumeGroup("magnet0"), mesh.volumeGroup("magnet1")};
    const double m0 = 1 / (kMu0 * 1.05);
    for (size_t t = 0; t < T; ++t) {
        const int g = mesh.groupsOfTet(t).empty() ? -1 : mesh.groupsOfTet(t)[0];
        if (g == rotor || g == stator) model.nu[t] = 1 / (kMu0 * 1000);
        if (g == magnets[0] || g == magnets[1]) {
            model.nu[t] = 1 / (kMu0 * 1.05);
            model.magnetization[t] = {m0 * std::cos(angle), m0 * std::sin(angle), 0};
        }
    }
    MagnetoOptions opt;
    opt.tolerance = 1e-10;
    const TetResult r = solveTet(model, opt);
    *iterations = r.converged ? r.iterations : -1;
    return virtualWorkTorque(model, r.B, radialWeight(mesh, 10e-3, 10.5e-3));
}
} // namespace

int main(int argc, char** argv) {
    try {
        // the generator on given solids (no gmsh needed)
        std::vector<GmshSolid> solids(3);
        solids[0] = {1, {-.008, -.008, 0}, {.008, .008, .01}};
        solids[1] = {2, {.004, -.009, 0}, {.01, .009, .01}};
        solids[2] = {3, {-.02, -.02, .0003}, {.02, .02, .0097}};
        GmshMachineSpec spec;
        spec.geometry.script = "// solids";
        spec.parts = {{"rotor", {1}, 0}, {"magnet", {2}, 0}, {"stator", {3}, .002}};
        spec.slidingRadius = .01025;
        spec.sectors = 360;
        spec.ringSize = .002;
        {
            // air: padding half the radius (10 mm) round the solids; the stator's ends lie within a quarter ring step of
            // the rotor's and merge into their middle
            std::vector<double> z;
            for (const ProfilePoint& p : slidingRings(spec, solids)) z.push_back(p[1]);
            bool has0 = false, has1 = false, hasStator = false;
            double hmin = 1, hmax = 0;
            for (size_t i = 0; i < z.size(); ++i) {
                has0 = has0 || std::abs(z[i] - .00015) < 1e-15;
                has1 = has1 || std::abs(z[i] - .00985) < 1e-15;
                hasStator = hasStator || std::abs(z[i] - .0003) < 1e-12 || z[i] == 0 || z[i] == .01;
                if (i) {
                    hmin = std::min(hmin, z[i] - z[i - 1]);
                    hmax = std::max(hmax, z[i] - z[i - 1]);
                }
            }
            check(z.front() == -.01 && std::abs(z.back() - .02) < 1e-15, "rings from the air's bottom to its top", z.front() * 1e3);
            check(has0 && has1 && !hasStator, "rings at the solids' ends, close ones merged");
            check(hmin > 1.4e-3 && hmax < 2.6e-3, "ring spacing near ringSize", hmax / hmin);
            spec.airZ0 = .00005; // within a quarter step of the rotor's bottom: the air's end stays
            check(slidingRings(spec, solids).front()[1] == .00005 && slidingRings(spec, solids)[1][1] > .001, "the air's end kept in its cluster");
            spec.airZ0 = NAN;
            const std::string geo = machineGeo(spec, solids);
            check(contains(geo, "Physical Volume(\"rotor\") = {1};") && contains(geo, "Physical Volume(\"stator\") = {3};") &&
                      contains(geo, "Physical Volume(\"air\") = air();") && contains(geo, "Physical Surface(\"sliding\") = sf();"),
                  "physical groups per part, the air and the sliding surface");
            check(contains(geo, "S = 360;") && contains(geo, "Transfinite Surface{ss(i)} = {ends(n), other(m), other(1-m), ends(1-n)};") && contains(geo, "Field[2] = Constant;"),
                  "structured sliding faces and the part's size rule");
        }
        {
            // the element count the sizes ask for: a uniform size gives the volume's, half the size eight times as many
            GmshMachineSpec s = spec;
            s.parts[2].size = 0;
            s.airRadius = .03;
            s.airZ0 = -.01;
            s.airZ1 = .02;
            s.gapSize = s.maxSize = .001;
            const double uniform = expectedTetrahedra(s, solids), count = pi * .03 * .03 * .03 * 6 * std::sqrt(2.) / 1e-9;
            check(std::abs(uniform / count - 1) < 1e-9, "expected tetrahedra: a uniform size", uniform / count);
            s.gapSize = s.maxSize = .0005;
            check(std::abs(expectedTetrahedra(s, solids) / count - 8) < 1e-8, "expected tetrahedra: half the size", expectedTetrahedra(s, solids) / count);
            s.gapSize = s.maxSize = .001;
            s.ringSize = 1e-7;
            check(std::abs(expectedTetrahedra(s, solids) / (4. * s.sectors * .03 / 1e-7) - 1) < 1e-9, "expected tetrahedra: a fine sliding surface", expectedTetrahedra(s, solids));
            s.ringSize = 0;
            s.parts[1].size = .00001;
            std::vector<GmshSolid> sized = solids;
            sized[1].volume = 1e-6;
            const double part = 1e-6 * 6 * std::sqrt(2.) / 1e-15;
            check(std::abs(expectedTetrahedra(s, sized) / part - 1) < 1e-9, "expected tetrahedra: a part's own size", expectedTetrahedra(s, sized) / part);
            // a refinement box of which 10 x 10 x 10 mm lie in the air
            s.parts[1].size = 0;
            s.refine = {{{.02, -.005, .01}, {1, .005, 1}, .00001}};
            const double box = 1e-6 * 6 * std::sqrt(2.) / 1e-15;
            check(std::abs(expectedTetrahedra(s, solids) / box - 1) < 1e-9, "expected tetrahedra: a refinement box, as far as it lies in the air", expectedTetrahedra(s, solids) / box);
        }
        {
            // sliding surfaces of other shapes: the air reaches from -10 to 20 mm along z and to r = sqrt(2) 20 + 10 mm
            const double R = std::hypot(.02, .02) + .5 * std::hypot(.02, .02);
            const auto line = [&](const std::vector<ProfilePoint>& profile, double z = NAN) {
                GmshMachineSpec s = spec;
                s.slidingRadius = 0;
                s.slidingZ = z;
                s.slidingProfile = profile;
                s.airRadius = R;
                s.airZ0 = -.01;
                s.airZ1 = .02;
                return slidingLine(s, solids);
            };
            const auto same = [](const std::vector<ProfilePoint>& a, const std::vector<ProfilePoint>& b) {
                bool ok = a.size() == b.size();
                for (size_t i = 0; ok && i < a.size(); ++i) ok = std::hypot(a[i][0] - b[i][0], a[i][1] - b[i][1]) < 1e-12;
                return ok;
            };
            check(same(line({}, .012), {{0, .012}, {R, .012}}), "a plane from the axis to the air's side");
            check(same(line({{.01, 0}, {.011, .001}}), {{0, -.01}, {.03, .02}}), "a cone's line runs on to the air's bottom and top");
            check(same(line({{.004, .015}, {.004, .012}, {.012, .012}, {.012, -.002}, {.003, -.002}}), {{.004, .02}, {.004, .012}, {.012, .012}, {.012, -.002}, {0, -.002}}),
                  "a line round a rotor: its corners stay, its ends run on");
            refuses("a line that crosses itself", "crosses or touches itself", [&] { line({{.01, .015}, {.01, 0}, {.02, 0}, {.02, .01}, {.005, .01}}); });
            refuses("a line folded back", "crosses or touches itself", [&] { line({{.01, .012}, {.02, .012}, {.015, .012}}); });
            refuses("a line with a corner on the axis", "only its ends may meet", [&] { line({{.01, .012}, {0, .012}, {.01, 0}}); });
            refuses("a plane beyond the air", "inside the air", [&] { line({}, .03); });
            refuses("a plane and a radius", "one of them", [&] {
                GmshMachineSpec s = spec;
                s.slidingZ = .012;
                slidingLine(s, solids);
            });
            // rings along r: at the solids' vertex radii, the size a step of the largest solid's rim
            GmshMachineSpec s = spec;
            s.slidingRadius = 0;
            s.slidingZ = .012;
            std::vector<GmshSolid> detailed = solids;
            detailed[0].vertexR0 = detailed[0].vertexR1 = .008;
            const auto rings = slidingRings(s, detailed);
            check(rings.front()[0] == 0 && std::any_of(rings.begin(), rings.end(), [](const ProfilePoint& p) { return std::abs(p[0] - .008) < 1e-12; }) &&
                      std::all_of(rings.begin(), rings.end(), [](const ProfilePoint& p) { return p[1] == .012; }),
                  "a plane's rings: from the axis, one at the rotor's edge", double(rings.size()));
        }
        check(runCommand("exit 3", 0) == 3 && runCommand("exit 3", 1) == 3 && runCommand("exit 0", 1) == 0, "a command's exit code, with and without a memory limit");
        refuses("a solid in no part", "is in no part", [&] {
            GmshMachineSpec s = spec;
            s.parts.pop_back();
            machineGeo(s, solids);
        });
        refuses("a solid in two parts", "is in parts rotor and again", [&] {
            GmshMachineSpec s = spec;
            s.parts.push_back({"again", {1}, 0});
            machineGeo(s, solids);
        });
        refuses("an unknown solid", "has no solid 7", [&] {
            GmshMachineSpec s = spec;
            s.parts[0].solids.push_back(7);
            machineGeo(s, solids);
        });
        refuses("sectors not a multiple of 4", "multiple of 4", [&] {
            GmshMachineSpec s = spec;
            s.sectors = 90;
            machineGeo(s, solids);
        });
        refuses("a sliding surface outside the air", "inside the air", [&] {
            GmshMachineSpec s = spec;
            s.slidingRadius = .05;
            machineGeo(s, solids);
        });
        refuses("a sliding surface name that ends its Gmsh string", "without double quotes", [&] {
            auto s = spec;
            s.slidingName = "x\") = {1}; Printf(\"no\"); //";
            machineGeo(s, solids);
        });
        refuses("a part named like the air", "reserved", [&] {
            GmshMachineSpec s = spec;
            s.parts[0].name = "air";
            machineGeo(s, solids);
        });

        const fs::path work = fs::path(argc > 1 ? argv[1] : "test-artifacts") / "gmsh_machine";
        fs::create_directories(work);
        {
            // a program that ends without an error line, as Gmsh does when one of its libraries gives up
#ifdef _WIN32
            const fs::path ends = fs::absolute(work / "ends.cmd");
            std::ofstream(ends) << "@echo off\necho reading\necho OpenBLAS threads: %OPENBLAS_NUM_THREADS%\nexit /b 3\n";
#else
            const fs::path ends = fs::absolute(work / "ends.sh");
            std::ofstream(ends) << "#!/bin/sh\necho reading\necho \"OpenBLAS threads: $OPENBLAS_NUM_THREADS\"\nexit 3\n";
            fs::permissions(ends, fs::perms::owner_all);
#endif
            const auto run = [&] { runGmsh(ends, work, {"any.geo"}, "ends.log"); };
            refuses("a Gmsh that just ends: the exit code", "gmsh failed (exit 3", run);
            refuses("a Gmsh that just ends: the log's last lines, OpenBLAS with one thread", "\n  reading\n  OpenBLAS threads: 1", run);
            const ScopedEnvironment limit("OMFDM_MAX_MEMORY_GB", "0.5");
            refuses("a Gmsh that just ends under a memory limit: the limit and the last lines", "if it needs more\n  reading\n  OpenBLAS threads: 1", run);
        }
#ifdef _WIN32
        {
            // a program that writes only into the log file it is given, as gmsh.info's Gmsh 4.15.2 does: any.geo -log NAME
            const fs::path quiet = fs::absolute(work / "quiet.cmd");
            std::ofstream(quiet) << "@echo off\necho OMFDM solid 1 0 0 0 1 2 3 > %3\necho Error   : said in the log only>> %3\nexit /b %QUIET_EXIT%\n";
            const auto run = [&] { runGmsh(quiet, work, {"any.geo"}, "quiet.log"); };
            {
                const ScopedEnvironment fails("QUIET_EXIT", "1");
                refuses("a Gmsh with nothing in its output: the error of its log file", "said in the log only", run);
            }
            const ScopedEnvironment ends("QUIET_EXIT", "0");
            run();
            std::ifstream in(work / "quiet.log");
            std::string first;
            std::getline(in, first);
            check(first.rfind("OMFDM solid 1 0 0 0 1 2 3", 0) == 0 && !fs::exists(work / "quiet.log.own"), "a Gmsh with nothing in its output: one log, with its lines");
        }
#endif

        // with gmsh: the test machine
        const fs::path gmsh = testGmsh();
        if (gmsh.empty()) {
            std::cout << "  gmsh not found (OMFDM_GMSH, PATH, FreeCAD): meshing skipped\n";
        } else {
            std::cout << "gmsh: " << gmsh.u8string() << '\n';
            GmshMachineSpec m;
            m.geometry.script = kTestMachine;
            m.parts = {{"rotor", {1}, 0}, {"magnet0", {2}, 0}, {"magnet1", {3}, 0}, {"stator", {4}, 0}};
            for (int k = 0; k < 6; ++k) m.parts.push_back({"coil" + std::to_string(k), {5 + k}, 0});
            m.slidingRadius = .01025;
            m.airRadius = .03;
            m.airZ0 = 0;
            m.airZ1 = .01; // Dirichlet at the stack's ends: z-invariant, as the prism model
            const std::vector<GmshSolid> probed = probeGmsh(gmsh, m.geometry, work);
            check(probed.size() == 10, "the script's solids", double(probed.size()));

#ifndef __APPLE__
            {
                // about 6 million tetrahedra, some GB: a limit of 200 MB ends Gmsh, and the message names it
                std::ofstream(work / "large.geo") << "SetFactory(\"OpenCASCADE\");\nBox(1) = {0, 0, 0, 1, 1, 1};\nMesh.MeshSizeMax = 0.011;\n";
                const ScopedEnvironment limit("OMFDM_MAX_MEMORY_GB", "0.2");
                refuses("Gmsh within the server's memory limit", "this server allows it 0.2 GB", [&] { runGmsh(gmsh, work, {"large.geo", "-3", "-o", "large.msh"}, "large.log"); });
            }
#endif

            {
                // solids that the sliding surface or the end of the air cuts, although the piece with the solid's tag keeps
                // its bounding box: a ring cut along its length, a square with its corners outside
                GmshMachineSpec cut;
                const std::string rotor = "Cylinder(1) = {0, 0, 0, 0, 0, 0.01, 0.005};\n", bore = "Cylinder(3) = {0, 0, 0, 0, 0, 0.01, 0.01};\n",
                                  ring = "BooleanDifference(4) = { Volume{2}; Delete; }{ Volume{3}; Delete; };\n";
                cut.parts = {{"rotor", {1}, 0}, {"stator", {4}, 0}};
                cut.sectors = 48;
                cut.slidingRadius = .015;
                cut.geometry.script = rotor + "Cylinder(2) = {0, 0, 0, 0, 0, 0.01, 0.02};\n" + bore + ring;
                const std::vector<GmshSolid> rings = probeGmsh(gmsh, cut.geometry, work / "cut");
                refuses("a ring the sliding surface runs through", "solid 4 was cut", [&] { meshMachine(gmsh, cut, rings, work / "cut", work / "cut" / "m.msh"); });
                cut.slidingRadius = .0075;
                cut.airRadius = .024;
                cut.geometry.script = rotor + "Box(2) = {-0.02, -0.02, 0, 0.04, 0.04, 0.01};\n" + bore + ring;
                const std::vector<GmshSolid> square = probeGmsh(gmsh, cut.geometry, work / "square");
                refuses("a square with its corners outside the air", "solid 4 was cut", [&] { meshMachine(gmsh, cut, square, work / "square", work / "square" / "m.msh"); });
                cut.airZ0 = .02;
                cut.airZ1 = .03;
                refuses("solids outside the air", "lies outside the air", [&] { slidingRings(cut, square); });
                // a ring round the air: its bounding box holds the air, and nothing cuts it
                cut.airZ0 = cut.airZ1 = NAN;
                cut.airRadius = .0095;
                refuses("a ring round the air", "solid 4 lies outside the air", [&] { meshMachine(gmsh, cut, square, work / "square", work / "square" / "m.msh"); });
                // the sliding surface 10 um inside the stator's bore: a layer of 0.04 % of its volume
                GmshMachineSpec thin;
                thin.parts = {{"rotor", {1}, 0}, {"stator", {4}, 0}};
                thin.sectors = 360;
                thin.slidingRadius = .0075;
                thin.geometry.script = rotor + "Cylinder(2) = {0, 0, 0, 0, 0, 0.01, 0.02};\nCylinder(3) = {0, 0, 0, 0, 0, 0.01, 0.00749};\n" + ring;
                const std::vector<GmshSolid> bored = probeGmsh(gmsh, thin.geometry, work / "thin");
                refuses("a thin layer cut off a bore", "solid 4 was cut", [&] { meshMachine(gmsh, thin, bored, work / "thin", work / "thin" / "m.msh"); });
                // free-form faces divided by a neighbour: OpenCASCADE's volume changes by 2.5e-4, but nothing is cut
                GmshMachineSpec touching;
                touching.parts = {{"rotor", {22}, 0}, {"wire", {1}, 0}, {"pin", {21}, 0}};
                touching.sectors = 48;
                touching.slidingRadius = .0075;
                touching.maxSize = .004;
                touching.optimizeNetgen = false;
                touching.geometry.script =
                    "Point(1) = {0.02, 0, 0}; Point(2) = {0.022, 0.003, 0}; Point(3) = {0.025, 0.001, 0}; Point(4) = {0.024, -0.003, 0};\n"
                    "Point(5) = {0.021, -0.002, 0}; Spline(1) = {1, 2, 3, 4, 5, 1}; Curve Loop(1) = {1}; Plane Surface(1) = {1};\n"
                    "o() = Extrude {0, 0, 0.02} { Surface{1}; };\n"
                    "Sphere(20) = {0.023, 0.002, 0.01, 0.0025};\n"
                    "BooleanDifference(21) = { Volume{20}; Delete; }{ Volume{1}; };\n"
                    "Cylinder(22) = {0, 0, 0, 0, 0, 0.02, 0.005};\n";
                const std::vector<GmshSolid> wire = probeGmsh(gmsh, touching.geometry, work / "touching");
                meshMachine(gmsh, touching, wire, work / "touching", work / "touching" / "m.msh");
                check(fs::exists(work / "touching" / "m.msh"), "a solid whose free-form faces a neighbour divides is not taken for cut");
            }

            // the prism path at 360 sectors (cogging at 20 deg, near the peak)
            BandSpec band;
            band.rInner = 10e-3;
            band.rOuter = 10.5e-3;
            band.layers = 4;
            band.sectors = 360;
            SectionMeshOptions so;
            so.maxSize = 2e-3;
            const SectionMesh sm = buildSectionMesh(machineSection(), band, so);
            MagnetoOptions opt;
            opt.tolerance = 1e-11;
            QuasiStaticMachine prisms(MachineModel{&sm, materials(1), {0, .005, .01}}, opt);
            const double reference = prisms.solve(state(20, 360, 0, 0, 1)).torque.total;
            std::cout << "  prisms (360 sectors), 20 deg: " << reference << " N*m\n";
            double err[2] = {0, 0};
            for (int level = 0; level < 2; ++level) {
                m.sectors = level ? 360 : 180;
                const fs::path dir = work / ("s" + std::to_string(m.sectors)), msh = dir / "machine.msh";
                meshMachine(gmsh, m, probed, dir, msh);
                const TetMesh mesh = readGmsh(msh);
                const MachineMesh mm = machineMesh(mesh, mesh.surfaceGroup("sliding"), {mesh.volumeGroup("rotor"), mesh.volumeGroup("magnet0"), mesh.volumeGroup("magnet1")});
                const int rings = int(slidingRings(m, probed).size());
                check(mm.sliding.sectors == m.sectors && mm.sliding.rings == rings, "sliding surface as generated (" + std::to_string(m.sectors) + " sectors)",
                      mm.sliding.rings, rings);
                double qmin = 1;
                for (size_t t = 0; t < mesh.tetrahedra(); ++t) qmin = std::min(qmin, mesh.shape(t));
                check(qmin > .1, "no flat tetrahedra (shape quality)", qmin, .1);
                int its0 = 0, its20 = 0;
                const double t0 = cogging(mm, 0, &its0), t20 = cogging(mm, m.sectors / 18, &its20);
                err[level] = t20 / reference - 1;
                const double expected = expectedTetrahedra(m, probed) / double(mesh.tetrahedra());
                check(expected > .7 && expected < 2.5, "about as many tetrahedra as the sizes ask for", expected);
                std::cout << "  " << m.sectors << " sectors, " << mesh.tetrahedra() << " tetrahedra: 0 deg " << t0 << ", 20 deg " << t20
                          << " N*m (" << its0 << ", " << its20 << " iterations)\n";
                check(its0 > 0 && its20 > 0, "converged");
                check(std::abs(t0) < 2e-2 * std::abs(reference), "little torque at the symmetric position (/ peak)", std::abs(t0 / reference), 2e-2);
            }
            // measured (Gmsh 4.15, Netgen optimiser): +3.2 % at 180 sectors, -0.4 % at 360 (without the optimiser +2.7 / +0.6 %)
            check(std::abs(err[0]) < 6e-2, "180 sectors against the prisms", err[0], 6e-2);
            check(std::abs(err[1]) < 1.5e-2 && std::abs(err[1]) < .5 * std::abs(err[0]), "360 sectors: closer", err[1], 1.5e-2);
        }
    } catch (const std::exception& e) {
        std::cout << "  FAIL exception: " << e.what() << '\n';
        ++failures;
    }
    std::cout << (failures ? "FAILED: " : "all passed: ") << failures << " failure(s)\n";
    return failures ? 1 : 0;
}
