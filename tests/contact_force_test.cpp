// FDM Forces rows of the contact virtual work (ContactForce.h, the default
// solver.fdm.force_method): every calc_force material gets a row, touching
// other bodies, a side or a periodic seam or not.
#include "ContactForce.h"
#include "MagneticFieldAnalyzer.h"
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace fs = std::filesystem;
constexpr double pi = 3.14159265358979323846, mu0 = 4e-7 * pi;
using Row = std::vector<double>;
using Loads = std::map<std::string, Row>;
// CSV numeric columns: RGB(0..2), Fx(3), Fy(4), |F|(5), torque origin(7), centre(8), pixels(10).
enum { FX = 3, FY = 4, TQ = 7, TC = 8 };

void check(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}
void near(double actual, double expected, double tol, const std::string& message) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > tol) {
        std::cerr << std::setprecision(12) << message << ": actual=" << actual << ", expected=" << expected << '\n';
        throw std::runtime_error(message);
    }
}
Loads readLoads(const fs::path& file) {
    std::ifstream input(file);
    std::string line;
    Loads loads;
    while (std::getline(input, line)) {
        if (line.empty() || line[0] == '#' || line.rfind("Material,", 0) == 0) continue;
        std::istringstream stream(line);
        std::string name, value;
        std::getline(stream, name, ',');
        Row row;
        while (std::getline(stream, value, ',')) row.push_back(std::stod(value));
        loads[name] = row;
    }
    return loads;
}

// Paints a Cartesian image (y up) and solves it; returns the Forces rows.
struct Case {
    int nx = 64, ny = 64;
    std::string bc = "  left: {type: dirichlet, value: 0}\n  right: {type: dirichlet, value: 0}\n"
                     "  bottom: {type: dirichlet, value: 0}\n  top: {type: dirichlet, value: 0}\n";
    std::string materials, extra;
    std::function<cv::Vec3b(int, int)> paint;
};
Loads run(const fs::path& dir, const Case& c, Eigen::MatrixXd* az = nullptr) {
    fs::create_directories(dir);
    cv::Mat im(c.ny, c.nx, CV_8UC3, cv::Scalar(255, 255, 255));
    for (int y = 0; y < c.ny; ++y) for (int x = 0; x < c.nx; ++x) im.at<cv::Vec3b>(c.ny - 1 - y, x) = c.paint(x, y);
    cv::imwrite((dir / "input.png").string(), im);
    {
        std::ofstream yaml(dir / "input.yaml");
        yaml << "coordinate_system: cartesian\nmesh: {dx: .001, dy: .001}\nboundary_conditions:\n" << c.bc
             << "materials:\n  air: {rgb: [255,255,255], mu_r: 1}\n" << c.materials << c.extra;
    }
    MagneticFieldAnalyzer a((dir / "input.yaml").string(), (dir / "input.png").string());
    a.solve();
    const Eigen::MatrixXd before = a.getAz();
    a.calculateForces();
    check((a.getAz() - before).norm() == 0, "Force calculation changed the solved potential");
    a.exportForcesToCSV((dir / "forces.csv").string());
    if (az) *az = a.getAz();
    return readLoads(dir / "forces.csv");
}
const cv::Vec3b WHITE{255, 255, 255};
// Colours are written as BGR; the YAML rgb lists the reverse.
const cv::Vec3b RED{0, 0, 255}, GREY{128, 128, 128}, DARK{64, 64, 64}, GREEN{0, 200, 0}, BLUE{255, 0, 0};

// A coil and a magnet in a uniform field made by the sides; the joined and
// split iron of the Amperian fixture.
void uniformField(const fs::path& root) {
    Case c;
    c.bc = "  left: {type: dirichlet, value: 0}\n  right: {type: dirichlet, value: -.0063}\n"
           "  bottom: {type: neumann, value: 0}\n  top: {type: neumann, value: 0}\n";
    c.paint = [](int x, int y) { return x >= 26 && x < 38 && y >= 26 && y < 38 ? RED : WHITE; };
    c.materials = "  coil: {rgb: [255,0,0], mu_r: 1, jz: 1e6, calc_force: true}\n";
    auto coil = run(root / "coil", c).at("coil");
    std::cout << std::setprecision(12) << "UNIFORM coil fx=" << coil[FX] << " (J x B -14.4)\n";
    near(coil[FX], -14.4, 14.4 * 1e-5, "Free-current force J x B");
    near(coil[FY], 0, 1e-5, "Coil force across the field");
    near(coil[TC], 0, 1e-8, "Uniform-field centred coil torque");
    c.materials = "  pm: {rgb: [255,0,0], mu_r: 1, calc_force: true, magnetization: {Br: 1, pattern: parallel, angle: 0}}\n";
    auto pm = run(root / "pm", c).at("pm");
    const double torque = 144e-6 * .1 / mu0; // m x B of the uniform field
    std::cout << "UNIFORM pm torque=" << pm[TC] << " (m x B " << torque << ") fx=" << pm[FX] << '\n';
    near(pm[TC], torque, torque * 1e-3, "PM torque vs interaction energy");
    near(pm[FX], 0, 1e-3, "PM translational self force");

    Row joined;
    for (const std::string name : {"joined", "split", "marker"}) {
        Case s;
        s.paint = [name](int x, int y) {
            if (x >= 38 && x < 46 && y >= 24 && y < 40) return RED;
            if (name == "marker" && x >= 28 && x < 34 && y >= 24 && y < 40) return DARK;
            if (x >= 24 && x < 26 && y >= 20 && y < 44) return name == "split" && x == 25 ? DARK : GREY;
            return WHITE;
        };
        s.materials = "  coil: {rgb: [255,0,0], mu_r: 1, jz: 1e6, calc_force: true}\n"
                      "  body: {rgb: [128,128,128], mu_r: 1000, calc_force: true}\n";
        if (name != "joined") s.materials += std::string("  part: {rgb: [64,64,64], mu_r: ") + (name == "split" ? "1000" : "1") + ", calc_force: true}\n";
        const auto loads = run(root / name, s);
        if (name == "joined") {
            joined = loads.at("body");
            for (const auto& kv : loads) check(kv.first.rfind("_GROUP", 0) != 0, "A body alone got a group row");
        }
        if (name == "split") {
            const Row &b = loads.at("body"), &p = loads.at("part"), &g = loads.at("_GROUP:body+part");
            for (const int k : {FX, FY, TQ, TC}) {
                near(b[k] + p[k], joined[k], 1e-12 * std::abs(joined[k]) + 1e-15, "Split rows do not add up to the joined body");
                near(g[k], b[k] + p[k], 1e-12 * std::abs(joined[k]) + 1e-15, "Group row is not the sum of its rows");
            }
            check(!loads.count("_GROUP:coil+body+part"), "Separate coil joined the group");
        }
        if (name == "marker") {
            for (const int k : {FX, FY, TQ, TC}) near(loads.at("part")[k], 0, 0, "Inert marker ghost force");
            check(!loads.count("_GROUP:body+part"), "A source-free marker formed a group");
        }
    }
}

// A magnet on iron is pulled onto it (the Amperian rows as the reference: the
// pair touches no side); the rows do not depend on which other bodies are
// marked, nor on the thread count.
void magnetOnIron(const fs::path& root) {
    Case c;
    c.nx = c.ny = 96;
    c.paint = [](int x, int y) {
        if (x >= 38 && x < 58 && y >= 40 && y < 48) return GREEN;
        if (x >= 30 && x < 66 && y >= 20 && y < 40) return GREY;
        if (x >= 74 && x < 82 && y >= 60 && y < 70) return RED;
        return WHITE;
    };
    auto materials = [](bool coilForce) {
        return std::string("  iron: {rgb: [128,128,128], mu_r: 1000, calc_force: true}\n"
                           "  pm: {rgb: [0,200,0], mu_r: 1.05, calc_force: true, magnetization: {Br: 1, pattern: parallel, angle: 90}}\n"
                           "  coil: {rgb: [255,0,0], mu_r: 1, jz: 3e6") + (coilForce ? ", calc_force: true" : "") + "}\n";
    };
    c.materials = materials(true);
    const auto vw = run(root / "pm_vw", c);
    c.extra = "solver: {fdm: {force_method: amperian}}\n";
    const auto amp = run(root / "pm_amp", c);
    const Row &pm = vw.at("pm"), &grp = vw.at("_GROUP:iron+pm");
    std::cout << "MAGNET ON IRON pm fy=" << pm[FY] << " (Amperian " << amp.at("pm")[FY] << "), group fy="
              << grp[FY] << " (Amperian " << amp.at("_GROUP:iron+pm")[FY] << ")\n";
    check(pm[FY] < 0, "The magnet is not pulled onto the iron");
    // The contact force converges like the Amperian one (both to about -2335
    // N/m on finer pixels), from 4 % below it here.
    near(pm[FY], amp.at("pm")[FY], std::abs(amp.at("pm")[FY]) * .05, "Magnet on iron vs Amperian");
    near(grp[FY], amp.at("_GROUP:iron+pm")[FY], std::abs(amp.at("_GROUP:iron+pm")[FY]) * .01, "Magnet+iron group vs Amperian");
    near(vw.at("coil")[FX], amp.at("coil")[FX], std::abs(amp.at("coil")[FX]) * .01, "Coil vs Amperian");
    c.extra.clear();
    c.materials = materials(false);
    const auto unmarked = run(root / "pm_unmarked", c);
    check(!unmarked.count("coil"), "An unmarked coil got a row");
    for (const std::string name : {"pm", "iron", "_GROUP:iron+pm"})
        for (const int k : {FX, FY, TQ})
            near(unmarked.at(name)[k], vw.at(name)[k], 1e-12 * std::abs(pm[FY]), "A row depends on the marking of another body");
#ifdef _OPENMP
    c.materials = materials(true);
    const int threads = omp_get_max_threads();
    omp_set_num_threads(1);
    const auto one = run(root / "pm_one_thread", c);
    omp_set_num_threads(threads);
    for (const auto& kv : vw)
        for (const int k : {FX, FY, TQ}) near(one.at(kv.first)[k], kv.second[k], 0, "Forces depend on the thread count");
#endif
}

// A coil in an iron slot gets its Lorentz force (the Amperian row of a
// non-magnetic body is the sum of J x B over its pixels), the iron the rest of
// the group's virtual work. (From the face tractions alone the coil's row was
// 30 % off.)
void coilInSlot(const fs::path& root) {
    Case c;
    c.nx = c.ny = 96;
    c.paint = [](int x, int y) {
        if (x >= 40 && x < 52 && y >= 40 && y < 56) return RED;
        if (x >= 24 && x < 52 && y >= 28 && y < 68) return GREY;
        if (x >= 66 && x < 74 && y >= 56 && y < 80) return GREEN;
        return WHITE;
    };
    c.materials = "  iron: {rgb: [128,128,128], mu_r: 1000, calc_force: true}\n"
                  "  coil: {rgb: [255,0,0], mu_r: 1, jz: 3e6, calc_force: true}\n"
                  "  pm: {rgb: [0,200,0], mu_r: 1.05, calc_force: true, magnetization: {Br: 1, pattern: parallel, angle: 30}}\n";
    const auto vw = run(root / "slot_vw", c);
    c.extra = "solver: {fdm: {force_method: amperian}}\n";
    const auto amp = run(root / "slot_amp", c);
    const Row &coil = vw.at("coil"), &ref = amp.at("coil"), &grp = vw.at("_GROUP:iron+coil");
    const double scale = std::hypot(ref[FX], ref[FY]);
    std::cout << "COIL IN SLOT fx=" << coil[FX] << " fy=" << coil[FY] << " (J x B " << ref[FX] << ", " << ref[FY] << "), group fx="
              << grp[FX] << " (Amperian " << amp.at("_GROUP:iron+coil")[FX] << ")\n";
    for (const int k : {FX, FY}) near(coil[k], ref[k], 1e-9 * scale, "Coil in a slot vs its Lorentz force");
    near(coil[TQ], ref[TQ], 1e-9 * scale * .1, "Torque of a coil in a slot");
    for (const int k : {FX, FY, TQ})
        near(coil[k] + vw.at("iron")[k], grp[k], 1e-9 * std::abs(grp[FX]), "Coil and iron rows do not add up to the group");
    near(grp[FX], amp.at("_GROUP:iron+coil")[FX], std::abs(grp[FX]) * .02, "Coil and iron group vs Amperian");
    // copper's own mu_r is no iron: the coil keeps its Lorentz row
    c.extra.clear();
    c.materials.replace(c.materials.find("mu_r: 1, jz"), 7, "mu_r: 0.999991");
    const auto copper = run(root / "slot_copper", c);
    for (const int k : {FX, FY}) near(copper.at("coil")[k], ref[k], 1e-3 * scale, "Coil of mu_r 0.999991 in a slot vs its Lorentz force");
}

// Two materials of one colour: the pixels belong to the last one, as in the
// field (its row was zero).
void sharedColour(const fs::path& root) {
    Case c;
    c.paint = [](int x, int y) {
        if (x >= 20 && x < 28 && y >= 20 && y < 44) return GREY;
        return x >= 40 && x < 48 && y >= 26 && y < 38 ? RED : WHITE;
    };
    const std::string mats = "  body: {rgb: [128,128,128], mu_r: 1000, calc_force: true}\n  coil: {rgb: [255,0,0], mu_r: 1, jz: 1e6}\n";
    c.materials = mats;
    const auto one = run(root / "colour_one", c);
    c.materials = "  old: {rgb: [128,128,128], mu_r: 1}\n" + mats;
    const auto two = run(root / "colour_two", c);
    check(std::abs(one.at("body")[FX]) > 0, "No force on the body");
    for (const int k : {FX, FY, TQ}) near(two.at("body")[k], one.at("body")[k], 1e-9 * std::abs(one.at("body")[FX]), "A material sharing its colour");
    // a magnet that lost its pixels leaves no magnetisation in them
    c.materials = "  old: {rgb: [128,128,128], mu_r: 1.05, magnetization: {Br: 1, pattern: parallel, angle: 0}}\n" + mats;
    const auto magnet = run(root / "colour_magnet", c);
    for (const int k : {FX, FY, TQ}) near(magnet.at("body")[k], one.at("body")[k], 1e-9 * std::abs(one.at("body")[FX]), "A magnet sharing the colour of a later material");
    // the Amperian rows too: the first material holds no pixel
    c.materials = "  old: {rgb: [128,128,128], mu_r: 1, calc_force: true}\n" + mats;
    c.extra = "solver: {fdm: {force_method: amperian}}\n";
    const auto amp = run(root / "colour_amp", c);
    check(std::abs(amp.at("body")[FX]) > 0, "No Amperian force on the body");
    for (const int k : {FX, FY, TQ}) check(amp.at("old")[k] == 0, "The pixels of a shared colour were counted twice");
}

// A force method that is none is refused by the FDM; the FEM, which reads its
// configuration through the same class, has no such key.
void forceMethodKey(const fs::path& root) {
    const auto dir = root / "method";
    fs::create_directories(dir);
    cv::imwrite((dir / "input.png").string(), cv::Mat(8, 8, CV_8UC3, cv::Scalar(255, 255, 255)));
    auto accepted = [&](const std::string& engine) {
        std::ofstream(dir / "input.yaml") << "coordinate_system: cartesian\nmesh: {dx: .001, dy: .001}\nsolver: {" << engine
            << "fdm: {force_method: maxwell}}\nmaterials:\n  air: {rgb: [255,255,255], mu_r: 1}\n";
        try { MagneticFieldAnalyzer a((dir / "input.yaml").string(), (dir / "input.png").string()); } catch (const std::exception&) { return false; }
        return true;
    };
    check(!accepted("") && !accepted("engine: fdm, "), "An unknown FDM force method was accepted");
    check(accepted("engine: fem, "), "The FEM's configuration was refused for an FDM key");
}

// A field that is not finite is an error, not a row of nan.
void finiteField() {
    using namespace openmagfdm::detail;
    const int n = 8;
    ContactGrid g;
    ContactInput in;
    in.az = Eigen::MatrixXd::Zero(n, n);
    in.nu = Eigen::MatrixXd::Constant(n, n, 1 / mu0);
    in.mx = in.my = in.b1 = in.b2 = in.jz = in.az;
    in.material.assign(n * n, -1);
    in.solid.assign(n * n, 0);
    in.magnetic = in.solid;
    in.calcForce = {1};
    in.material[27] = 0;
    in.solid[27] = 1;
    in.jz(3, 3) = 1;
    contactVirtualWork(in, g);
    for (const double bad : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
        in.az(5, 6) = bad;
        bool refused = false;
        try { contactVirtualWork(in, g); } catch (const std::invalid_argument&) { refused = true; }
        check(refused, "A field that is not finite gave forces");
    }
}

// Iron on an A = 0 side next to a wire: the half of a model mirrored about
// that side, whose iron and wire carry the same force along the side.
void wallMirror(const fs::path& root) {
    const int half = 64, ny = 96;
    auto iron = [](int x, int y) { return x < 8 && y >= 38 && y < 58; };
    auto wire = [](int x, int y) { return (x - 24) * (x - 24) + (y - 70) * (y - 70) <= 16; };
    const std::string mats = "  iron: {rgb: [128,128,128], mu_r: 1000, calc_force: true}\n"
                             "  wire: {rgb: [255,0,0], mu_r: 1, jz: 3e7, calc_force: true}\n"
                             "  back: {rgb: [0,0,255], mu_r: 1, jz: -3e7, calc_force: true}\n";
    Case h;
    h.nx = half; h.ny = ny; h.materials = mats;
    h.paint = [&](int x, int y) { return iron(x, y) ? GREY : wire(x, y) ? RED : WHITE; };
    Eigen::MatrixXd azHalf, azFull;
    const auto a = run(root / "wall_half", h, &azHalf);
    Case f;
    f.nx = 2 * half - 1; f.ny = ny; f.materials = mats;
    f.paint = [&](int x, int y) {
        const int u = std::abs(x - (half - 1));
        if (iron(u, y)) return GREY;
        return wire(u, y) ? (x >= half - 1 ? RED : BLUE) : WHITE;
    };
    const auto b = run(root / "wall_full", f, &azFull);
    near((azFull.rightCols(half) - azHalf).norm() / azHalf.norm(), 0, 1e-6, "The mirrored model has another field");
    std::cout << "WALL iron fy half=" << a.at("iron")[FY] << " full/2=" << .5 * b.at("iron")[FY]
              << ", wire fx half=" << a.at("wire")[FX] << " full=" << b.at("wire")[FX] << '\n';
    near(a.at("iron")[FY], .5 * b.at("iron")[FY], std::abs(b.at("iron")[FY]) * 2e-3, "Iron on a side vs the mirrored model");
    near(a.at("wire")[FX], b.at("wire")[FX], std::abs(b.at("wire")[FX]) * 2e-3, "Wire near a side vs the mirrored model");
    near(a.at("wire")[FY], b.at("wire")[FY], std::abs(b.at("wire")[FX]) * 2e-3, "Wire near a side vs the mirrored model (y)");
}

// A polar rotor on the inner side (the Amperian rows reject it): its torque
// against Arkkio in the air gap, the full turn against the anti-periodic half,
// and the storage orientation.
struct Polar { double torque, arkkio; };
Polar polar(const fs::path& root, int refinement, bool half, bool vertical, bool nonlinear = false) {
    const int nr = 39 * refinement + 1, full = 64 * refinement, nt = half ? full / 2 : full;
    const double dr = .001 / refinement, dt = 2 * pi / full, rs = .01;
    const auto dir = root / ("polar_" + std::to_string(refinement) + (half ? "half" : "full") + (vertical ? "v" : "h") + (nonlinear ? "nl" : ""));
    fs::create_directories(dir);
    cv::Mat normalized(nt, nr, CV_8UC3, cv::Scalar(255, 255, 255));
    for (int j = 0; j < nt; ++j) for (int i = 0; i < nr; ++i) {
        const double edge = refinement * (17 + 3 * std::cos(2 * j * dt - .7));
        if (i < edge) normalized.at<cv::Vec3b>(j, i) = GREY;
        // magnets on the rotor surface, radial, two poles (anti-periodic over half a turn)
        const double q = std::fmod(j * dt, pi);
        if (i >= edge && i < edge + 2 * refinement && q > .4 && q < 2.6) normalized.at<cv::Vec3b>(j, i) = GREEN;
    }
    cv::Mat im;
    if (vertical) cv::transpose(normalized, im); else im = normalized;
    cv::flip(im, im, 0);
    cv::imwrite((dir / "input.png").string(), im);
    const auto profile = dir / "outer.txt";
    {
        std::ofstream out(profile);
        out << std::setprecision(17);
        for (int j = 0; j < nt; ++j) out << .001 * std::cos(j * dt - .4) << '\n';
    }
    {
        std::ofstream yaml(dir / "input.yaml");
        yaml << std::setprecision(17) << "coordinate_system: polar\npolar_domain: {r_start: .01, r_end: .049, r_orientation: "
             << (vertical ? "vertical" : "horizontal") << ", theta_range: " << (half ? "pi" : "2*pi") << ", theta_offset: 0}\n"
             << "polar_boundary_conditions:\n  inner: {type: dirichlet, value: 0}\n  outer: {type: dirichlet, value: 0, value_profile: '"
             << profile.generic_string() << "'}\n  theta_min: {type: periodic, value: " << (half ? -1 : 1)
             << "}\n  theta_max: {type: periodic, value: " << (half ? -1 : 1) << "}\nmaterials:\n"
             << "  air: {rgb: [255,255,255], mu_r: 1}\n  rotor: {rgb: [128,128,128], "
             << (nonlinear ? "B-H: '$H/(40+0.52*$H)+4*pi*1e-7*$H'" : "mu_r: 1000") << ", calc_force: true}\n"
             << "  pm: {rgb: [0,200,0], mu_r: 1.05, calc_force: true, magnetization: {Br: 1.2, pattern: radial_array, p: 2}}\n";
        if (nonlinear) yaml << "nonlinear_solver: {enabled: true, solver_type: newton-krylov, jacobian: tangent, tolerance: 1e-7, max_iterations: 200}\n";
    }
    MagneticFieldAnalyzer a((dir / "input.yaml").string(), (dir / "input.png").string());
    a.solve();
    a.calculateForces();
    a.exportForcesToCSV((dir / "forces.csv").string());
    const auto loads = readLoads(dir / "forces.csv");
    Eigen::MatrixXd az = a.getAz();
    if (vertical) az.transposeInPlace();
    auto value = [&](int j, int i) { return az((j + nt) % nt, i) * (half && (j < 0 || j >= nt) ? -1 : 1); };
    // Arkkio in the air between the rotor and the outer side.
    double ark = 0;
    const int first = 24 * refinement, last = 30 * refinement;
    const double width = (last - first) * dr;
    for (int j = 0; j < nt; ++j) for (int i = first; i <= last; ++i) {
        const double r = rs + i * dr;
        const double br = (value(j + 1, i) - value(j - 1, i)) / (2 * dt * r);
        const double bt = -(value(j, i + 1) - value(j, i - 1)) / (2 * dr);
        ark += (i == first || i == last ? .5 : 1) * r * r * br * bt * dr * dt / (mu0 * width);
    }
    const double torque = loads.at("_GROUP:rotor+pm")[TQ];
    near(loads.at("rotor")[TQ] + loads.at("pm")[TQ], torque, 1e-12 * std::abs(torque), "Rotor rows do not add up to the group");
    std::cout << std::setprecision(12) << "POLAR " << dir.filename().string() << " torque=" << torque << " arkkio=" << ark
              << " relative=" << torque / ark - 1 << '\n';
    return {torque, ark};
}

int main(int argc, char** argv) {
    try {
#ifdef _OPENMP
        omp_set_num_threads(3);
#endif
        const auto root = fs::absolute(argc > 1 ? argv[1] : "contact_force_fixture");
        fs::create_directories(root);
        uniformField(root);
        magnetOnIron(root);
        coilInSlot(root);
        sharedColour(root);
        forceMethodKey(root);
        finiteField();
        wallMirror(root);
        const auto full = polar(root, 1, false, false), halfTurn = polar(root, 1, true, false);
        near(2 * halfTurn.torque, full.torque, 1e-9 * std::abs(full.torque), "Anti-periodic half vs full turn");
        near(polar(root, 1, false, true).torque, full.torque, 1e-10 * std::abs(full.torque), "Polar storage orientation");
        near(full.torque, full.arkkio, std::abs(full.arkkio) * 3e-3, "Rotor torque vs Arkkio");
        const auto fine = polar(root, 2, true, false);
        near(fine.torque, fine.arkkio, std::abs(fine.arkkio) * 1e-3, "Rotor torque vs Arkkio (fine)");
        const auto nl = polar(root, 1, true, false, true);
        near(nl.torque, nl.arkkio, std::abs(nl.arkkio) * 3e-3, "Nonlinear rotor torque vs Arkkio");
        std::cout << "Contact virtual work force tests passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
