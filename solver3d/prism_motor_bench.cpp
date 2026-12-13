// IEEJ-D motor on the prism mesh: body-fitted section (CDT) with a structured cylindrical band in the
// air gap, extruded along z. Linear materials, current-driven, Arkkio torque in the band.
//
//   prism_motor_bench <arrangement.json> [key=value ...]
//     band=27.5,28 layers=4 sectors=1440   band radii [mm], radial cells, angular steps
//     gap=0 hmax=2 growth=1.25 minangle=25 section mesh sizes [mm] (gap 0: the band step)
//     stack=0,60 nz=2                      laminated stack [mm] and its layers
//     zgrade=h0,ratio                      graded stack: h0 [mm] at both ends growing by ratio (instead of nz)
//     zpad=0,1.5 padlen=20                 air layers above and below (count, growth ratio), their length [mm]
//     zextra=a,b                           move the nearest levels onto these z [mm] (part ends)
//     ends=ext|real                        ext: every part spans the stack (2D problem);
//                                          real: parts keep their z range (parts z0/z1), coils extend
//     je=5e6 theta_e=0 steps=0             current density [A/m^2], electrical angle [deg], rotor steps
//     mu_iron=1000 br=1.27 mur_mag=1.05 pc=hx|jacobi tol=1e-8 maxit=3000
//     section_vtu=path vtu=path
#include "section_mesh.h"
#include <chrono>
#include <cmath>
#include <iostream>
#include <map>
#include <sstream>

using namespace omfdm::d3;
namespace {
constexpr double kPi = 3.14159265358979323846;
constexpr double mu0 = 4e-7 * kPi;

struct Args {
    std::map<std::string, std::string> kv;
    double num(const std::string& key, double fallback) const {
        auto it = kv.find(key);
        return it == kv.end() ? fallback : std::stod(it->second);
    }
    std::string str(const std::string& key, const std::string& fallback = "") const {
        auto it = kv.find(key);
        return it == kv.end() ? fallback : it->second;
    }
    std::vector<double> list(const std::string& key, std::vector<double> fallback) const {
        auto it = kv.find(key);
        if (it == kv.end()) return fallback;
        std::vector<double> out;
        std::stringstream ss(it->second);
        std::string item;
        while (std::getline(ss, item, ',')) out.push_back(std::stod(item));
        return out;
    }
};
double since(std::chrono::steady_clock::time_point t) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); }
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            std::cerr << "usage: prism_motor_bench arrangement.json [key=value ...]\n";
            return 2;
        }
        Args args;
        for (int i = 2; i < argc; ++i) {
            const std::string s = argv[i];
            const auto eq = s.find('=');
            require(eq != std::string::npos, "Expected key=value: " + s);
            args.kv[s.substr(0, eq)] = s.substr(eq + 1);
        }
        const double mm = 1e-3;
        const auto t0 = std::chrono::steady_clock::now();
        const Arrangement arr = readArrangement(argv[1], mm);
        const auto bandMm = args.list("band", {27.5, 28.0});
        require(bandMm.size() == 2, "band=r_inner,r_outer");
        BandSpec band;
        band.rInner = bandMm[0] * mm;
        band.rOuter = bandMm[1] * mm;
        band.layers = int(args.num("layers", 4));
        band.sectors = int(args.num("sectors", 1440));
        SectionMeshOptions so;
        so.gapSize = args.num("gap", 0) * mm;
        so.maxSize = args.num("hmax", 2) * mm;
        so.growth = args.num("growth", 1.25);
        so.minAngleDeg = args.num("minangle", 25);
        const SectionMesh sm = buildSectionMesh(arr, band, so);
        std::cout << "section: " << sm.mesh.nodes.size() << " nodes, " << sm.cdtTriangles << " CDT + " << sm.bandTriangles
                  << " band triangles, min angle " << sm.minAngleDeg << " deg (" << since(t0) << " s)\n";
        {
            // Mesh check: triangle area of every face against the exact CAD area.
            std::vector<double> area(arr.faces.size(), 0.0);
            for (size_t t = 0; t < sm.mesh.triangles.size(); ++t) {
                const auto &a = sm.mesh.nodes[size_t(sm.mesh.triangles[t][0])], &b = sm.mesh.nodes[size_t(sm.mesh.triangles[t][1])],
                           &c = sm.mesh.nodes[size_t(sm.mesh.triangles[t][2])];
                area[size_t(sm.mesh.region[t])] += .5 * ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]));
            }
            std::map<std::string, double> worst;
            double total = 0, exact = 0;
            for (size_t f = 0; f < arr.faces.size(); ++f) {
                const double e = std::abs(area[f] / arr.faces[f].area - 1);
                worst[arr.faces[f].role] = std::max(worst[arr.faces[f].role], e);
                total += area[f];
                exact += arr.faces[f].area;
            }
            std::cout << "mesh check: area error per role (max over faces):";
            for (const auto& [role, e] : worst) std::cout << ' ' << role << ' ' << e;
            std::cout << ", total " << std::abs(total / exact - 1) << "\n";
        }
        const int steps = int(args.num("steps", 0));
        TriMesh2D section = rotatedSection(sm, steps);
        const double phi = 2 * kPi / band.sectors * steps;
        if (!args.str("section_vtu").empty()) writeSectionVtu(args.str("section_vtu"), section);

        // z levels: the stack, then optional graded air layers on both ends.
        const auto stack = args.list("stack", {0, 60});
        const int nz = int(args.num("nz", 2));
        const auto zpad = args.list("zpad", {0, 1.5});
        const double padLength = args.num("padlen", 20) * mm;
        require(stack.size() == 2 && stack[1] > stack[0] && nz >= 1 && zpad.size() == 2, "stack=z0,z1 nz>=1 zpad=n,ratio");
        std::vector<double> z;
        const int np = int(zpad[0]);
        const double ratio = zpad[1];
        // stack levels: uniform (nz layers), or graded from `zgrade` fine layers at both ends
        std::vector<double> stackLevels;
        const auto zgrade = args.list("zgrade", {});
        const double z0 = stack[0] * mm, z1 = stack[1] * mm;
        if (zgrade.size() == 2) {
            require(zgrade[0] > 0 && zgrade[1] >= 1, "zgrade=h0,ratio needs h0 > 0 and ratio >= 1");
            std::vector<double> half{0};
            double w = zgrade[0] * mm;
            while (half.back() + w < .5 * (z1 - z0) - .5 * w) { half.push_back(half.back() + w); w *= zgrade[1]; }
            const double scale = .5 * (z1 - z0) / (half.back() + w);
            for (double& v : half) v *= scale;
            for (double v : half) stackLevels.push_back(z0 + v);
            for (size_t i = half.size(); i-- > 0;) stackLevels.push_back(z1 - half[i]);
        } else {
            for (int i = 0; i <= nz; ++i) stackLevels.push_back(z0 + (z1 - z0) * i / nz);
        }
        std::vector<double> pad; // widths from the stack outwards, summing to padLength, starting at the end layer width
        if (np > 0) {
            double sum = 0;
            for (int i = 0; i < np; ++i) sum += std::pow(ratio, i);
            for (int i = 0; i < np; ++i) pad.push_back(padLength * std::pow(ratio, i) / sum);
        }
        double zb = z0;
        for (double w : pad) zb -= w;
        z.push_back(zb);
        for (int i = np - 1; i >= 0; --i) z.push_back(z.back() + pad[size_t(i)]);
        z.insert(z.end(), stackLevels.begin() + 1, stackLevels.end());
        for (int i = 0; i < np; ++i) z.push_back(z.back() + pad[size_t(i)]);
        // extra levels (part ends such as the rotor overhang) move the nearest level onto them
        for (double e : args.list("zextra", {})) {
            const double ze = e * mm;
            size_t best = 0;
            for (size_t i = 1; i < z.size(); ++i)
                if (std::abs(z[i] - ze) < std::abs(z[best] - ze)) best = i;
            require(best > 0 && best + 1 < z.size() && ze > z[best - 1] && ze < z[best + 1], "zextra level outside the mesh");
            require(best != size_t(np) && best != size_t(np) + stackLevels.size() - 1, "zextra would move a stack end level");
            z[best] = ze;
        }
        PrismMesh mesh(section, z);
        std::cout << "prism mesh: " << mesh.layers() << " layers, " << mesh.prisms() << " prisms, " << mesh.edges() << " edges\n";

        // Materials per prism.
        const double muIron = args.num("mu_iron", 1000), br = args.num("br", 1.27), murMag = args.num("mur_mag", 1.05);
        const double je = args.num("je", 5e6), thetaE = args.num("theta_e", 0) * kPi / 180;
        const double jPhase[3] = {je * std::cos(thetaE), je * std::cos(thetaE - 2 * kPi / 3), je * std::cos(thetaE + 2 * kPi / 3)};
        const bool real = args.str("ends", "ext") == "real";
        require(real || args.str("ends", "ext") == "ext", "ends=ext|real");
        PrismModel model;
        model.mesh = &mesh;
        const size_t T = mesh.sectionTriangles(), P = mesh.prisms();
        model.nu.assign(P, 1 / mu0);
        model.magnetization.assign(P, Vec{0, 0, 0});
        model.current.assign(P, Vec{0, 0, 0});
        for (size_t p = 0; p < P; ++p) {
            const auto& face = arr.faces[size_t(section.region[p % T])];
            if (face.part < 0) continue;
            const Json& part = arr.parts.at(size_t(face.part));
            const std::string role = part.at("role");
            const double zc = mesh.centroid(p)[2];
            bool inside = true;
            if (real && role != "coil") inside = zc > double(part.at("z0")) * mm && zc < double(part.at("z1")) * mm;
            if (!real) inside = zc > stack[0] * mm && zc < stack[1] * mm;
            if (!inside && role != "coil") continue;
            if (role == "stator" || role == "rotor") {
                model.nu[p] = 1 / (mu0 * muIron);
            } else if (role == "magnet") {
                model.nu[p] = 1 / (mu0 * murMag);
                const double ang = double(part.at("ang")) * kPi / 180;
                const double s = std::abs(std::sin(ang)) > .5 ? 1.0 : -1.0, m0 = br / (mu0 * murMag);
                model.magnetization[p] = {s * m0 * std::cos(ang + phi), s * m0 * std::sin(ang + phi), 0};
            } else if (role == "coil") {
                const std::string ph = part.at("phase");
                model.current[p] = {0, 0, (ph[1] == '+' ? 1.0 : -1.0) * jPhase[ph[0] - 'A']};
            }
        }

        MagnetoOptions opt;
        const std::string pc = args.str("pc", "hx");
        require(pc == "hx" || pc == "jacobi", "pc=hx|jacobi");
        opt.preconditioner = pc == "jacobi" ? Preconditioner::Jacobi : Preconditioner::HiptmairXu;
        opt.tolerance = args.num("tol", 1e-8);
        opt.maxIterations = int(args.num("maxit", 3000));
        const auto r = solvePrism(model, opt);
        std::cout << "solve: " << (r.converged ? "converged" : "NOT converged") << ", iterations " << r.iterations << ", residual "
                  << r.relativeResidual << ", unknowns " << r.unknowns << ", nonzeros " << r.nonzeros << ", setup " << r.setupSeconds
                  << " s, solve " << r.solveSeconds << " s, energy " << r.energy << " J, source div " << r.sourceDivergence << "\n";

        // Arkkio torque over the band and per band layer; z profile of the gap flux density.
        const double width = band.rOuter - band.rInner, length = (stack[1] - stack[0]) * mm;
        std::vector<double> perLayer(size_t(band.layers), 0.0);
        std::vector<double> brz(mesh.layers(), 0.0), vz(mesh.layers(), 0.0), tz(mesh.layers(), 0.0);
        double torque = 0;
        forEachQuadraturePoint(mesh, r.a, [&](size_t p) { return section.region[p % T] == sm.bandFace; },
                               [&](size_t p, const Vec& x, double w, const Vec& B) {
                                   const double rr = std::hypot(x[0], x[1]), c = x[0] / rr, s = x[1] / rr;
                                   const double Br = c * B[0] + s * B[1], Bt = -s * B[0] + c * B[1];
                                   const double dT = w * rr * Br * Bt / (mu0 * width);
                                   torque += dT;
                                   tz[p / T] += dT;
                                   // band layer of the triangle (centroid): quadrature points on a chord of a band
                                   // circle lie just inside it and would fall into the layer below
                                   const Vec cp = mesh.centroid(p);
                                   const double rc = std::hypot(cp[0], cp[1]);
                                   const int layer = std::clamp(int((rc - band.rInner) / width * band.layers), 0, band.layers - 1);
                                   perLayer[size_t(layer)] += dT * band.layers;
                                   brz[p / T] += w * Br * Br;
                                   vz[p / T] += w;
                               });
        std::cout << "torque (Arkkio, band " << bandMm[0] << ".." << bandMm[1] << " mm) " << torque << " N*m = " << torque / length
                  << " N*m/m of stack\n  per band layer [N*m/m]:";
        for (double v : perLayer) std::cout << ' ' << v / length;
        std::cout << "\n  z layer [mm]: centre, gap rms Br [T], Arkkio torque per length [N*m/m]\n";
        for (size_t l = 0; l < mesh.layers(); ++l)
            std::cout << "    " << .5 * (mesh.z[l] + mesh.z[l + 1]) / mm << "  " << std::sqrt(brz[l] / vz[l]) << "  "
                      << tz[l] / (mesh.z[l + 1] - mesh.z[l]) << "\n";
        if (!args.str("vtu").empty()) writePrismVtu(args.str("vtu"), mesh, {{"B", &r.B}});
        std::cout << "total " << since(t0) << " s\n";
        return r.converged ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
