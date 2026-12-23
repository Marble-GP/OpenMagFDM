// IEEJ-D motor on the prism mesh: body-fitted section (CDT) with a structured cylindrical band in the
// air gap, extruded along z. Linear or nonlinear (B-H) iron, current-driven, Arkkio torque in the band.
//
//   prism_motor_bench <arrangement.json | polygons.json | image.json> [key=value ...]
//     the section: a planar arrangement (export_arrangement.py), a polygon section (lines and arcs,
//     export_polygons.py) cut into one by the geometry kernel (section_geometry.h), or a label image
//     (section_image.h) described by
//       {"image": "file.png", "pixel_mm": 0.0625, "origin_mm": [x, y] (bottom-left corner; default: the image
//        centred on the rotation axis), "air": [255, 255, 255],
//        "parts": [{"rgb": [r, g, b], "role": "stator" | "rotor" | "magnet" | "coil", "ang": ..., "phase": ...}, ...]}
//     fit=1 fit_tol=0.75                   image boundaries fitted with lines and arcs (tolerance [pixels]),
//                                          or fit=0: along the pixel edges (band circles exact either way)
//     arrangement_out=path                 write the arrangement (mm)
//     band=27.5,28 layers=4 sectors=1440   band radii [mm], radial cells, angular steps
//     gap=0 hmax=2 growth=1.25 minangle=25 section mesh sizes [mm] (gap 0: the band step)
//     hpart=role:size,... hedge=role:size,...   per role [mm]: the largest element inside its faces, and the size on
//                                          their boundaries, growing like the band's (e.g. hedge=magnet:0.1)
//     stack=0,60 nz=2                      laminated stack [mm] and its layers
//     zgrade=h0,ratio                      graded stack: h0 [mm] at both ends growing by ratio (instead of nz)
//     zpad=0,1.5 padlen=20                 air layers above and below (count, growth ratio), their length [mm]
//     zextra=a,b                           move the nearest levels onto these z [mm] (part ends)
//     ends=ext|real                        ext: every part spans the stack (2D problem);
//                                          real: parts keep their z range (parts z0/z1), coils as `coil_ends`
//     coil_ends=extend|confined|ring overhang=0 ring_len=10   ends=real: coil sides straight to the end planes,
//                                          or ending `overhang` [mm] past their z range (open, or closed by end
//                                          rings `ring_len` [mm] long; zextra can put levels on the ring ends)
//     ring_close=1                         rings: close the side-to-ring junction inside the rings (0: through the
//                                          whole volume by the source projection, for comparison)
//     je=5e6 theta_e=0 steps=0             current density [A/m^2], electrical angle [deg], rotor steps
//     mu_iron=1000 br=1.27 mur_mag=1.05 pc=hx|jacobi tol=1e-8 maxit=3000
//     blocks=1 layersub=1                  HX smoother: exact z-level and layer blocks (blocks=0: point Gauss-Seidel
//                                          and, with layersub=1, the per-layer vertical-edge subspace)
//     massproj=1                           project a divergent source (open or ring coil ends) with the edge mass
//                                          matrix (massproj=0: unit weights, the graph Laplacian)
//     kf=1 kf_inplane=1                    laminated stator and rotor iron: stacking factor (axial law in series; the
//                                          in-plane law in parallel unless kf_inplane=0)
//     bh=none|pure_iron                    stator and rotor iron: linear mu_iron, or the pure-iron B-H curve of
//                                          the 2D IEEJ-D benchmark (Newton iteration, R2)
//     newton_tol=1e-6 newton_maxit=30 eta_max=0.1   Newton tolerance |R|/|f|, iterations, largest CG tolerance
//     pc_reuse=1 pc_rebuild_its=4          keep the preconditioner over Newton iterations while CG with it needs at most
//                                          this many iterations more than with a fresh one (pc_reuse=0: build every time)
//     ls_sigma=0.1 max_step=4              line search: accept at |phi'| <= sigma |phi'(0)|, longest step
//     band_path=1                          sweeps: new band edges start from paths of old edges (0: from zero)
//     extrap=0 band_spread=0               sweeps, tried (no gain): warm start extrapolated from the last two solutions;
//                                          the rotor turn spread over the band
//     section_vtu=path vtu=path
//   quasi-static sweep (R1): rotor positions first + i*stride band steps, i < count; phase currents
//     J_k = je cos(theta_e + sync * pole_pairs * theta_m - 2 pi k / 3)
//     sweep=first,count,stride pole_pairs=2 sync=1 warm=1 csv=path
//     times=1                              print each step's time breakdown (the sweep's mean is always printed)
//     newton_log=1                         print each step's Newton residuals |R|/|f| and accepted step lengths
//     vw=1                                 also solve at +-1 step with the same currents: virtual-work torque
//                                          dW'/dtheta from the co-energy, against Arkkio
//   flux linkage (R3): per phase psi_k = int A . j_k dV (j_k the current density per unit phase current density,
//     dW' = sum psi_k dJ_k + T dtheta) and lambda_k = sum over its coil sides of sign * turns * mean(int A_z dz)
//     (flux linkage, per turn with turns=1); over whole periods of the currents the mean torque equals
//     -<sum_k psi_k dJ_k/dtheta> (power balance, no extra solve; printed after a sweep that covers whole periods,
//     with or without the repeated end point)
//     turns=1                              series turns of every coil side
//     puvw=1                               rotor torque by partition-of-unity virtual work as well (against Arkkio)
#include "machine.h"
#include "section_geometry.h"
#include "section_image.h"
#ifdef OMFDM3D_HAVE_OPENCV
#include <opencv2/imgcodecs.hpp>
#endif
#include <chrono>
#include <cmath>
#include <fstream>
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

// The arrangement of a label image section (see the header), with the fit summary and the part areas.
Arrangement imageArrangement(const fs::path& path, const Json& d, const BandSpec& band, const Args& args) {
#ifndef OMFDM3D_HAVE_OPENCV
    (void)path, (void)d, (void)band, (void)args;
    throw std::runtime_error("This build reads no images (OpenCV was not found)");
#else
    const double mm = 1e-3;
    const fs::path file = path.parent_path() / d.at("image").get<std::string>();
    const cv::Mat bgr = cv::imread(file.string(), cv::IMREAD_COLOR);
    require(!bgr.empty(), "Cannot read the image " + file.string());
    const int W = bgr.cols, H = bgr.rows;
    std::vector<unsigned char> rgb(size_t(W) * size_t(H) * 3);
    for (int j = 0; j < H; ++j)
        for (int i = 0; i < W; ++i) {
            const cv::Vec3b& p = bgr.at<cv::Vec3b>(j, i);
            unsigned char* q = &rgb[3 * (size_t(j) * size_t(W) + size_t(i))];
            q[0] = p[2];
            q[1] = p[1];
            q[2] = p[0];
        }
    const double pixel = d.at("pixel_mm").get<double>() * mm;
    std::array<double, 2> origin{-.5 * W * pixel, -.5 * H * pixel};
    if (d.contains("origin_mm")) origin = {d["origin_mm"].at(0).get<double>() * mm, d["origin_mm"].at(1).get<double>() * mm};
    auto colour = [](const Json& c) { return std::array<int, 3>{c.at(0).get<int>(), c.at(1).get<int>(), c.at(2).get<int>()}; };
    std::vector<std::array<int, 3>> colours;
    std::vector<SectionPart> parts;
    for (const Json& p : d.at("parts")) {
        colours.push_back(colour(p.at("rgb")));
        SectionPart sp;
        sp.role = p.value("role", std::string("part"));
        sp.data = p;
        sp.data.erase("rgb");
        parts.push_back(sp);
    }
    const LabelImage image = labelImage(W, H, rgb.data(), colours, d.contains("air") ? colour(d["air"]) : std::array<int, 3>{255, 255, 255}, pixel, origin);
    ImageFitOptions fo;
    fo.fit = args.num("fit", 1) != 0;
    fo.tolerance = args.num("fit_tol", fo.tolerance);
    fo.band = {band.rInner, band.rOuter};
    ImageFitReport rep;
    const Arrangement arr = buildArrangement(imageSection(image, parts, fo, &rep), &band);
    std::cout << "image " << W << " x " << H << " pixels of " << pixel / mm << " mm" << (fo.fit ? "" : " (pixel edges, not fitted)") << ": " << rep.chains
              << " chains (" << rep.cycles << " closed), " << rep.junctions << " junctions; " << rep.lines << " lines, " << rep.arcs << " arcs, "
              << rep.circles << " circles (" << rep.concentric << " about the axis), " << rep.short_ << " short runs; worst deviation "
              << rep.worstDeviation << " px\n";
    std::vector<double> area(parts.size(), 0.0);
    for (const auto& f : arr.faces)
        if (f.part >= 0) area[size_t(f.part)] += f.area;
    std::cout << "  part areas [mm^2] (section, pixels):";
    for (size_t k = 0; k < parts.size(); ++k)
        std::cout << "  " << k << ' ' << parts[k].role << ' ' << area[k] / (mm * mm) << ' ' << rep.rasterArea[k] / (mm * mm);
    std::cout << "\n";
    return arr;
#endif
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            std::cerr << "usage: prism_motor_bench arrangement.json|polygons.json|image.json [key=value ...]\n";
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
        const auto bandMm = args.list("band", {27.5, 28.0});
        require(bandMm.size() == 2, "band=r_inner,r_outer");
        BandSpec band;
        band.rInner = bandMm[0] * mm;
        band.rOuter = bandMm[1] * mm;
        band.layers = int(args.num("layers", 4));
        band.sectors = int(args.num("sectors", 1440));
        const Json input = readJson(argv[1]);
        const bool image = input.is_object() && input.contains("image");
        const bool polygons = !image && isPolygonSection(input);
        const Arrangement arr = image      ? imageArrangement(argv[1], input, band, args)
                                : polygons ? buildArrangement(polygonSection(input), &band)
                                           : readArrangement(argv[1], mm);
        if (polygons || image) {
            std::cout << "arrangement from " << (image ? "the image: " : "polygons: ") << arr.vertices.size() << " vertices, " << arr.edges.size() << " edges, " << arr.faces.size()
                      << " faces (" << since(t0) << " s)\n";
        }
        if (!args.str("arrangement_out").empty()) writeJson(args.str("arrangement_out"), arrangementJson(arr, mm));
        SectionMeshOptions so;
        so.gapSize = args.num("gap", 0) * mm;
        so.maxSize = args.num("hmax", 2) * mm;
        so.growth = args.num("growth", 1.25);
        so.minAngleDeg = args.num("minangle", 25);
        // per-role size rules: role:size[,role:size...] [mm] on every face of that role
        const auto roleSizes = [&](const std::string& key, std::vector<double>& perFace) {
            std::stringstream list(args.str(key));
            std::string item;
            while (std::getline(list, item, ',')) {
                const size_t colon = item.find(':');
                require(colon != std::string::npos, key + "=role:size,... expected");
                const std::string role = item.substr(0, colon);
                require(role != "band", key + ": the band is structured (its size is the band step)");
                double h = 0;
                try {
                    h = std::stod(item.substr(colon + 1)) * mm;
                } catch (const std::exception&) {
                    throw std::runtime_error(key + ": not a size: " + item);
                }
                require(h > 0, key + ": sizes must be positive");
                bool found = false;
                perFace.resize(arr.faces.size(), 0.0);
                for (size_t f = 0; f < arr.faces.size(); ++f)
                    if (arr.faces[f].role == role) { perFace[f] = h; found = true; }
                require(found, key + ": no face has the role " + role);
            }
        };
        roleSizes("hpart", so.faceMaxSize);
        roleSizes("hedge", so.faceEdgeSize);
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
        if (!args.str("section_vtu").empty()) writeSectionVtu(args.str("section_vtu"), rotatedSection(sm, steps));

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
        // Materials per face of the section.
        const double muIron = args.num("mu_iron", 1000), br = args.num("br", 1.27), murMag = args.num("mur_mag", 1.05);
        const bool real = args.str("ends", "ext") == "real";
        const std::string bh = args.str("bh", "none");
        require(bh == "none" || bh == "pure_iron", "bh=none|pure_iron");
        const auto iron = bh == "pure_iron" ? std::make_shared<const BHCurve>(BHCurve::fromFunction(pureIronB)) : nullptr;
        require(real || args.str("ends", "ext") == "ext", "ends=ext|real");
        MachineModel model;
        model.section = &sm;
        model.levels = z;
        model.materials.resize(arr.faces.size());
        for (size_t f = 0; f < arr.faces.size(); ++f) {
            const auto& face = arr.faces[f];
            if (face.part < 0) continue;
            const Json& part = arr.parts.at(size_t(face.part));
            const std::string role = part.at("role");
            MachineMaterial& m = model.materials[f];
            m.z0 = real ? double(part.at("z0")) * mm : stack[0] * mm;
            m.z1 = real ? double(part.at("z1")) * mm : stack[1] * mm;
            if (role == "stator" || role == "rotor") {
                m.mur = muIron;
                m.bh = iron;
                m.stackingFactor = args.num("kf", 1);
                m.laminateInPlane = args.num("kf_inplane", 1) != 0;
            } else if (role == "magnet") {
                m.mur = murMag;
                m.br = br;
                const double ang = double(part.at("ang")) * kPi / 180;
                m.magnetAngle = std::abs(std::sin(ang)) > .5 ? ang : ang + kPi; // N/S alternate (parts.json convention)
            } else if (role == "coil") {
                const std::string ph = part.at("phase");
                require(ph.size() == 2 && ph[0] >= 'A' && ph[0] <= 'C' && (ph[1] == '+' || ph[1] == '-'), "phase must be A+ ... C-");
                m.phase = ph[0] - 'A';
                m.phaseSign = ph[1] == '+' ? 1.0 : -1.0;
                m.turns = args.num("turns", 1);
            }
        }
        model.virtualWork = args.num("puvw", 0) != 0;
        const std::string ends = args.str("coil_ends", "extend");
        require(ends == "extend" || ends == "confined" || ends == "ring", "coil_ends=extend|confined|ring");
        model.coilEnds = ends == "ring" ? MachineModel::CoilEnds::Ring
                         : ends == "confined" ? MachineModel::CoilEnds::Confined : MachineModel::CoilEnds::Extended;
        model.coilOverhang = args.num("overhang", 0) * mm;
        model.ringLength = args.num("ring_len", 10) * mm;
        model.bandPathStart = args.num("band_path", 1) != 0;
        model.extrapolate = args.num("extrap", 0) != 0;
        model.spreadBandTurn = args.num("band_spread", 0) != 0;
        model.closeRingsInside = args.num("ring_close", 1) != 0;
        MagnetoOptions opt;
        const std::string pc = args.str("pc", "hx");
        require(pc == "hx" || pc == "jacobi", "pc=hx|jacobi");
        opt.preconditioner = pc == "jacobi" ? Preconditioner::Jacobi : Preconditioner::HiptmairXu;
        opt.tolerance = args.num("tol", 1e-8);
        opt.maxIterations = int(args.num("maxit", 3000));
        opt.layerSubspace = args.num("layersub", 1) != 0;
        opt.layerBlocks = args.num("blocks", 1) != 0;
        opt.massProjection = args.num("massproj", 1) != 0;
        NewtonOptions newton;
        newton.tolerance = args.num("newton_tol", 1e-6);
        newton.maxIterations = int(args.num("newton_maxit", 30));
        newton.etaMax = args.num("eta_max", 0.1);
        newton.reusePreconditioner = args.num("pc_reuse", 1) != 0;
        newton.rebuildIterations = int(args.num("pc_rebuild_its", 4));
        newton.lineSearchSigma = args.num("ls_sigma", newton.lineSearchSigma);
        newton.maxStep = args.num("max_step", newton.maxStep);
        QuasiStaticMachine machine(model, opt, newton);

        const double je = args.num("je", 5e6), thetaE0 = args.num("theta_e", 0) * kPi / 180;
        const double polePairs = args.num("pole_pairs", 2), sync = args.num("sync", 1);
        const double length = (stack[1] - stack[0]) * mm, dphi = 2 * kPi / band.sectors;
        auto state = [&](int st) {
            const double te = thetaE0 + sync * polePairs * dphi * st;
            return MachineState{st, {je * std::cos(te), je * std::cos(te - 2 * kPi / 3), je * std::cos(te + 2 * kPi / 3)}};
        };
        const auto sweep = args.list("sweep", {});
        const bool showTimes = args.num("times", 0) != 0;
        const bool showNewton = args.num("newton_log", 0) != 0;
        MachineSolution::Times sumTimes;
        const auto addTimes = [](MachineSolution::Times& to, const MachineSolution::Times& t) {
            to.mesh += t.mesh;
            to.warmStart += t.warmStart;
            to.model += t.model;
            to.solve += t.solve;
            to.post += t.post;
            PrismTimes& a = to.prism;
            const PrismTimes& b = t.prism;
            a.assemble += b.assemble;
            a.projection += b.projection;
            a.tangent += b.tangent;
            a.preconditioner += b.preconditioner;
            a.krylov += b.krylov;
            a.residual += b.residual;
            a.post += b.post;
        };
        // wall seconds (divided by n): machine parts, then the solve's parts
        const auto printTimes = [](const char* what, const MachineSolution::Times& t, double n) {
            const PrismTimes& p = t.prism;
            std::cout << what << " [s]: mesh " << t.mesh / n << ", warm start " << t.warmStart / n << ", model " << t.model / n << ", solve "
                      << t.solve / n << " (assemble " << p.assemble / n << ", projection+gauge " << p.projection / n << ", tangent "
                      << p.tangent / n << ", preconditioner " << p.preconditioner / n << ", CG " << p.krylov / n << ", residuals "
                      << p.residual / n << ", post " << p.post / n << "), after " << t.post / n << "\n";
        };
        const bool warm = args.num("warm", 1) != 0, vw = args.num("vw", 0) != 0;
        if (sweep.empty()) {
            const MachineSolution r = machine.solve(state(steps));
            printTimes("time", r.times, 1);
            const PrismMesh& mesh = machine.mesh();
            std::cout << "prism mesh: " << mesh.layers() << " layers, " << mesh.prisms() << " prisms, " << mesh.edges() << " edges\n";
            const PrismResult& f = machine.field();
            std::cout << "solve: " << (r.converged ? "converged" : "NOT converged") << ", iterations " << r.iterations;
            if (iron) {
                std::cout << " (Newton " << r.newtonIterations << ", line-search evaluations " << f.lineSearchEvaluations << "; |R|/|f| alpha CG:";
                for (size_t i = 0; i < f.residualHistory.size(); ++i) {
                    std::cout << ' ' << f.residualHistory[i];
                    if (i < f.stepHistory.size()) std::cout << ' ' << f.stepHistory[i] << ' ' << f.linearHistory[i] << ',';
                }
                std::cout << ")";
            }
            std::cout << ", residual " << r.relativeResidual << ", unknowns " << f.unknowns << ", nonzeros " << f.nonzeros << ", setup " << f.setupSeconds
                      << " s, solve " << f.solveSeconds << " s, energy " << r.energy << " J, co-energy " << r.coenergy
                      << " J, source div " << f.sourceDivergence << "\n";
            std::cout << "torque (Arkkio, band " << bandMm[0] << ".." << bandMm[1] << " mm) " << r.torque.total << " N*m = "
                      << r.torque.total / length << " N*m/m of stack\n  per band layer [N*m/m]:";
            for (double v : r.torque.perBandLayer) std::cout << ' ' << v / length;
            std::cout << "\n  z layer [mm]: centre, gap rms Br [T], Arkkio torque per length [N*m/m]\n";
            for (size_t l = 0; l < mesh.layers(); ++l)
                std::cout << "    " << .5 * (mesh.z[l] + mesh.z[l + 1]) / mm << "  " << std::sqrt(r.torque.gapBrSquared[l]) << "  "
                          << r.torque.perZLayer[l] / (mesh.z[l + 1] - mesh.z[l]) << "\n";
            if (iron) {
                double bmax = 0, nuMin = 1e300;
                for (size_t p = 0; p < mesh.prisms(); ++p) {
                    const int face = mesh.section.region[p % mesh.sectionTriangles()];
                    if (face == sm.bandFace || !model.materials[size_t(face)].bh) continue;
                    const MachineMaterial& mat = model.materials[size_t(face)];
                    const size_t layer = p / mesh.sectionTriangles();
                    const double zc = .5 * (mesh.z[layer] + mesh.z[layer + 1]);
                    if (!(zc > mat.z0 && zc < mat.z1)) continue; // air outside the part's z range (ends=real)
                    bmax = std::max(bmax, std::sqrt(f.B[p][0] * f.B[p][0] + f.B[p][1] * f.B[p][1] + f.B[p][2] * f.B[p][2]));
                    nuMin = std::min(nuMin, f.nu[p]);
                }
                std::cout << "iron: max |B| at prism centroids " << bmax << " T, lowest mean secant mu_r " << 1 / (nuMin * mu0) << "\n";
            }
            std::cout << "flux linkage per phase: psi [Wb*m^2] / lambda [Wb]:";
            for (size_t k = 0; k < r.phaseLinkage.size(); ++k) std::cout << ' ' << char('A' + k) << ' ' << r.phaseLinkage[k] << " / " << r.fluxLinkage[k];
            std::cout << "\n";
            if (model.virtualWork)
                std::cout << "rotor torque by partition-of-unity virtual work " << r.virtualWork[0].torque[2] << " N*m = " << r.virtualWork[0].torque[2] / length
                          << " N*m/m (Arkkio " << r.torque.total / length << "), rotor force " << r.virtualWork[0].force[0] << ", " << r.virtualWork[0].force[1]
                          << " N, balance |rotor + rest| " << std::abs(r.virtualWork[0].torque[2] + r.virtualWork[1].torque[2]) << " N*m\n";
            if (!args.str("vtu").empty()) writePrismVtu(args.str("vtu"), mesh, {{"B", &f.B}});
            std::cout << "total " << since(t0) << " s\n";
            return r.converged ? 0 : 1;
        }

        require(sweep.size() == 3 && sweep[1] >= 1 && sweep[2] != 0, "sweep=first,count,stride");
        std::ofstream csv;
        if (!args.str("csv").empty()) {
            csv.open(args.str("csv"));
            require(bool(csv), "Cannot write " + args.str("csv"));
            csv << "step,theta_m_deg,theta_e_deg,J_A,J_B,J_C,torque_Nm,torque_Nm_per_m,coenergy_J,energy_J,gap_rms_Br_T" << (vw ? ",vw_torque_Nm" : "")
                << (model.virtualWork ? ",puvw_torque_Nm" : "") << ",psi_A,psi_B,psi_C,lambda_A,lambda_B,lambda_C,newton_iterations,iterations,seconds\n";
            csv.precision(12);
        }
        std::cout << "sweep: " << sweep[1] << " positions from step " << sweep[0] << " by " << sweep[2] << " (" << sweep[2] * 360. / band.sectors
                  << " deg), pole pairs " << polePairs << ", sync " << sync << (warm ? ", warm start" : ", cold start") << (vw ? ", virtual work" : "") << "\n";
        std::cout << "  step  theta_m  theta_e  torque[N*m/m]" << (vw ? "  vw[N*m/m]" : "") << (model.virtualWork ? "  puvw[N*m/m]" : "")
                  << "  co-energy[J]  lambda_A[Wb]  " << (iron ? "newton  " : "") << "its  s\n";
        double sum = 0, tmin = 1e300, tmax = -1e300, vwErr = 0, vwScale = 0, puErr = 0;
        // Mean Arkkio torque and the power-balance mean -<sum psi_k dJ_k/dtheta>, equal over whole periods of the
        // currents: trapezoid weights when the sweep repeats its first point a whole number of periods later, equal
        // weights when it stops one step short of that.
        double wsum = 0, arkkioMean = 0, balanceMean = 0;
        const double perStep = std::abs(sync * polePairs * dphi * sweep[2]) / (2 * kPi); // periods of the currents per step
        auto whole = [](double x) { return x > .5 && std::abs(x - std::round(x)) < 1e-6; };
        const bool closedSweep = whole(perStep * (sweep[1] - 1)), openSweep = !closedSweep && whole(perStep * sweep[1]);
        int totalIts = 0, totalNewton = 0, totalBuilds = 0;
        bool allConverged = true;
        for (int i = 0; i < int(sweep[1]); ++i) {
            const int st = int(sweep[0]) + i * int(sweep[2]);
            const MachineState ms = state(st);
            const MachineSolution r = machine.solve(ms, warm);
            addTimes(sumTimes, r.times);
            if (showTimes) printTimes("    time", r.times, 1);
            if (showNewton) {
                const PrismResult& f = machine.field();
                std::cout << "    |R|/|f|:";
                for (double x : f.residualHistory) std::cout << ' ' << x;
                std::cout << "\n    steps:";
                for (double x : f.stepHistory) std::cout << ' ' << x;
                std::cout << '\n';
            }
            allConverged = allConverged && r.converged;
            totalIts += r.iterations;
            totalNewton += r.newtonIterations;
            totalBuilds += r.preconditionerBuilds;
            double tv = NAN;
            if (vw) {
                MachineState plus = ms, minus = ms;
                plus.steps = st + 1;
                minus.steps = st - 1;
                const MachineSolution up = machine.solve(plus, warm), down = machine.solve(minus, warm);
                allConverged = allConverged && up.converged && down.converged;
                const double wp = up.coenergy, wm = down.coenergy;
                tv = (wp - wm) / (2 * dphi);
                vwErr = std::max(vwErr, std::abs(tv - r.torque.total));
                vwScale = std::max(vwScale, std::abs(r.torque.total));
            }
            const double tm = r.torque.total / length;
            double br2 = 0, hz = 0; // gap rms Br over all z layers (band volume per layer is proportional to its height)
            for (size_t l = 0; l < z.size() - 1; ++l) {
                br2 += r.torque.gapBrSquared[l] * (z[l + 1] - z[l]);
                hz += z[l + 1] - z[l];
            }
            const double gapRms = std::sqrt(br2 / hz);
            sum += tm;
            tmin = std::min(tmin, tm);
            tmax = std::max(tmax, tm);
            const double thm = dphi * st * 180 / kPi, the = (thetaE0 + sync * polePairs * dphi * st) * 180 / kPi;
            {
                const double te = thetaE0 + sync * polePairs * dphi * st, w = closedSweep && (i == 0 || i + 1 == int(sweep[1])) ? .5 : 1;
                double p = 0;
                for (int k = 0; k < 3 && k < int(r.phaseLinkage.size()); ++k)
                    p -= r.phaseLinkage[size_t(k)] * (-je * sync * polePairs * std::sin(te - 2 * kPi / 3 * k));
                wsum += w;
                arkkioMean += w * r.torque.total;
                balanceMean += w * p;
            }
            const double tpu = model.virtualWork ? r.virtualWork[0].torque[2] : NAN;
            if (model.virtualWork) puErr = std::max(puErr, std::abs(tpu - r.torque.total));
            std::cout << "  " << st << "  " << thm << "  " << the << "  " << tm;
            if (vw) std::cout << "  " << tv / length;
            if (model.virtualWork) std::cout << "  " << tpu / length;
            std::cout << "  " << r.coenergy << "  " << (r.fluxLinkage.empty() ? 0.0 : r.fluxLinkage[0]) << "  ";
            if (iron) std::cout << r.newtonIterations << "  ";
            std::cout << r.iterations << "  " << r.seconds << (r.converged ? "" : "  NOT converged") << "\n";
            if (csv.is_open()) {
                csv << st << ',' << thm << ',' << the << ',' << ms.phaseCurrentDensity[0] << ',' << ms.phaseCurrentDensity[1] << ','
                    << ms.phaseCurrentDensity[2] << ',' << r.torque.total << ',' << tm << ',' << r.coenergy << ',' << r.energy << ',' << gapRms;
                if (vw) csv << ',' << tv;
                if (model.virtualWork) csv << ',' << tpu;
                for (size_t k = 0; k < 3; ++k) csv << ',' << (k < r.phaseLinkage.size() ? r.phaseLinkage[k] : 0.0);
                for (size_t k = 0; k < 3; ++k) csv << ',' << (k < r.fluxLinkage.size() ? r.fluxLinkage[k] : 0.0);
                csv << ',' << r.newtonIterations << ',' << r.iterations << ',' << r.seconds << '\n';
            }
        }
        std::cout << "summary: mean torque " << sum / sweep[1] << " N*m/m, min " << tmin << ", max " << tmax << ", ripple (max - min) "
                  << tmax - tmin << ", iterations " << totalIts << " (" << double(totalIts) / sweep[1] << " per step)";
        if (iron)
            std::cout << ", Newton " << totalNewton << " (" << double(totalNewton) / sweep[1] << " per step), preconditioners "
                      << totalBuilds << " (" << double(totalBuilds) / sweep[1] << " per step)";
        if (vw) std::cout << ", max |vw - Arkkio| " << vwErr / length << " N*m/m (" << vwErr / std::max(vwScale, 1e-300) << " of max |T|)";
        if (model.virtualWork) std::cout << ", max |puvw - Arkkio| " << puErr / length << " N*m/m";
        std::cout << ", total " << since(t0) << " s\n";
        printTimes(vw ? "time per step (without the vw solves)" : "time per step", sumTimes, sweep[1]);
        if (closedSweep || openSweep)
            std::cout << "power balance over " << std::lround(perStep * (sweep[1] - (closedSweep ? 1 : 0))) << " period(s) of the currents: mean Arkkio "
                      << arkkioMean / wsum / length << " N*m/m, -<sum psi_k dJ_k/dtheta> " << balanceMean / wsum / length << " N*m/m\n";
        else
            std::cout << "power balance: the sweep is not a whole number of periods of the currents (means over the sweep: Arkkio "
                      << arkkioMean / wsum / length << " N*m/m, -<sum psi_k dJ_k/dtheta> " << balanceMean / wsum / length << " N*m/m)\n";
        return allConverged ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
