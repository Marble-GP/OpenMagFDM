// Gates for flux linkage and partition-of-unity virtual work on the prism mesh (R3): the inductance of a
// round conductor against the closed form, gauge invariance (a divergence-free coil under an added gradient,
// a coil that ends inside the domain under any gauge of the solution), reciprocity and 2W/J^2 of the test
// machine, the co-energy derivative by a phase current, the mean torque from the flux linkages over a period
// of the torque, and the rotor torque by partition-of-unity virtual work against Arkkio.
#include "test_machine_model.h"
#include <cmath>
#include <iostream>
#include <random>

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
constexpr double mu0 = 4e-7 * pi;

// a + G phi with phi random on the free nodes (zero on the outer boundary and, with Dirichlet ends, on the
// bottom and top levels).
std::vector<double> addGradient(const PrismMesh& m, const std::vector<double>& a, bool dirichletEnds, double size, unsigned seed) {
    const size_t N = m.sectionNodes(), L = m.layers();
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> u(-size, size);
    std::vector<double> phi(m.nodes(), 0.0);
    for (size_t i = 0; i < phi.size(); ++i) {
        const size_t l = i / N;
        if (!m.topology.boundaryNode[i % N] && !(dirichletEnds && (l == 0 || l == L))) phi[i] = u(gen);
    }
    std::vector<double> out = a;
    for (size_t e = 0; e < m.edges(); ++e) {
        const auto n = m.edgeNodes(e);
        out[e] += phi[n[1]] - phi[n[0]];
    }
    return out;
}

// ---- Round conductor inside a Dirichlet circle: L' = mu0 / (2 pi) (ln(R / a) + 1/4) -------------------
// Returns L' / exact - 1 for the mesh sizes maxSize [mm] and the band's sectors (its step sets the finest size).
double roundConductor(double maxSize, int sectors, bool gauge) {
    const double mm = 1e-3, r0 = 2, R = 10;
    Arrangement arr;
    auto circle = [&](double r) {
        arr.vertices.push_back({r * mm, 0});
        const int v = int(arr.vertices.size() - 1);
        Arrangement::Edge e;
        e.a = e.b = v;
        const int n = int(std::ceil(2 * pi * r / 0.005));
        for (int k = 0; k <= n; ++k) e.points.push_back({r * std::cos(2 * pi * k / n) * mm, r * std::sin(2 * pi * k / n) * mm});
        e.points.front() = e.points.back() = arr.vertices[size_t(v)];
        arr.edges.push_back(e);
    };
    for (double r : {r0, 4.0, 4.5, R}) circle(r);
    arr.faces.push_back({"conductor", -1, {.5 * mm, .1 * mm}, pi * r0 * r0 * mm * mm});
    arr.faces.push_back({"air", -1, {3 * mm, .1 * mm}, pi * (16 - r0 * r0) * mm * mm});
    arr.faces.push_back({"band", -1, {4.25 * mm, .1 * mm}, pi * (4.5 * 4.5 - 16) * mm * mm});
    arr.faces.push_back({"air", -1, {7 * mm, .1 * mm}, pi * (R * R - 4.5 * 4.5) * mm * mm});
    BandSpec band;
    band.rInner = 4 * mm;
    band.rOuter = 4.5 * mm;
    band.sectors = sectors;
    SectionMeshOptions so;
    so.maxSize = maxSize * mm;
    const SectionMesh sm = buildSectionMesh(arr, band, so);
    const double height = .01;
    const TriMesh2D section = rotatedSection(sm, 0); // the sliding circle joined (sm.mesh keeps two copies of it)
    PrismMesh mesh(section, {0, .004, height});
    PrismModel model;
    model.mesh = &mesh;
    const size_t T = mesh.sectionTriangles();
    model.nu.assign(mesh.prisms(), 1 / mu0);
    model.current.assign(mesh.prisms(), Vec{0, 0, 0});
    model.windings.resize(1);
    const double je = 1e6;
    double area = 0;
    for (size_t t = 0; t < T; ++t) {
        if (section.region[t] != 0) continue;
        const auto& v = section.triangles[t];
        const auto &p0 = section.nodes[size_t(v[0])], &p1 = section.nodes[size_t(v[1])], &p2 = section.nodes[size_t(v[2])];
        area += .5 * ((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]));
    }
    for (size_t p = 0; p < mesh.prisms(); ++p)
        if (section.region[p % T] == 0) {
            model.current[p] = {0, 0, je};
            model.windings[0].prisms.push_back(p);
            model.windings[0].current.push_back({0, 0, 1});
        }
    MagnetoOptions opt;
    opt.tolerance = 1e-11;
    const PrismResult r = solvePrism(model, opt);
    // one turn of current I = je S: flux linkage psi / S, inductance per length psi / (S I h)
    const double I = je * area, L = r.linkage[0] / (area * I * height), exact = mu0 / (2 * pi) * (std::log(R / r0) + .25);
    const double fromEnergy = 2 * r.energy / (I * I * height);
    std::cout << "    max size " << maxSize << " mm, " << sectors << " sectors: " << T << " triangles, " << r.iterations << " HX iterations; L' " << L
              << " H/m (closed form " << exact << ", error " << L / exact - 1 << "), 2W/I^2 " << fromEnergy << "\n";
    check(r.converged && std::abs(fromEnergy / L - 1) < 1e-8, "flux linkage equals 2 W / I^2", std::abs(fromEnergy / L - 1), 1e-8);
    if (!gauge) return L / exact - 1;
    const double plain = windingLinkage(mesh, r.a, model.windings[0]);
    double amax = 0;
    for (double v : r.a) amax = std::max(amax, std::abs(v));
    const double shifted = windingLinkage(mesh, addGradient(mesh, r.a, true, 10 * amax, 7), model.windings[0]);
    check(std::abs(plain / r.linkage[0] - 1) < 1e-12, "the reported linkage is int A.J dV of the solution", std::abs(plain / r.linkage[0] - 1), 1e-12);
    check(std::abs(shifted / plain - 1) < 1e-11, "divergence-free coil: an added gradient does not change the linkage", std::abs(shifted / plain - 1), 1e-11);
    return L / exact - 1;
}
void roundConductor() {
    std::cout << "round conductor (radius 2 mm) inside a Dirichlet circle (10 mm), z-invariant\n";
    const double e1 = roundConductor(1, 180, false), e2 = roundConductor(.5, 360, false), e3 = roundConductor(.25, 720, true);
    check(e1 < 0 && e2 < 0 && e3 < 0, "the inductance converges from below (the discrete co-energy is a lower bound)", e3);
    // (the size field is not scaled uniformly: the growth from the band stays, so the ratio is below 4)
    check(e1 / e2 > 1.5 && e2 / e3 > 1.5, "the error falls with the mesh size (ratio per halving)", std::min(e1 / e2, e2 / e3), 1.5);
    check(std::abs(e3) < 1e-3, "inductance per length against mu0/(2 pi)(ln(R/a) + 1/4), finest mesh", std::abs(e3), 1e-3);
}

// ---- A coil that ends inside the domain: the linkage does not depend on the gauge of the solution ----------
void openCoil() {
    std::cout << "coil ending inside the domain (source not divergence-free)\n";
    TriMesh2D s;
    const int n = 12;
    for (int j = 0; j <= n; ++j)
        for (int i = 0; i <= n; ++i) s.nodes.push_back({-1 + 2. * i / n + (i > 0 && i < n && j > 0 && j < n ? .03 * std::sin(3.1 * i + 1.7 * j) : 0), -1 + 2. * j / n});
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) {
            const int a = j * (n + 1) + i, b = a + 1, c = a + n + 2, d = a + n + 1;
            s.triangles.push_back({a, b, c});
            s.triangles.push_back({a, c, d});
        }
    s.region.assign(s.triangles.size(), 0);
    PrismMesh mesh(s, {0, .2, .35, .5, .65, .8, 1});
    PrismModel model;
    model.mesh = &mesh;
    model.nu.assign(mesh.prisms(), 1 / mu0);
    model.current.assign(mesh.prisms(), Vec{0, 0, 0});
    model.windings.resize(1);
    for (size_t p = 0; p < mesh.prisms(); ++p) {
        const Vec c = mesh.centroid(p);
        if (std::abs(c[0] - .1) < .35 && std::abs(c[1]) < .3 && c[2] > .2 && c[2] < .8) {
            model.current[p] = {0, 0, 1e6};
            model.windings[0].prisms.push_back(p);
            model.windings[0].current.push_back({0, 0, 1});
        }
    }
    MagnetoOptions opt;
    opt.tolerance = 1e-11;
    const PrismResult plain = solvePrism(model, opt);
    MagnetoOptions gauged = opt;
    gauged.gaugeSolution = true;
    const PrismResult g = solvePrism(model, gauged);
    const std::vector<double> start = addGradient(mesh, std::vector<double>(mesh.edges(), 0.0), true, 1e-2, 11);
    model.initial = &start;
    const PrismResult shifted = solvePrism(model, opt);
    const double raw = windingLinkage(mesh, shifted.a, model.windings[0]);
    std::cout << "    source divergence " << plain.sourceDivergence << "; linkage " << plain.linkage[0] << " (gauged solve " << g.linkage[0]
              << ", gradient start " << shifted.linkage[0] << ", its plain int A.J dV " << raw << ")\n";
    check(plain.sourceDivergence > 1e-3, "the coil source has a divergence", plain.sourceDivergence, 1e-3);
    check(std::abs(g.linkage[0] / plain.linkage[0] - 1) < 1e-8 && std::abs(shifted.linkage[0] / plain.linkage[0] - 1) < 1e-8,
          "the linkage does not depend on the gauge of the solution",
          std::max(std::abs(g.linkage[0] / plain.linkage[0] - 1), std::abs(shifted.linkage[0] / plain.linkage[0] - 1)), 1e-8);
    check(std::abs(raw / shifted.linkage[0] - 1) > 1e-3, "(the plain integral of an ungauged solution would differ)", std::abs(raw / shifted.linkage[0] - 1), 1e-3);
}

// ---- The test machine ---------------------------------------------------------------------------------
struct Bench {
    SectionMesh sm;
    int S = 0;
};
Bench bench() {
    BandSpec band;
    band.rInner = 10e-3;
    band.rOuter = 10.5e-3;
    band.layers = 4;
    band.sectors = 360;
    SectionMeshOptions so;
    so.maxSize = 2e-3;
    return {buildSectionMesh(machineSection(), band, so), band.sectors};
}

void machineInductance(const Bench& b) {
    std::cout << "test machine without magnets, linear: inductance matrix\n";
    MachineModel model{&b.sm, materials(1), {0, .005, .01}};
    for (size_t k : {10, 11}) model.materials[k].br = 0;
    MagnetoOptions opt;
    opt.tolerance = 1e-11;
    QuasiStaticMachine m(model, opt);
    const double je = 1e6;
    const MachineSolution a = m.solve({15, {je, 0, 0}}, false), bb = m.solve({15, {0, je, 0}}, false);
    const double Laa = a.phaseLinkage[0] / je, Lab = a.phaseLinkage[1] / je, Lba = bb.phaseLinkage[0] / je, Lbb = bb.phaseLinkage[1] / je;
    std::cout << "    psi/J [Wb m^2 per A/m^2]: L_AA " << Laa << ", L_AB " << Lab << ", L_BA " << Lba << ", L_BB " << Lbb << "; 2W/J^2 " << 2 * a.energy / (je * je)
              << "; flux linkage per turn of A " << a.fluxLinkage[0] << " Wb\n";
    check(Laa > 0 && Lab < 0, "self inductance positive, mutual negative (120 deg apart)", Lab / Laa);
    check(std::abs(Lab - Lba) < 1e-8 * Laa, "reciprocity L_AB = L_BA (/ L_AA)", std::abs(Lab - Lba) / Laa, 1e-8);
    check(std::abs(2 * a.energy / (je * je) / Laa - 1) < 1e-7, "L_AA equals 2 W / J^2", std::abs(2 * a.energy / (je * je) / Laa - 1), 1e-7);
    check(std::abs(2 * a.coenergy / (je * je) / Laa - 1) < 1e-12, "L_AA equals 2 W' / J^2 (same source vector)", std::abs(2 * a.coenergy / (je * je) / Laa - 1),
          1e-12);
}

// Mean torque from the flux linkages against Arkkio, and the rotor torque by partition-of-unity virtual work along
// the way. With balanced currents the 6-slot, 2-pole machine repeats every 60 deg (the field turns with the rotor,
// the phases swap), so W' is 60-deg periodic and one window of 60 deg is a whole period of the torque. Sampled
// every 5 deg (12 points); every 15 deg over the full turn the Arkkio mean is off by 0.7 % (24th harmonic),
// every 30 deg by 6 %, while the mean from the flux linkages hardly moves.
void powerBalance(const Bench& b, const std::shared_ptr<const BHCurve>& iron, double je) {
    const int stride = 5, window = 60;
    std::cout << (iron ? "saturated" : "linear") << " test machine, synchronous currents " << je << " A/m^2, 0.." << window << " deg every " << stride << " deg\n";
    MachineModel model{&b.sm, materials(1), {0, .005, .01}};
    model.virtualWork = true;
    if (iron) model.materials[0].bh = model.materials[2].bh = iron;
    MagnetoOptions opt;
    opt.tolerance = 1e-11;
    NewtonOptions nw;
    nw.tolerance = 1e-9;
    QuasiStaticMachine m(model, opt, nw);
    double arkkio = 0, balance = 0, scale = 0, vwErr = 0, balanceErr = 0, forceRatio = 0;
    int count = 0;
    for (int st = 0; st < window * b.S / 360; st += stride * b.S / 360, ++count) {
        const MachineState s = state(st, b.S, je, pi / 2, 1);
        const MachineSolution r = m.solve(s);
        const double te = pi / 2 + 2 * pi / b.S * st;
        for (int k = 0; k < 3; ++k) balance += r.phaseLinkage[size_t(k)] * je * std::sin(te - 2 * pi / 3 * k); // -psi_k dJ_k/dtheta
        arkkio += r.torque.total;
        scale = std::max(scale, std::abs(r.torque.total));
        const BodyForce &rotor = r.virtualWork[0], &rest = r.virtualWork[1];
        vwErr = std::max(vwErr, std::abs(rotor.torque[2] - r.torque.total));
        balanceErr = std::max(balanceErr, std::abs(rotor.torque[2] + rest.torque[2]) / rotor.scale);
        forceRatio = std::max(forceRatio, std::hypot(rotor.force[0], rotor.force[1]) / rotor.scale);
        if (st % 30 == 0)
            std::cout << "    " << st << " deg: Arkkio " << r.torque.total << " N*m, virtual work " << rotor.torque[2] << ", psi_A " << r.phaseLinkage[0]
                      << (iron ? ", Newton " + std::to_string(r.newtonIterations) : "") << "\n";
    }
    arkkio /= count;
    balance /= count;
    std::cout << "    mean torque: Arkkio " << arkkio << " N*m, from the flux linkages " << balance << " N*m\n";
    // (Arkkio itself differs from the co-energy derivative by 0.2-0.4 % at this mesh, see tests_machine)
    check(std::abs(balance / arkkio - 1) < 1e-2, "mean torque -<sum psi_k dJ_k/dtheta> equals mean Arkkio", std::abs(balance / arkkio - 1), 1e-2);
    // The d^-4 weight (force.h) is 0.7 % off on this coarse mesh and converges with it (0.37 % and 0.13 % on the
    // contact rows with the mesh size halved and quartered); on IEEJ-D it comes within 0.03 % of Arkkio.
    check(vwErr < 1e-2 * scale, "rotor torque by partition-of-unity virtual work against Arkkio (/ peak)", vwErr / scale, 1e-2);
    check(balanceErr < 1e-10, "rotor and rest balance (/ sum |dF|)", balanceErr, 1e-10);
    check(forceRatio < 1e-2, "no net force on the symmetric rotor (/ sum |dF|)", forceRatio, 1e-2);
}

// dW'/dJ_A at fixed position by a central difference of the co-energy, against psi_A (saturated machine).
void coenergyDerivative(const Bench& b, const std::shared_ptr<const BHCurve>& iron) {
    std::cout << "saturated test machine: co-energy derivative by the phase current density\n";
    MachineModel model{&b.sm, materials(1), {0, .005, .01}};
    model.materials[0].bh = model.materials[2].bh = iron;
    MagnetoOptions opt;
    opt.tolerance = 1e-11;
    NewtonOptions nw;
    nw.tolerance = 1e-10;
    QuasiStaticMachine m(model, opt, nw);
    const double je = 6e7, d = 1e-3 * je;
    const MachineState s = state(30, b.S, je, pi / 2, 1);
    const MachineSolution r = m.solve(s, false);
    for (int k = 0; k < 2; ++k) {
        MachineState plus = s, minus = s;
        plus.phaseCurrentDensity[size_t(k)] += d;
        minus.phaseCurrentDensity[size_t(k)] -= d;
        const double dw = (m.solve(plus).coenergy - m.solve(minus).coenergy) / (2 * d);
        std::cout << "    phase " << char('A' + k) << ": psi " << r.phaseLinkage[size_t(k)] << ", dW'/dJ " << dw << "\n";
        check(std::abs(dw / r.phaseLinkage[size_t(k)] - 1) < 1e-5, std::string("dW'/dJ equals psi, phase ") + char('A' + k),
              std::abs(dw / r.phaseLinkage[size_t(k)] - 1), 1e-5);
    }
}
} // namespace

int main() {
    try {
        roundConductor();
        openCoil();
        const Bench b = bench();
        std::cout << "machine section: " << b.sm.mesh.nodes.size() << " nodes, " << b.sm.mesh.triangles.size() << " triangles\n";
        machineInductance(b);
        const auto iron = std::make_shared<const BHCurve>(BHCurve::fromFunction(pureIronB));
        powerBalance(b, nullptr, 5e6);
        powerBalance(b, iron, 6e7);
        coenergyDerivative(b, iron);
    } catch (const std::exception& e) {
        std::cout << "  FAIL exception: " << e.what() << '\n';
        ++failures;
    }
    std::cout << (failures ? "FAILED " : "all passed ") << failures << '\n';
    return failures ? 1 : 0;
}
