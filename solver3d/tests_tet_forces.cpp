// Gates for the forces on bodies in tetrahedral meshes (tetBodyForces in tet_force.h), as tests_forces.cpp for prisms:
// the material stress (B-H curve, a tilted lamination, a magnet) against the derivative of the energy under a
// deformation, a magnet on iron against the limit of a vanishing air gap between them, the same model turned in space
// (the rows turn with it), and the test machine under load: the rotor's rows against its torque and against the prisms'
// rows, the coils' Lorentz torque, the balance of all rows.
#include "tet_force.h"
#include "tet_machine.h"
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
double dotv(const Vec& a, const Vec& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
double norm(const Vec& a) { return std::sqrt(dotv(a, a)); }
using Matrix = std::array<Vec, 3>;
Vec times(const Matrix& R, const Vec& v) { return {dotv(R[0], v), dotv(R[1], v), dotv(R[2], v)}; }
Matrix turnAbout(Vec axis, double angle) {
    const double n = norm(axis), c = std::cos(angle), s = std::sin(angle);
    for (double& x : axis) x /= n;
    const auto [x, y, z] = axis;
    return {Vec{c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s},
            Vec{y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s},
            Vec{z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)}};
}

// tetStress against d/ds [e(B_s) det F_s] at s = 0, F_s = I + s G, B_s = F_s B / det F_s (and M0 likewise), by a
// central difference; the lamination keeps its direction.
void stressDerivative() {
    std::cout << "material stress against the derivative of the energy under a deformation\n";
    const BHCurve iron = BHCurve::fromFunction(pureIronB);
    std::mt19937 gen(11);
    std::uniform_real_distribution<double> u(-1, 1);
    const double third = 1 / std::sqrt(3.0);
    struct Law {
        std::string name;
        double nu = 1 / mu0, nuNormal = 0;
        const BHCurve *curve = nullptr, *curveNormal = nullptr;
        Vec normal{0, 0, 0}, m0{0, 0, 0};
        double b = 1.2;
    };
    const std::vector<Law> laws = {
        {"air"},
        {"B-H curve, saturated", 1 / mu0, 0, &iron, nullptr, {0, 0, 0}, {0, 0, 0}, 2.1},
        {"tilted sheets, linear", 1 / (900 * mu0), 1 / (20 * mu0), nullptr, nullptr, {third, -third, third}, {0, 0, 0}, 1.2},
        {"tilted sheets, B-H curves", 1 / mu0, 0, &iron, &iron, {.6, 0, .8}, {0, 0, 0}, 1.6},
        {"magnet", 1 / (1.05 * mu0), 0, nullptr, nullptr, {0, 0, 0}, {6e5, -4e5, 2e5}, 1.1},
    };
    for (const Law& law : laws) {
        TetModel model;
        model.nu = {law.nu};
        if (law.curve) model.curve = {law.curve};
        if (norm(law.normal) > 0) {
            model.laminationNormal = {law.normal};
            model.nuNormal = {law.nuNormal};
            model.curveNormal = {law.curveNormal};
        }
        if (norm(law.m0) > 0) model.magnetization = {law.m0};
        double worst = 0;
        for (int trial = 0; trial < 5; ++trial) {
            Vec B{u(gen), u(gen), u(gen)};
            const double n = norm(B);
            for (double& x : B) x *= law.b / n;
            Matrix G;
            for (auto& row : G)
                for (double& x : row) x = u(gen);
            double T[3][3];
            tetStress(model, 0, B, T);
            double analytic = 0, scale = 0;
            for (size_t i = 0; i < 3; ++i)
                for (size_t j = 0; j < 3; ++j) {
                    analytic += T[i][j] * G[i][j];
                    scale += std::abs(T[i][j] * G[i][j]);
                }
            auto deformed = [&](double s) {
                Matrix F;
                for (size_t i = 0; i < 3; ++i)
                    for (size_t j = 0; j < 3; ++j) F[i][j] = (i == j ? 1 : 0) + s * G[i][j];
                const double det = F[0][0] * (F[1][1] * F[2][2] - F[1][2] * F[2][1]) - F[0][1] * (F[1][0] * F[2][2] - F[1][2] * F[2][0]) +
                                   F[0][2] * (F[1][0] * F[2][1] - F[1][1] * F[2][0]);
                Vec Bs = times(F, B), Ms = times(F, law.m0);
                for (size_t i = 0; i < 3; ++i) {
                    Bs[i] /= det;
                    Ms[i] /= det;
                }
                return (tetEnergyDensity(model, 0, Bs) - dotv(Ms, Bs)) * det;
            };
            const double s = 1e-6, error = std::abs(analytic - (deformed(s) - deformed(-s)) / (2 * s)) / scale;
            worst = std::isfinite(error) ? std::max(worst, error) : INFINITY;
        }
        check(worst < 1e-6, "T : G equals d/ds e(B_s) det F_s, " + law.name + " (/ sum |T_ij G_ij|)", worst, 1e-6);
    }
}

// largest |sum of all rows| of force and torque against the sum of |dF| of all rows
double imbalance(const std::vector<BodyForce>& rows, double arm) {
    Vec f{}, t{};
    double scale = 0;
    for (const auto& r : rows) {
        for (size_t i = 0; i < 3; ++i) {
            f[i] += r.force[i];
            t[i] += r.torque[i];
        }
        scale += r.scale;
    }
    return std::max(norm(f), norm(t) / arm) / scale;
}

// ---- contacts: a magnet on iron against the same magnet a thin air gap away
TriMesh2D grid(const std::vector<double>& xs, const std::vector<double>& ys) {
    TriMesh2D m;
    const int nx = int(xs.size()) - 1, ny = int(ys.size()) - 1;
    for (double y : ys)
        for (double x : xs) m.nodes.push_back({x, y});
    auto id = [&](int i, int j) { return j * (nx + 1) + i; };
    for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) {
            const int a = id(i, j), b = id(i + 1, j), c = id(i + 1, j + 1), d = id(i, j + 1);
            if ((i + j) % 2 == 0) {
                m.triangles.push_back({a, b, c});
                m.triangles.push_back({a, c, d});
            } else {
                m.triangles.push_back({a, b, d});
                m.triangles.push_back({b, c, d});
            }
        }
    m.region.assign(m.triangles.size(), 0);
    return m;
}
// from, from + h, ..., to [mm -> m], each shifted by `shift` [mm]
void steps(std::vector<double>& v, double from, double to, double h, double shift) {
    for (int k = 0; from + k * h <= to + 1e-9; ++k) v.push_back((from + k * h + shift) * 1e-3);
}
struct Contact {
    double gap = 0;     // [mm]
    double tilt = 0;    // magnetisation: towards the iron, tilted by this angle [rad]
    bool turned = false; // the whole model turned in space
};
const Matrix kTurn = turnAbout({1, 2, -1}, .7);
// A 10 x 10 x 3 mm magnet (body 0, Br 1.2 T, mu_r 1.05) on a 16 x 16 x 6 mm iron block (body 1, mu_r 1000) in a box of
// air (+-15 mm, tangential A = 0), cells of 1 mm. Returns the rows (magnet, iron, boundary).
std::vector<BodyForce> contactRows(const Contact& c) {
    std::vector<double> xs, ys, zs;
    const double box = 15, h = 1, mm = 1e-3;
    steps(xs, -box, box, h, 0);
    ys = xs;
    steps(zs, -box, 0, h, 0);
    if (c.gap > 0) zs.push_back(c.gap * mm);
    steps(zs, h, box, h, c.gap);
    TetMesh mesh = tetsFromPrisms(PrismMesh(grid(xs, ys), zs), {}, 0, 0);
    const size_t T = mesh.tetrahedra();
    TetModel md;
    md.nu.assign(T, 1 / mu0);
    md.magnetization.assign(T, Vec{0, 0, 0});
    std::vector<int> body(T, -1);
    std::vector<uint8_t> kind(T, kNonMagnetic);
    const double m0 = 1.2 / (1.05 * mu0), g = c.gap * mm;
    for (size_t t = 0; t < T; ++t) {
        const Vec x = mesh.centroid(t);
        const double r = std::max(std::abs(x[0]), std::abs(x[1]));
        if (r < 5 * mm && x[2] > g && x[2] < g + 3 * mm) {
            body[t] = 0;
            kind[t] = kMagnet;
            md.nu[t] = 1 / (1.05 * mu0);
            md.magnetization[t] = {m0 * std::sin(c.tilt), 0, -m0 * std::cos(c.tilt)};
            if (c.turned) md.magnetization[t] = times(kTurn, md.magnetization[t]);
        } else if (r < 8 * mm && x[2] > -6 * mm && x[2] < 0) {
            body[t] = 1;
            kind[t] = kSoft;
            md.nu[t] = 1 / (1000 * mu0);
        }
    }
    if (c.turned)
        for (Vec& x : mesh.nodes) x = times(kTurn, x);
    md.mesh = &mesh;
    MagnetoOptions opt;
    opt.tolerance = 1e-10;
    const TetResult r = solveTet(md, opt);
    require(r.converged, "test: the contact model did not converge");
    return tetBodyForces(md, r.B, body, kind, 2);
}

void contacts() {
    std::cout << "a magnet on iron against the limit of a vanishing air gap between them\n";
    for (double tilt : {0.0, pi / 4}) {
        const std::string where = tilt != 0 ? "tilted 45 deg" : "magnetised across";
        const auto f = contactRows({0, tilt}), a = contactRows({1. / 16, tilt}), b = contactRows({1. / 64, tilt});
        Vec limit{};
        for (size_t i = 0; i < 3; ++i) limit[i] = b[0].force[i] + (b[0].force[i] - a[0].force[i]) / 3;
        std::cout << "  " << where << ": magnet (" << f[0].force[0] << ", " << f[0].force[2] << ") N, iron (" << f[1].force[0] << ", " << f[1].force[2]
                  << ") N; vanishing gap: magnet (" << limit[0] << ", " << limit[2] << ") N\n";
        check(imbalance(f, .01) < 1e-10, "rows add up to zero, " + where, imbalance(f, .01), 1e-10);
        const double across = std::abs(f[0].force[2] / limit[2] - 1), limAcross = tilt == 0 ? 5e-2 : .12;
        check(f[0].force[2] < 0 && across < limAcross, "magnet pulled onto the iron: force across against the gap limit, " + where, across, limAcross);
        if (tilt == 0) continue;
        const double along = std::abs(f[0].force[0] / limit[0] - 1);
        check(along < .1, "force along the contact against the gap limit, " + where, along, .1);
        // the model turned in space: the same rows, turned
        const auto r = contactRows({0, tilt, true});
        double worst = 0;
        for (size_t k = 0; k < f.size(); ++k) {
            const Vec want = times(kTurn, f[k].force), wantT = times(kTurn, f[k].torque);
            for (size_t i = 0; i < 3; ++i)
                worst = std::max({worst, std::abs(r[k].force[i] - want[i]) / f[0].scale, std::abs(r[k].torque[i] - wantT[i]) / (.01 * f[0].scale)});
        }
        check(worst < 1e-6, "the model turned in space: the rows turn with it (/ sum |dF|)", worst, 1e-6);
    }
}

// ---- the test machine under load
enum { kRotor, kMagnets, kStator, kCoils, kBodies };
void machineRows(const std::shared_ptr<const BHCurve>& iron, double je, const std::string& label) {
    std::cout << label << ", synchronous currents " << je << " A/m^2\n";
    BandSpec band;
    band.rInner = 10e-3;
    band.rOuter = 10.5e-3;
    band.layers = 4;
    band.sectors = 360;
    SectionMeshOptions so;
    so.maxSize = 2e-3;
    const SectionMesh sm = buildSectionMesh(machineSection(), band, so);
    const int S = band.sectors, sliding = 900;
    const std::vector<double> levels{0, .005, .01};
    std::vector<int> base;
    TriMesh2D section = rotatedSection(sm, 0, &base);
    std::vector<int> stepOf(sm.mesh.nodes.size(), -1), slideAngle(section.nodes.size(), -1);
    for (int j = 0; j < S; ++j) stepOf[size_t(sm.slideStator[size_t(j)])] = (sm.firstStep + j) % S;
    for (size_t n = 0; n < section.nodes.size(); ++n) slideAngle[n] = stepOf[size_t(base[n])];
    const MachineMesh mm = machineMesh(tetsFromPrisms(PrismMesh(section, levels), slideAngle, S, sliding), sliding, {1, 11, 12, 13, 14});

    std::vector<MachineMaterial> mats = materials(1);
    if (iron) {
        mats[0].bh = mats[2].bh = iron;
        for (int k = 0; k < kSlots; ++k) mats[size_t(3 + k)].mur = .999991; // copper's own: still a coil
    }
    MachineModel prisms{&sm, mats, levels};
    prisms.bodies = kBodies;
    prisms.faceBody.assign(mats.size(), -1);
    prisms.faceBody[0] = kRotor;
    prisms.faceBody[10] = prisms.faceBody[11] = kMagnets;
    prisms.faceBody[2] = kStator;
    for (int k = 0; k < kSlots; ++k) prisms.faceBody[size_t(3 + k)] = kCoils;
    MagnetoOptions opt;
    opt.tolerance = 1e-10;
    NewtonOptions nw;
    nw.tolerance = 1e-8;
    QuasiStaticMachine reference(prisms, opt, nw);

    double peak = 0, rotorErr = 0, statorErr = 0, coilErr = 0, ironErr = 0, balance = 0, prismErr = 0;
    for (int st : {0, 30}) {
        const MachineState s = state(st, S, je, pi / 2, 1);
        const TetMesh mesh = rotatedMesh(mm, st);
        const double angle = st * mm.sliding.step();
        const size_t T = mesh.tetrahedra();
        TetModel model;
        model.mesh = &mesh;
        model.nu.assign(T, 1 / mu0);
        model.magnetization.assign(T, Vec{0, 0, 0});
        model.current.assign(T, Vec{0, 0, 0});
        if (iron) model.curve.assign(T, nullptr);
        std::vector<int> body(T, -1);
        std::vector<uint8_t> kind(T, kNonMagnetic);
        for (size_t t = 0; t < T; ++t) {
            const size_t region = size_t(mesh.tetEntity[t] - 1);
            const MachineMaterial& m = mats[region];
            body[t] = prisms.faceBody[region];
            kind[t] = m.br != 0 ? kMagnet : m.mur > 2 ? kSoft : kNonMagnetic;
            model.nu[t] = 1 / (mu0 * m.mur);
            if (m.bh) model.curve[t] = m.bh.get();
            if (m.br != 0) {
                const double m0 = m.br / (mu0 * m.mur), dir = m.magnetAngle + (mm.rotorTet[t] ? angle : 0);
                model.magnetization[t] = {m0 * std::cos(dir), m0 * std::sin(dir), 0};
            }
            if (m.phase >= 0) model.current[t] = {0, 0, m.phaseSign * s.phaseCurrentDensity[size_t(m.phase)]};
        }
        const TetResult r = solveTet(model, opt, nw);
        const auto f = tetBodyForces(model, r.B, body, kind, kBodies);
        const auto p = reference.solve(s).bodyForces;
        const double torque = virtualWorkTorque(model, r.B, radialWeight(mesh, band.rInner, band.rOuter));
        std::cout << "    " << st << " deg: torque " << torque << " N*m; rows (tetrahedra | prisms): rotor iron " << f[kRotor].torque[2] << " | "
                  << p[kRotor].torque[2] << ", magnets " << f[kMagnets].torque[2] << " | " << p[kMagnets].torque[2] << ", stator iron "
                  << f[kStator].torque[2] << " | " << p[kStator].torque[2] << ", coils " << f[kCoils].torque[2] << " | " << p[kCoils].torque[2]
                  << ", boundary " << f[kBodies].torque[2] << '\n';
        double lorentz = 0;
        for (size_t t = 0; t < T; ++t)
            if (body[t] == kCoils) {
                const Vec x = mesh.centroid(t);
                lorentz += mesh.volume(t) * model.current[t][2] * (x[0] * r.B[t][0] + x[1] * r.B[t][1]);
            }
        peak = std::max(peak, std::abs(torque));
        rotorErr = std::max(rotorErr, std::abs(f[kRotor].torque[2] + f[kMagnets].torque[2] - torque));
        statorErr = std::max(statorErr, std::abs(f[kStator].torque[2] + f[kCoils].torque[2] + torque));
        coilErr = std::max(coilErr, std::abs(f[kCoils].torque[2] - lorentz) / std::abs(torque));
        ironErr = std::max(ironErr, std::abs(f[kRotor].torque[2]));
        balance = std::max(balance, imbalance(f, .02));
        for (int b = 0; b < kBodies; ++b) prismErr = std::max(prismErr, std::abs(f[size_t(b)].torque[2] - p[size_t(b)].torque[2]));
        check(r.converged, "the solve converged");
    }
    check(balance < 1e-10, "all rows add up to zero (/ sum |dF|)", balance, 1e-10);
    check(rotorErr < 2e-2 * peak, "rotor rows (iron + magnets) against the torque (/ peak)", rotorErr / peak, 2e-2);
    check(statorErr < 2e-2 * peak, "stator rows (iron + coils) against the torque (/ peak)", statorErr / peak, 2e-2);
    check(coilErr < 1e-10, "coil rows: their Lorentz torque (/ torque)", coilErr, 1e-10);
    check(ironErr < 2e-2 * peak, "rotor iron under the magnets: almost no torque (/ peak)", ironErr / peak, 2e-2);
    check(prismErr < 3e-2 * peak, "every row against the prisms' (/ peak)", prismErr / peak, 3e-2);
}
} // namespace

int main() {
    try {
        stressDerivative();
        contacts();
        machineRows(nullptr, 5e6, "linear test machine");
        machineRows(std::make_shared<const BHCurve>(BHCurve::fromFunction(pureIronB)), 6e7, "saturated test machine");
    } catch (const std::exception& e) {
        std::cout << "  FAIL exception: " << e.what() << '\n';
        ++failures;
    }
    std::cout << (failures ? "FAILED " : "all passed ") << failures << '\n';
    return failures ? 1 : 0;
}
