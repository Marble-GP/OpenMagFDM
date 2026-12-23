// Gates for the forces on bodies that touch each other and the boundary (contactVirtualWork in force.h): the material
// stress against the derivative of the energy under a deformation (linear, B-H curve, laminated, magnet), a magnet on
// iron (beside it in the section and on top of it along z, magnetised across the contact and tilted) against the
// limit of a vanishing air gap between them, the balance of all bodies, the rotor and stator rows against Arkkio
// (bodies in contact: rotor iron and magnets, stator iron and coils; the coils' rows their Lorentz torque, the iron
// core under the magnets almost free of torque), bodies in air against partitionVirtualWork, a stator whose outer
// circle is the boundary, saturated iron, and the axial force of a rotor shifted along z.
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

// prismStress against d/ds [e(B_s) det F_s] at s = 0, F_s = I + s G, B_s = F_s B / det F_s (and M0 likewise for a
// magnet, e = e_law(B) - M0 . B), by a central difference.
void stressDerivative() {
    std::cout << "material stress against the derivative of the energy under a deformation\n";
    const BHCurve iron = BHCurve::fromFunction(pureIronB);
    std::mt19937 gen(7);
    std::uniform_real_distribution<double> u(-1, 1);
    struct Law {
        std::string name;
        double nu = 1 / mu0, nuZ = 0;
        const BHCurve *curve = nullptr, *curveZ = nullptr;
        Vec m0{0, 0, 0};
        double b = 1.2; // |B| [T]
    };
    const std::vector<Law> laws = {
        {"air", 1 / mu0},
        {"linear iron", 1 / (1000 * mu0)},
        {"B-H curve below the knee", 1 / mu0, 0, &iron, nullptr, {0, 0, 0}, 1.2},
        {"B-H curve, saturated", 1 / mu0, 0, &iron, nullptr, {0, 0, 0}, 2.1},
        {"laminated, linear", 1 / (900 * mu0), 1 / (20 * mu0)},
        {"laminated, B-H curves", 1 / mu0, 0, &iron, &iron, {0, 0, 0}, 1.6},
        {"magnet", 1 / (1.05 * mu0), 0, nullptr, nullptr, {6e5, -4e5, 2e5}, 1.1},
    };
    for (const Law& law : laws) {
        PrismModel pm;
        pm.nu = {law.nu};
        if (law.nuZ > 0) pm.nuZ = {law.nuZ};
        if (law.curve) pm.curve = {law.curve};
        if (law.curveZ) {
            pm.curveZ = {law.curveZ};
            if (!law.curve) pm.curve = {nullptr};
        }
        if (law.m0[0] != 0 || law.m0[1] != 0 || law.m0[2] != 0) pm.magnetization = {law.m0};
        const bool lam = law.nuZ > 0 || law.curveZ;
        auto energy = [&](const Vec& B, const Vec& M) {
            double e = 0;
            const double bxy = std::hypot(B[0], B[1]), b = std::sqrt(dotv(B, B));
            if (lam) {
                e += law.curve ? law.curve->energy(bxy) : .5 * law.nu * bxy * bxy;
                e += law.curveZ ? law.curveZ->energy(std::abs(B[2])) : .5 * law.nuZ * B[2] * B[2];
            } else {
                e += law.curve ? law.curve->energy(b) : .5 * law.nu * b * b;
            }
            return e - dotv(M, B);
        };
        double worst = 0;
        for (int trial = 0; trial < 5; ++trial) {
            Vec B{u(gen), u(gen), u(gen)};
            const double n = std::sqrt(dotv(B, B));
            for (double& x : B) x *= law.b / n;
            double G[3][3];
            for (auto& row : G)
                for (double& x : row) x = u(gen);
            double T[3][3];
            prismStress(pm, 0, B, T);
            double analytic = 0;
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) analytic += T[i][j] * G[i][j];
            auto deformed = [&](double s) {
                double F[3][3];
                for (int i = 0; i < 3; ++i)
                    for (int j = 0; j < 3; ++j) F[i][j] = (i == j ? 1 : 0) + s * G[i][j];
                const double det = F[0][0] * (F[1][1] * F[2][2] - F[1][2] * F[2][1]) - F[0][1] * (F[1][0] * F[2][2] - F[1][2] * F[2][0]) +
                                   F[0][2] * (F[1][0] * F[2][1] - F[1][1] * F[2][0]);
                Vec Bs{}, Ms{};
                for (int i = 0; i < 3; ++i)
                    for (int j = 0; j < 3; ++j) {
                        Bs[size_t(i)] += F[i][j] * B[size_t(j)] / det;
                        Ms[size_t(i)] += F[i][j] * law.m0[size_t(j)] / det;
                    }
                return energy(Bs, Ms) * det;
            };
            const double s = 1e-6, numeric = (deformed(s) - deformed(-s)) / (2 * s);
            double scale = 0;
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) scale += std::abs(T[i][j] * G[i][j]);
            const double error = std::abs(analytic - numeric) / scale;
            worst = std::isfinite(error) ? std::max(worst, error) : INFINITY; // std::max would drop a NaN
        }
        check(worst < 1e-6, "T : G equals d/ds e(B_s) det F_s, " + law.name + " (/ sum |T_ij G_ij|)", worst, 1e-6);
    }
}

struct Bench {
    SectionMesh sm;
    int S = 0;
    bool box = true;
};
Bench bench(bool box) {
    BandSpec band;
    band.rInner = 10e-3;
    band.rOuter = 10.5e-3;
    band.layers = 4;
    band.sectors = 360;
    SectionMeshOptions so;
    so.maxSize = 2e-3;
    return {buildSectionMesh(machineSection(box), band, so), band.sectors, box};
}
// face index of the boxed layout in this bench
int face(const Bench& b, int boxed) { return b.box || boxed < 9 ? boxed : boxed - 1; }
std::vector<MachineMaterial> benchMaterials(const Bench& b, double stackEnd) {
    std::vector<MachineMaterial> m = materials(stackEnd);
    if (!b.box) m.erase(m.begin() + 9);
    return m;
}
// bodies: 0 rotor iron, 1 magnets, 2 stator iron, 3 coils
enum { kRotor, kMagnets, kStator, kCoils, kBodies };
void assignBodies(const Bench& b, MachineModel& model) {
    model.bodies = kBodies;
    model.faceBody.assign(model.materials.size(), -1);
    model.faceBody[size_t(face(b, 0))] = kRotor;
    model.faceBody[size_t(face(b, 10))] = model.faceBody[size_t(face(b, 11))] = kMagnets;
    model.faceBody[size_t(face(b, 2))] = kStator;
    for (int k = 0; k < kSlots; ++k) model.faceBody[size_t(face(b, 3 + k))] = kCoils;
}
// largest |sum of all rows| of force and torque against the sum of |dF| of all rows
double imbalance(const std::vector<BodyForce>& rows) {
    Vec f{}, t{};
    double scale = 0;
    for (const auto& r : rows) {
        for (int i = 0; i < 3; ++i) {
            f[size_t(i)] += r.force[size_t(i)];
            t[size_t(i)] += r.torque[size_t(i)];
        }
        scale += r.scale;
    }
    return std::max(std::sqrt(dotv(f, f)), std::sqrt(dotv(t, t)) / 0.02) / scale;
}

// The rotor (iron + magnets, in contact) and the stator (iron + coils, in contact) against Arkkio at a few rotor
// positions under load; the rigid-rotor virtual work alongside.
double loadedRows(const Bench& b, const std::shared_ptr<const BHCurve>& iron, double je, const std::string& label) {
    std::cout << label << ", synchronous currents " << je << " A/m^2\n";
    MachineModel model{&b.sm, benchMaterials(b, 1), {0, .005, .01}};
    model.virtualWork = true;
    if (iron) {
        model.materials[size_t(face(b, 0))].bh = model.materials[size_t(face(b, 2))].bh = iron;
        // copper's own mu_r: the coils' rows stay their Lorentz torque
        for (int k = 0; k < kSlots; ++k) model.materials[size_t(face(b, 3 + k))].mur = .999991;
    }
    assignBodies(b, model);
    MagnetoOptions opt;
    opt.tolerance = 1e-11;
    NewtonOptions nw;
    nw.tolerance = 1e-9;
    QuasiStaticMachine m(model, opt, nw);
    double rotorErr = 0, statorErr = 0, rigidErr = 0, balance = 0, peak = 0, statorTorque = 0, coilErr = 0, rotorIron = 0;
    for (int st : {0, 20, 40}) {
        const MachineSolution r = m.solve(state(st, b.S, je, pi / 2, 1));
        const auto& f = r.bodyForces;
        const double rotor = f[kRotor].torque[2] + f[kMagnets].torque[2], stator = f[kStator].torque[2] + f[kCoils].torque[2];
        const double arkkio = r.torque.total;
        std::cout << "    " << st << " deg: Arkkio " << arkkio << " N*m; rows: rotor iron " << f[kRotor].torque[2] << ", magnets "
                  << f[kMagnets].torque[2] << ", stator iron " << f[kStator].torque[2] << ", coils " << f[kCoils].torque[2] << ", other "
                  << f[kBodies].torque[2] << ", boundary " << f[kBodies + 1].torque[2] << "; rigid rotor " << r.virtualWork[0].torque[2] << "\n";
        { // the coils' row is their Lorentz torque int r x (J x B) dV (J along z)
            const auto& mesh = m.mesh();
            const size_t T = mesh.sectionTriangles();
            const MachineState now = state(st, b.S, je, pi / 2, 1);
            double lorentz = 0;
            auto coil = [&](size_t p) {
                for (int k = 0; k < kSlots; ++k)
                    if (mesh.section.region[p % T] == face(b, 3 + k)) return true;
                return false;
            };
            forEachQuadraturePoint(mesh, m.field().a, coil, [&](size_t p, const Vec& x, double w, const Vec& B) {
                const auto& mat = model.materials[size_t(mesh.section.region[p % T])];
                lorentz += w * mat.phaseSign * now.phaseCurrentDensity[size_t(mat.phase)] * (x[0] * B[0] + x[1] * B[1]);
            });
            coilErr = std::max(coilErr, std::abs(f[kCoils].torque[2] - lorentz) / std::abs(arkkio));
        }
        peak = std::max(peak, std::abs(arkkio));
        rotorErr = std::max(rotorErr, std::abs(rotor - arkkio));
        statorErr = std::max(statorErr, std::abs(stator + arkkio));
        rigidErr = std::max(rigidErr, std::abs(rotor - r.virtualWork[0].torque[2]));
        rotorIron = std::max(rotorIron, std::abs(f[kRotor].torque[2]));
        balance = std::max(balance, imbalance(f));
        if (st == 0) statorTorque = f[kStator].torque[2];
    }
    check(balance < 1e-10, "all rows add up to zero (/ sum |dF|)", balance, 1e-10);
    check(rotorErr < 1e-2 * peak, "rotor rows (iron + magnets) against Arkkio (/ peak)", rotorErr / peak, 1e-2);
    check(statorErr < 1e-2 * peak, "stator rows (iron + coils) against -Arkkio (/ peak)", statorErr / peak, 1e-2);
    check(rigidErr < 1e-2 * peak, "rotor rows against the rigid-rotor virtual work (/ peak)", rigidErr / peak, 1e-2);
    check(coilErr < 1e-10, "coil rows: their Lorentz torque (/ Arkkio)", coilErr, 1e-10);
    // A smooth iron core under the magnets: across the vanishing gap only B_n H_t, with H_t that of the iron (mu_r
    // 1000): the magnets take the torque (the equal shares of the magnetised bodies gave the core 5 % with the gap term)
    check(rotorIron < 1e-2 * peak, "rotor iron under the magnets: almost no torque (/ peak)", rotorIron / peak, 1e-2);
    return statorTorque;
}

// Bodies surrounded by air (coils as air, rotor iron and magnets as one body): the same as partitionVirtualWork.
void freeBodies(const Bench& b) {
    std::cout << "bodies in air against partitionVirtualWork (magnets only, coils as air)\n";
    MachineModel model{&b.sm, benchMaterials(b, 1), {0, .005, .01}};
    for (int k = 0; k < kSlots; ++k) model.materials[size_t(face(b, 3 + k))].phase = -1;
    model.bodies = 2;
    model.faceBody.assign(model.materials.size(), -1);
    model.faceBody[size_t(face(b, 0))] = model.faceBody[size_t(face(b, 10))] = model.faceBody[size_t(face(b, 11))] = 0;
    model.faceBody[size_t(face(b, 2))] = 1;
    QuasiStaticMachine m(model);
    const MachineSolution r = m.solve(state(10, b.S, 0, 0, 1));
    const PrismMesh& mesh = m.mesh();
    const size_t T = mesh.sectionTriangles();
    std::vector<int> cls(mesh.prisms(), 0);
    for (size_t p = 0; p < cls.size(); ++p) {
        const int fc = mesh.section.region[p % T];
        if (fc == face(b, 0) || fc == face(b, 10) || fc == face(b, 11)) cls[p] = 2;
        if (fc == face(b, 2)) cls[p] = 3;
    }
    const auto old = partitionVirtualWork(mesh, m.field().a, cls, 2);
    double worst = 0;
    for (int k = 0; k < 2; ++k)
        for (int i = 0; i < 3; ++i)
            worst = std::max({worst, std::abs(r.bodyForces[size_t(k)].force[size_t(i)] - old[size_t(k)].force[size_t(i)]) / old[size_t(k)].scale,
                              std::abs(r.bodyForces[size_t(k)].torque[size_t(i)] - old[size_t(k)].torque[size_t(i)]) / (0.02 * old[size_t(k)].scale)});
    std::cout << "    rotor torque " << r.bodyForces[0].torque[2] << " (partitionVirtualWork " << old[0].torque[2] << "), stator "
              << r.bodyForces[1].torque[2] << " (" << old[1].torque[2] << ")\n";
    check(worst < 1e-10, "rotor and stator equal partitionVirtualWork (/ sum |dF|)", worst, 1e-10);
}

// A rotor shifted along z by 1 mm against the stator (magnets only, air layers above and below, the end planes
// boundary): the axial force pulls it back; unshifted it vanishes. The coils, without current, either as air or as
// Extended coil sides that run through the air layers to the end planes: the end planes stay boundary (no iron or
// magnet reaches them), so the rotor's force is the same.
void axialForce(const Bench& b) {
    std::cout << "axial force of a rotor shifted along z (magnets only, air layers)\n";
    // symmetric about z = 0, so the centred rotor's axial force is rounding
    // Fine enough in z that the coil bodies of the third variant (which reshape the weight field near the
    // end planes) change the rotor's force by well under 1 % (2 % on the 15-level mesh this used to be).
    std::vector<double> levels;
    for (double z : {0.0, .001, .002, .003, .004, .0045, .005, .0055, .006, .0065, .007, .008, .009, .010, .012, .014, .017, .02}) {
        levels.push_back(z);
        if (z > 0) levels.insert(levels.begin(), -z);
    }
    const char* name[3] = {"centred", "shifted +1 mm", "shifted +1 mm, coil sides to the end planes"};
    double fz[3] = {0, 0, 0}, scale = 0, statorFz = 0;
    for (int v = 0; v < 3; ++v) {
        MachineModel model{&b.sm, benchMaterials(b, .005), levels};
        if (v < 2)
            for (int k = 0; k < kSlots; ++k) model.materials[size_t(face(b, 3 + k))].phase = -1;
        else
            for (int k = 0; k < kSlots; ++k) model.materials[size_t(face(b, 3 + k))].z0 = -1, model.materials[size_t(face(b, 3 + k))].z1 = 1;
        if (v > 0)
            for (int fc : {face(b, 0), face(b, 10), face(b, 11)}) {
                model.materials[size_t(fc)].z0 = -.004;
                model.materials[size_t(fc)].z1 = .006;
            }
        assignBodies(b, model);
        QuasiStaticMachine m(model);
        const MachineSolution r = m.solve(state(10, b.S, 0, 0, 1));
        const auto& f = r.bodyForces;
        fz[v] = f[kRotor].force[2] + f[kMagnets].force[2];
        if (v == 2) statorFz = f[kStator].force[2];
        scale = std::max(scale, f[kRotor].scale + f[kMagnets].scale);
        std::cout << "    " << name[v] << ": rotor F_z " << fz[v] << " N, stator F_z " << f[kStator].force[2] << " N, coils " << f[kCoils].force[2]
                  << " N, boundary " << f[kBodies + 1].force[2] << " N\n";
        check(imbalance(f) < 1e-10, std::string("all rows add up to zero, ") + name[v], imbalance(f), 1e-10);
    }
    check(std::abs(fz[0]) < 1e-9 * scale, "centred rotor: no axial force (/ sum |dF|)", std::abs(fz[0]) / scale, 1e-9);
    check(fz[1] < 0 && std::abs(fz[1]) > 100 * std::abs(fz[0]), "shifted rotor: pulled back (F_z < 0, 100 x the centred value)", fz[1]);
    check(std::abs(fz[2] / fz[1] - 1) < 1e-2, "the same with coil sides reaching the end planes", std::abs(fz[2] / fz[1] - 1), 1e-2);
    // the coils carry no current: no force (their Lorentz force), the stator iron takes the reaction to the rotor's pull
    check(std::abs(statorFz + fz[2]) < 1e-3 * std::abs(fz[2]), "coil sides to the end planes: the stator iron's F_z balances the rotor's",
          std::abs(statorFz + fz[2]) / std::abs(fz[2]), 1e-3);
}

// ---- contacts: a magnet on iron against the same magnet a thin air gap away
// A structured section: the cells between the x and y lines, each split along an alternating diagonal.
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
    double h = 1;          // cell size [mm]
    double gap = 0;        // [mm]
    bool axial = false;    // the magnet on top of the iron along z (else beside it in the section, z-invariant)
    double tilt = 0;       // magnetisation: towards the iron, tilted by this angle [rad]
    ContactOwners owners = ContactOwners::LowPermeability;
    bool vanishingGap = true;
};
// The magnet (body 0, 12 x 4 mm, Br 1.2 T, mu_r 1.05) on the iron (body 1, 24 x 10 mm, mu_r 1000) in a box of air
// (+-30 mm, A = 0 on its sides), z-invariant; axial: a 10 x 10 x 3 mm magnet on a 16 x 16 x 6 mm iron block, the box
// +-15 mm in all directions (A x n = 0 on the ends too). Returns the rows (magnet, iron, boundary).
std::vector<BodyForce> contactRows(const Contact& c) {
    std::vector<double> xs, ys, zs;
    const double box = c.axial ? 15 : 30;
    steps(xs, -box, box, c.h, 0);
    if (c.axial) {
        steps(ys, -box, box, c.h, 0);
        steps(zs, -box, 0, c.h, 0);
        if (c.gap > 0) zs.push_back(c.gap * 1e-3);
        steps(zs, c.h, box, c.h, c.gap);
    } else {
        steps(ys, -box, 0, c.h, 0);
        if (c.gap > 0) ys.push_back(c.gap * 1e-3);
        steps(ys, c.h, box, c.h, c.gap);
        zs = {0, .01};
    }
    const PrismMesh mesh(grid(xs, ys), zs);
    const size_t T = mesh.sectionTriangles(), P = mesh.prisms();
    PrismModel md;
    md.mesh = &mesh;
    md.dirichletEnds = true;
    md.nu.assign(P, 1 / mu0);
    md.magnetization.assign(P, Vec{0, 0, 0});
    std::vector<int> body(P, -1);
    std::vector<uint8_t> kind(P, kNonMagnetic);
    const double m0 = 1.2 / (1.05 * mu0), g = c.gap * 1e-3, mm = 1e-3;
    for (size_t p = 0; p < P; ++p) {
        const Vec x = mesh.centroid(p);
        // the coordinate across the contact (towards the magnet) and the two along it
        const double u = c.axial ? x[2] : x[1], s = x[0], t = c.axial ? x[1] : 0;
        const double wm = c.axial ? 5 * mm : 6 * mm, wi = c.axial ? 8 * mm : 12 * mm, hm = c.axial ? 3 * mm : 4 * mm, hi = c.axial ? 6 * mm : 10 * mm;
        if (std::abs(s) < wm && std::abs(t) < wm && u > g && u < g + hm) {
            body[p] = 0;
            kind[p] = kMagnet;
            md.nu[p] = 1 / (1.05 * mu0);
            const double across = -m0 * std::cos(c.tilt), along = m0 * std::sin(c.tilt);
            md.magnetization[p] = c.axial ? Vec{along, 0, across} : Vec{along, across, 0};
        } else if (std::abs(s) < wi && std::abs(t) < wi && u > -hi && u < 0) {
            body[p] = 1;
            kind[p] = kSoft;
            md.nu[p] = 1 / (1000 * mu0);
        }
    }
    (void)T;
    MagnetoOptions opt;
    opt.tolerance = 1e-10;
    const PrismResult r = solvePrism(md, opt);
    ContactVirtualWorkOptions vo;
    vo.wallEnds = c.axial;
    vo.owners = c.owners;
    vo.vanishingGap = c.vanishingGap;
    vo.stress = [&md](size_t p, const Vec& B, double S[3][3]) { prismStress(md, p, B, S); };
    vo.intensity = [&md](size_t p, const Vec& B, double nu[2]) { return prismH(md, p, B, nu); };
    return contactVirtualWork(mesh, r.a, body, kind, 2, vo);
}

// The vanishing gap's force on the magnet: the gap model a few gaps down to h / 64, extrapolated linearly to no gap
// (the force grows like 1 - 2 gap / thickness as the gap closes).
std::vector<BodyForce> gapLimit(const Contact& c) {
    Contact a = c, b = c;
    a.gap = c.h / 16;
    b.gap = c.h / 64;
    const auto fa = contactRows(a), fb = contactRows(b);
    std::vector<BodyForce> out = fb;
    for (size_t k = 0; k < out.size(); ++k)
        for (size_t i = 0; i < 3; ++i) out[k].force[i] = fb[k].force[i] + (fb[k].force[i] - fa[k].force[i]) / 3;
    return out;
}

void contacts() {
    std::cout << "a magnet on iron against the limit of a vanishing air gap between them\n";
    auto show = [](const std::string& what, const std::vector<BodyForce>& f, int a) {
        std::cout << "    " << what << ": magnet (" << f[0].force[0] << ", " << f[0].force[size_t(a)] << ") N, iron (" << f[1].force[0] << ", "
                  << f[1].force[size_t(a)] << ") N\n";
    };
    for (bool axial : {false, true})
        for (double tilt : {0.0, pi / 4}) {
            const int a = axial ? 2 : 1; // the axis across the contact
            const std::string where = std::string(axial ? "along z" : "in the section") + (tilt != 0 ? ", tilted 45 deg" : "");
            std::cout << "  " << where << '\n';
            Contact c;
            c.axial = axial;
            c.tilt = tilt;
            c.h = axial ? 1 : .25;
            const auto f = contactRows(c), ref = gapLimit(c);
            show("contact, h " + std::to_string(c.h) + " mm", f, a);
            show("vanishing gap", ref, a);
            Contact old = c;
            old.owners = ContactOwners::Magnetised;
            show("old: equal shares + gap term", contactRows(old), a);
            old.vanishingGap = false;
            show("old: equal shares alone", contactRows(old), a);
            check(imbalance(f) < 1e-10, "rows add up to zero, " + where, imbalance(f), 1e-10);
            const double across = std::abs(f[0].force[size_t(a)] / ref[0].force[size_t(a)] - 1);
            // the tilted magnet's charged sides meet the iron at the corners of the contact: slower convergence
            const double limAcross = tilt == 0 ? (axial ? 5e-2 : 2.5e-2) : (axial ? .12 : 8e-2);
            check(f[0].force[size_t(a)] < 0 && across < limAcross, "magnet pulled onto the iron: force across against the gap limit, " + where, across,
                  limAcross);
            if (tilt != 0) {
                const double along = std::abs(f[0].force[0] / ref[0].force[0] - 1), limAlong = axial ? .1 : 3e-2;
                check(along < limAlong, "force along the contact against the gap limit, " + where, along, limAlong);
            }
            if (!axial && tilt == 0) { // O(h): half the error at half the cell size
                Contact coarse = c;
                coarse.h = 2 * c.h;
                const double fc = contactRows(coarse)[0].force[1], rc = gapLimit(coarse)[0].force[1];
                const double ratio = std::abs(f[0].force[1] - ref[0].force[1]) / std::abs(fc - rc);
                std::cout << "    h " << coarse.h << " mm: contact " << fc << " N, vanishing gap " << rc << " N\n";
                check(ratio < .7, "error against the gap limit falls with h (h / 2 against h)", ratio, .7);
            }
        }
}
} // namespace

int main() {
    try {
        stressDerivative();
        contacts();
        const Bench boxed = bench(true), walled = bench(false);
        std::cout << "machine section: " << boxed.sm.mesh.nodes.size() << " nodes; without the box " << walled.sm.mesh.nodes.size() << " nodes\n";
        const double inBox = loadedRows(boxed, nullptr, 5e6, "linear test machine in air");
        const double onWall = loadedRows(walled, nullptr, 5e6, "linear test machine, stator on the boundary");
        check(std::abs(onWall / inBox - 1) < 2e-2, "stator iron torque on the boundary against the stator in air", std::abs(onWall / inBox - 1), 2e-2);
        const auto iron = std::make_shared<const BHCurve>(BHCurve::fromFunction(pureIronB));
        loadedRows(boxed, iron, 6e7, "saturated test machine in air");
        freeBodies(boxed);
        axialForce(boxed);
    } catch (const std::exception& e) {
        std::cout << "  FAIL exception: " << e.what() << '\n';
        ++failures;
    }
    std::cout << (failures ? "FAILED " : "all passed ") << failures << '\n';
    return failures ? 1 : 0;
}
