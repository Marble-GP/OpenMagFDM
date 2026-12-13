// Motor bench: a voxelised IPM motor (MagVoxelizer VTI + a parts table) through the
// A-formulation prototype. Used to compare a z-extruded model (tangential A = 0 on the
// top and bottom faces, which is exactly the 2D problem) with a model that has air
// layers above and below the stack (end effect).
//
//   motor_bench <model.vti> <parts.json> [key=value ...]
//
// parts.json: one entry per solid in the STEP order (solid_id = index + 1) with
//   role (stator|rotor|magnet|coil), ang (deg), phase ("A+", "A-", ... for coils).
// Keys: out=DIR  mu_iron=1000  bh=0|1  br=1.27  mur_mag=1.05  je=J[A/m^2]
//       theta_e=0[deg]  tol=1e-8  rgap=27.75[mm]  zlo= zhi= (torque cylinder, mm)
//       caps=0|1 (end caps for a body that is shorter than the model in z)
#include "magneto.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>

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
};

// Pure-iron B(H) of the 2D benchmark (IEEJ-D yaml); inverted to nu(B^2) by table lookup.
struct BhTable {
    std::vector<double> b, nu;   // b ascending
    BhTable() {
        const int n = 4000;
        for (int i = 0; i < n; ++i) {
            const double h = 1e-3 * std::pow(1e9, double(i) / (n - 1));
            const double bh = (h / (40 + 0.52 * h) + mu0 * h) / (1 + std::exp(-0.1 * (h - 40)));
            if (!b.empty() && bh <= b.back()) continue;
            b.push_back(bh);
            nu.push_back(h / bh);
        }
    }
    double at(double b2) const {
        const double v = std::sqrt(b2);
        if (v <= b.front()) return nu.front();
        if (v >= b.back()) return nu.back();
        const size_t k = std::upper_bound(b.begin(), b.end(), v) - b.begin();
        const double t = (v - b[k - 1]) / (b[k] - b[k - 1]);
        return nu[k - 1] + t * (nu[k] - nu[k - 1]);
    }
};

Vec trilinearB(const MagnetoModel& m, const std::vector<Vec>& cellB, const Vec& origin, const Vec& p) {
    double u[3];
    int i0[3];
    for (int a = 0; a < 3; ++a) {
        u[a] = (p[a] - origin[a]) / m.spacing[a] - 0.5;
        u[a] = std::clamp(u[a], 0.0, double(m.cells[a] - 1) - 1e-9);
        i0[a] = int(std::floor(u[a]));
        u[a] -= i0[a];
    }
    Vec out{0, 0, 0};
    for (int c = 0; c < 8; ++c) {
        const int dx = c & 1, dy = (c >> 1) & 1, dz = (c >> 2) & 1;
        const double w = (dx ? u[0] : 1 - u[0]) * (dy ? u[1] : 1 - u[1]) * (dz ? u[2] : 1 - u[2]);
        const size_t n = CubicalComplex::index({i0[0] + dx, i0[1] + dy, i0[2] + dz}, m.cells);
        for (int a = 0; a < 3; ++a) out[a] += w * cellB[n][a];
    }
    return out;
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 3) {
            std::cerr << "usage: motor_bench model.vti parts.json [key=value ...]\n";
            return 2;
        }
        Args args;
        for (int i = 3; i < argc; ++i) {
            const std::string s = argv[i];
            const auto eq = s.find('=');
            require(eq != std::string::npos, "Expected key=value: " + s);
            args.kv[s.substr(0, eq)] = s.substr(eq + 1);
        }
        const auto t0 = std::chrono::steady_clock::now();
        const Grid grid = readGrid(argv[1], 100000000);
        const Json parts = readJson(argv[2]);
        std::cout << "grid " << grid.size[0] << " x " << grid.size[1] << " x " << grid.size[2]
                  << "  spacing[mm] " << grid.spacing[0] * 1e3 << " " << grid.spacing[1] * 1e3 << " "
                  << grid.spacing[2] * 1e3 << "\n";

        const double muIron = args.num("mu_iron", 1000), br = args.num("br", 1.27),
                     murMag = args.num("mur_mag", 1.05), je = args.num("je", 0),
                     thetaE = args.num("theta_e", 0) * kPi / 180, tol = args.num("tol", 1e-8);
        const bool nonlinear = args.num("bh", 0) != 0;
        const double jPhase[3] = {je * std::cos(thetaE), je * std::cos(thetaE - 2 * kPi / 3),
                                  je * std::cos(thetaE + 2 * kPi / 3)};

        const size_t cells = grid.count();
        MagnetoModel model;
        model.cells = grid.size;
        model.spacing = grid.spacing;
        model.nu.assign(cells, 1 / mu0);
        model.magnetization.assign(cells, Vec{0, 0, 0});
        std::vector<Vec> density(cells, Vec{0, 0, 0});
        std::vector<char> iron(cells, 0);
        std::vector<int> group(cells, -1);   // coil group 0..5 = A+ A- B+ B- C+ C-
        for (size_t n = 0; n < cells; ++n) {
            const uint32_t id = grid.solid[n];
            if (!id) continue;
            const auto& part = parts.at(id - 1);
            const std::string role = part.at("role");
            if (role == "stator" || role == "rotor") {
                model.nu[n] = 1 / (mu0 * muIron);
                iron[n] = 1;
            } else if (role == "magnet") {
                model.nu[n] = 1 / (mu0 * murMag);
                const double ang = double(part.at("ang")) * kPi / 180;
                // 4-pole flat magnets: magnetised along the radial direction; the two at
                // 90/270 degrees point outward, the two at 0/180 inward (as in the 2D model).
                const double s = std::abs(std::sin(ang)) > 0.5 ? 1.0 : -1.0;
                const double m0 = br / (mu0 * murMag);
                model.magnetization[n] = {s * m0 * std::cos(ang), s * m0 * std::sin(ang), 0};
            } else if (role == "coil") {
                model.nu[n] = 1 / mu0;
                const std::string ph = part.at("phase");
                const int p = ph[0] - 'A';
                const double sign = ph[1] == '+' ? 1.0 : -1.0;
                density[n] = {0, 0, sign * jPhase[p]};
                group[n] = 2 * p + (sign > 0 ? 0 : 1);
            }
        }
        // Coil closure. The CAD has no end windings, so a coil that ends inside the domain
        // cannot carry a divergence free current. "extend" (default) continues every coil
        // column straight through the air above and below the stack up to the top and bottom
        // faces, where the current leaves (the same as the 2D problem); "project" keeps the
        // coils as modelled and lets the solver remove the divergence of the source by a
        // potential flow through the whole domain (artefact, see V2_ISSUES_3D).
        if (args.str("coil", "extend") == "extend") {
            const size_t layer = size_t(grid.size[0]) * grid.size[1];
            for (size_t col = 0; col < layer; ++col) {
                Vec jc{0, 0, 0};
                int g = -1;
                for (int z = 0; z < grid.size[2]; ++z)
                    if (group[col + layer * z] >= 0) { jc = density[col + layer * z]; g = group[col + layer * z]; break; }
                if (g < 0) continue;
                for (int z = 0; z < grid.size[2]; ++z)
                    if (!grid.solid[col + layer * z]) { density[col + layer * z] = jc; group[col + layer * z] = g; }
            }
        }
        model.current = edgeCurrentFromCellDensity(grid.size, grid.spacing, density);

        MagnetoOptions lin;
        lin.tolerance = tol;
        lin.maxIterations = int(args.num("maxit", 3000));
        {
            const std::string pc = args.str("pc", "hx");
            lin.preconditioner = pc == "jacobi" ? Preconditioner::Jacobi
                               : pc == "sgs"    ? Preconditioner::SymmetricGaussSeidel
                               : pc == "none"   ? Preconditioner::None : Preconditioner::HiptmairXu;
        }
        MagnetoResult result;
        int outer = 0, linIters = 0;
        const auto t1 = std::chrono::steady_clock::now();
        if (nonlinear) {
            const BhTable table;
            NonlinearOptions nl;
            nl.linear = lin;
            nl.nu = [&](size_t cell, double b2) { return iron[cell] ? table.at(b2) : model.nu[cell]; };
            nl.tolerance = args.num("nl_tol", 1e-4);
            nl.maxIterations = int(args.num("nl_max", 200));
            auto r = solveNonlinear(model, nl);
            result = std::move(r.field);
            outer = r.iterations;
            linIters = r.linearIterations;
            std::cout << "nonlinear " << (r.converged ? "converged" : "NOT converged") << ", outer " << outer
                      << ", linear iterations " << linIters << ", change " << r.change << "\n";
            model.nu = r.reluctivity;
        } else {
            result = solveMagnetostatic(model, lin);
            outer = 1;
            linIters = result.iterations;
        }
        const auto t2 = std::chrono::steady_clock::now();
        std::cout << "solve: " << (result.converged ? "converged" : "NOT converged") << ", iterations "
                  << result.iterations << ", residual " << result.relativeResidual << ", unknowns "
                  << result.unknowns << ", energy " << result.energy << " J, div B " << result.divergenceB
                  << ", source div " << result.sourceDivergence << "\n";
        std::cout << "time: read " << std::chrono::duration<double>(t1 - t0).count() << " s, solve "
                  << std::chrono::duration<double>(t2 - t1).count() << " s\n";

        // Torque on the rotor: Maxwell stress on a cylinder in the air gap (plus optional caps).
        const double rg = args.num("rgap", 27.75) * 1e-3;
        const double zLoDomain = grid.origin[2], zHiDomain = grid.origin[2] + grid.size[2] * grid.spacing[2];
        const double zlo = args.num("zlo", zLoDomain * 1e3) * 1e-3, zhi = args.num("zhi", zHiDomain * 1e3) * 1e-3;
        const bool caps = args.num("caps", 0) != 0;
        const int nth = 1440, nz = std::max(8, int(std::lround((zhi - zlo) / grid.spacing[2])) * 2);
        const double dth = 2 * kPi / nth, dz = (zhi - zlo) / nz;
        double torque = 0, radialForceX = 0, radialForceY = 0;
        std::vector<double> torquePerZ(nz, 0.0);
        for (int k = 0; k < nz; ++k) {
            const double z = zlo + (k + 0.5) * dz;
            for (int i = 0; i < nth; ++i) {
                const double th = (i + 0.5) * dth;
                const Vec p{rg * std::cos(th), rg * std::sin(th), z};
                const Vec b = trilinearB(model, result.cellB, grid.origin, p);
                const double br_ = b[0] * std::cos(th) + b[1] * std::sin(th);
                const double bt = -b[0] * std::sin(th) + b[1] * std::cos(th);
                const double dA = rg * dth * dz;
                const double t = rg * br_ * bt / mu0 * dA;
                torque += t;
                torquePerZ[k] += t;
                const double b2 = b[0] * b[0] + b[1] * b[1] + b[2] * b[2];
                const double tr = (br_ * br_ - 0.5 * b2) / mu0 * dA, tt = br_ * bt / mu0 * dA;
                radialForceX += tr * std::cos(th) - tt * std::sin(th);
                radialForceY += tr * std::sin(th) + tt * std::cos(th);
            }
        }
        double capTorque = 0;
        if (caps) {
            const int nr = int(std::lround(rg / grid.spacing[0]) * 2), nphi = nth / 2;
            const double dr = rg / nr;
            for (int side = 0; side < 2; ++side) {
                const double z = side ? zhi : zlo, nzs = side ? 1.0 : -1.0;
                for (int j = 0; j < nr; ++j) {
                    const double r = (j + 0.5) * dr;
                    for (int i = 0; i < nphi; ++i) {
                        const double th = (i + 0.5) * 2 * kPi / nphi;
                        const Vec p{r * std::cos(th), r * std::sin(th), z};
                        const Vec b = trilinearB(model, result.cellB, grid.origin, p);
                        const double bn = b[2] * nzs, b2 = b[0] * b[0] + b[1] * b[1] + b[2] * b[2];
                        const double tx = (bn * b[0]) / mu0, ty = (bn * b[1]) / mu0;
                        (void)b2;
                        capTorque += (p[0] * ty - p[1] * tx) * r * dr * (2 * kPi / nphi);
                    }
                }
            }
            torque += capTorque;
        }
        std::cout << std::setprecision(6) << "torque " << torque << " N*m (cylinder r=" << rg * 1e3
                  << " mm, z " << zlo * 1e3 << ".." << zhi * 1e3 << " mm, caps " << (caps ? "on" : "off")
                  << (caps ? ", cap part " + std::to_string(capTorque) : std::string()) << ")\n";
        std::cout << "torque per length " << torque / (zhi - zlo) << " N*m/m;  net radial force "
                  << radialForceX << ", " << radialForceY << " N\n";

        // Distributed Amperian force on the rotor body (rotor iron + magnets), as in the 2D solver:
        // the body is replaced by the equivalent current curl(M_tot), M_tot = (1/mu0 - nu) B + M0
        // inside the body and 0 outside, and every edge carries the force I_e (e_a x B_e) h_a with B_e
        // the mean of the four cells around the edge.
        {
            const Index n = grid.size;
            std::vector<Vec> mTot(cells, Vec{0, 0, 0});
            for (size_t c = 0; c < cells; ++c) {
                if (!grid.solid[c]) continue;
                const std::string role = parts.at(grid.solid[c] - 1).at("role");
                if (role != "rotor" && role != "magnet") continue;
                for (int a = 0; a < 3; ++a)
                    mTot[c][a] = (1 / mu0 - model.nu[c]) * result.cellB[c][a] + model.magnetization[c][a];
            }
            auto cell = [&](int x, int y, int z) -> long {
                if (x < 0 || y < 0 || z < 0 || x >= n[0] || y >= n[1] || z >= n[2]) return -1;
                return long(CubicalComplex::index({x, y, z}, n));
            };
            double tz = 0, fx = 0, fy = 0, fz = 0;
            for (int a = 0; a < 3; ++a) {
                const int b = (a + 1) % 3, c = (a + 2) % 3;
                Index e{n[0] + 1, n[1] + 1, n[2] + 1};
                e[a] = n[a];
                for (int k = 0; k < e[2]; ++k)
                    for (int j = 0; j < e[1]; ++j)
                        for (int i = 0; i < e[0]; ++i) {
                            const int ip[3] = {i, j, k};
                            long cl[2][2];   // [db][dc] cell at (b-1+db, c-1+dc)
                            bool any = false;
                            for (int db = 0; db < 2; ++db)
                                for (int dc = 0; dc < 2; ++dc) {
                                    int q[3] = {ip[0], ip[1], ip[2]};
                                    q[b] += db - 1;
                                    q[c] += dc - 1;
                                    cl[db][dc] = cell(q[0], q[1], q[2]);
                                    if (cl[db][dc] >= 0 && (mTot[cl[db][dc]][0] != 0 || mTot[cl[db][dc]][1] != 0 || mTot[cl[db][dc]][2] != 0)) any = true;
                                }
                            if (!any) continue;
                            auto M = [&](int db, int dc, int comp) { return cl[db][dc] < 0 ? 0.0 : mTot[cl[db][dc]][comp]; };
                            const double hb = grid.spacing[b], hc = grid.spacing[c], ha = grid.spacing[a];
                            const double cur = hb * ((M(0, 0, b) + M(1, 0, b)) / 2 - (M(0, 1, b) + M(1, 1, b)) / 2) +
                                               hc * ((M(1, 0, c) + M(1, 1, c)) / 2 - (M(0, 0, c) + M(0, 1, c)) / 2);
                            Vec B{0, 0, 0};
                            int cnt = 0;
                            for (int db = 0; db < 2; ++db)
                                for (int dc = 0; dc < 2; ++dc)
                                    if (cl[db][dc] >= 0) {
                                        for (int q = 0; q < 3; ++q) B[q] += result.cellB[cl[db][dc]][q];
                                        ++cnt;
                                    }
                            if (!cnt) continue;
                            for (int q = 0; q < 3; ++q) B[q] /= cnt;
                            // e_a x B
                            Vec F{0, 0, 0};
                            F[b] = -B[c] * (a == 0 ? 0 : 0);   // placeholder, filled below
                            const Vec ea = a == 0 ? Vec{1, 0, 0} : a == 1 ? Vec{0, 1, 0} : Vec{0, 0, 1};
                            F = {ea[1] * B[2] - ea[2] * B[1], ea[2] * B[0] - ea[0] * B[2], ea[0] * B[1] - ea[1] * B[0]};
                            for (int q = 0; q < 3; ++q) F[q] *= cur * ha;
                            const double px = grid.origin[0] + (i + (a == 0 ? .5 : 0)) * grid.spacing[0],
                                         py = grid.origin[1] + (j + (a == 1 ? .5 : 0)) * grid.spacing[1];
                            tz += px * F[1] - py * F[0];
                            fx += F[0]; fy += F[1]; fz += F[2];
                        }
            }
            const double zlen = grid.size[2] * grid.spacing[2];
            std::cout << "torque (Amperian, rotor+magnets) " << tz << " N*m = " << tz / zlen
                      << " N*m/m;  net force " << fx << ", " << fy << ", " << fz << " N\n";
        }

        // Arkkio torque: volume integral over the air cells whose centre lies in the gap annulus,
        // tau = 1/(mu0 (ro - ri)) * sum r B_r B_theta dV. Uses the cell-centred B directly (no interpolation).
        {
            const double ri = args.num("ri", 27.5) * 1e-3, ro = args.num("ro", 28.0) * 1e-3;
            double sum = 0, vol = 0;
            for (int z = 0; z < grid.size[2]; ++z) {
                const double zc = grid.origin[2] + (z + .5) * grid.spacing[2];
                if (zc < zlo || zc > zhi) continue;
                for (int y = 0; y < grid.size[1]; ++y)
                    for (int x = 0; x < grid.size[0]; ++x) {
                        const double xc = grid.origin[0] + (x + .5) * grid.spacing[0],
                                     yc = grid.origin[1] + (y + .5) * grid.spacing[1];
                        const double r = std::hypot(xc, yc);
                        if (r < ri || r > ro) continue;
                        const size_t n = CubicalComplex::index({x, y, z}, grid.size);
                        if (grid.solid[n]) continue;
                        const Vec& b = result.cellB[n];
                        const double c = xc / r, sn = yc / r;
                        const double dV = grid.spacing[0] * grid.spacing[1] * grid.spacing[2];
                        sum += r * (b[0] * c + b[1] * sn) * (-b[0] * sn + b[1] * c) * dV;
                        vol += dV;
                    }
            }
            const double arkkio = sum / (mu0 * (ro - ri));
            std::cout << "torque (Arkkio, annulus " << ri * 1e3 << ".." << ro * 1e3 << " mm) " << arkkio
                      << " N*m  = " << arkkio / (zhi - zlo) << " N*m/m;  annulus volume ratio "
                      << vol / (3.14159265358979 * (ro * ro - ri * ri) * (zhi - zlo)) << "\n";
        }

        // Phase-group mean A_z (z edges), for flux-linkage comparisons: mean over each group's cells.
        {
            const auto& az = result.a[2];
            const Index ne{grid.size[0] + 1, grid.size[1] + 1, grid.size[2]};
            double sum[6] = {0}, cnt[6] = {0};
            for (int z = 0; z < grid.size[2]; ++z)
                for (int y = 0; y < grid.size[1]; ++y)
                    for (int x = 0; x < grid.size[0]; ++x) {
                        const size_t n = CubicalComplex::index({x, y, z}, grid.size);
                        const int g = group[n];
                        if (g < 0) continue;
                        double v = 0;
                        for (int dy = 0; dy < 2; ++dy)
                            for (int dx = 0; dx < 2; ++dx)
                                v += az[CubicalComplex::index({x + dx, y + dy, z}, ne)];
                        sum[g] += v / 4 / grid.spacing[2];
                        cnt[g] += 1;
                    }
            const char* names[6] = {"A+", "A-", "B+", "B-", "C+", "C-"};
            std::cout << "mean Az per group [Wb/m]:";
            for (int g = 0; g < 6; ++g) std::cout << " " << names[g] << "=" << (cnt[g] ? sum[g] / cnt[g] : 0.0);
            std::cout << "\n";
        }

        const std::string out = args.str("out");
        if (!out.empty()) {
            fs::create_directories(out);
            std::ofstream gap(fs::path(out) / "gap_B.csv");
            gap << "theta_deg,Br,Bt,Bz\n" << std::setprecision(9);
            const double zmid = 0.5 * (zlo + zhi);
            for (int i = 0; i < 720; ++i) {
                const double th = (i + 0.5) * 2 * kPi / 720;
                const Vec b = trilinearB(model, result.cellB, grid.origin, {rg * std::cos(th), rg * std::sin(th), zmid});
                gap << th * 180 / kPi << "," << b[0] * std::cos(th) + b[1] * std::sin(th) << ","
                    << -b[0] * std::sin(th) + b[1] * std::cos(th) << "," << b[2] << "\n";
            }
            // z profile of the radial gap flux density at the centre of the pole at 90 degrees
            // and of the torque per slice.
            std::ofstream zp(fs::path(out) / "z_profile.csv");
            zp << "z_mm,Br_pole90,Bz_pole90,torque_per_length\n" << std::setprecision(9);
            for (int k = 0; k < nz; ++k) {
                const double z = zlo + (k + 0.5) * dz;
                const Vec b = trilinearB(model, result.cellB, grid.origin, {0.0, rg, z});
                zp << z * 1e3 << "," << b[1] << "," << b[2] << "," << torquePerZ[k] / dz << "\n";
            }
        }
        return result.converged ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 2;
    }
}
