#ifndef OPENMAGFDM_CONTACT_FORCE_H
#define OPENMAGFDM_CONTACT_FORCE_H

// Contact virtual work on the FDM pixel grid (the FDM form of the FEM's
// contactForces): every body gets the virtual work of its own rigid motion,
// whether it touches other bodies, a side or a periodic seam or not.
//
// A weight g_X moves with body X: 1 on its pixels, 0 on the other solids and
// on the free side pixels, and in between in the air (see the weights in
// contactVirtualWork). The force is
//   F_X = -integral T grad g_X dV = -sum over faces (g_X(b) - g_X(a)) L T n_ab,
// a face of length L between pixels a and b with unit normal n_ab from a to b.
// g changes only across faces in the air, on a body's surface or between two
// bodies, so every face that counts lies in air or in a vanishing air gap at a
// material interface: its traction is the air stress of
//   B_gap = B_n n + mu0 H_t t,
// B_n and H_t being continuous. H_t is the face flux of the solver itself,
// nu_face (dA/dn) - M_t,face, with the solver's face nu (mean of nu, the
// harmonic mean of mu) and face magnetisation (the central difference of M is
// the difference of face means), so it is the discrete H_t the equations
// balance. B_n is the mean of the two pixels' B along the face normal.
//
// All weights add up to one at every pixel, so the rows, the other bodies and
// the sides balance exactly, and a lone body feels nothing from itself.
//
// A body of non-magnetic pixels only (a coil) gets its Lorentz force instead,
// the sum of J x B over its pixels, and the rest of its virtual work goes to
// the magnetic bodies it touches (as the 2D FEM and the 3D solver): the face
// tractions between a coil and iron are a small difference of large iron
// stresses, and the slot coils of a test machine came out 30 % off. Coils that
// touch no magnetic body keep their Lorentz force only.
//
// Where g changes matters on a pixel grid. A face on the staircase surface of
// a permeable body carries a large traction that swings from face to face at
// the corners; it cancels only when the whole surface is weighted alike (a
// body alone, or a contact). So the air pixels touching a body (its skin) move
// with it, and g changes only in the air between the skins. The air weights
// are inverse distances to the fourth power: then grad g vanishes at every
// skin, also those of other bodies, and far bodies do not reach into the gap
// of a machine. (Without skins, with the first power, the rotor of a test
// machine got 20 times its torque from its surface faces; with them the
// torque agrees with Arkkio in the air gap to 0.1 % and with the Amperian
// group row to about 1 %.)

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef _MSC_VER
#pragma float_control(precise, on, push)
#endif

namespace openmagfdm::detail {

// Normalized storage as AmperianGrid: rows = y/theta, columns = x/r.
struct ContactGrid {
    bool polar = false;
    double h1 = 1.0, h2 = 1.0, rStart = 0.0, thetaOffset = 0.0;
    bool periodic1 = false, periodic2 = false;
    bool anti1 = false, anti2 = false;
    // Air weights (see the top). Kept options of the study, off by default:
    // power 1 and no skin (the former 2D FEM form) put g's change on the body
    // surfaces; geodesic distances (paths through the air only) and the blend
    // of the two nearest sets only (plateau: d1/(d1+d2) below which the nearest
    // takes all) changed nothing once the skins were in.
    double power = 4.0;
    bool skin = true;
    bool geodesic = false;
    int blend = 0;
    double plateau = 0.25;
    // The side runs through the centres of its pixels (a Dirichlet row, or a
    // mirrored Neumann side): faces along it are half inside the domain.
    // Index 0/1: the low/high side of direction 1 (x, r) or 2 (y, theta).
    bool half1[2] = {false, false}, half2[2] = {false, false};
};

struct ContactInput {
    // Field of one solved state (rows x cols, normalized): Az, 1/mu, the
    // source magnetisation (global x/y components) and B (Bx, By or the local
    // Br, Btheta in polar coordinates).
    Eigen::MatrixXd az, nu, mx, my, b1, b2;
    Eigen::MatrixXd jz; // current density of the pixels (the Lorentz rows)
    // Per pixel (row-major y * cols + x): configured material (-1: none, e.g.
    // an anti-aliased shade) and whether the pixel is a solid (a current, a
    // magnetisation or mu != mu0), and a magnetic one (the last two).
    std::vector<int> material;
    std::vector<char> solid, magnetic;
    std::vector<char> calcForce; // per material
};

struct ContactLoad { double fx = 0.0, fy = 0.0, torque = 0.0; };

struct ContactCluster {
    std::vector<int> materials; // sorted configured materials of the cluster
    bool force = false;         // has a calc_force material
    int pixels = 0;
    ContactLoad load;           // sum of its bodies (valid when force)
};

struct ContactResult {
    std::vector<ContactLoad> body;       // per material (valid for calc_force ones)
    std::vector<ContactCluster> clusters;
};

inline ContactResult contactVirtualWork(const ContactInput& in, const ContactGrid& g) {
    constexpr double kMu0 = 4.0e-7 * 3.14159265358979323846;
    const int rows = static_cast<int>(in.az.rows()), cols = static_cast<int>(in.az.cols());
    const int N = rows * cols;
    const int nMat = static_cast<int>(in.calcForce.size());
    if (rows < 2 || cols < 2 || !(g.h1 > 0) || !(g.h2 > 0)
        || (g.polar && (g.rStart < 0 || g.periodic1))
        || (g.anti1 && !g.periodic1) || (g.anti2 && !g.periodic2))
        throw std::invalid_argument("Invalid contact force grid");
    for (const auto* m : {&in.az, &in.nu, &in.mx, &in.my, &in.b1, &in.b2, &in.jz}) {
        if (m->rows() != rows || m->cols() != cols)
            throw std::invalid_argument("Invalid contact force arrays");
        const double* v = m->data();
        for (int k = 0; k < N; ++k)
            if (!std::isfinite(v[k])) throw std::invalid_argument("Invalid contact force arrays: the field is not finite");
    }
    if ((int)in.material.size() != N || (int)in.solid.size() != N || (int)in.magnetic.size() != N)
        throw std::invalid_argument("Invalid contact force pixel maps");
    ContactResult out;
    out.body.assign(nMat, ContactLoad{});
    auto at = [cols](int y, int x) { return y * cols + x; };
    // Neighbour (y + dy, x + dx) across periodic sides: index, or -1 off the grid.
    auto neighbour = [&](int y, int x, int dy, int dx) {
        x += dx; y += dy;
        if (x < 0 || x >= cols) { if (!g.periodic1) return -1; x = (x + cols) % cols; }
        if (y < 0 || y >= rows) { if (!g.periodic2) return -1; y = (y + rows) % rows; }
        return at(y, x);
    };

    // Contact clusters: 8-connected solids (periodic sides wrapped), numbered
    // in order of their first pixel.
    std::vector<int> parent(N);
    for (int k = 0; k < N; ++k) parent[k] = k;
    auto find = [&](int i) { while (parent[i] != i) { parent[i] = parent[parent[i]]; i = parent[i]; } return i; };
    for (int y = 0; y < rows; ++y) for (int x = 0; x < cols; ++x) {
        const int k = at(y, x);
        if (!in.solid[k]) continue;
        for (int dy = 0; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx) {
            if (dy == 0 && dx <= 0) continue;
            const int n = neighbour(y, x, dy, dx);
            if (n < 0 || !in.solid[n]) continue;
            const int ra = find(k), rb = find(n);
            if (ra != rb) parent[std::max(ra, rb)] = std::min(ra, rb);
        }
    }
    std::vector<int> cluster(N, -1);
    {
        std::map<int, int> idOf;
        for (int k = 0; k < N; ++k) {
            if (!in.solid[k]) continue;
            const auto ins = idOf.emplace(find(k), (int)out.clusters.size());
            if (ins.second) out.clusters.emplace_back();
            cluster[k] = ins.first->second;
            auto& cl = out.clusters[cluster[k]];
            ++cl.pixels;
            if (in.material[k] >= 0 && in.material[k] < nMat) cl.materials.push_back(in.material[k]);
        }
    }
    const int nC = (int)out.clusters.size();
    bool anyForce = false;
    for (auto& cl : out.clusters) {
        std::sort(cl.materials.begin(), cl.materials.end());
        cl.materials.erase(std::unique(cl.materials.begin(), cl.materials.end()), cl.materials.end());
        for (int m : cl.materials) cl.force = cl.force || in.calcForce[m] != 0;
        anyForce = anyForce || cl.force;
    }
    // Nothing to move: the distance fields of the other clusters are not needed.
    if (nC == 0 || !anyForce) return out;

    // Body of each solid pixel: its material; a solid without one (an
    // anti-aliased shade) joins the body it touches (breadth first, in pixel
    // order), else the other solids (nMat).
    std::vector<int> body(N, -1), queue;
    for (int k = 0; k < N; ++k)
        if (in.solid[k] && in.material[k] >= 0 && in.material[k] < nMat) { body[k] = in.material[k]; queue.push_back(k); }
    for (size_t q = 0; q < queue.size(); ++q) {
        const int k = queue[q], y = k / cols, x = k % cols;
        for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx) {
            const int n = neighbour(y, x, dy, dx);
            if (n >= 0 && in.solid[n] && body[n] < 0) { body[n] = body[k]; queue.push_back(n); }
        }
    }
    for (int k = 0; k < N; ++k) if (in.solid[k] && body[k] < 0) body[k] = nMat;
    // Pieces (body, cluster) of the clusters with a calc_force material, in
    // order of their first pixel; the other clusters enter only as a whole.
    std::map<std::pair<int,int>, int> pieceOf;
    std::vector<int> pieceBody, pieceCluster, piece(N, -1);
    for (int k = 0; k < N; ++k) {
        if (!in.solid[k] || !out.clusters[cluster[k]].force) continue;
        const auto ins = pieceOf.emplace(std::make_pair(body[k], cluster[k]), (int)pieceBody.size());
        if (ins.second) { pieceBody.push_back(body[k]); pieceCluster.push_back(cluster[k]); }
        piece[k] = ins.first->second;
    }
    const int K = (int)pieceBody.size();
    // Free side pixels (no solid) belong to the sides; a side pixel of a
    // solid moves with it. The polar axis is no side.
    std::vector<char> wall(N, 0);
    bool anyWall = false;
    for (int y = 0; y < rows; ++y) for (int x = 0; x < cols; ++x) {
        const bool side1 = !g.periodic1 && ((x == 0 && !(g.polar && g.rStart <= 1e-12)) || x == cols - 1);
        const bool side2 = !g.periodic2 && (y == 0 || y == rows - 1);
        const int k = at(y, x);
        if ((side1 || side2) && !in.solid[k]) { wall[k] = 1; anyWall = true; }
    }

    // Graph distance on the 8-neighbour pixel graph (forward/backward
    // chamfer sweeps until nothing changes: the exact shortest paths, the
    // same for any thread count).
    auto radius = [&](int x) { return g.rStart + x * g.h1; };
    std::vector<double> stepT(cols), stepD(cols);
    for (int x = 0; x < cols; ++x) {
        const double tangential = g.polar ? std::max(radius(x), 0.5 * g.h1) * g.h2 : g.h2;
        stepT[x] = tangential;
        const double mid = g.polar ? std::max(radius(x) + 0.5 * g.h1, 0.5 * g.h1) * g.h2 : g.h2;
        stepD[x] = std::hypot(g.h1, mid); // between columns x and x + 1
    }
    const double inf = std::numeric_limits<double>::infinity();
    // One sweep of the pixel rows, up (dir 1) or down (-1): the shortest path
    // through the row before and along the row (old: a buffer of one row).
    auto sweepRows = [&](std::vector<double>& d, int dir, std::vector<double>& old) {
        bool changed = false;
        const int last = cols - 1;
        for (int i = 0; i < rows; ++i) {
            const int y = dir > 0 ? i : rows - 1 - i;
            double* c = d.data() + (size_t)y * cols;
            std::memcpy(old.data(), c, sizeof(double) * cols);
            int before = y - dir;
            if (before < 0 || before >= rows) before = g.periodic2 ? (before + rows) % rows : -1;
            if (before >= 0) {
                const double* p = d.data() + (size_t)before * cols;
                const double *t = stepT.data(), *s = stepD.data();
                auto lower = [](double a, double b) { return a < b ? a : b; };
                for (int x = 0; x < cols; ++x) c[x] = lower(p[x] + t[x], c[x]);
                for (int x = 1; x < cols; ++x) c[x] = lower(p[x - 1] + s[x - 1], c[x]);
                for (int x = 0; x < last; ++x) c[x] = lower(p[x + 1] + s[x], c[x]);
                if (g.periodic1) {
                    c[0] = lower(p[last] + s[last], c[0]);
                    c[last] = lower(p[0] + s[last], c[last]);
                }
            }
            double carry = !g.periodic1 ? inf : dir > 0 ? c[last] : c[0];
            for (int j = 0; j < cols; ++j) {
                const int x = dir > 0 ? j : last - j;
                carry += g.h1;
                if (carry < c[x]) c[x] = carry;
                else carry = c[x];
            }
            changed = changed || std::memcmp(old.data(), c, sizeof(double) * cols) != 0;
        }
        return changed;
    };
    auto distance = [&](const std::vector<int>& seeds, std::vector<double>& d) {
        d.assign(N, inf);
        for (int k : seeds) d[k] = 0.0;
        if (!g.geodesic) {
            std::vector<double> old(cols);
            for (int sweep = 0; sweep < 1000; ++sweep) {
                const bool up = sweepRows(d, 1, old), down = sweepRows(d, -1, old);
                if (!up && !down) break;
            }
            return;
        }
        for (int sweep = 0; sweep < 1000; ++sweep) {
            bool changed = false;
            auto relax = [&](int k, int n, double w) {
                if (in.solid[k]) return;
                if (n >= 0 && d[n] + w < d[k]) { d[k] = d[n] + w; changed = true; }
            };
            for (int y = 0; y < rows; ++y) for (int x = 0; x < cols; ++x) {
                const int k = at(y, x);
                relax(k, neighbour(y, x, 0, -1), g.h1);
                relax(k, neighbour(y, x, -1, 0), stepT[x]);
                if (x > 0 || g.periodic1) relax(k, neighbour(y, x, -1, -1), stepD[x > 0 ? x - 1 : cols - 1]);
                if (x < cols - 1 || g.periodic1) relax(k, neighbour(y, x, -1, 1), stepD[x]);
            }
            for (int y = rows - 1; y >= 0; --y) for (int x = cols - 1; x >= 0; --x) {
                const int k = at(y, x);
                relax(k, neighbour(y, x, 0, 1), g.h1);
                relax(k, neighbour(y, x, 1, 0), stepT[x]);
                if (x < cols - 1 || g.periodic1) relax(k, neighbour(y, x, 1, 1), stepD[x]);
                if (x > 0 || g.periodic1) relax(k, neighbour(y, x, 1, -1), stepD[x > 0 ? x - 1 : cols - 1]);
            }
            if (!changed) break;
        }
    };
    // A skin pixel (distance 0) of several sets is shared equally: 1/d is capped.
    const double dFloor = 1e-6 * std::min(g.h1, g.polar ? g.h2 * std::max(g.rStart, g.h1) : g.h2);
    auto inv = [&](double d) {
        d = std::max(d, dFloor);
        if (g.power == 4.0) { const double q = 1.0 / (d * d); return q * q; }
        return g.power == 1.0 ? 1.0 / d : std::pow(d, -g.power);
    };
    // Seeds of the clusters, of the pieces and of the sides: the pixels of
    // the set and its skin, the air pixels that touch them (8 neighbours).
    std::vector<std::vector<int>> clusterSeeds(nC), pieceSeeds(K);
    std::vector<int> wallSeeds;
    for (int k = 0; k < N; ++k) {
        if (wall[k]) wallSeeds.push_back(k);
        if (!in.solid[k]) continue;
        auto seed = [&](int p) {
            clusterSeeds[cluster[k]].push_back(p);
            if (piece[k] >= 0) pieceSeeds[piece[k]].push_back(p);
        };
        seed(k);
        if (!g.skin) continue;
        const int y = k / cols, x = k % cols;
        for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx) {
            const int n = neighbour(y, x, dy, dx);
            if (n >= 0 && !in.solid[n]) seed(n);
        }
    }
    // Pass 1: per free pixel the sum of w(d) over all sets of solids, every
    // cluster in order and the sides last (a batch of fields at a time: the
    // same sum for any thread count and whatever the marking of the clusters).
    std::vector<double> total(N, 0.0);
    // Blend 1: the two nearest sets per pixel (cluster c, the sides nC).
    const size_t nBlend = g.blend == 1 ? (size_t)N : 0;
    std::vector<double> d1(nBlend, inf), d2(nBlend, inf);
    std::vector<int> e1(nBlend, -1), e2(nBlend, -1);
    auto offer = [&](int p, double d, int e) {
        if (e == e1[p]) { d1[p] = std::min(d1[p], d); return; }
        if (e == e2[p]) { d2[p] = std::min(d2[p], d); if (d2[p] < d1[p]) { std::swap(d1[p], d2[p]); std::swap(e1[p], e2[p]); } return; }
        if (d < d1[p]) { d2[p] = d1[p]; e2[p] = e1[p]; d1[p] = d; e1[p] = e; }
        else if (d < d2[p]) { d2[p] = d; e2[p] = e; }
    };
    int threads = 1;
#ifdef _OPENMP
    threads = std::max(1, omp_get_max_threads());
#endif
    {
        std::vector<std::vector<double>> field(threads);
        const int sets = nC + 1;
        for (int first = 0; first < sets; first += threads) {
            const int n = std::min(threads, sets - first);
            #pragma omp parallel for schedule(dynamic, 1)
            for (int i = 0; i < n; ++i) {
                const int c = first + i;
                if (c == nC) {
                    if (anyWall) distance(wallSeeds, field[i]);
                    else field[i].assign(N, inf);
                } else {
                    distance(clusterSeeds[c], field[i]);
                }
            }
            // per pixel the sets in order
            #pragma omp parallel for schedule(static)
            for (int p = 0; p < N; ++p)
                for (int i = 0; i < n; ++i) {
                    if (field[i][p] == inf) continue;
                    total[p] += inv(field[i][p]);
                    if (g.blend == 1) offer(p, field[i][p], first + i);
                }
        }
    }

    // Face tractions T n_ab of the vanishing gap (global x/y), with the face
    // length and centre. dir 0: b = (y, x + 1), dir 1: b = (y + 1, x).
    struct Face { bool valid; double tx, ty, L, cx, cy; };
    auto face = [&](int y, int x, int dir) -> Face {
        const int yb = dir ? y + 1 : y, xb = dir ? x : x + 1;
        const bool wrap = dir ? yb >= rows : xb >= cols;
        if (wrap && !(dir ? g.periodic2 : g.periodic1)) return {false, 0, 0, 0, 0, 0};
        const int yy = yb % rows, xx = xb % cols;
        const double s = wrap && (dir ? g.anti2 : g.anti1) ? -1.0 : 1.0;
        const double nuF = 0.5 * (in.nu(y, x) + in.nu(yy, xx));
        const double dA = s * in.az(yy, xx) - in.az(y, x);
        double bn, ht, tn, tt;
        if (!g.polar) {
            if (dir == 0) { // n = +x: B_t = By = -dA/dx, H_y
                bn = 0.5 * (in.b1(y, x) + s * in.b1(yy, xx));
                ht = nuF * (-dA / g.h1) - 0.5 * (in.my(y, x) + s * in.my(yy, xx));
            } else {        // n = +y: Bx = dA/dy, H_x
                bn = 0.5 * (in.b2(y, x) + s * in.b2(yy, xx));
                ht = nuF * (dA / g.h2) - 0.5 * (in.mx(y, x) + s * in.mx(yy, xx));
            }
            tn = 0.5 / kMu0 * (bn * bn - kMu0 * kMu0 * ht * ht);
            tt = bn * ht;
            if (dir == 0) return {true, tn, tt, g.h2, (x + 0.5) * g.h1, y * g.h2};
            return {true, tt, tn, g.h1, x * g.h1, (y + 0.5) * g.h2};
        }
        auto local = [&](int yi, int xi, double& mr, double& mt) {
            const double th = g.thetaOffset + yi * g.h2, c = std::cos(th), sn = std::sin(th);
            mr = in.mx(yi, xi) * c + in.my(yi, xi) * sn;
            mt = -in.mx(yi, xi) * sn + in.my(yi, xi) * c;
        };
        double mra, mta, mrb, mtb;
        local(y, x, mra, mta);
        local(yy, xx, mrb, mtb);
        const double ra = radius(x), rb = radius(xx);
        double tr, tth, th, L, rc;
        if (dir == 0) { // n = e_r(theta_y): B_t = Btheta = -dA/dr, H_theta
            const double rf = ra + 0.5 * g.h1;
            bn = ra > 1e-10 ? 0.5 * (in.b1(y, x) + in.b1(yy, xx)) : in.b1(yy, xx);
            ht = nuF * (-dA / g.h1) - (ra * mta + rb * mtb) / (2.0 * rf);
            tn = 0.5 / kMu0 * (bn * bn - kMu0 * kMu0 * ht * ht);
            tr = tn; tth = bn * ht;
            th = g.thetaOffset + y * g.h2; L = rf * g.h2; rc = rf;
        } else {        // n = e_theta(theta_y+1/2): B_t = Br = dA/(r dtheta), H_r
            if (ra <= 1e-10) return {false, 0, 0, 0, 0, 0};
            bn = 0.5 * (in.b2(y, x) + s * in.b2(yy, xx));
            ht = nuF * (dA / (ra * g.h2)) - 0.5 * (mra + s * mrb);
            tn = 0.5 / kMu0 * (bn * bn - kMu0 * kMu0 * ht * ht);
            tr = bn * ht; tth = tn;
            th = g.thetaOffset + (y + 0.5) * g.h2; L = g.h1; rc = ra;
        }
        const double c = std::cos(th), sn = std::sin(th);
        return {true, tr * c - tth * sn, tr * sn + tth * c, L, rc * c, rc * sn};
    };
    // Pass 2, one cluster with a calc_force material at a time: its distance
    // field and those of its pieces, the weights of the pieces in their place,
    // F_k = -sum (w_k(b) - w_k(a)) L t and the torque about the origin c x dF
    // (per row in pixel order, then the rows in order: the same for any
    // thread count). On a free pixel the clusters and the sides share by
    // g_C = w(d_C) / total, w(d) = d^-power, and a cluster shares g_C among its
    // pieces the same way; a skin shared by several sets is shared equally.
    // Memory: the fields of one cluster at a time.
    std::vector<ContactLoad> pieceLoad(K);
    for (int c = 0; c < nC; ++c) {
        if (!out.clusters[c].force) continue;
        std::vector<int> pk; // the pieces of c
        for (int k = 0; k < K; ++k) if (pieceCluster[k] == c) pk.push_back(k);
        const int P = (int)pk.size();
        std::vector<std::vector<double>> w(P + 1); // w[P]: the distance of the cluster
        if (P == 1) w[0].assign(N, 0.0);
        #pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i <= P; ++i) {
            if (i == P) distance(clusterSeeds[c], w[P]);
            else if (P > 1) distance(pieceSeeds[pk[i]], w[i]);
        }
        // Weights in place of the distances.
        #pragma omp parallel for schedule(static)
        for (int p = 0; p < N; ++p) {
            if (in.solid[p] || wall[p]) {
                for (int i = 0; i < P; ++i) w[i][p] = piece[p] == pk[i] ? 1.0 : 0.0;
                continue;
            }
            const double wc = w[P][p] == inf ? 0.0 : inv(w[P][p]);
            // a sole contributor gets exactly 1 (x / x need not be 1 under /fp:fast)
            double gc = wc == 0.0 ? 0.0 : wc == total[p] ? 1.0 : wc / total[p];
            if (g.blend == 1) {
                double h = 1.0;
                if (e2[p] >= 0) {
                    const double t = d1[p] + d2[p] > 0.0 ? d1[p] / (d1[p] + d2[p]) : 0.5;
                    if (t > g.plateau) {
                        const double u = std::min(1.0, (t - g.plateau) / (0.5 - g.plateau));
                        h = 1.0 - 0.5 * u * u * (3.0 - 2.0 * u);
                    }
                }
                gc = c == e1[p] ? h : c == e2[p] ? 1.0 - h : 0.0;
            }
            if (P == 1) { w[0][p] = gc; continue; }
            double sum = 0.0;
            for (int i = 0; i < P; ++i) { w[i][p] = w[i][p] == inf ? 0.0 : inv(w[i][p]); sum += w[i][p]; }
            for (int i = 0; i < P; ++i)
                w[i][p] = sum > 0.0 ? gc * (w[i][p] == sum ? 1.0 : w[i][p] / sum) : 0.0;
        }
        std::vector<double> rowSum((size_t)rows * P * 3, 0.0);
        #pragma omp parallel for schedule(static)
        for (int y = 0; y < rows; ++y) {
            double* acc = &rowSum[(size_t)y * P * 3];
            for (int x = 0; x < cols; ++x) {
                const int a = at(y, x);
                for (int dir = 0; dir < 2; ++dir) {
                    const int b = neighbour(y, x, dir, 1 - dir);
                    if (b < 0) continue;
                    bool varies = false;
                    for (int i = 0; i < P && !varies; ++i) varies = w[i][a] != w[i][b];
                    if (!varies) continue;
                    Face f = face(y, x, dir);
                    if (!f.valid) continue;
                    // A face along a side whose pixels are half cells: its inner half.
                    const int along = dir ? x : y, last = dir ? cols - 1 : rows - 1;
                    const bool* half = dir ? g.half1 : g.half2;
                    if ((along == 0 && half[0]) || (along == last && half[1])) {
                        f.L *= 0.5;
                        const double inward = along == 0 ? 0.25 : -0.25;
                        if (!g.polar) {
                            if (dir) f.cx += inward * g.h1; else f.cy += inward * g.h2;
                        } else {
                            const double r = std::hypot(f.cx, f.cy), th = std::atan2(f.cy, f.cx);
                            const double r2 = dir ? r + inward * g.h1 : r, th2 = dir ? th : th + inward * g.h2;
                            f.cx = r2 * std::cos(th2); f.cy = r2 * std::sin(th2);
                        }
                    }
                    for (int i = 0; i < P; ++i) {
                        const double dg = w[i][b] - w[i][a];
                        if (dg == 0.0) continue;
                        const double fx = -dg * f.L * f.tx, fy = -dg * f.L * f.ty;
                        acc[3*i] += fx; acc[3*i + 1] += fy; acc[3*i + 2] += f.cx * fy - f.cy * fx;
                    }
                }
            }
        }
        for (int y = 0; y < rows; ++y)
            for (int i = 0; i < P; ++i) {
                const double* acc = &rowSum[((size_t)y * P + i) * 3];
                ContactLoad& l = pieceLoad[pk[i]];
                l.fx += acc[0]; l.fy += acc[1]; l.torque += acc[2];
            }
    }
    // Plain pieces (non-magnetic pixels only; an anti-aliased shade counts as
    // the material it joined): the Lorentz force of their currents. The rest
    // of their virtual work goes to the magnetic pieces they touch, by contact
    // length; else (touching at a corner, or through another coil) to those of
    // their cluster, by contact length with its plain pieces, else in equal
    // shares: the sum of a cluster with a magnetic piece stays its virtual work.
    std::vector<char> plain(K, 1);
    for (int k = 0; k < N; ++k)
        if (piece[k] >= 0 && in.magnetic[k] && (in.material[k] >= 0 || pieceBody[piece[k]] == nMat)) plain[piece[k]] = 0;
    if (std::find(plain.begin(), plain.end(), 1) != plain.end()) {
        std::vector<ContactLoad> lorentz(K);
        std::map<std::pair<int,int>, double> contact; // length between a plain and a magnetic piece
        for (int y = 0; y < rows; ++y) for (int x = 0; x < cols; ++x) {
            const int a = at(y, x);
            if (piece[a] < 0) continue;
            for (int dir = 0; dir < 2; ++dir) {
                const int b = neighbour(y, x, dir, 1 - dir);
                if (b < 0 || piece[b] < 0 || plain[piece[a]] == plain[piece[b]]) continue;
                const double length = dir ? g.h1 : (g.polar ? radius(x) + 0.5 * g.h1 : 1.0) * g.h2;
                contact[plain[piece[a]] ? std::make_pair(piece[a], piece[b]) : std::make_pair(piece[b], piece[a])] += length;
            }
            const double j = in.jz(y, x);
            if (!plain[piece[a]] || j == 0.0) continue;
            // the cell of the pixel (half of it on a side through its centre)
            double area = (g.polar ? radius(x) : 1.0) * g.h1 * g.h2;
            if ((x == 0 && g.half1[0]) || (x == cols - 1 && g.half1[1])) area *= 0.5;
            if ((y == 0 && g.half2[0]) || (y == rows - 1 && g.half2[1])) area *= 0.5;
            ContactLoad& l = lorentz[piece[a]];
            const double f1 = -j * in.b2(y, x) * area, f2 = j * in.b1(y, x) * area;
            if (g.polar) {
                const double th = g.thetaOffset + y * g.h2, c = std::cos(th), s = std::sin(th);
                l.fx += f1 * c - f2 * s; l.fy += f1 * s + f2 * c; l.torque += radius(x) * f2;
            } else {
                l.fx += f1; l.fy += f2; l.torque += x * g.h1 * f2 - y * g.h2 * f1;
            }
        }
        std::vector<double> plainContact(K, 0.0), share(K);
        for (const auto& kv : contact) plainContact[kv.first.second] += kv.second;
        for (int k = 0; k < K; ++k) {
            if (!plain[k]) continue;
            const double dx = pieceLoad[k].fx - lorentz[k].fx, dy = pieceLoad[k].fy - lorentz[k].fy,
                         dt = pieceLoad[k].torque - lorentz[k].torque;
            double sum = 0.0;
            for (int rule = 0; rule < 3 && !(sum > 0.0); ++rule)
                for (int j = 0; j < K; ++j) {
                    share[j] = 0.0;
                    if (plain[j] || pieceCluster[j] != pieceCluster[k]) continue;
                    if (rule == 0) { const auto it = contact.find({k, j}); share[j] = it == contact.end() ? 0.0 : it->second; }
                    else share[j] = rule == 1 ? plainContact[j] : 1.0;
                    sum += share[j];
                }
            for (int j = 0; j < K && sum > 0.0; ++j) {
                if (share[j] == 0.0) continue;
                const double s = share[j] / sum;
                pieceLoad[j].fx += s * dx; pieceLoad[j].fy += s * dy; pieceLoad[j].torque += s * dt;
            }
            pieceLoad[k] = lorentz[k];
        }
    }
    for (int k = 0; k < K; ++k) {
        for (ContactLoad* l : {pieceBody[k] < nMat ? &out.body[pieceBody[k]] : nullptr, &out.clusters[pieceCluster[k]].load}) {
            if (!l) continue;
            l->fx += pieceLoad[k].fx; l->fy += pieceLoad[k].fy; l->torque += pieceLoad[k].torque;
        }
    }
    return out;
}

} // namespace openmagfdm::detail
#ifdef _MSC_VER
#pragma float_control(pop)
#endif
#endif
