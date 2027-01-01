#include "tet_force.h"
#include <array>
#include "contact_rows.h"
#include "tet_machine.h"

namespace omfdm::d3 {
namespace {
double dot(const Vec& a, const Vec& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
Vec sub(const Vec& a, const Vec& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
Vec cross(const Vec& a, const Vec& b) { return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; }
constexpr int kFace[4][3] = {{1, 2, 3}, {0, 2, 3}, {0, 1, 3}, {0, 1, 2}}; // opposite of node 0, 1, 2, 3

void add(BodyForce& row, const Vec& f, const Vec& x, const Vec& o) {
    const Vec t = cross(sub(x, o), f);
    for (size_t i = 0; i < 3; ++i) {
        row.force[i] += f[i];
        row.torque[i] += t[i];
    }
    row.scale += std::sqrt(dot(f, f));
}

// Sums rows over the tetrahedra in fixed chunks, added up in order (the same result for any number of threads).
template <class Work> void overTets(size_t T, std::vector<BodyForce>& rows, const Work& work) {
    const size_t chunk = std::max<size_t>(4096, T / 64 + 1);
    const int chunks = int((T + chunk - 1) / chunk);
    std::vector<std::vector<BodyForce>> partial(static_cast<size_t>(chunks), std::vector<BodyForce>(rows.size()));
#pragma omp parallel for schedule(dynamic, 1)
    for (int c = 0; c < chunks; ++c) work(size_t(c) * chunk, std::min(T, size_t(c + 1) * chunk), partial[size_t(c)]);
    for (const auto& part : partial)
        for (size_t s = 0; s < rows.size(); ++s) {
            for (size_t i = 0; i < 3; ++i) {
                rows[s].force[i] += part[s].force[i];
                rows[s].torque[i] += part[s].torque[i];
            }
            rows[s].scale += part[s].scale;
        }
}

// The node that stands for node i: in a sector its master (one node of the whole machine), else i.
size_t representative(const TetMesh& m, size_t i) { return m.sector.count > 0 ? size_t(m.sector.master[i]) : i; }

// The nodes of the exterior faces, without the mesh's flat ends along x, y and z that iron or a magnet reaches.
std::vector<uint8_t> boundaryNodes(const TetMesh& m, const std::vector<int>& tetBody, const std::vector<uint8_t>& kind) {
    Vec lo = m.nodes[0], hi = m.nodes[0];
    for (const Vec& x : m.nodes)
        for (size_t i = 0; i < 3; ++i) {
            lo[i] = std::min(lo[i], x[i]);
            hi[i] = std::max(hi[i], x[i]);
        }
    const double tol = 1e-7 * std::sqrt(dot(sub(hi, lo), sub(hi, lo)));
    const auto end = [&](const std::array<int, 3>& f) { // 2 i the lowest plane across axis i, 2 i + 1 the highest, -1 none
        for (int e = 0; e < 6; ++e) {
            const size_t i = size_t(e) / 2;
            bool on = true;
            for (int v : f) on = on && std::abs(m.nodes[size_t(v)][i] - (e % 2 ? hi[i] : lo[i])) <= tol;
            if (on) return e;
        }
        return -1;
    };
    std::vector<int8_t> plane(m.boundaryFaces.size());
    bool cut[6] = {};
    for (size_t f = 0; f < plane.size(); ++f) {
        const size_t t = size_t(m.boundaryFaceTet[f]);
        plane[f] = int8_t(end(m.boundaryFaces[f]));
        if (plane[f] >= 0 && tetBody[t] >= 0 && kind[t] != kNonMagnetic) cut[plane[f]] = true;
    }
    std::vector<uint8_t> out(m.nodes.size(), 0);
    for (size_t f = 0; f < plane.size(); ++f)
        if (plane[f] < 0 || !cut[plane[f]])
            for (int v : m.boundaryFaces[f]) out[representative(m, size_t(v))] = 1;
    return out;
}

// The triangles between two different bodies: their tetrahedra t1 < t2. In a sector also those on its sides, where t2 comes
// to lie next to t1 once it is turned by `turn` sectors.
struct ContactFace {
    std::array<int, 3> nodes; // of t1
    int t1, t2, turn = 0;
};
std::vector<ContactFace> contactFaces(const TetMesh& m, const std::vector<int>& tetBody) {
    const size_t T = m.tets.size();
    // only faces whose three nodes touch two bodies or more can lie between two
    std::vector<int> first(m.nodes.size(), -1);
    std::vector<uint8_t> shared(m.nodes.size(), 0);
    for (size_t t = 0; t < T; ++t)
        if (tetBody[t] >= 0)
            for (int v : m.tets[t]) {
                if (first[size_t(v)] < 0) first[size_t(v)] = tetBody[t];
                else if (first[size_t(v)] != tetBody[t]) shared[size_t(v)] = 1;
            }
    std::vector<std::pair<std::array<int, 3>, int>> faces;
    for (size_t t = 0; t < T; ++t) {
        if (tetBody[t] < 0) continue;
        for (const auto& k : kFace) {
            std::array<int, 3> f{m.tets[t][size_t(k[0])], m.tets[t][size_t(k[1])], m.tets[t][size_t(k[2])]};
            if (!shared[size_t(f[0])] || !shared[size_t(f[1])] || !shared[size_t(f[2])]) continue;
            std::sort(f.begin(), f.end());
            faces.push_back({f, int(t)});
        }
    }
    std::sort(faces.begin(), faces.end());
    std::vector<ContactFace> out;
    for (size_t i = 0; i + 1 < faces.size(); ++i)
        if (faces[i].first == faces[i + 1].first && tetBody[size_t(faces[i].second)] != tetBody[size_t(faces[i + 1].second)])
            out.push_back({faces[i].first, faces[i].second, faces[i + 1].second});
    for (const TetMesh::JoinedFace& f : m.joinedFaces) {
        const int a = tetBody[size_t(f.tetA)], b = tetBody[size_t(f.tetB)];
        if (a >= 0 && b >= 0 && a != b) out.push_back({f.a, f.tetA, f.tetB, f.turn});
    }
    return out;
}

// A contact's side as its copy some sectors on: turned about z by `angle`, its field times `sign`.
void turnSide(detail::ContactSide& s, double angle, int sign) {
    const double ca = std::cos(angle), sa = std::sin(angle), R[3][3] = {{ca, -sa, 0}, {sa, ca, 0}, {0, 0, 1}};
    s.B = turnedAboutZ(s.B, sign * ca, sign * sa);
    s.H = turnedAboutZ(s.H, sign * ca, sign * sa);
    s.B[2] *= sign;
    s.H[2] *= sign;
    double T[3][3] = {};
    Vec mu{0, 0, 0};
    for (size_t i = 0; i < 3; ++i)
        for (size_t j = 0; j < 3; ++j) {
            mu[i] += R[i][j] * R[i][j] * s.mu[j];
            for (size_t k = 0; k < 3; ++k)
                for (size_t l = 0; l < 3; ++l) T[i][j] += R[i][k] * s.T[k][l] * R[j][l];
        }
    s.mu = mu;
    for (size_t i = 0; i < 3; ++i)
        for (size_t j = 0; j < 3; ++j) s.T[i][j] = T[i][j];
}
} // namespace

std::vector<BodyForce> tetBodyForces(const TetModel& model, const std::vector<Vec>& B, const std::vector<int>& tetBody,
                                     const std::vector<uint8_t>& kind, int bodies, const TetForceOptions& options) {
    require(model.mesh != nullptr, "tetBodyForces: no mesh");
    const TetMesh& m = *model.mesh;
    const size_t T = m.tets.size(), N = m.nodes.size();
    require(bodies >= 0, "Negative body count");
    require(B.size() == T && tetBody.size() == T && kind.size() == T, "tetBodyForces: size mismatch");
    require(!m.tetEdges.empty(), "tetBodyForces: the mesh is not finished");
    const int seeds = bodies + 1;
    const Vec& o = options.torqueCentre;
    const std::vector<uint8_t> boundary = boundaryNodes(m, tetBody, kind);
    const detail::NodeOwners own = detail::contactOwners(
        N, 4, [&](size_t t, size_t k) { return representative(m, size_t(m.tets[t][k])); }, tetBody, kind, bodies, options.owners, false,
        [&](size_t i) { return boundary[i] != 0; });

    // the weights, by the distance along the edges. In a sector they go on across its sides: a node is its master, and a
    // seed stands for its copies in every sector (its row is the sector's share of the force on all of them)
    std::vector<size_t> start(N + 1, 0);
    for (const auto& e : m.edges)
        for (int v : e) ++start[representative(m, size_t(v)) + 1];
    for (size_t i = 0; i < N; ++i) start[i + 1] += start[i];
    std::vector<std::pair<int, double>> next(start[N]);
    {
        std::vector<size_t> at(start.begin(), start.end() - 1);
        for (const auto& e : m.edges) {
            const Vec d = sub(m.nodes[size_t(e[1])], m.nodes[size_t(e[0])]);
            const double len = std::sqrt(dot(d, d));
            const size_t a = representative(m, size_t(e[0])), b = representative(m, size_t(e[1]));
            next[at[a]++] = {int(b), len};
            next[at[b]++] = {int(a), len};
        }
    }
    const detail::SeedWeights weight(
        N, own, seeds, options.weightPower,
        [&](size_t u, const auto& relax) {
            for (size_t k = start[u]; k < start[u + 1]; ++k) relax(size_t(next[k].first), next[k].second);
        },
        [&](size_t i) { return representative(m, i) == i; });

    // every tetrahedron where a weight varies, with its material's stress
    std::vector<BodyForce> out(static_cast<size_t>(seeds));
    overTets(T, out, [&](size_t from, size_t to, std::vector<BodyForce>& acc) {
        for (size_t t = from; t < to; ++t) {
            const auto& v = m.tets[t];
            bool ready = false;
            std::array<Vec, 4> n{}; // V grad l_k: a third of the opposite face's inward area vector
            Vec c{};
            double S[3][3];
            for (int s = 0; s < seeds; ++s) {
                double g[4];
                for (size_t k = 0; k < 4; ++k) g[k] = weight(s, representative(m, size_t(v[k])));
                if (g[1] == g[0] && g[2] == g[0] && g[3] == g[0]) continue;
                if (!ready) {
                    ready = true;
                    const Vec& x0 = m.nodes[size_t(v[0])];
                    const Vec e1 = sub(m.nodes[size_t(v[1])], x0), e2 = sub(m.nodes[size_t(v[2])], x0), e3 = sub(m.nodes[size_t(v[3])], x0);
                    n[1] = cross(e2, e3);
                    n[2] = cross(e3, e1);
                    n[3] = cross(e1, e2);
                    for (size_t i = 0; i < 3; ++i) {
                        for (size_t k = 1; k < 4; ++k) n[k][i] /= 6;
                        n[0][i] = -(n[1][i] + n[2][i] + n[3][i]);
                    }
                    c = m.centroid(t);
                    tetStress(model, t, B[t], S);
                }
                Vec dg{}, f{};
                for (size_t k = 0; k < 4; ++k)
                    for (size_t i = 0; i < 3; ++i) dg[i] += g[k] * n[k][i];
                for (size_t i = 0; i < 3; ++i) f[i] = -(S[i][0] * dg[0] + S[i][1] * dg[1] + S[i][2] * dg[2]);
                add(acc[size_t(s)], f, c, o);
            }
        }
    });

    // the contacts: the force across a vanishing air gap (linear in the position and the shares: the edges' midpoints)
    std::map<std::pair<int, int>, double> area;
    for (const ContactFace& face : contactFaces(m, tetBody)) {
        const size_t t[2] = {size_t(face.t1), size_t(face.t2)};
        const int X = tetBody[t[0]], Y = tetBody[t[1]];
        const Vec x[3] = {m.nodes[size_t(face.nodes[0])], m.nodes[size_t(face.nodes[1])], m.nodes[size_t(face.nodes[2])]};
        Vec n = cross(sub(x[1], x[0]), sub(x[2], x[0]));
        const double twice = std::sqrt(dot(n, n));
        const double side = dot(n, sub(m.centroid(t[0]), x[0])) > 0 ? -1 : 1; // out of X
        for (double& v : n) v *= side / twice;
        area[{X, Y}] += twice / 2;
        area[{Y, X}] += twice / 2;
        if (!options.vanishingGap) continue;
        detail::ContactSide sides[2];
        for (int k : {0, 1}) {
            sides[k].B = B[t[k]];
            Vec nu{};
            sides[k].H = tetH(model, t[k], B[t[k]], &nu);
            for (size_t i = 0; i < 3; ++i) sides[k].mu[i] = 1 / nu[i];
            tetStress(model, t[k], B[t[k]], sides[k].T);
            if (k == 1 && face.turn != 0) turnSide(sides[k], face.turn * m.sector.angle(), m.sector.sign(face.turn));
        }
        for (size_t a = 0; a < 3; ++a) {
            const size_t b = (a + 1) % 3;
            const auto share = [&](int body) { return .5 * (own.share(body, representative(m, size_t(face.nodes[a]))) + own.share(body, representative(m, size_t(face.nodes[b])))); };
            sides[0].share = share(X);
            sides[1].share = share(Y);
            if (!(sides[0].share + sides[1].share > 0)) continue;
            const Vec at{.5 * (x[a][0] + x[b][0]), .5 * (x[a][1] + x[b][1]), .5 * (x[a][2] + x[b][2])};
            detail::addGapTerm(out, X, Y, sides[0], sides[1], n, at, twice / 6, o);
        }
    }

    // bodies of non-magnetic tetrahedra only (coils): the Lorentz force
    std::vector<uint8_t> plain(static_cast<size_t>(bodies), 0), magnetic(static_cast<size_t>(bodies), 0);
    for (size_t t = 0; t < T; ++t)
        if (tetBody[t] >= 0) (kind[t] == kNonMagnetic ? plain : magnetic)[size_t(tetBody[t])] = 1;
    for (int b = 0; b < bodies; ++b) plain[size_t(b)] = plain[size_t(b)] && !magnetic[size_t(b)];
    if (std::none_of(plain.begin(), plain.end(), [](uint8_t v) { return v != 0; })) return out;
    std::vector<BodyForce> lorentz(static_cast<size_t>(bodies));
    if (!model.current.empty() && bodies > 0)
        overTets(T, lorentz, [&](size_t from, size_t to, std::vector<BodyForce>& acc) {
            for (size_t t = from; t < to; ++t) {
                const int b = tetBody[t];
                if (b < 0 || !plain[size_t(b)]) continue;
                Vec f = cross(model.current[t], B[t]);
                const double V = m.volume(t);
                for (double& v : f) v *= V;
                add(acc[size_t(b)], f, m.centroid(t), o);
            }
        });
    detail::takeLorentzRows(out, lorentz, plain, area);
    return out;
}
} // namespace omfdm::d3
