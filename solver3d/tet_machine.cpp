#include "tet_machine.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>

namespace omfdm::d3 {
namespace {
constexpr double kPi = 3.14159265358979323846;
double dot(const Vec& a, const Vec& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
Vec sub(const Vec& a, const Vec& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
Vec cross(const Vec& a, const Vec& b) { return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; }

// Barycentric gradients and volume of a tetrahedron.
void gradients(const TetMesh& m, size_t t, std::array<Vec, 4>& g, double& volume) {
    const auto& v = m.tets[t];
    const Vec& x0 = m.nodes[size_t(v[0])];
    const Vec e1 = sub(m.nodes[size_t(v[1])], x0), e2 = sub(m.nodes[size_t(v[2])], x0), e3 = sub(m.nodes[size_t(v[3])], x0);
    const Vec c23 = cross(e2, e3), c31 = cross(e3, e1), c12 = cross(e1, e2);
    const double det = dot(e1, c23);
    volume = det / 6;
    for (int a = 0; a < 3; ++a) {
        g[1][size_t(a)] = c23[size_t(a)] / det;
        g[2][size_t(a)] = c31[size_t(a)] / det;
        g[3][size_t(a)] = c12[size_t(a)] / det;
        g[0][size_t(a)] = -(g[1][size_t(a)] + g[2][size_t(a)] + g[3][size_t(a)]);
    }
}

std::array<int, 3> sorted3(std::array<int, 3> f) {
    std::sort(f.begin(), f.end());
    return f;
}

struct UnionFind {
    std::vector<int> parent;
    explicit UnionFind(size_t n) : parent(n) { std::iota(parent.begin(), parent.end(), 0); }
    int root(int i) {
        while (parent[size_t(i)] != i) i = parent[size_t(i)] = parent[size_t(parent[size_t(i)])];
        return i;
    }
    void join(int a, int b) {
        a = root(a);
        b = root(b);
        if (a != b) parent[size_t(std::max(a, b))] = std::min(a, b);
    }
};
} // namespace

double SlidingSurface::cylinderRadius() const {
    if (profile.empty()) return 0;
    const double r = profile[0].a[0];
    for (const ProfileSegment& s : profile)
        for (const ProfilePoint& p : {s.a, s.b})
            if (std::abs(p[0] - r) > 1e-6 * r) return 0;
    return r;
}

MachineMesh machineMesh(TetMesh mesh, int slidingGroup, const std::vector<int>& rotorGroups) {
    require(!mesh.tetEdges.empty(), "machineMesh: the mesh is not finished");
    const size_t T = mesh.tets.size(), N = mesh.nodes.size();
    MachineMesh out;
    SlidingSurface& s = out.sliding;
    for (size_t f = 0; f < mesh.faces.size(); ++f) {
        const auto& g = mesh.groupsOfFace(f);
        if (std::find(g.begin(), g.end(), slidingGroup) != g.end()) s.faces.push_back(int(f));
    }
    require(!s.faces.empty(), "The mesh has no sliding surface (no triangles in its surface group)");

    // rings: the sliding nodes grouped by (z, distance from the axis)
    Vec lo = mesh.nodes[0], hi = mesh.nodes[0];
    for (const auto& x : mesh.nodes)
        for (size_t a = 0; a < 3; ++a) { lo[a] = std::min(lo[a], x[a]); hi[a] = std::max(hi[a], x[a]); }
    const double size = std::sqrt(dot(sub(hi, lo), sub(hi, lo))), tol = 1e-7 * size;
    std::vector<int> nodes;
    std::vector<uint8_t> on(N, 0);
    for (int f : s.faces)
        for (int v : mesh.faces[size_t(f)])
            if (!on[size_t(v)]) { on[size_t(v)] = 1; nodes.push_back(v); }
    struct P { double z, rho, theta; int node; };
    std::vector<P> p;
    for (int v : nodes) {
        const Vec& x = mesh.nodes[size_t(v)];
        p.push_back({x[2], std::hypot(x[0], x[1]), std::atan2(x[1], x[0]), v});
    }
    std::sort(p.begin(), p.end(), [](const P& a, const P& b) { return a.z < b.z || (a.z == b.z && a.rho < b.rho); });
    std::vector<std::vector<P>> rings;
    for (size_t i = 0; i < p.size();) {
        size_t j = i + 1;
        while (j < p.size() && p[j].z - p[j - 1].z <= tol) ++j;
        std::vector<P> level(p.begin() + std::ptrdiff_t(i), p.begin() + std::ptrdiff_t(j));
        std::sort(level.begin(), level.end(), [](const P& a, const P& b) { return a.rho < b.rho; });
        for (size_t a = 0; a < level.size();) {
            size_t b = a + 1;
            while (b < level.size() && level[b].rho - level[b - 1].rho <= tol) ++b;
            rings.emplace_back(level.begin() + std::ptrdiff_t(a), level.begin() + std::ptrdiff_t(b));
            a = b;
        }
        i = j;
    }
    const auto onAxis = [&](const std::vector<P>& ring) { return ring[0].rho <= tol; };
    s.rings = int(rings.size());
    for (const auto& ring : rings)
        if (!onAxis(ring)) {
            s.sectors = int(ring.size());
            break;
        }
    require(s.sectors >= 3, "Sliding surface: a ring has fewer than three nodes");
    const double step = s.step();
    s.node.assign(size_t(s.rings) * size_t(s.sectors), -1);
    out.slidingIndex.assign(N, -1);
    for (size_t j = 0; j < rings.size(); ++j) {
        auto& ring = rings[j];
        if (onAxis(ring)) {
            require(ring.size() == 1, "Sliding surface: several nodes at one point of the rotation axis");
            for (int k = 0; k < s.sectors; ++k) s.node[j * size_t(s.sectors) + size_t(k)] = ring[0].node;
            out.slidingIndex[size_t(ring[0].node)] = int(j) * s.sectors;
            continue;
        }
        if (int(ring.size()) != s.sectors) {
            std::ostringstream msg;
            msg << "Sliding surface: ring " << j << " (z " << ring[0].z << ", r " << ring[0].rho << ") has " << ring.size()
                << " nodes, the first " << s.sectors << " (every ring needs the same number, equally spaced)";
            throw std::runtime_error(msg.str());
        }
        std::sort(ring.begin(), ring.end(), [](const P& a, const P& b) { return a.theta < b.theta; });
        const double theta0 = ring[0].theta;
        for (size_t k = 0; k < ring.size(); ++k) {
            const double expected = theta0 + double(k) * step;
            if (std::abs(ring[k].theta - expected) > 1e-6 * step) {
                std::ostringstream msg;
                msg << "Sliding surface: the nodes of ring " << j << " are not equally spaced (node " << ring[k].node << " is "
                    << (ring[k].theta - expected) / step << " steps off)";
                throw std::runtime_error(msg.str());
            }
            const int code = int(j) * s.sectors + int(k);
            s.node[size_t(code)] = ring[k].node;
            out.slidingIndex[size_t(ring[k].node)] = code;
        }
    }
    // the triangulation repeats with every step
    auto code3 = [&](const std::array<int, 3>& f, int shift) {
        std::array<int, 3> c{};
        for (size_t a = 0; a < 3; ++a) {
            const int i = out.slidingIndex[size_t(f[a])];
            const int ring = i / s.sectors, sec = (i % s.sectors + shift) % s.sectors;
            c[a] = ring * s.sectors + (onAxis(rings[size_t(ring)]) ? 0 : sec);
        }
        return sorted3(c);
    };
    {
        std::set<std::array<int, 3>> faces;
        for (int f : s.faces) faces.insert(code3(mesh.faces[size_t(f)], 0));
        for (int f : s.faces)
            if (!faces.count(code3(mesh.faces[size_t(f)], 1)))
                throw std::runtime_error("Sliding surface: the triangulation does not repeat with every angular step (triangle " +
                                         std::to_string(f) + ")");
        require(faces.size() == s.faces.size(), "Sliding surface: a triangle is listed twice");
        std::set<std::array<int, 2>> pairs; // rings a triangle joins
        for (const auto& f : faces)
            for (const auto& [a, b] : {std::pair{f[0], f[1]}, std::pair{f[1], f[2]}, std::pair{f[0], f[2]}})
                if (a / s.sectors != b / s.sectors) pairs.insert({a / s.sectors, b / s.sectors});
        const auto at = [&](int ring) { return ProfilePoint{rings[size_t(ring)][0].rho, rings[size_t(ring)][0].z}; };
        for (const auto& [a, b] : pairs) s.profile.push_back({at(a), at(b)});
    }

    // sides: tetrahedra joined through faces off the sliding surface
    std::vector<std::array<int, 3>> slide;
    for (int f : s.faces) slide.push_back(sorted3(mesh.faces[size_t(f)]));
    std::sort(slide.begin(), slide.end());
    std::vector<std::pair<std::array<int, 3>, int>> all;
    all.reserve(4 * T);
    static const int kFace[4][3] = {{1, 2, 3}, {0, 3, 2}, {0, 1, 3}, {0, 2, 1}};
    for (size_t t = 0; t < T; ++t)
        for (const auto& k : kFace) all.push_back({sorted3({mesh.tets[t][size_t(k[0])], mesh.tets[t][size_t(k[1])], mesh.tets[t][size_t(k[2])]}), int(t)});
    std::sort(all.begin(), all.end());
    UnionFind uf(T);
    std::vector<std::array<int, 2>> slideTets;
    for (size_t i = 0; i < all.size();) {
        size_t j = i + 1;
        while (j < all.size() && all[j].first == all[i].first) ++j;
        const bool sliding = std::binary_search(slide.begin(), slide.end(), all[i].first);
        if (sliding) {
            require(j - i == 2, "Sliding surface: a triangle on the outer boundary (it must lie inside the mesh)");
            slideTets.push_back({all[i].second, all[i + 1].second});
        } else if (j - i == 2)
            uf.join(all[i].second, all[i + 1].second);
        i = j;
    }
    require(slideTets.size() == slide.size(), "Sliding surface: a triangle is not a face of the tetrahedra");
    std::set<int> rotorRoots;
    for (size_t t = 0; t < T; ++t) {
        const auto& g = mesh.groupsOfTet(t);
        for (int r : rotorGroups)
            if (std::find(g.begin(), g.end(), r) != g.end()) rotorRoots.insert(uf.root(int(t)));
    }
    require(!rotorRoots.empty(), "No tetrahedron belongs to the rotor's volume groups");
    out.rotorTet.assign(T, 0);
    for (size_t t = 0; t < T; ++t) out.rotorTet[t] = rotorRoots.count(uf.root(int(t))) ? 1 : 0;
    for (const auto& st : slideTets)
        require(out.rotorTet[size_t(st[0])] != out.rotorTet[size_t(st[1])],
                "The sliding surface does not separate the rotor from the stator (a sliding triangle with the same side on both faces)");
    out.rotorNode.assign(N, 0);
    for (size_t t = 0; t < T; ++t)
        if (out.rotorTet[t])
            for (int v : mesh.tets[t])
                if (out.slidingIndex[size_t(v)] < 0) out.rotorNode[size_t(v)] = 1;
    for (size_t t = 0; t < T; ++t)
        if (!out.rotorTet[t])
            for (int v : mesh.tets[t])
                require(!out.rotorNode[size_t(v)], "The rotor and the stator share a node off the sliding surface (node " + std::to_string(v) + ")");
    out.rotorFace.assign(mesh.faces.size(), 0);
    for (size_t f = 0; f < mesh.faces.size(); ++f) {
        const std::array<int, 3> key = sorted3(mesh.faces[f]);
        if (std::binary_search(slide.begin(), slide.end(), key)) continue;
        const auto it = std::lower_bound(all.begin(), all.end(), std::pair<std::array<int, 3>, int>{key, -1});
        require(it != all.end() && it->first == key, "A surface triangle of the mesh file is no face of its tetrahedra");
        out.rotorFace[f] = out.rotorTet[size_t(it->second)];
    }
    out.mesh = std::move(mesh);
    return out;
}

TetMesh rotatedMesh(const MachineMesh& mm, int steps) {
    const SlidingSurface& s = mm.sliding;
    TetMesh m = mm.mesh;
    const int S = s.sectors;
    const int k = ((steps % S) + S) % S;
    const double angle = double(steps) * s.step(), c = std::cos(angle), sn = std::sin(angle);
    for (size_t i = 0; i < m.nodes.size(); ++i)
        if (mm.rotorNode[i]) {
            const Vec x = m.nodes[i];
            m.nodes[i] = {c * x[0] - sn * x[1], sn * x[0] + c * x[1], x[2]};
        }
    auto ahead = [&](int v) {
        const int i = mm.slidingIndex[size_t(v)];
        if (i < 0) return v;
        return s.node[size_t((i / S) * S + (i % S + k) % S)];
    };
    for (size_t t = 0; t < m.tets.size(); ++t)
        if (mm.rotorTet[t])
            for (int& v : m.tets[t]) v = ahead(v);
    for (size_t f = 0; f < m.faces.size(); ++f)
        if (mm.rotorFace[f])
            for (int& v : m.faces[f]) v = ahead(v);
    m.finish();
    return m;
}

void tetStress(const TetModel& model, size_t t, const Vec& B, double T[3][3]) {
    const Vec M = model.magnetization.empty() ? Vec{0, 0, 0} : model.magnetization[t];
    Vec H = tetH(model, t, B); // the law's H minus M
    for (size_t i = 0; i < 3; ++i) H[i] += M[i];
    const double coenergy = dot(H, B) - tetEnergyDensity(model, t, B), mb = dot(M, B);
    for (size_t i = 0; i < 3; ++i)
        for (size_t j = 0; j < 3; ++j) T[i][j] = H[i] * B[j] - M[i] * B[j] - B[i] * M[j] - (i == j ? coenergy - mb : 0.0);
}

double virtualWorkTorque(const TetModel& model, const std::vector<Vec>& B, const std::vector<double>& psi) {
    const TetMesh& m = *model.mesh;
    const size_t T = m.tets.size();
    require(B.size() == T && psi.size() == m.nodes.size(), "virtualWorkTorque: size mismatch");
    std::vector<double> part(T, 0.0);
#pragma omp parallel for schedule(static)
    for (int64_t ti = 0; ti < int64_t(T); ++ti) {
        const size_t t = size_t(ti);
        const auto& v = m.tets[t];
        const double p0 = psi[size_t(v[0])];
        if (psi[size_t(v[1])] == p0 && psi[size_t(v[2])] == p0 && psi[size_t(v[3])] == p0) continue; // symmetric stress: no torque
        std::array<Vec, 4> g{};
        double volume = 0;
        gradients(m, t, g, volume);
        Vec gp{0, 0, 0}, c{0, 0, 0};
        double pc = 0;
        for (size_t k = 0; k < 4; ++k) {
            const double pk = psi[size_t(v[k])];
            pc += .25 * pk;
            for (size_t a = 0; a < 3; ++a) {
                gp[a] += pk * g[k][a];
                c[a] += .25 * m.nodes[size_t(v[k])][a];
            }
        }
        double S[3][3];
        tetStress(model, t, B[t], S);
        const Vec vel{-c[1], c[0], 0};
        double w = 0;
        for (size_t i = 0; i < 3; ++i)
            for (size_t j = 0; j < 3; ++j) w += S[i][j] * vel[i] * gp[j];
        w += pc * (S[1][0] - S[0][1]); // sigma_ij d_j v_i with v = (-y, x, 0)
        part[t] = -volume * w;
    }
    double torque = 0;
    for (double x : part) torque += x;
    return torque;
}

std::vector<double> radialWeight(const TetMesh& mesh, double r1, double r2) {
    require(r2 > r1, "radialWeight: r2 must exceed r1");
    std::vector<double> psi(mesh.nodes.size());
    for (size_t i = 0; i < psi.size(); ++i) {
        const double r = std::hypot(mesh.nodes[i][0], mesh.nodes[i][1]);
        psi[i] = std::clamp((r2 - r) / (r2 - r1), 0.0, 1.0);
    }
    return psi;
}

std::vector<double> slidingDistance(const MachineMesh& machine, std::vector<double>* footRadius) {
    const auto& nodes = machine.mesh.nodes;
    std::vector<double> out(nodes.size(), 0.0);
    if (footRadius) footRadius->assign(nodes.size(), 0.0);
#pragma omp parallel for schedule(static)
    for (int64_t n = 0; n < int64_t(nodes.size()); ++n) {
        const size_t i = size_t(n);
        const double r = std::hypot(nodes[i][0], nodes[i][1]);
        const ProfileFoot foot = profileFoot(machine.sliding.profile, {r, nodes[i][2]});
        if (footRadius) (*footRadius)[i] = foot.at[0];
        if (machine.slidingIndex[i] < 0) out[i] = machine.rotorNode[i] ? foot.distance : -foot.distance;
    }
    return out;
}

std::vector<double> gapWeight(const std::vector<double>& distance, double from, double to) {
    require(to > from, "gapWeight: the weight's end must lie on the rotor's side of its start");
    std::vector<double> psi(distance.size());
    for (size_t i = 0; i < psi.size(); ++i) psi[i] = std::clamp((distance[i] - from) / (to - from), 0.0, 1.0);
    return psi;
}

TetMesh tetsFromPrisms(const PrismMesh& pm, const std::vector<int>& slideAngle, int sectors, int slidingGroup) {
    const TriMesh2D& sec = pm.section;
    require(sec.periodic.count == 0, "tetsFromPrisms: sector models are not supported");
    const size_t Nn = pm.sectionNodes(), L = pm.layers();
    require(slideAngle.empty() || slideAngle.size() == Nn, "tetsFromPrisms: one angular index per section node");
    auto sliding = [&](int n) { return !slideAngle.empty() && slideAngle[size_t(n)] >= 0; };
    // a < b in the orientation of the section's edges: sliding nodes first, round the circle in increasing angle;
    // others by index. Acyclic in every triangle, so each prism is split by its vertex order; shared faces agree.
    auto before = [&](int a, int b) {
        if (sliding(a) && sliding(b)) return (slideAngle[size_t(a)] + 1) % sectors == slideAngle[size_t(b)];
        if (sliding(a) != sliding(b)) return sliding(a);
        return a < b;
    };
    TetMesh m;
    m.nodes.reserve(pm.nodes());
    for (size_t i = 0; i < pm.nodes(); ++i) m.nodes.push_back(pm.node(i));
    std::set<int> regions;
    for (size_t t = 0; t < sec.triangles.size(); ++t) {
        std::array<int, 3> v = sec.triangles[t];
        std::array<int, 3> o{};
        bool found = false;
        std::sort(v.begin(), v.end());
        do {
            if (before(v[0], v[1]) && before(v[1], v[2]) && before(v[0], v[2])) { o = v; found = true; break; }
        } while (std::next_permutation(v.begin(), v.end()));
        require(found, "tetsFromPrisms: no vertex order in a section triangle (two sliding nodes not adjacent on the circle?)");
        const int region = sec.region.empty() ? 0 : sec.region[t];
        regions.insert(region);
        for (size_t l = 0; l < L; ++l) {
            const int A0 = int(l * Nn) + o[0], A1 = int(l * Nn) + o[1], A2 = int(l * Nn) + o[2];
            const int B0 = A0 + int(Nn), B1 = A1 + int(Nn), B2 = A2 + int(Nn);
            for (const std::array<int, 4>& tet : {std::array<int, 4>{A0, A1, A2, B2}, std::array<int, 4>{A0, A1, B1, B2}, std::array<int, 4>{A0, B0, B1, B2}}) {
                m.tets.push_back(tet);
                m.tetEntity.push_back(region + 1);
            }
        }
    }
    for (int r : regions) m.volumeGroups[r + 1] = {r + 1};
    if (!slideAngle.empty()) {
        for (const auto& e : pm.topology.edges) {
            int a = e[0], b = e[1];
            if (!sliding(a) || !sliding(b)) continue;
            if (!before(a, b)) std::swap(a, b);
            require(before(a, b), "tetsFromPrisms: two sliding nodes joined but not adjacent on the circle");
            for (size_t l = 0; l < L; ++l) {
                const int Aa = int(l * Nn) + a, Ab = int(l * Nn) + b, Ba = Aa + int(Nn), Bb = Ab + int(Nn);
                m.faces.push_back({Aa, Ab, Bb});
                m.faces.push_back({Aa, Ba, Bb});
                m.faceEntity.push_back(slidingGroup);
                m.faceEntity.push_back(slidingGroup);
            }
        }
        m.surfaceGroups[slidingGroup] = {slidingGroup};
    }
    m.finish();
    return m;
}
} // namespace omfdm::d3
