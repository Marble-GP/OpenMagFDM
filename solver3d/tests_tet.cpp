// Gates for the tetrahedral path: the Gmsh reader (formats 4.1 ASCII / binary and 2.2, orientation, physical
// groups, refusals), the Whitney edge-element solver (uniform and interface patch tests with a magnet and a natural
// boundary, a manufactured 3D solution converging at first order), and the VTU writer.
#include "tet.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>

using namespace omfdm::d3;
namespace {
const double pi = 3.14159265358979323846, mu0 = 4e-7 * pi;
int failures = 0;
void check(bool ok, const std::string& what, double value = NAN, double limit = NAN) {
    std::cout << (ok ? "  ok   " : "  FAIL ") << what;
    if (!std::isnan(value)) std::cout << "  value=" << value;
    if (!std::isnan(limit)) std::cout << "  limit=" << limit;
    std::cout << '\n';
    if (!ok) ++failures;
}
double norm(const Vec& a) { return std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]); }
Vec cross(const Vec& a, const Vec& b) { return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; }

// The unit cube in n^3 cells, each split into the six Kuhn tetrahedra (conforming), interior nodes moved by up to
// `jitter` cell widths (nodes on the plane x = 1/2 only within it, so that it stays an interface). Entity 1 (group
// 101 "air") for x < 1/2, entity 2 (group 102 "iron") beyond; the exterior triangles are file faces, entity 11 (group
// 201 "bottom") on z = 0 and 12 (group 202 "outer") elsewhere. Every other tetrahedron is listed with the
// negative orientation.
TetMesh cube(int n, double jitter) {
    TetMesh m;
    const double h = 1.0 / n;
    auto id = [&](int i, int j, int k) { return (k * (n + 1) + j) * (n + 1) + i; };
    for (int k = 0; k <= n; ++k)
        for (int j = 0; j <= n; ++j)
            for (int i = 0; i <= n; ++i) {
                Vec x{i * h, j * h, k * h};
                const bool inside = i > 0 && i < n && j > 0 && j < n && k > 0 && k < n;
                if (inside && jitter > 0) {
                    if (2 * i != n) x[0] += jitter * h * std::sin(12.9898 * i + 78.233 * j + 37.719 * k);
                    x[1] += jitter * h * std::sin(39.3468 * i + 11.135 * j + 83.155 * k);
                    x[2] += jitter * h * std::sin(73.156 * i + 52.235 * j + 9.151 * k);
                }
                m.nodes.push_back(x);
            }
    const int perms[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
    for (int k = 0; k < n; ++k)
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i)
                for (const auto& p : perms) {
                    int c[3] = {i, j, k};
                    std::array<int, 4> t{};
                    t[0] = id(c[0], c[1], c[2]);
                    for (int s = 0; s < 3; ++s) {
                        ++c[p[s]];
                        t[size_t(s) + 1] = id(c[0], c[1], c[2]);
                    }
                    if (m.tets.size() % 2) std::swap(t[1], t[2]);
                    m.tets.push_back(t);
                    m.tetEntity.push_back(2 * i < n ? 1 : 2);
                }
    m.volumeGroups = {{1, {101}}, {2, {102}}};
    m.volumeNames = {{101, "air"}, {102, "iron"}};
    m.surfaceGroups = {{11, {201}}, {12, {202}}};
    m.surfaceNames = {{201, "bottom"}, {202, "outer"}};
    m.finish();
    m.faces = m.boundaryFaces;
    for (const auto& f : m.faces) {
        const bool bottom = m.nodes[size_t(f[0])][2] == 0 && m.nodes[size_t(f[1])][2] == 0 && m.nodes[size_t(f[2])][2] == 0;
        m.faceEntity.push_back(bottom ? 11 : 12);
    }
    m.finish();
    return m;
}

// ---- Gmsh writers (the test's own, from the format description) ----
template <class T>
void put(std::ostream& o, T v) { o.write(reinterpret_cast<const char*>(&v), sizeof v); }

// node tags 1 + 3 i (not contiguous); the tetrahedra as stored (orientation flipped on every third), then the faces
void writeMsh41(const fs::path& path, const TetMesh& m, bool binary) {
    std::ofstream o(path, std::ios::binary);
    o.precision(17);
    o << "$MeshFormat\n4.1 " << (binary ? 1 : 0) << " 8\n";
    if (binary) { put<int32_t>(o, 1); o << "\n"; }
    o << "$EndMeshFormat\n$PhysicalNames\n4\n3 101 \"air\"\n3 102 \"iron\"\n2 201 \"bottom\"\n2 202 \"outer\"\n$EndPhysicalNames\n";
    struct Ent { int dim, tag, group; };
    const Ent ents[4] = {{2, 11, 201}, {2, 12, 202}, {3, 1, 101}, {3, 2, 102}};
    o << "$Entities\n";
    if (binary) {
        for (uint64_t c : {uint64_t(0), uint64_t(0), uint64_t(2), uint64_t(2)}) put<uint64_t>(o, c);
        for (const auto& e : ents) {
            put<int32_t>(o, e.tag);
            for (int k = 0; k < 6; ++k) put<double>(o, k < 3 ? 0.0 : 1.0);
            put<uint64_t>(o, 1);
            put<int32_t>(o, e.group);
            put<uint64_t>(o, 0);
        }
        o << "\n";
    } else {
        o << "0 0 2 2\n";
        for (const auto& e : ents) o << e.tag << " 0 0 0 1 1 1 1 " << e.group << " 0\n";
    }
    o << "$EndEntities\n$Nodes\n";
    const size_t N = m.nodes.size();
    auto tag = [](size_t i) { return uint64_t(1 + 3 * i); };
    if (binary) {
        put<uint64_t>(o, 1); put<uint64_t>(o, N); put<uint64_t>(o, tag(0)); put<uint64_t>(o, tag(N - 1));
        put<int32_t>(o, 3); put<int32_t>(o, 1); put<int32_t>(o, 0); put<uint64_t>(o, N);
        for (size_t i = 0; i < N; ++i) put<uint64_t>(o, tag(i));
        for (const auto& x : m.nodes)
            for (double c : x) put<double>(o, c);
        o << "\n";
    } else {
        o << "1 " << N << ' ' << tag(0) << ' ' << tag(N - 1) << "\n3 1 0 " << N << "\n";
        for (size_t i = 0; i < N; ++i) o << tag(i) << "\n";
        for (const auto& x : m.nodes) o << x[0] << ' ' << x[1] << ' ' << x[2] << "\n";
    }
    o << "$EndNodes\n$Elements\n";
    // blocks: faces by entity, tetrahedra by entity
    std::vector<std::pair<std::array<int, 4>, std::vector<std::vector<int>>>> blocks; // (dim, entity, type, -), elements
    for (int ent : {11, 12}) {
        std::vector<std::vector<int>> el;
        for (size_t f = 0; f < m.faces.size(); ++f)
            if (m.faceEntity[f] == ent) el.push_back({m.faces[f][0], m.faces[f][1], m.faces[f][2]});
        blocks.push_back({{2, ent, 2, 0}, el});
    }
    for (int ent : {1, 2}) {
        std::vector<std::vector<int>> el;
        for (size_t t = 0; t < m.tets.size(); ++t)
            if (m.tetEntity[t] == ent) {
                auto v = m.tets[t];
                if (t % 3 == 0) std::swap(v[0], v[1]);
                el.push_back({v[0], v[1], v[2], v[3]});
            }
        blocks.push_back({{3, ent, 4, 0}, el});
    }
    size_t total = 0;
    for (const auto& b : blocks) total += b.second.size();
    uint64_t next = 1;
    if (binary) {
        put<uint64_t>(o, blocks.size()); put<uint64_t>(o, total); put<uint64_t>(o, 1); put<uint64_t>(o, total);
        for (const auto& b : blocks) {
            put<int32_t>(o, b.first[0]); put<int32_t>(o, b.first[1]); put<int32_t>(o, b.first[2]); put<uint64_t>(o, b.second.size());
            for (const auto& el : b.second) {
                put<uint64_t>(o, next++);
                for (int v : el) put<uint64_t>(o, tag(size_t(v)));
            }
        }
        o << "\n";
    } else {
        o << blocks.size() << ' ' << total << " 1 " << total << "\n";
        for (const auto& b : blocks) {
            o << b.first[0] << ' ' << b.first[1] << ' ' << b.first[2] << ' ' << b.second.size() << "\n";
            for (const auto& el : b.second) {
                o << next++;
                for (int v : el) o << ' ' << tag(size_t(v));
                o << "\n";
            }
        }
    }
    o << "$EndElements\n";
}

// format 2.2: the iron tetrahedra a second time in group 103 "rotor" (Gmsh lists an element once per group)
void writeMsh22(const fs::path& path, const TetMesh& m) {
    std::ofstream o(path, std::ios::binary);
    o.precision(17);
    o << "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$PhysicalNames\n5\n3 101 \"air\"\n3 102 \"iron\"\n3 103 \"rotor\"\n"
         "2 201 \"bottom\"\n2 202 \"outer\"\n$EndPhysicalNames\n$Nodes\n"
      << m.nodes.size() << "\n";
    for (size_t i = 0; i < m.nodes.size(); ++i) o << i + 1 << ' ' << m.nodes[i][0] << ' ' << m.nodes[i][1] << ' ' << m.nodes[i][2] << "\n";
    size_t iron = 0;
    for (int e : m.tetEntity) iron += e == 2;
    o << "$EndNodes\n$Elements\n" << m.faces.size() + m.tets.size() + iron << "\n";
    size_t next = 1;
    for (size_t f = 0; f < m.faces.size(); ++f) {
        const int ent = m.faceEntity[f];
        o << next++ << " 2 2 " << (ent == 11 ? 201 : 202) << ' ' << ent;
        for (int v : m.faces[f]) o << ' ' << v + 1;
        o << "\n";
    }
    for (int pass = 0; pass < 2; ++pass)
        for (size_t t = 0; t < m.tets.size(); ++t) {
            const int ent = m.tetEntity[t];
            if (pass == 1 && ent != 2) continue;
            o << next++ << " 4 2 " << (pass ? 103 : (ent == 1 ? 101 : 102)) << ' ' << ent;
            for (int v : m.tets[t]) o << ' ' << v + 1;
            o << "\n";
        }
    o << "$EndElements\n";
}

bool throwsWith(const std::function<void()>& f, const std::string& part) {
    try {
        f();
    } catch (const std::exception& e) {
        return std::string(e.what()).find(part) != std::string::npos;
    }
    return false;
}

void reader(const fs::path& dir) {
    std::cout << "Gmsh reader\n";
    const TetMesh ref = cube(4, 0.2);
    double vol = 0;
    for (size_t t = 0; t < ref.tets.size(); ++t) vol += ref.volume(t);
    check(std::abs(vol - 1) < 1e-12, "reference cube volume", vol);
    struct Case { std::string name; int kind; double scale; };
    for (const Case& c : {Case{"4.1 ascii", 0, 1.0}, Case{"4.1 binary", 1, 1e-3}, Case{"2.2 ascii", 2, 1.0}}) {
        const fs::path p = dir / ("cube_" + std::to_string(c.kind) + ".msh");
        if (c.kind == 2) writeMsh22(p, ref);
        else writeMsh41(p, ref, c.kind == 1);
        TetMesh m;
        try {
            m = readGmsh(p, c.scale);
        } catch (const std::exception& e) {
            check(false, c.name + ": read failed: " + e.what());
            continue;
        }
        double maxDx = 0, v = 0, minV = 1;
        for (size_t i = 0; i < std::min(m.nodes.size(), ref.nodes.size()); ++i)
            for (int a = 0; a < 3; ++a) maxDx = std::max(maxDx, std::abs(m.nodes[i][size_t(a)] / c.scale - ref.nodes[i][size_t(a)]));
        for (size_t t = 0; t < m.tets.size(); ++t) {
            v += m.volume(t);
            minV = std::min(minV, m.volume(t));
        }
        check(m.nodes.size() == ref.nodes.size() && m.tets.size() == ref.tets.size() && m.edges.size() == ref.edges.size(),
              c.name + ": nodes, tetrahedra and edges");
        check(maxDx < 1e-15, c.name + ": node coordinates (scale " + std::to_string(c.scale) + ")", maxDx);
        check(minV > 0 && std::abs(v / std::pow(c.scale, 3) - 1) < 1e-12, c.name + ": oriented, total volume", v / std::pow(c.scale, 3));
        size_t wrongEntity = 0;
        for (size_t t = 0; t < m.tets.size(); ++t) wrongEntity += m.tetEntity[t] != (m.centroid(t)[0] / c.scale < .5 ? 1 : 2);
        check(wrongEntity == 0, c.name + ": volume entities");
        const auto& ironGroups = m.volumeGroups[2];
        const bool rotor = std::find(ironGroups.begin(), ironGroups.end(), 103) != ironGroups.end();
        check(std::find(ironGroups.begin(), ironGroups.end(), 102) != ironGroups.end() && rotor == (c.kind == 2) &&
                  m.volumeGroup("iron") == 102 && m.surfaceGroup("bottom") == 201,
              c.name + ": physical groups and names");
        size_t unmatched = 0, wrongSurface = 0;
        for (size_t f = 0; f < m.boundaryFaces.size(); ++f) {
            const int file = m.boundaryFaceFile[f];
            if (file < 0) { ++unmatched; continue; }
            bool bottom = true;
            for (int k : m.boundaryFaces[f]) bottom = bottom && m.nodes[size_t(k)][2] == 0;
            const auto& g = m.groupsOfFace(size_t(file));
            wrongSurface += g.size() != 1 || g[0] != (bottom ? 201 : 202);
        }
        check(m.boundaryFaces.size() == 2 * 6 * 16 && unmatched == 0 && wrongSurface == 0, c.name + ": exterior faces matched to the file's surfaces");
    }
    // refusals
    auto writeText = [&](const std::string& name, const std::string& text) {
        const fs::path p = dir / name;
        std::ofstream(p, std::ios::binary) << text;
        return p;
    };
    const std::string head = "$MeshFormat\n4.1 0 8\n$EndMeshFormat\n$Nodes\n1 4 1 4\n3 1 0 4\n1\n2\n3\n4\n0 0 0\n1 0 0\n0 1 0\n0 0 1\n$EndNodes\n";
    check(throwsWith([&] { readGmsh(writeText("hex.msh", head + "$Elements\n1 1 1 1\n3 1 5 1\n1 1 2 3 4 1 2 3 4\n$EndElements\n")); },
                     "only tetrahedra"),
          "hexahedra refused");
    check(throwsWith([&] { readGmsh(writeText("tet10.msh", head + "$Elements\n1 1 1 1\n3 1 11 1\n1 1 2 3 4 1 2 3 4 1 2\n$EndElements\n")); },
                     "second-order"),
          "second-order tetrahedra refused");
    check(throwsWith([&] { readGmsh(writeText("v3.msh", "$MeshFormat\n3.0 0 8\n$EndMeshFormat\n")); }, "not supported"), "format 3.0 refused");
    // counts far beyond the file: refused before memory is taken for them
    const std::string v41 = "$MeshFormat\n4.1 0 8\n$EndMeshFormat\n$Nodes\n", v22 = "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n";
    check(throwsWith([&] { readGmsh(writeText("huge1.msh", v41 + "1 2000000000 1 2000000000\n")); }, "too short") &&
              throwsWith([&] { readGmsh(writeText("huge2.msh", v41 + "1 1 1 1\n3 1 0 900000000000\n")); }, "too short") &&
              throwsWith([&] { readGmsh(writeText("huge3.msh", v22 + "2000000000\n1 0 0 0\n")); }, "too short") &&
              throwsWith([&] { readGmsh(writeText("huge4.msh", v22 + "-5\n")); }, "too short"),
          "node counts beyond the file refused");
    {
        std::string binary = "$MeshFormat\n4.1 1 8\n";
        const int32_t one = 1;
        const uint64_t head41[4] = {1, 2000000000, 1, 2000000000};
        binary.append(reinterpret_cast<const char*>(&one), 4).append("\n$EndMeshFormat\n$Nodes\n").append(reinterpret_cast<const char*>(head41), 32);
        check(throwsWith([&] { readGmsh(writeText("huge5.msh", binary)); }, "too short"), "the same in a binary file");
    }
    check(throwsWith([&] { readGmsh(writeText("flat.msh", head + "$Elements\n1 1 1 1\n2 1 2 1\n1 1 2 3\n$EndElements\n")); }, "no tetrahedra"),
          "a surface mesh refused");
    check(throwsWith([&] { readGmsh(writeText("deg.msh",
                                              "$MeshFormat\n4.1 0 8\n$EndMeshFormat\n$Nodes\n1 4 1 4\n3 1 0 4\n1\n2\n3\n4\n0 0 0\n1 0 0\n0 1 0\n1 1 0\n$EndNodes\n"
                                              "$Elements\n1 1 1 1\n3 1 4 1\n1 1 2 3 4\n$EndElements\n")); },
                     "degenerate"),
          "a flat tetrahedron refused");
    check(throwsWith([&] { readGmsh(writeText("onetag.msh", "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n4\n1 0 0 0\n2 1 0 0\n3 0 1 0\n"
                                                         "4 0 0 1\n$EndNodes\n$Elements\n1\n1 4 1 101 1 2 3 4\n$EndElements\n")); },
                     "elementary entity tag"),
          "format 2.2 without the elementary tag refused");
    // two volumes meshed apart: the common face has two copies of its nodes
    check(throwsWith([&] { readGmsh(writeText("apart.msh", "$MeshFormat\n4.1 0 8\n$EndMeshFormat\n$Nodes\n1 8 1 8\n3 1 0 8\n1\n2\n3\n4\n5\n6\n7\n8\n"
                                                        "0 0 0\n1 0 0\n0 1 0\n0 0 1\n0 0 0\n1 0 0\n0 1 0\n0 0 -1\n$EndNodes\n"
                                                        "$Elements\n1 2 1 2\n3 1 4 2\n1 1 2 3 4\n2 5 7 6 8\n$EndElements\n")); },
                     "coincide"),
          "volumes meshed without a common interface refused");
    // a single tetrahedron with an unused node: dropped
    const TetMesh one = readGmsh(writeText("one.msh", "$MeshFormat\n4.1 0 8\n$EndMeshFormat\n$Nodes\n1 5 1 5\n3 1 0 5\n1\n2\n3\n4\n5\n0 0 0\n1 0 0\n0 1 0\n0 0 1\n"
                                                      "9 9 9\n$EndNodes\n$Elements\n1 1 1 1\n3 1 4 1\n7 1 3 2 4\n$EndElements\n"));
    check(one.nodes.size() == 4 && one.edges.size() == 6 && one.boundaryFaces.size() == 4 && std::abs(one.volume(0) - 1. / 6) < 1e-15,
          "unused node dropped, orientation fixed");
}

// Exact interpolation of a field A on every edge (Simpson; exact for quadratic A . t along the edge).
std::vector<double> interpolate(const TetMesh& m, const std::function<Vec(const Vec&)>& A) {
    std::vector<double> a(m.edges.size());
    for (size_t e = 0; e < a.size(); ++e) {
        const Vec x0 = m.nodes[size_t(m.edges[e][0])], x1 = m.nodes[size_t(m.edges[e][1])];
        const Vec xm{.5 * (x0[0] + x1[0]), .5 * (x0[1] + x1[1]), .5 * (x0[2] + x1[2])};
        const Vec t{x1[0] - x0[0], x1[1] - x0[1], x1[2] - x0[2]};
        auto d = [&](const Vec& v) { return v[0] * t[0] + v[1] * t[1] + v[2] * t[2]; };
        a[e] = (d(A(x0)) + 4 * d(A(xm)) + d(A(x1))) / 6;
    }
    return a;
}

void patches() {
    std::cout << "Patch tests\n";
    const TetMesh m = cube(4, 0.2);
    const size_t T = m.tets.size();
    // uniform field in one material
    {
        const Vec B0{0.3, -0.7, 1.1};
        TetModel model;
        model.mesh = &m;
        model.nu.assign(T, 1 / mu0);
        model.boundaryPotential = [&](const Vec& x) { const Vec c = cross(B0, x); return Vec{c[0] / 2, c[1] / 2, c[2] / 2}; };
        MagnetoOptions o;
        o.tolerance = 1e-11;
        const TetResult r = solveTet(model, o);
        double err = 0;
        for (const Vec& B : r.B) err = std::max(err, norm({B[0] - B0[0], B[1] - B0[1], B[2] - B0[2]}));
        check(r.converged && err < 1e-9 * norm(B0), "uniform B on a distorted mesh", err / norm(B0), 1e-9);
        const double energy = .5 / mu0 * (B0[0] * B0[0] + B0[1] * B0[1] + B0[2] * B0[2]);
        check(std::abs(r.energy - energy) < 1e-9 * energy, "energy 1/2 nu B^2 V", r.energy / energy - 1);
        // the edge interpolation of the field
        const std::vector<double> a = interpolate(m, model.boundaryPotential);
        double errA = 0, errB = 0;
        for (size_t t = 0; t < T; t += 7) {
            const std::array<double, 4> l{0.1, 0.2, 0.3, 0.4};
            Vec x{0, 0, 0};
            for (size_t k = 0; k < 4; ++k)
                for (int c = 0; c < 3; ++c) x[size_t(c)] += l[k] * m.nodes[size_t(m.tets[t][k])][size_t(c)];
            const Vec A = tetA(m, a, t, l), Ae = model.boundaryPotential(x), B = tetB(m, a, t);
            errA = std::max(errA, norm({A[0] - Ae[0], A[1] - Ae[1], A[2] - Ae[2]}));
            errB = std::max(errB, norm({B[0] - B0[0], B[1] - B0[1], B[2] - B0[2]}));
        }
        check(errA < 1e-14 && errB < 1e-13, "edge interpolation of A = B0 x r / 2 (tetA, tetB)", std::max(errA, errB));
    }
    // two materials, a magnet magnetised along the interface, a natural boundary on z = 0 (H x n = 0 there):
    // B1 = (0, 0, b), B2 = (0, M / nu2, nu1 b / nu2), A = B1 x r / 2 (+ the jump field beyond x = 1/2)
    {
        const double nu1 = 1 / mu0, nu2 = 1 / (50 * mu0), b = 0.8, M = 4e5;
        const Vec B1{0, 0, b}, B2{0, M / nu2, nu1 * b / nu2};
        const double dy = B2[1] - B1[1], dz = B2[2] - B1[2];
        auto exact = [&](const Vec& x) {
            const Vec c = cross(B1, x);
            Vec A{c[0] / 2, c[1] / 2, c[2] / 2};
            if (x[0] > .5) {
                A[1] += dz * (x[0] - .5);
                A[2] -= dy * (x[0] - .5);
            }
            return A;
        };
        TetModel model;
        model.mesh = &m;
        model.nu.resize(T);
        model.magnetization.resize(T);
        for (size_t t = 0; t < T; ++t) {
            const bool iron = m.tetEntity[t] == 2;
            model.nu[t] = iron ? nu2 : nu1;
            model.magnetization[t] = iron ? Vec{0, M, 0} : Vec{0, 0, 0};
        }
        model.boundaryPotential = exact;
        model.naturalSurfaces = {201};
        MagnetoOptions o;
        o.tolerance = 1e-11;
        const TetResult r = solveTet(model, o);
        double err = 0;
        for (size_t t = 0; t < T; ++t) {
            const Vec& e = m.tetEntity[t] == 2 ? B2 : B1;
            err = std::max(err, norm({r.B[t][0] - e[0], r.B[t][1] - e[1], r.B[t][2] - e[2]}) / norm(e));
        }
        check(r.converged && err < 1e-8, "interface + magnet + natural z = 0: piecewise uniform B", err, 1e-8);
        TetModel all = model;
        all.naturalSurfaces = {201, 202};
        check(throwsWith([&] { solveTet(all, o); }, "Dirichlet boundary"), "every face natural refused");
        // the natural face keeps its tangential edges free
        const TetResult dirichlet = [&] { TetModel d = model; d.naturalSurfaces.clear(); return solveTet(d, o); }();
        check(r.dirichletEdges < dirichlet.dirichletEdges, "the natural face's edges are unknowns",
              double(dirichlet.dirichletEdges - r.dirichletEdges));
    }
}

// A = (sin(pi y) sin(pi z), 0, sin(pi x) sin(pi y)), nu = 1: J = curl curl A = 2 pi^2 A (div A = 0).
void manufactured() {
    std::cout << "Manufactured solution\n";
    auto A = [](const Vec& x) { return Vec{std::sin(pi * x[1]) * std::sin(pi * x[2]), 0, std::sin(pi * x[0]) * std::sin(pi * x[1])}; };
    auto B = [](const Vec& x) {
        const double sx = std::sin(pi * x[0]), cx = std::cos(pi * x[0]), sy = std::sin(pi * x[1]), cy = std::cos(pi * x[1]),
                     sz = std::sin(pi * x[2]), cz = std::cos(pi * x[2]);
        return Vec{pi * sx * cy, pi * sy * (cz - cx), -pi * cy * sz};
    };
    {
        const TetMesh m = cube(4, 0);
        TetModel model;
        model.mesh = &m;
        model.nu.assign(m.tets.size(), 1.0);
        model.currentField = [](const Vec& x) -> Vec { if (x[0] > .5) throw std::runtime_error("no current here"); return {0, 0, 0}; };
        check(throwsWith([&] { solveTet(model, {}); }, "no current here"), "an exception of currentField reaches the caller");
    }
    std::vector<double> errors;
    for (int n : {4, 8, 16}) {
        const TetMesh m = cube(n, 0.15);
        TetModel model;
        model.mesh = &m;
        model.nu.assign(m.tets.size(), 1.0);
        model.boundaryPotential = A;
        model.currentField = [&](const Vec& x) { const Vec a = A(x); return Vec{2 * pi * pi * a[0], 0, 2 * pi * pi * a[2]}; };
        MagnetoOptions o;
        o.tolerance = 1e-10;
        const TetResult r = solveTet(model, o);
        // L2 error of B (degree-2 rule)
        const double qa = 0.5854101966249685, qb = 0.1381966011250105;
        double e2 = 0, b2 = 0;
        for (size_t t = 0; t < m.tets.size(); ++t)
            for (int q = 0; q < 4; ++q) {
                Vec x{0, 0, 0};
                for (int k = 0; k < 4; ++k)
                    for (int c = 0; c < 3; ++c) x[size_t(c)] += (k == q ? qa : qb) * m.nodes[size_t(m.tets[t][size_t(k)])][size_t(c)];
                const Vec Be = B(x), d{r.B[t][0] - Be[0], r.B[t][1] - Be[1], r.B[t][2] - Be[2]};
                e2 += m.volume(t) / 4 * (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
                b2 += m.volume(t) / 4 * (Be[0] * Be[0] + Be[1] * Be[1] + Be[2] * Be[2]);
            }
        errors.push_back(std::sqrt(e2 / b2));
        std::cout << "    n=" << n << " tetrahedra=" << m.tets.size() << " cg=" << r.iterations << " divergence=" << r.sourceDivergence
                  << " L2(B)=" << errors.back() << '\n';
        check(r.converged, "n=" + std::to_string(n) + " converged");
    }
    const double rate = std::log2(errors[1] / errors[2]);
    check(rate > 0.9 && rate < 1.3, "first-order convergence of B", rate);
}

void vtu(const fs::path& dir) {
    std::cout << "VTU\n";
    const TetMesh m = cube(2, 0);
    std::vector<Vec> B(m.tets.size(), Vec{1, 2, 3});
    std::vector<double> s(m.tets.size(), 4.0);
    const fs::path p = dir / "cube.vtu";
    writeTetVtu(p, m, {{"B", &B}}, {{"s", &s}});
    std::ifstream in(p, std::ios::binary);
    std::stringstream text;
    text << in.rdbuf();
    const std::string head = text.str().substr(0, 2000);
    check(head.find("NumberOfCells=\"" + std::to_string(m.tets.size()) + "\"") != std::string::npos && head.find("Name=\"B\"") != std::string::npos &&
              head.find("Name=\"group\"") != std::string::npos && head.find("Name=\"s\"") != std::string::npos,
          "tetrahedra, groups and fields written");
}
} // namespace

int main(int argc, char** argv) {
    const fs::path dir = argc > 1 ? fs::path(argv[1]) / "tet" : fs::temp_directory_path() / "omfdm_tet_tests";
    fs::create_directories(dir);
    try {
        reader(dir);
        patches();
        manufactured();
        vtu(dir);
    } catch (const std::exception& e) {
        check(false, std::string("exception: ") + e.what());
    }
    std::cout << (failures ? "FAILED " : "all passed ") << failures << '\n';
    return failures ? 1 : 0;
}
