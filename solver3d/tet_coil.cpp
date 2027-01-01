#include "tet_coil.h"
#include <Eigen/Dense>
#include <Eigen/IterativeLinearSolvers>
#include <Eigen/SparseCholesky>
#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace omfdm::d3 {
namespace {
using NodeTriple = std::array<int, 3>;
using SparseMatrix = Eigen::SparseMatrix<double>;

double dot(const Vec& a, const Vec& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
Vec cross(const Vec& a, const Vec& b) { return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; }
Vec sub(const Vec& a, const Vec& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
Vec scaled(const Vec& a, double s) { return {a[0] * s, a[1] * s, a[2] * s}; }
double norm(const Vec& a) { return std::sqrt(dot(a, a)); }

struct UnionFind {
    std::vector<int> parent;
    explicit UnionFind(size_t n) : parent(n) { std::iota(parent.begin(), parent.end(), 0); }
    int find(int i) {
        while (parent[size_t(i)] != i) i = parent[size_t(i)] = parent[size_t(parent[size_t(i)])];
        return i;
    }
    void unite(int a, int b) {
        a = find(a);
        b = find(b);
        if (a != b) parent[size_t(std::max(a, b))] = std::min(a, b);
    }
};

// gradients of the barycentric coordinates of tetrahedron t and its volume
struct Gradients {
    std::array<Vec, 4> g;
    double volume = 0;
};
Gradients gradients(const TetMesh& m, size_t t) {
    const auto& n = m.tets[t];
    const Vec x0 = m.nodes[size_t(n[0])];
    Eigen::Matrix3d J;
    for (int k = 0; k < 3; ++k) {
        const Vec d = sub(m.nodes[size_t(n[size_t(k) + 1])], x0);
        for (int i = 0; i < 3; ++i) J(i, k) = d[size_t(i)];
    }
    const Eigen::Matrix3d inv = J.inverse();
    Gradients out;
    out.volume = J.determinant() / 6;
    out.g[0] = {0, 0, 0};
    for (size_t k = 1; k < 4; ++k) {
        out.g[k] = {inv(int(k) - 1, 0), inv(int(k) - 1, 1), inv(int(k) - 1, 2)};
        for (size_t i = 0; i < 3; ++i) out.g[0][i] -= out.g[k][i];
    }
    return out;
}

// The fraction of a tetrahedron's volume where a linear function with node values v is below c (the volume
// distribution of a linear function: cubic pieces between the sorted node values).
double fractionBelow(std::array<double, 4> v, double c) {
    std::sort(v.begin(), v.end());
    if (c <= v[0]) return 0;
    if (c >= v[3]) return 1;
    if (c < v[1]) return (c - v[0]) / (v[1] - v[0]) * (c - v[0]) / (v[2] - v[0]) * (c - v[0]) / (v[3] - v[0]);
    if (c >= v[2]) return 1 - (v[3] - c) / (v[3] - v[0]) * (v[3] - c) / (v[3] - v[1]) * (v[3] - c) / (v[3] - v[2]);
    // two nodes below, two above: the part below is the prism between the triangles (e0, P, Q) and (e1, R, S) cut on the
    // edges towards nodes 2 and 3 (barycentric coordinates; its side faces are planar), three tetrahedra
    const double a = (c - v[0]) / (v[2] - v[0]), b = (c - v[0]) / (v[3] - v[0]), p = (c - v[1]) / (v[2] - v[1]), q = (c - v[1]) / (v[3] - v[1]);
    const Eigen::Vector4d A(1, 0, 0, 0), B(0, 1, 0, 0), P(1 - a, 0, a, 0), Q(1 - b, 0, 0, b), R(0, 1 - p, p, 0), S(0, 1 - q, 0, q);
    const auto volume = [](const Eigen::Vector4d& w, const Eigen::Vector4d& x, const Eigen::Vector4d& y, const Eigen::Vector4d& z) {
        Eigen::Matrix4d M;
        M.row(0) = w;
        M.row(1) = x;
        M.row(2) = y;
        M.row(3) = z;
        return std::abs(M.determinant());
    };
    return volume(A, P, Q, S) + volume(A, P, R, S) + volume(A, B, R, S);
}

struct FaceRecord {
    NodeTriple key;      // sorted node numbers
    size_t tet;    // a marked tetrahedron with this face
    int opposite;  // its local node not on the face
    bool operator<(const FaceRecord& o) const { return key != o.key ? key < o.key : tet < o.tet; }
};

std::string kindName(Conductor::Kind k) { return k == Conductor::Kind::Loop ? "loop" : k == Conductor::Kind::Ends ? "open bar" : "conductor with terminals"; }

// a sector's face on one of its sides: its sorted nodes and the tetrahedron at the face it is joined with (kNoTet: that is
// another conductor's for certain)
constexpr size_t kNoTet = size_t(-1);
struct SideFace {
    NodeTriple key;
    size_t other;
    bool operator<(const SideFace& o) const { return key < o.key; }
};
using ExteriorFaces = std::vector<std::pair<NodeTriple, uint8_t>>; // sorted nodes, 1: natural

// the face records of some tetrahedra, sorted
std::vector<FaceRecord> faceRecords(const TetMesh& m, const std::vector<size_t>& tets) {
    std::vector<FaceRecord> records;
    records.reserve(4 * tets.size());
    for (size_t t : tets)
        for (int k = 0; k < 4; ++k) {
            NodeTriple key{};
            for (int j = 0, n = 0; j < 4; ++j)
                if (j != k) key[size_t(n++)] = m.tets[t][size_t(j)];
            std::sort(key.begin(), key.end());
            records.push_back({key, t, k});
        }
    std::sort(records.begin(), records.end());
    return records;
}

// One connected conductor: its sorted tetrahedra and their face records (sorted). `first`: its first tetrahedron's number
// in the messages.
Conductor analyse(const TetMesh& m, std::vector<size_t> tets, const std::vector<FaceRecord>& records, const ExteriorFaces& exterior,
                  const std::vector<SideFace>& sides, const CoilOptions& options, size_t first, std::vector<int>& nodeScratch,
                  std::vector<int>& edgeScratch) {
    Conductor c;
    c.tets = std::move(tets);
    const size_t nt = c.tets.size();
    auto fail = [&](const std::string& why) {
        std::ostringstream msg;
        msg << "Coil conductor at tetrahedron " << first << " (" << nt << " tetrahedra): " << why;
        throw std::runtime_error(msg.str());
    };
    // local nodes and edges (ascending global numbers, so a local edge keeps the global orientation a < b)
    std::vector<int> nodes, edges;
    for (size_t t : c.tets) {
        for (int v : m.tets[t]) nodes.push_back(v);
        for (int e : m.tetEdges[t]) edges.push_back(e);
    }
    std::sort(nodes.begin(), nodes.end());
    nodes.erase(std::unique(nodes.begin(), nodes.end()), nodes.end());
    std::sort(edges.begin(), edges.end());
    edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
    const size_t V = nodes.size(), E = edges.size();
    for (size_t i = 0; i < V; ++i) nodeScratch[size_t(nodes[i])] = int(i);
    for (size_t i = 0; i < E; ++i) edgeScratch[size_t(edges[i])] = int(i);
    struct ScratchReset {
        std::vector<int>&ns, &es;
        const std::vector<int>&n, &e;
        ~ScratchReset() {
            for (int v : n) ns[size_t(v)] = -1;
            for (int v : e) es[size_t(v)] = -1;
        }
    } reset{nodeScratch, edgeScratch, nodes, edges};

    std::vector<Gradients> grad(nt);
    std::vector<Vec> centre(nt);
    for (size_t i = 0; i < nt; ++i) {
        grad[i] = gradients(m, c.tets[i]);
        centre[i] = m.centroid(c.tets[i]);
        c.volume += grad[i].volume;
        for (size_t d = 0; d < 3; ++d) c.centroid[d] += grad[i].volume * centre[i][d];
    }
    c.centroid = scaled(c.centroid, 1 / c.volume);

    // unique faces: their local edges (ab, bc, ac of the sorted nodes) and whether they bound the conductor
    struct LocalFace {
        NodeTriple key;
        std::array<int, 3> edge;  // local edges ab, bc, ac
        bool boundary = false;
        Vec normal{0, 0, 0};       // outward unit normal (boundary faces)
        double area = 0;
        int exterior = 0;          // 0 inside the model, 1 Dirichlet exterior, 2 natural exterior
        size_t tet = 0;            // a tetrahedron of it
        bool side = false;         // on a side of the sector
    };
    std::vector<LocalFace> faces;
    size_t sideFaces = 0, ringFaces = 0; // on the sector's sides; those joined with the conductor itself
    for (size_t i = 0; i < records.size();) {
        size_t j = i + 1;
        while (j < records.size() && records[j].key == records[i].key) ++j;
        LocalFace f;
        f.key = records[i].key;
        f.boundary = j - i == 1;
        const size_t t = records[i].tet;
        f.tet = t;
        const auto pairEdge = [&](int a, int b) {
            for (size_t k = 0; k < 6; ++k) {
                const int p = m.tets[t][size_t(kTetEdge[k][0])], q = m.tets[t][size_t(kTetEdge[k][1])];
                if ((p == a && q == b) || (p == b && q == a)) return edgeScratch[size_t(m.tetEdges[t][k])];
            }
            return -1;
        };
        f.edge = {pairEdge(f.key[0], f.key[1]), pairEdge(f.key[1], f.key[2]), pairEdge(f.key[0], f.key[2])};
        if (f.boundary) {
            const Vec a = m.nodes[size_t(f.key[0])], b = m.nodes[size_t(f.key[1])], cc = m.nodes[size_t(f.key[2])];
            Vec n = cross(sub(b, a), sub(cc, a));
            if (dot(n, sub(a, m.nodes[size_t(m.tets[t][size_t(records[i].opposite)])])) < 0) n = scaled(n, -1);
            f.area = .5 * norm(n);
            f.normal = scaled(n, 1 / norm(n));
            const auto it = std::lower_bound(exterior.begin(), exterior.end(), std::make_pair(f.key, uint8_t(0)));
            if (it != exterior.end() && it->first == f.key) f.exterior = it->second ? 2 : 1;
            const auto side = std::lower_bound(sides.begin(), sides.end(), SideFace{f.key, 0});
            if (side != sides.end() && side->key == f.key) {
                f.side = true;
                ++sideFaces;
                ringFaces += std::binary_search(c.tets.begin(), c.tets.end(), side->other) ? 1 : 0;
            }
        }
        faces.push_back(f);
        i = j;
    }
    const size_t F = faces.size();
    // edge -> faces
    std::vector<size_t> edgeStart(E + 1, 0), edgeFaces(3 * F);
    for (const auto& f : faces)
        for (int e : f.edge) ++edgeStart[size_t(e) + 1];
    for (size_t e = 0; e < E; ++e) edgeStart[e + 1] += edgeStart[e];
    {
        std::vector<size_t> fill(edgeStart.begin(), edgeStart.end() - 1);
        for (size_t f = 0; f < F; ++f)
            for (int e : faces[f].edge) edgeFaces[fill[size_t(e)]++] = f;
    }

    // topology: Euler characteristic V - E + F - T = 1 - holes + cavities, cavities = boundary components - 1
    UnionFind surfaces(F);
    for (size_t e = 0; e < E; ++e) {
        int firstFace = -1;
        for (size_t k = edgeStart[e]; k < edgeStart[e + 1]; ++k) {
            const size_t f = edgeFaces[k];
            if (!faces[f].boundary) continue;
            if (firstFace < 0) firstFace = int(f);
            else surfaces.unite(firstFace, int(f));
        }
    }
    int components = 0;
    for (size_t f = 0; f < F; ++f)
        if (faces[f].boundary && surfaces.find(int(f)) == int(f)) ++components;
    const long long chi = (long long)V - (long long)E + (long long)F - (long long)nt;
    const long long holes = components - chi;

    // A ring round the axis, from side to side of the sector: its copies make one closed conductor (a closed coil that
    // touches its own copies in an anti-periodic sector does not: theirs is the opposite current)
    const bool ring = ringFaces > 0 && !(m.sector.anti && holes == 1);
    c.around = ring;
    const std::string crossing = "it goes through the sector's side, and no conductor of the same current goes on there: give the CAD file of the "
                                 "whole machine (an anti-periodic sector drawn alone does not tell how a coil goes on), or turn the sector (start_deg) so "
                                 "that its sides run between the coils, or lengthwise through coil sides drawn without end windings";
    if (ring) {
        if (ringFaces != sideFaces || holes != 0) fail(crossing);
        if (std::any_of(nodes.begin(), nodes.end(), [&](int v) { return m.sector.axis[size_t(v)] != 0; })) fail("it goes round the axis without a hole there");
        if (m.sector.anti) fail("it goes round the axis with the same current in every sector: that needs a periodic sector, not an anti-periodic one");
    }

    // terminal patches: Dirichlet exterior faces joined through their nodes
    UnionFind byNode(V);
    std::vector<int> terminalFaces;
    for (size_t f = 0; f < F; ++f)
        if (faces[f].exterior == 1) {
            terminalFaces.push_back(int(f));
            byNode.unite(nodeScratch[size_t(faces[f].key[0])], nodeScratch[size_t(faces[f].key[1])]);
            byNode.unite(nodeScratch[size_t(faces[f].key[0])], nodeScratch[size_t(faces[f].key[2])]);
        }
    std::vector<int> patchRoots;
    for (int f : terminalFaces) {
        const int r = byNode.find(nodeScratch[size_t(faces[size_t(f)].key[0])]);
        if (std::find(patchRoots.begin(), patchRoots.end(), r) == patchRoots.end()) patchRoots.push_back(r);
    }
    if (!patchRoots.empty()) {
        if (ring) fail("it goes round the axis and reaches the Dirichlet boundary");
        if (holes != 0) fail("it reaches the Dirichlet boundary and has a hole (a loop with terminals): give it no hole or no terminals");
        if (patchRoots.size() != 2) fail("it reaches the Dirichlet boundary in " + std::to_string(patchRoots.size()) + " patches; terminals need exactly two");
        c.kind = Conductor::Kind::Terminals;
    } else if (ring) {
        c.kind = Conductor::Kind::Loop;
    } else if (holes == 0) {
        c.kind = Conductor::Kind::Ends;
    } else if (holes == 1) {
        c.kind = Conductor::Kind::Loop;
    } else {
        fail(std::to_string(holes) + " holes; a coil loop has one");
    }

    // P1 stiffness of the conductor (unit conductivity) over its local nodes
    std::vector<Eigen::Triplet<double>> kt;
    kt.reserve(16 * nt);
    std::vector<std::array<int, 4>> local(nt);
    for (size_t i = 0; i < nt; ++i)
        for (size_t a = 0; a < 4; ++a) local[i][a] = nodeScratch[size_t(m.tets[c.tets[i]][a])];
    for (size_t i = 0; i < nt; ++i)
        for (size_t a = 0; a < 4; ++a)
            for (size_t b = 0; b < 4; ++b) kt.emplace_back(local[i][a], local[i][b], grad[i].volume * dot(grad[i].g[a], grad[i].g[b]));
    // solves K phi = rhs with phi fixed where fixedValue is not NaN
    const auto solve = [&](std::vector<double> rhs, const std::vector<double>& fixedValue) {
        std::vector<int> freeIndex(V, -1);
        int nf = 0;
        for (size_t i = 0; i < V; ++i)
            if (std::isnan(fixedValue[i])) freeIndex[i] = nf++;
        std::vector<Eigen::Triplet<double>> ff;
        Eigen::VectorXd b = Eigen::VectorXd::Zero(nf);
        for (size_t i = 0; i < V; ++i)
            if (freeIndex[i] >= 0) b[freeIndex[i]] = rhs[i];
        for (const auto& e : kt) {
            const int r = freeIndex[size_t(e.row())];
            if (r < 0) continue;
            const int col = freeIndex[size_t(e.col())];
            if (col >= 0) ff.emplace_back(r, col, e.value());
            else b[r] -= e.value() * fixedValue[size_t(e.col())];
        }
        SparseMatrix K(nf, nf);
        K.setFromTriplets(ff.begin(), ff.end());
        Eigen::SimplicialLDLT<SparseMatrix> ldlt(K);
        if (ldlt.info() != Eigen::Success) fail("the conduction problem is singular");
        const Eigen::VectorXd x = ldlt.solve(b);
        std::vector<double> phi(V);
        for (size_t i = 0; i < V; ++i) phi[i] = freeIndex[i] >= 0 ? x[freeIndex[i]] : fixedValue[i];
        return phi;
    };

    std::vector<Vec> field(nt, Vec{0, 0, 0}); // E per tetrahedron for a unit potential difference or period
    bool hairpin = false;                     // an open conductor with both ends in one plane
    std::vector<std::array<double, 4>> level(nt); // the potential at the tetrahedron's nodes (continued across a loop's cut)
    if (ring) {
        // the potential of a node on the second side is its master's on the first and one more: a node that stands for another
        // takes that one's place in the equations
        std::vector<int> place(V);
        std::vector<double> ahead(V, 0.0), rhs(V, 0.0), fixedValue(V, NAN);
        for (size_t i = 0; i < V; ++i) {
            const int master = nodeScratch[size_t(m.sector.master[size_t(nodes[i])])];
            place[i] = int(i);
            if (master < 0 || master == int(i)) continue;
            place[i] = master;
            ahead[i] = m.sector.turn[size_t(nodes[i])];
            fixedValue[i] = 0; // no equation of its own
        }
        for (auto& e : kt) {
            rhs[size_t(place[size_t(e.row())])] -= e.value() * ahead[size_t(e.col())];
            e = {place[size_t(e.row())], place[size_t(e.col())], e.value()};
        }
        for (size_t i = 0; i < V; ++i)
            if (place[i] == int(i)) {
                fixedValue[i] = 0;
                break;
            }
        const std::vector<double> phi = solve(rhs, fixedValue);
        for (size_t i = 0; i < nt; ++i)
            for (size_t a = 0; a < 4; ++a) {
                level[i][a] = phi[size_t(place[size_t(local[i][a])])] + ahead[size_t(local[i][a])];
                for (size_t d = 0; d < 3; ++d) field[i][d] += level[i][a] * grad[i].g[a][d];
            }
    } else if (c.kind != Conductor::Kind::Loop) {
        std::vector<int> inFaces, outFaces; // potential 1 and 0
        if (c.kind == Conductor::Kind::Terminals) {
            for (int f : terminalFaces)
                (byNode.find(nodeScratch[size_t(faces[size_t(f)].key[0])]) == patchRoots[0] ? inFaces : outFaces).push_back(f);
        } else {
            // the axis: the reference direction, else the largest principal direction of the volume distribution
            Vec axis = options.reference;
            if (norm(axis) > 0) {
                axis = scaled(axis, 1 / norm(axis));
            } else {
                Eigen::Matrix3d C = Eigen::Matrix3d::Zero();
                for (size_t i = 0; i < nt; ++i) {
                    const Vec d = sub(centre[i], c.centroid);
                    for (int a = 0; a < 3; ++a)
                        for (int b = 0; b < 3; ++b) C(a, b) += grad[i].volume * d[size_t(a)] * d[size_t(b)];
                }
                const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(C);
                axis = {es.eigenvectors()(0, 2), es.eigenvectors()(1, 2), es.eigenvectors()(2, 2)};
            }
            double pmin = INFINITY, pmax = -INFINITY;
            for (int v : nodes) {
                const double p = dot(m.nodes[size_t(v)], axis);
                pmin = std::min(pmin, p);
                pmax = std::max(pmax, p);
            }
            const double extent = pmax - pmin;
            // planar patches of the conductor's surface: boundary faces joined across edges with the same normal
            UnionFind planar(F);
            for (size_t e = 0; e < E; ++e) {
                int a = -1;
                for (size_t k = edgeStart[e]; k < edgeStart[e + 1]; ++k) {
                    const size_t f = edgeFaces[k];
                    if (!faces[f].boundary) continue;
                    if (a < 0) a = int(f);
                    else if (dot(faces[size_t(a)].normal, faces[f].normal) > 1 - 1e-9) planar.unite(a, int(f));
                }
            }
            struct Patch {
                double area = 0;
                Vec centroid{0, 0, 0};
                Vec normal{0, 0, 0};
            };
            std::vector<Patch> patch(F);
            for (size_t f = 0; f < F; ++f) {
                if (!faces[f].boundary) continue;
                Patch& p = patch[size_t(planar.find(int(f)))];
                Vec xc{0, 0, 0};
                for (int v : faces[f].key)
                    for (size_t d = 0; d < 3; ++d) xc[d] += m.nodes[size_t(v)][d] / 3;
                p.area += faces[f].area;
                for (size_t d = 0; d < 3; ++d) p.centroid[d] += faces[f].area * xc[d];
                p.normal = faces[f].normal;
            }
            int top = -1, bottom = -1;
            for (size_t f = 0; f < F; ++f) {
                if (!faces[f].boundary || planar.find(int(f)) != int(f)) continue;
                Patch& p = patch[f];
                p.centroid = scaled(p.centroid, 1 / p.area);
                const double along = dot(p.normal, axis), at = dot(p.centroid, axis);
                if (along > .5 && (top < 0 || at > dot(patch[size_t(top)].centroid, axis))) top = int(f);
                if (along < -.5 && (bottom < 0 || at < dot(patch[size_t(bottom)].centroid, axis))) bottom = int(f);
            }
            const double minArea = .2 * c.volume / extent;
            // the separate flat patches in the plane of an end patch near the extreme (none if there is no such end)
            const auto plane = [&](int end, bool high) {
                std::vector<int> roots;
                if (end < 0) return roots;
                const Patch& q = patch[size_t(end)];
                const double at = dot(q.centroid, axis);
                if (q.area < minArea || (high ? at < pmax - .25 * extent : at > pmin + .25 * extent)) return roots;
                for (size_t f = 0; f < F; ++f) {
                    if (!faces[f].boundary || planar.find(int(f)) != int(f)) continue;
                    const Patch& p = patch[f];
                    if (dot(p.normal, q.normal) > 1 - 1e-9 && std::abs(dot(q.normal, sub(p.centroid, q.centroid))) < 1e-9 * extent) roots.push_back(int(f));
                }
                return roots;
            };
            const std::vector<int> topPlane = plane(top, true), bottomPlane = plane(bottom, false);
            const bool ends = !topPlane.empty() || !bottomPlane.empty();
            if (sideFaces > 0 && !ends) fail(crossing);
            const auto pair = [&](const std::vector<int>& r) {
                return r.size() == 2 && patch[size_t(r[0])].area >= minArea && patch[size_t(r[1])].area >= minArea;
            };
            int in = -1, out = -1;
            if (pair(topPlane) && pair(bottomPlane)) {
                fail("both end planes hold two separate faces: the ends of a hairpin are ambiguous");
            } else if (pair(topPlane) || pair(bottomPlane)) {
                // a hairpin (both legs end in one plane): the current enters through one leg's end and leaves through the other's
                hairpin = true;
                const std::vector<int>& r = pair(topPlane) ? topPlane : bottomPlane;
                in = r[0];
                out = r[1];
            } else if (topPlane.size() == 1 && bottomPlane.size() == 1) {
                in = bottom;
                out = top;
            } else if (topPlane.size() > 2 || bottomPlane.size() > 2) {
                fail("an end plane holds " + std::to_string(std::max(topPlane.size(), bottomPlane.size())) +
                     " separate faces (a bar has one, a hairpin two)");
            } else {
                fail("an open conductor inside the model needs two flat end faces across its long axis, or a hairpin's two leg ends in one "
                     "plane (or end windings, or terminals on the Dirichlet boundary)");
            }
            for (size_t f = 0; f < F; ++f) {
                if (!faces[f].boundary) continue;
                const int root = planar.find(int(f));
                if (root != in && root != out) continue;
                if (faces[f].side) fail(crossing);
                if (faces[f].exterior == 2) fail("an end face lies on a natural boundary (the current would cross a flux-normal plane)");
                (root == in ? inFaces : outFaces).push_back(int(f));
            }
        }
        std::vector<double> fixedValue(V, NAN);
        for (int f : inFaces)
            for (int v : faces[size_t(f)].key) fixedValue[size_t(nodeScratch[size_t(v)])] = 1;
        for (int f : outFaces)
            for (int v : faces[size_t(f)].key) {
                double& x = fixedValue[size_t(nodeScratch[size_t(v)])];
                if (x == 1) fail("its two terminals or ends touch");
                x = 0;
            }
        const std::vector<double> phi = solve(std::vector<double>(V, 0.0), fixedValue);
        for (size_t i = 0; i < nt; ++i)
            for (size_t a = 0; a < 4; ++a) {
                level[i][a] = phi[size_t(local[i][a])];
                for (size_t d = 0; d < 3; ++d) field[i][d] -= phi[size_t(local[i][a])] * grad[i].g[a][d];
            }
    } else {
        // A closed edge cochain h (every face: h_ab + h_bc - h_ac = 0) that is not a gradient: zero on a spanning tree,
        // the rest determined face by face; where that stalls one edge is set to 1 (the hole) and the propagation goes on.
        std::vector<int> edgeA(E), edgeB(E);
        for (size_t e = 0; e < E; ++e) {
            edgeA[e] = nodeScratch[size_t(m.edges[size_t(edges[e])][0])];
            edgeB[e] = nodeScratch[size_t(m.edges[size_t(edges[e])][1])];
        }
        std::vector<std::vector<int>> nodeEdges(V);
        for (size_t e = 0; e < E; ++e) {
            nodeEdges[size_t(edgeA[e])].push_back(int(e));
            nodeEdges[size_t(edgeB[e])].push_back(int(e));
        }
        std::vector<uint8_t> known(E, 0), seen(V, 0);
        std::vector<int> queue{0};
        seen[0] = 1;
        for (size_t q = 0; q < queue.size(); ++q)
            for (int e : nodeEdges[size_t(queue[q])]) {
                const int other = edgeA[size_t(e)] == queue[q] ? edgeB[size_t(e)] : edgeA[size_t(e)];
                if (seen[size_t(other)]) continue;
                seen[size_t(other)] = 1;
                known[size_t(e)] = 1; // tree edge: h = 0
                queue.push_back(other);
            }
        if (queue.size() != V) fail("its nodes are not connected through edges");
        const double sign[3] = {1, 1, -1};
        std::vector<double> h(E, 0.0);
        std::vector<int> unknown(F, 0);
        for (size_t f = 0; f < F; ++f)
            for (int e : faces[f].edge) unknown[f] += known[size_t(e)] ? 0 : 1;
        const auto faceSum = [&](size_t f) {
            double s = 0;
            for (size_t k = 0; k < 3; ++k) s += sign[k] * h[size_t(faces[f].edge[k])];
            return s;
        };
        // after edge e became known: update its faces; false on a contradiction
        const auto settle = [&](size_t e, std::vector<size_t>& stack) {
            for (size_t k = edgeStart[e]; k < edgeStart[e + 1]; ++k) {
                const size_t g = edgeFaces[k];
                if (--unknown[g] == 1) stack.push_back(g);
                else if (unknown[g] == 0 && std::abs(faceSum(g)) > 1e-9) return false;
            }
            return true;
        };
        const auto propagate = [&](std::vector<size_t>& stack) {
            while (!stack.empty()) {
                const size_t f = stack.back();
                stack.pop_back();
                if (unknown[f] != 1) continue;
                size_t u = 0;
                double s = 0;
                for (size_t k = 0; k < 3; ++k) {
                    const size_t e = size_t(faces[f].edge[k]);
                    if (known[e]) s += sign[k] * h[e];
                    else u = k;
                }
                const size_t e = size_t(faces[f].edge[u]);
                h[e] = -s / sign[u];
                known[e] = 1;
                if (!settle(e, stack)) return false;
            }
            return true;
        };
        std::vector<size_t> stack;
        for (size_t f = 0; f < F; ++f)
            if (unknown[f] == 1) stack.push_back(f);
        if (!propagate(stack)) fail("inconsistent cochain on the spanning tree");
        bool found = false;
        int tries = 0;
        for (size_t start = 0; start < E && !found && tries < 64; ++start) {
            if (known[start]) continue;
            ++tries;
            const std::vector<double> h0 = h;
            const std::vector<uint8_t> known0 = known;
            const std::vector<int> unknown0 = unknown;
            h[start] = 1;
            known[start] = 1;
            stack.clear();
            bool ok = settle(start, stack) && propagate(stack);
            if (ok && std::find(known.begin(), known.end(), uint8_t(0)) != known.end()) {
                // the propagation stalled again: the remaining edges by least squares over the faces that hold them
                std::vector<int> index(E, -1);
                int nu = 0;
                for (size_t e = 0; e < E; ++e)
                    if (!known[e]) index[e] = nu++;
                std::vector<Eigen::Triplet<double>> rows;
                std::vector<double> rhs;
                for (size_t f = 0; f < F; ++f) {
                    if (unknown[f] == 0) continue;
                    double s = 0;
                    for (size_t k = 0; k < 3; ++k) {
                        const size_t e = size_t(faces[f].edge[k]);
                        if (index[e] >= 0) rows.emplace_back(int(rhs.size()), index[e], sign[k]);
                        else s += sign[k] * h[e];
                    }
                    rhs.push_back(-s);
                }
                SparseMatrix A(Eigen::Index(rhs.size()), nu);
                A.setFromTriplets(rows.begin(), rows.end());
                Eigen::LeastSquaresConjugateGradient<SparseMatrix> ls(A);
                ls.setTolerance(1e-14);
                const Eigen::VectorXd x = ls.solve(Eigen::Map<const Eigen::VectorXd>(rhs.data(), Eigen::Index(rhs.size())));
                for (size_t e = 0; e < E; ++e)
                    if (index[e] >= 0) {
                        h[e] = x[index[e]];
                        known[e] = 1;
                    }
            }
            if (ok)
                for (size_t f = 0; f < F && ok; ++f) ok = std::abs(faceSum(f)) <= 1e-8;
            if (ok) {
                found = true;
            } else {
                h = h0;
                known = known0;
                unknown = unknown0;
            }
        }
        if (!found) fail("no closed edge field around its hole was found");
        // the mean of the Whitney field of h in each tetrahedron (edge a -> b: (grad l_b - grad l_a) / 4), then its
        // gradient part removed in the conductor: E = Eh + grad phi with int (Eh + grad phi) . grad psi = 0
        std::vector<Vec> Eh(nt, Vec{0, 0, 0});
        std::vector<double> rhs(V, 0.0);
        for (size_t i = 0; i < nt; ++i) {
            const size_t t = c.tets[i];
            for (size_t k = 0; k < 6; ++k) {
                size_t p = size_t(kTetEdge[k][0]), q = size_t(kTetEdge[k][1]);
                if (m.tets[t][p] > m.tets[t][q]) std::swap(p, q);
                const double v = h[size_t(edgeScratch[size_t(m.tetEdges[t][k])])] / 4;
                for (size_t d = 0; d < 3; ++d) Eh[i][d] += v * (grad[i].g[q][d] - grad[i].g[p][d]);
            }
            for (size_t a = 0; a < 4; ++a) rhs[size_t(local[i][a])] -= grad[i].volume * dot(grad[i].g[a], Eh[i]);
        }
        std::vector<double> fixedValue(V, NAN);
        fixedValue[0] = 0;
        const std::vector<double> phi = solve(rhs, fixedValue);
        double before = 0, after = 0;
        for (size_t i = 0; i < nt; ++i) {
            field[i] = Eh[i];
            for (size_t a = 0; a < 4; ++a)
                for (size_t d = 0; d < 3; ++d) field[i][d] += phi[size_t(local[i][a])] * grad[i].g[a][d];
            // the multivalued potential phi + (h from node 0): its gradient is field[i]
            const size_t t = c.tets[i];
            level[i][0] = phi[size_t(local[i][0])];
            for (size_t p = 1; p < 4; ++p) {
                const double hp = h[size_t(edgeScratch[size_t(m.tetEdges[t][p - 1])])]; // local edge (0, p)
                level[i][p] = phi[size_t(local[i][p])] + (m.tets[t][0] < m.tets[t][p] ? hp : -hp);
            }
            before += grad[i].volume * dot(Eh[i], Eh[i]);
            after += grad[i].volume * dot(field[i], field[i]);
        }
        if (!(after > 1e-10 * before)) fail("its edge field around the hole is a gradient (no current can circulate)");
    }

    // densities per ampere. Solid: E / int |E|^2 (the conduction current; int |E|^2 dV is the current of the unit
    // potential). Stranded: every cross-section (a level set of the potential Phi) carries the whole current with a uniform
    // density, |J| = 1 / S(c) along E. S(c) from the coarea formula, int_{c0 < Phi < c1} |grad Phi| dV = int S dc, exact
    // per tetrahedron (Phi linear, its volume distribution fractionBelow), so narrow bins of Phi only resolve S better
    // (a thick part of a coil spans little of Phi: a slot side of the test machine's loop 2 %); a tetrahedron takes the
    // mean of 1 / S over the bins it spans.
    double power = 0;
    for (size_t i = 0; i < nt; ++i) {
        const double e = norm(field[i]);
        c.area += grad[i].volume * e;
        power += grad[i].volume * e * e;
    }
    if (!(c.area > 0) || !(power > 0)) fail("no current flows");
    c.length = c.volume / c.area;
    c.density.assign(nt, Vec{0, 0, 0});
    if (!options.stranded) {
        for (size_t i = 0; i < nt; ++i) c.density[i] = scaled(field[i], 1 / power);
    } else {
        const bool periodic = c.kind == Conductor::Kind::Loop;
        double lo = 0, hi = 1;
        if (periodic) {
            for (auto& v : level) {
                const double shift = std::floor(*std::min_element(v.begin(), v.end()));
                for (double& x : v) x -= shift;
            }
        } else {
            lo = INFINITY;
            hi = -INFINITY;
            for (const auto& v : level) {
                lo = std::min(lo, *std::min_element(v.begin(), v.end()));
                hi = std::max(hi, *std::max_element(v.begin(), v.end()));
            }
        }
        // up to 1024 bins, fewer when the tetrahedra would span more than 32 bins on average
        double span = 0;
        for (const auto& v : level) span += (*std::max_element(v.begin(), v.end()) - *std::min_element(v.begin(), v.end())) / (hi - lo);
        const int nb = int(std::clamp<double>(std::floor(32 * double(nt) / std::max(span, 1e-300)), 16, 1024));
        const double width = (hi - lo) / nb;
        // over the bins a tetrahedron spans: f(bin index modulo nb, the share of its volume in it)
        const auto overBins = [&](const std::array<double, 4>& v, const auto& f) {
            const double vmin = *std::min_element(v.begin(), v.end()), vmax = *std::max_element(v.begin(), v.end());
            const int b0 = int(std::floor((vmin - lo) / width)), b1 = int(std::ceil((vmax - lo) / width));
            double below = 0;
            for (int b = b0; b < std::max(b1, b0 + 1); ++b) {
                const double next = fractionBelow(v, lo + (b + 1) * width), share = next - below;
                below = next;
                const int k = periodic ? ((b % nb) + nb) % nb : std::clamp(b, 0, nb - 1);
                if (share > 0) f(size_t(k), share);
            }
        };
        std::vector<double> S(size_t(nb), 0.0);
        for (size_t i = 0; i < nt; ++i) {
            const double flux = grad[i].volume * norm(field[i]);
            if (flux > 0) overBins(level[i], [&](size_t k, double share) { S[k] += flux * share / width; });
        }
        const double smax = *std::max_element(S.begin(), S.end());
        for (double& s : S)
            if (!(s > 1e-9 * smax)) fail("a cross-section of the conductor carries no current");
        for (size_t i = 0; i < nt; ++i) {
            const double e = norm(field[i]);
            if (!(e > 0)) continue;
            double inverse = 0;
            overBins(level[i], [&](size_t k, double share) { inverse += share / S[k]; });
            c.density[i] = scaled(field[i], inverse / e);
        }
    }
    // a bar cut lengthwise by the sector's side has the current of its cross-section there; one that goes through it does not
    if (sideFaces > 0 && c.kind != Conductor::Kind::Loop && !hairpin)
        for (const LocalFace& f : faces) {
            if (!f.side) continue;
            const size_t i = size_t(std::lower_bound(c.tets.begin(), c.tets.end(), f.tet) - c.tets.begin());
            if (std::abs(c.area * norm(c.density[i]) - 1) > .2) fail(crossing);
        }
    // sense
    for (size_t i = 0; i < nt; ++i) {
        const Vec s = c.kind == Conductor::Kind::Loop ? scaled(cross(centre[i], c.density[i]), .5) : c.density[i];
        for (size_t d = 0; d < 3; ++d) c.sense[d] += grad[i].volume * s[d];
    }
    // a hairpin's net current lies across its axis: its sense is always automatic
    Vec reference = hairpin ? Vec{0, 0, 0} : options.reference;
    if (norm(reference) == 0 && ring) reference = {0, 0, 1};
    if (norm(reference) == 0) {
        std::vector<Vec> candidates{{0, 0, 1}};
        const double r = std::hypot(c.centroid[0], c.centroid[1]);
        if (r > 1e-9 * std::cbrt(c.volume)) {
            candidates.push_back({c.centroid[0] / r, c.centroid[1] / r, 0});
            candidates.push_back({-c.centroid[1] / r, c.centroid[0] / r, 0});
        }
        double best = -1;
        for (const Vec& v : candidates)
            if (std::abs(dot(v, c.sense)) > best + 1e-12 * norm(c.sense)) {
                best = std::abs(dot(v, c.sense));
                reference = v;
            }
    }
    const double along = dot(reference, c.sense);
    if (std::abs(along) <= 1e-9 * norm(reference) * norm(c.sense))
        fail("its " + std::string(c.kind == Conductor::Kind::Loop ? "moment" : "net current") + " is perpendicular to the reference direction (" +
             kindName(c.kind) + ")");
    if (along < 0) {
        for (Vec& d : c.density) d = scaled(d, -1);
        c.sense = scaled(c.sense, -1);
    }
    return c;
}
} // namespace

namespace {
// A conductor that goes on through a sector's sides, its pieces put together: a mesh of its own, tetrahedron i being that of
// the sector's tets[i] turned by turn[i] sectors.
struct Unfolded {
    TetMesh mesh;
    std::vector<size_t> tets; // ascending
    std::vector<int> turn;
    ExteriorFaces exterior;
    std::vector<SideFace> sides; // those it does not go through
};
Unfolded unfold(const TetMesh& m, const std::vector<std::pair<size_t, int>>& tets, const ExteriorFaces& exterior, const std::vector<SideFace>& sides,
                const std::set<NodeTriple>& open) {
    Unfolded u;
    std::map<std::pair<int, int>, int> node; // a master and the sectors it has been turned -> the node there
    std::map<int, std::pair<double, double>> turns;
    for (const auto& [t, turn] : tets) {
        std::array<int, 4> v{};
        for (size_t k = 0; k < 4; ++k) {
            const size_t n = size_t(m.tets[t][k]);
            const int at = m.sector.axis[n] ? 0 : turn + m.sector.turn[n];
            const auto [it, added] = node.emplace(std::make_pair(m.sector.master[n], at), int(u.mesh.nodes.size()));
            if (added) {
                const auto cs = turns.emplace(turn, std::make_pair(std::cos(turn * m.sector.angle()), std::sin(turn * m.sector.angle()))).first->second;
                u.mesh.nodes.push_back(turnedAboutZ(m.nodes[n], cs.first, cs.second));
            }
            v[k] = it->second;
        }
        u.tets.push_back(t);
        u.turn.push_back(turn);
        u.mesh.tets.push_back(v);
        u.mesh.tetEntity.push_back(1);
        for (size_t k = 0; k < 4; ++k) {
            NodeTriple from{}, to{};
            for (size_t j = 0, n = 0; j < 4; ++j)
                if (j != k) {
                    from[n] = m.tets[t][j];
                    to[n++] = v[j];
                }
            std::sort(from.begin(), from.end());
            std::sort(to.begin(), to.end());
            const auto out = std::lower_bound(exterior.begin(), exterior.end(), std::make_pair(from, uint8_t(0)));
            if (out != exterior.end() && out->first == from) u.exterior.push_back({to, out->second});
            const auto side = std::lower_bound(sides.begin(), sides.end(), SideFace{from, 0});
            if (side != sides.end() && side->key == from && !open.count(from)) u.sides.push_back({to, kNoTet});
        }
    }
    std::sort(u.exterior.begin(), u.exterior.end());
    std::sort(u.sides.begin(), u.sides.end());
    u.mesh.finish();
    return u;
}
} // namespace

std::vector<Conductor> findConductors(const TetMesh& m, const std::vector<uint8_t>& inside, const std::set<int>& naturalSurfaces,
                                      const CoilOptions& options) {
    ConductorParts parts;
    parts.material.reserve(inside.size());
    for (uint8_t in : inside) parts.material.push_back(in ? 0 : -1);
    return findConductors(m, parts, naturalSurfaces, options);
}

std::vector<Conductor> findConductors(const TetMesh& m, const ConductorParts& parts, const std::set<int>& naturalSurfaces, const CoilOptions& options) {
    const size_t T = m.tets.size();
    require(parts.material.size() == T, "findConductors: one mark per tetrahedron");
    require(parts.next.empty() || (parts.next.size() == T && m.sector.count > 0), "findConductors: the next sector's material per tetrahedron of a sector");
    require(m.tetEdges.size() == T, "findConductors: the mesh is not finished");
    // exterior faces (sorted nodes) and whether they are natural
    ExteriorFaces exterior;
    exterior.reserve(m.boundaryFaces.size());
    for (size_t f = 0; f < m.boundaryFaces.size(); ++f) {
        NodeTriple key = m.boundaryFaces[f];
        std::sort(key.begin(), key.end());
        bool natural = false;
        const int file = m.boundaryFaceFile[f];
        if (file >= 0)
            for (int g : m.groupsOfFace(size_t(file)))
                if (naturalSurfaces.count(g)) natural = true;
        exterior.emplace_back(key, uint8_t(natural ? 1 : 0));
    }
    std::sort(exterior.begin(), exterior.end());

    // the pieces: tetrahedra of one material joined through shared faces
    std::vector<size_t> marked;
    std::vector<int> index(T, -1);
    for (size_t t = 0; t < T; ++t)
        if (parts.material[t] >= 0) {
            index[t] = int(marked.size());
            marked.push_back(t);
        }
    UnionFind joined(marked.size());
    {
        const std::vector<FaceRecord> records = faceRecords(m, marked);
        for (size_t i = 0; i + 1 < records.size(); ++i)
            if (records[i].key == records[i + 1].key && parts.material[records[i].tet] == parts.material[records[i + 1].tet])
                joined.unite(index[records[i].tet], index[records[i + 1].tet]);
    }
    std::vector<int> piece(T, -1);
    std::vector<std::vector<size_t>> tets;
    for (size_t i = 0; i < marked.size(); ++i) {
        const size_t root = marked[size_t(joined.find(int(i)))]; // the piece's first tetrahedron
        if (root == marked[i]) {
            piece[root] = int(tets.size());
            tets.emplace_back();
        }
        piece[marked[i]] = piece[root];
        tets[size_t(piece[root])].push_back(marked[i]);
    }

    // the sides: which pieces go on there, and into which, so many sectors on
    struct Link {
        int to, turn;
    };
    std::vector<std::vector<Link>> links(tets.size());
    std::vector<SideFace> sides;
    std::set<NodeTriple> open; // the faces that a conductor goes through
    for (const TetMesh::JoinedFace& f : m.joinedFaces) {
        NodeTriple a = f.a, b = f.b;
        std::sort(a.begin(), a.end());
        std::sort(b.begin(), b.end());
        const size_t ta = size_t(f.tetA), tb = size_t(f.tetB);
        size_t otherA = tb, otherB = ta;
        if (!parts.next.empty() && piece[ta] >= 0 && piece[tb] >= 0) {
            // face a is face b turned by f.turn sectors: beyond the side at a lies b's copy
            const int copy = f.turn > 0 ? parts.next[tb] : parts.next[ta], there = f.turn > 0 ? parts.material[ta] : parts.material[tb];
            if (copy >= 0 && copy == there) {
                links[size_t(piece[ta])].push_back({piece[tb], f.turn});
                links[size_t(piece[tb])].push_back({piece[ta], -f.turn});
                open.insert(a);
                open.insert(b);
            } else if (copy >= 0) {
                otherA = otherB = kNoTet;
            }
        }
        sides.push_back({a, otherA});
        sides.push_back({b, otherB});
    }
    std::sort(sides.begin(), sides.end());

    std::vector<int> nodeScratch(m.nodes.size(), -1), edgeScratch(m.edges.size(), -1);
    std::vector<Conductor> out;
    std::vector<int> turn(tets.size());
    std::vector<uint8_t> seen(tets.size(), 0);
    for (size_t k = 0; k < tets.size(); ++k) {
        if (seen[k]) continue;
        seen[k] = 1;
        std::vector<int> found{int(k)}; // the conductor's pieces
        bool around = false;
        turn[k] = 0;
        for (size_t q = 0; q < found.size(); ++q)
            for (const Link& link : links[size_t(found[q])]) {
                const int at = turn[size_t(found[q])] + link.turn;
                if (!seen[size_t(link.to)]) {
                    seen[size_t(link.to)] = 1;
                    turn[size_t(link.to)] = at;
                    found.push_back(link.to);
                } else {
                    around = around || turn[size_t(link.to)] != at;
                }
            }
        // at home where its first material is, in the lowest of the sectors when it has that in several
        const auto materialOf = [&](int p) { return parts.material[tets[size_t(p)].front()]; };
        int home = found[0];
        for (int p : found)
            if (std::make_pair(materialOf(p), turn[size_t(p)]) < std::make_pair(materialOf(home), turn[size_t(home)])) home = p;
        const int material = materialOf(home), from = turn[size_t(home)];
        try {
            if (found.size() == 1) { // whole in the sector, or a ring round the axis
                const std::vector<FaceRecord> records = faceRecords(m, tets[k]);
                const size_t first = tets[k].front();
                out.push_back(analyse(m, std::move(tets[k]), records, exterior, sides, options, first, nodeScratch, edgeScratch));
                out.back().material = material;
                continue;
            }
            std::vector<std::pair<size_t, int>> all;
            for (int p : found)
                for (size_t t : tets[size_t(p)]) all.push_back({t, turn[size_t(p)] - from});
            std::sort(all.begin(), all.end());
            if (around)
                throw std::runtime_error("Coil conductor at tetrahedron " + std::to_string(all.front().first) + " (" + std::to_string(all.size()) +
                                         " tetrahedra): it goes on through the sector's sides into a copy of itself. Coils of one material that touch "
                                         "each other are one conductor: keep them apart, or give them materials of their own");
            Unfolded u = unfold(m, all, exterior, sides, open);
            std::vector<size_t> own(all.size());
            std::iota(own.begin(), own.end(), size_t(0));
            const std::vector<FaceRecord> records = faceRecords(u.mesh, own);
            std::vector<int> nodes(u.mesh.nodes.size(), -1), edges(u.mesh.edges.size(), -1);
            Conductor c = analyse(u.mesh, std::move(own), records, u.exterior, u.sides, options, all.front().first, nodes, edges);
            for (size_t i = 0; i < u.tets.size(); ++i) {
                if (u.turn[i] == 0) continue;
                const double back = -u.turn[i] * m.sector.angle();
                c.density[i] = scaled(turnedAboutZ(c.density[i], std::cos(back), std::sin(back)), m.sector.sign(u.turn[i]));
            }
            c.material = material;
            c.tets = std::move(u.tets);
            c.turn = std::move(u.turn);
            out.push_back(std::move(c));
        } catch (const std::runtime_error& e) {
            throw ConductorError(material, e.what());
        }
    }
    return out;
}

TetWinding conductorWinding(const Conductor& c, double scale) {
    TetWinding w;
    w.tets = c.tets;
    w.current.reserve(c.density.size());
    for (const Vec& d : c.density) w.current.push_back(scaled(d, scale));
    return w;
}
} // namespace omfdm::d3
