#pragma once
#include <cmath>
#include <vector>
#include "tet_mesh.h"

// The whole machine made of a sector's mesh (TetMesh::sector) and its copies, for the tests that compare the two: copy k of
// tetrahedron t is k T + t, of the file face f k F + f; node[k][n] is that of the sector's node n.
struct WholeOfSector {
    omfdm::d3::TetMesh mesh; // to be finished
    std::vector<std::vector<int>> node;
};
inline WholeOfSector replicate(const omfdm::d3::TetMesh& s) {
    const int count = s.sector.count;
    const size_t N = s.nodes.size();
    WholeOfSector w;
    w.node.assign(size_t(count), std::vector<int>(N, -1));
    for (int k = 0; k < count; ++k)
        for (size_t n = 0; n < N; ++n) {
            if (s.sector.master[n] != int(n)) continue;
            if (k > 0 && s.sector.axis[n]) {
                w.node[size_t(k)][n] = w.node[0][n];
                continue;
            }
            w.node[size_t(k)][n] = int(w.mesh.nodes.size());
            w.mesh.nodes.push_back(omfdm::d3::turnedAboutZ(s.nodes[n], std::cos(k * s.sector.angle()), std::sin(k * s.sector.angle())));
        }
    for (int k = 0; k < count; ++k)
        for (size_t n = 0; n < N; ++n)
            if (s.sector.master[n] != int(n)) w.node[size_t(k)][n] = w.node[size_t((((k + s.sector.turn[n]) % count) + count) % count)][size_t(s.sector.master[n])];
    for (int k = 0; k < count; ++k) {
        for (size_t t = 0; t < s.tets.size(); ++t) {
            std::array<int, 4> v = s.tets[t];
            for (int& n : v) n = w.node[size_t(k)][size_t(n)];
            w.mesh.tets.push_back(v);
            w.mesh.tetEntity.push_back(s.tetEntity[t]);
        }
        for (size_t f = 0; f < s.faces.size(); ++f) {
            std::array<int, 3> v = s.faces[f];
            for (int& n : v) n = w.node[size_t(k)][size_t(n)];
            w.mesh.faces.push_back(v);
            w.mesh.faceEntity.push_back(s.faceEntity[f]);
        }
    }
    return w;
}
