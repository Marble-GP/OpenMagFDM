#pragma once
#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>
#include "core.h"

// Unstructured tetrahedral meshes of a whole 3D model, from any mesher that writes Gmsh's .msh format (Gmsh itself,
// or Netgen and others through it). The mesher is never linked: the file is read here.
//
// Volumes and surfaces carry Gmsh's elementary entity tags; physical groups (tag and name) are attached to entities,
// so one entity can belong to several groups (a material and a moving body, say).
namespace omfdm::d3 {
// A mesh that is one of `count` equal parts of a machine round the z axis, between the half planes at the angles `start`
// and start + 2 pi / count. Node n is where its master would be after turn[n] sectors, and the field there is the
// master's turned with it, of the other sign after an odd number of sectors when `anti`. Such nodes are those of the
// second side (one sector ahead of the first's) and the rotor's nodes on a sliding surface (tet_machine.h).
struct TetSector {
    int count = 0; // 0: a whole model
    bool anti = false;
    double start = 0;
    std::vector<int> master, turn; // per node; a node that stands for no other is its own master, 0 sectors ahead
    std::vector<uint8_t> axis;     // per node: on the z axis (any turn leaves it there)
    double angle() const { return 2 * 3.14159265358979323846 / count; }
    int sign(int turns) const { return anti && turns % 2 != 0 ? -1 : 1; }
};
Vec turnedAboutZ(const Vec& v, double cosine, double sine);

struct TetMesh {
    std::vector<Vec> nodes;                  // [m]
    std::vector<std::array<int, 4>> tets;    // positive volume (TetMesh::finish reorders)
    std::vector<int> tetEntity;              // elementary volume tag per tetrahedron
    std::vector<std::array<int, 3>> faces;   // triangles of the file's surfaces (boundaries, interfaces)
    std::vector<int> faceEntity;             // elementary surface tag per triangle
    // physical groups: entity tag -> its group tags, per dimension (2: surfaces, 3: volumes), and group names
    std::map<int, std::vector<int>> volumeGroups, surfaceGroups;
    std::map<int, std::string> volumeNames, surfaceNames;

    // Derived by finish(): unique edges (a < b; the edge points from a to b), per tetrahedron its six edges in the
    // local order (0,1) (0,2) (0,3) (1,2) (1,3) (2,3), and the exterior faces (on one tetrahedron) with that
    // tetrahedron and the file triangle covering them (-1: none).
    std::vector<std::array<int, 2>> edges;
    std::vector<std::array<int, 6>> tetEdges;
    std::vector<std::array<int, 3>> boundaryFaces; // outward (right-hand normal points out of the mesh)
    std::vector<int> boundaryFaceTet, boundaryFaceFile;

    // A sector (setSector, machineMesh): its nodes' masters, and from finish() what they make one: per edge the edge whose
    // value it has and the factor on it, and the pairs of faces that lie on each other once turned, which are no exterior
    // faces. Corner k of face a is corner k of face b turned by `turn` sectors.
    TetSector sector;
    std::vector<int> edgeMaster;
    std::vector<int8_t> edgeSign;
    struct JoinedFace {
        std::array<int, 3> a, b;
        int tetA, tetB, turn;
    };
    std::vector<JoinedFace> joinedFaces;

    size_t tetrahedra() const { return tets.size(); }
    double volume(size_t t) const;
    // Shape quality 12 (3 V)^(2/3) / sum of squared edge lengths: 1 for the regular tetrahedron, 0 when flat.
    double shape(size_t t) const;
    Vec centroid(size_t t) const;
    // Orients every tetrahedron positively (degenerate ones are an error) and builds the derived topology.
    void finish();
    // Makes the finished mesh a sector: pairs the nodes of its sides, which must be meshed alike, and finishes it again.
    void setSector(int count, bool anti, double start);
    // The physical groups of a tetrahedron's / file face's entity (empty when it has none).
    const std::vector<int>& groupsOfTet(size_t t) const;
    const std::vector<int>& groupsOfFace(size_t f) const;
    // Tag of the named group of that dimension (3 or 2), or -1.
    int volumeGroup(const std::string& name) const;
    int surfaceGroup(const std::string& name) const;
};
constexpr int kTetEdge[6][2] = {{0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}};

// Reads a Gmsh mesh: format 4.1 (ASCII or binary) or 2.2 (ASCII). Coordinates are multiplied by `scale` (1e-3 for a
// model drawn in millimetres). Kept: first-order tetrahedra (type 4) and triangles (type 2); points and lines are
// skipped. Other volume elements (hexahedra, prisms, pyramids) and second-order elements are an error. In format 2.2
// an element listed once per physical group is kept once, with all its groups on its entity. Returns a finished mesh.
TetMesh readGmsh(const fs::path& path, double scale = 1.0);
// Writes the mesh as Gmsh 4.1 ASCII: its nodes, tetrahedra and file faces with their entities and physical groups.
// readGmsh gives the same mesh back (nodes no element uses are dropped there).
void writeGmsh(const fs::path& path, const TetMesh& mesh);

// VTK unstructured grid of the tetrahedra: the entity tag, the first physical group (0: none) and optional
// per-tetrahedron vectors and scalars.
void writeTetVtu(const fs::path& path, const TetMesh& mesh,
                 const std::vector<std::pair<std::string, const std::vector<Vec>*>>& vectors = {},
                 const std::vector<std::pair<std::string, const std::vector<double>*>>& scalars = {});
} // namespace omfdm::d3
