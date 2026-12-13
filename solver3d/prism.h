#pragma once
#include <cstdint>
#include <functional>
#include "magneto.h"

// Magnetostatics with lowest-order edge (Nedelec) elements on right triangular prisms: a body-fitted
// 2D triangulation of the cross-section extruded through z levels. Interfaces follow the geometry (no
// staircase), the layers can be thin in-plane and long along z (laminated stacks), and a structured
// cylindrical band in the air gap (section_mesh.h) slides by whole angular steps for rotation.
//
//   curl(nu curl A) = J + curl(M0)  in weak form: sum_e a_e int nu curl N_e . curl N_f
//                                             = int J . N_f + int M0 . curl N_f
//
// Element basis on the prism (barycentric l_i of the triangle, zeta = (z - z0)/h):
//   horizontal edge i->j of the bottom (top) triangle: (l_i grad l_j - l_j grad l_i)(1 - zeta) (zeta)
//   vertical edge at vertex i:                         l_i grad zeta
// A z-invariant problem (current and magnetisation in the plane normal, Dirichlet ends) keeps only the
// vertical unknowns and reproduces the 2D P1 solution of the same triangulation exactly.
namespace omfdm::d3 {
struct TriMesh2D {
    std::vector<std::array<double, 2>> nodes;  // [m]
    std::vector<std::array<int, 3>> triangles; // counter-clockwise
    std::vector<int> region;                   // per triangle (free use by the caller)
};

// Unique edges (node pairs a < b) of a triangulation; per triangle its edges 0: v0-v1, 1: v1-v2,
// 2: v2-v0. A boundary edge belongs to one triangle, a boundary node to a boundary edge.
struct TriEdges {
    std::vector<std::array<int, 2>> edges;
    std::vector<std::array<int, 3>> triangleEdges;
    std::vector<uint8_t> boundaryEdge, boundaryNode;
};
TriEdges triangleEdges(const TriMesh2D& mesh);

// The section extruded through increasing z levels. Node (n, level l) is l*N + n, prism (t, layer l)
// is l*T + t. Edge unknowns: horizontal edge (e, level l) is l*E + e, vertical edge (n, layer l) is
// H + l*N + n with H = levels*E; edges point from the lower to the higher node index, and upwards.
struct PrismMesh {
    TriMesh2D section;
    TriEdges topology;
    std::vector<double> z;
    PrismMesh() = default;
    PrismMesh(TriMesh2D section, std::vector<double> levels);
    size_t layers() const { return z.size() - 1; }
    size_t sectionNodes() const { return section.nodes.size(); }
    size_t sectionTriangles() const { return section.triangles.size(); }
    size_t prisms() const { return sectionTriangles() * layers(); }
    size_t nodes() const { return sectionNodes() * z.size(); }
    size_t horizontalEdges() const { return topology.edges.size() * z.size(); }
    size_t edges() const { return horizontalEdges() + sectionNodes() * layers(); }
    Vec node(size_t i) const;
    std::array<size_t, 2> edgeNodes(size_t edge) const;
    Vec centroid(size_t prism) const;
};

struct PrismModel {
    const PrismMesh* mesh = nullptr;
    std::vector<double> nu;          // per prism [m/H]
    std::vector<Vec> magnetization;  // optional M0 per prism [A/m] (H = nu B - M0)
    std::vector<Vec> current;        // optional J per prism [A/m^2]
    std::function<Vec(const Vec&)> currentField;      // optional J(x), integrated with the element quadrature
    std::function<Vec(const Vec&)> boundaryPotential; // optional A(x) on the Dirichlet edges (Simpson line integral)
    // Tangential A = 0 on the bottom and top level (flux parallel to them); false leaves them natural
    // (H x n = 0). The section's outer boundary is always Dirichlet.
    bool dirichletEnds = true;
    // Optional initial guess for the edge unknowns (all edges, mesh numbering): warm start of a sequence
    // of nearby problems. Dirichlet edges keep their boundary values.
    const std::vector<double>* initial = nullptr;
};

struct PrismResult {
    std::vector<double> a;     // line integrals of A on all edges [Wb]
    std::vector<Vec> B;        // flux density at each prism centroid [T]
    bool converged = false;
    int iterations = 0;
    double relativeResidual = 0;
    double sourceDivergence = 0; // max |G^T f| / max |f| before the projection
    double energy = 0;           // 1/2 int nu |B|^2 [J]
    // 1/2 f.a with the (projected) source vector f: the magnetic co-energy up to a constant that does not
    // depend on the rotor position or the currents (for zero boundary data). Torque = dW'/dtheta at fixed
    // currents.
    double coenergy = 0;
    double setupSeconds = 0, solveSeconds = 0;
    size_t unknowns = 0, nonzeros = 0;
};

PrismResult solvePrism(const PrismModel& model, const MagnetoOptions& options = {});

// Flux density inside a prism at barycentric (l0, l1, 1 - l0 - l1) and zeta in [0, 1].
Vec prismB(const PrismMesh& mesh, const std::vector<double>& a, size_t prism, double l0, double l1, double zeta);

// Six-point rule (triangle edge midpoints x two-point Gauss in z), exact for the products of two
// fields of the element: f(prism, point, weight, B at the point).
void forEachQuadraturePoint(const PrismMesh& mesh, const std::vector<double>& a,
                            const std::function<bool(size_t prism)>& select,
                            const std::function<void(size_t prism, const Vec& x, double weight, const Vec& B)>& f);
} // namespace omfdm::d3
