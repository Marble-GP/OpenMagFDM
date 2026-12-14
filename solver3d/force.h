#pragma once
#include "magneto.h"
#include "prism.h"
#include <functional>

namespace omfdm::d3 {
// Force and torque on rigid bodies by partition-of-unity virtual work (the 3D
// counterpart of the FEM engine's virtualWorkForces of the 2D solver).
//
// A rigid motion of body C is spread into the surrounding air by a weight g_C: 1 on
// C, 0 on every other body and on the walls, and in between
//   g_C = (1 / d_C) / sum_D (1 / d_D),
// d_D the grid distance from the nodes of D. Only air cells deform, so
//   F_C = - sum over air cells of V T grad(g_C),   T = nu_air (B B - |B|^2 I / 2),
// (nu_air is the reluctivity of the cell itself), and the torque about a point is the sum of (c - o) x dF at the cell centroids
// (T is symmetric, so the rotation of the weight adds nothing). The weights of all
// bodies and of the rest add up to 1, so the forces of all bodies and the walls
// balance exactly and a lone body (g = 1) feels no force. Nothing is differenced
// between solutions: one field, no extra solve.
struct BodyForce {
    Vec force{}, torque{};
    double scale = 0;            // sum |T grad g| V of the body, the natural magnitude of its force
};

struct VirtualWorkOptions {
    Vec origin{0, 0, 0};                 // position of node (0,0,0) in the frame torques are taken in [m]
    Vec torqueCentre{0, 0, 0};           // torque reference point in that frame [m]
    bool wallAxis[3] = {true, true, false}; // outer box faces that are walls (g = 0): a z-extruded model must not use z
    // Optional: called for every air cell that contributes, with its force and the centroid in the torque frame.
    std::function<void(int body, const Index& cell, const Vec& force, const Vec& centre)> visitor;
};

// cellClass: 0 = air (stress is integrated), 1 = rest (other solids: seeds of weight 0),
// 2 + k = body k. A node that touches body k gets that body's seed; a node shared by a body and the
// rest belongs to the body (counted in `contacts` when given).
std::vector<BodyForce> partitionVirtualWork(const MagnetoModel& model, const MagnetoResult& result, const std::vector<int>& cellClass,
                                            int bodies, const VirtualWorkOptions& options = {}, size_t* contacts = nullptr);

// The same on the prism mesh (prism.h). The weights live on the mesh nodes, d_D is the distance along mesh
// edges, and g_C is interpolated like a prism's position (linear on the triangle, linear in z); the stress of
// the air prisms is integrated with the element's six-point rule. The outer boundary of the section is a wall;
// the bottom and top planes are walls only with `wallEnds` (an extruded model whose bodies reach the ends must
// leave them free).
struct PrismVirtualWorkOptions {
    Vec torqueCentre{0, 0, 0};         // torque reference point [m]
    bool wallEnds = false;
    double airReluctivity = 1 / (4e-7 * 3.14159265358979323846); // nu of the air prisms [m/H]
};
// prismClass as cellClass above (0 air, 1 rest, 2 + k body k). Returns bodies + 1 entries: the bodies, then the
// rest (class-1 prisms and the walls); all of them add up to zero up to rounding.
std::vector<BodyForce> partitionVirtualWork(const PrismMesh& mesh, const std::vector<double>& a, const std::vector<int>& prismClass,
                                            int bodies, const PrismVirtualWorkOptions& options = {}, size_t* contacts = nullptr);
} // namespace omfdm::d3
