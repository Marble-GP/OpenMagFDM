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
// d_D the grid distance from the nodes of D (on prisms d^-p replaces 1/d, p = 4 by default: see below).
// Only air cells deform, so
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
// leave them free). On prisms the weight is g_C = d_C^-p / sum_D d_D^-p with p = `weightPower` (4): the
// deformation then stays in the air between the bodies (the gap) instead of reaching into slots and pockets far
// from them. With p = 1 the IEEJ-D rotor torque kept a +0.2..0.75 % bias that refining the mesh did not remove;
// with p = 4 it converges to Arkkio (0.03 %).
struct PrismVirtualWorkOptions {
    Vec torqueCentre{0, 0, 0};         // torque reference point [m]
    bool wallEnds = false;
    double weightPower = 4;            // p above (> 0); 1 is the voxel weight
    double airReluctivity = 1 / (4e-7 * 3.14159265358979323846); // nu of the air prisms [m/H]
};
// prismClass as cellClass above (0 air, 1 rest, 2 + k body k). Returns bodies + 1 entries: the bodies, then the
// rest (class-1 prisms and the walls); all of them add up to zero up to rounding.
std::vector<BodyForce> partitionVirtualWork(const PrismMesh& mesh, const std::vector<double>& a, const std::vector<int>& prismClass,
                                            int bodies, const PrismVirtualWorkOptions& options = {}, size_t* contacts = nullptr);

// Bodies that may touch each other and the boundary, every solid in some body (no "rest" of solids). The weight of a
// body is 1 on its nodes and 0 on the other bodies' nodes; where bodies meet, the magnetised ones (iron, magnets)
// among them share the node equally, or all of them when none is magnetised (a coil against iron leaves the node to
// the iron); a node of the boundary that no body touches is the boundary's (an extra seed, so the boundary under a
// body moves with it: it is the body's outer surface, with no field beyond). The weight then varies inside solids
// too, so every prism is integrated with its material's stress T = H (x) B - w' I (`stress`, prismStress in prism.h),
// the derivative of its energy under the deformation:
//   F_C = - sum over prisms of int T grad(g_C) dV.
// In the continuum this is, for every body, the jump of T across each interface of the body times the body's weight
// there (1 against air, a coil or the boundary; the share at a contact) plus its Lorentz force int J x B; the jump
// between two parts of one material vanishes, so a cut through iron carries no force. Bodies surrounded by air get
// partitionVirtualWork's value for the same seeds (up to rounding).
struct ContactVirtualWorkOptions {
    Vec torqueCentre{0, 0, 0}; // torque reference point [m]
    double weightPower = 4;    // the weight's power of the distance (PrismVirtualWorkOptions)
    bool wallEnds = false;     // the bottom and top planes are boundary too (no body may reach them; see above)
    // T_ij of prism `prism` at B: the force direction i against the weight gradient j (required)
    std::function<void(size_t prism, const Vec& B, double T[3][3])> stress;
};
// prismBody: per prism, -1 for air, else its body in [0, bodies); magnetic: per prism, iron or magnet. Returns
// bodies + 1 entries, the bodies and then the boundary; all of them add up to zero up to rounding.
std::vector<BodyForce> contactVirtualWork(const PrismMesh& mesh, const std::vector<double>& a, const std::vector<int>& prismBody,
                                          const std::vector<uint8_t>& magnetic, int bodies, const ContactVirtualWorkOptions& options);
} // namespace omfdm::d3
