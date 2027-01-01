#pragma once
#include "force.h"
#include "tet.h"

namespace omfdm::d3 {
// Forces and torques on the bodies of a tetrahedral mesh that touch each other, air and the boundary: the method of
// contactVirtualWork (force.h) on Whitney tetrahedra. The weights live on the nodes (distance along the mesh's edges),
// B is constant in a tetrahedron, so every integral is exact:
//   F_C = - sum_t V_t T_t grad(g_C),  its torque with the lever arm of the centroid,
// with the stress T of tetStress (material law, lamination, magnetisation), and on every triangle between two bodies the
// term of a vanishing air gap. Bodies of non-magnetic tetrahedra only (coils) take their Lorentz force J x B V.
// The exterior faces are the boundary (weight 0 where no body touches), but for the mesh's flat ends along x, y and z that
// iron or a magnet reaches: a cut through the parts, such as a symmetry plane, left free. What a body pulls on across such
// a plane is not in its force.
// A sector of a machine (TetMesh::sector): a body is that of all its copies, and the rows are the sector's share of their
// forces. The machine's torque about z and force along z are `count` times those; its force across z is zero.
struct TetForceOptions {
    Vec torqueCentre{0, 0, 0}; // torque reference point [m]
    double weightPower = 4;    // the weight's power of the distance
    bool vanishingGap = true;  // the contacts' term; false leaves the owners' shares alone
    ContactOwners owners = ContactOwners::LowPermeability;
};
// B: per tetrahedron (TetResult::B); tetBody: -1 for air, else the body in [0, bodies); kind: its ContactKind. Returns
// bodies + 1 entries, the bodies and then the boundary; all of them add up to zero up to rounding.
std::vector<BodyForce> tetBodyForces(const TetModel& model, const std::vector<Vec>& B, const std::vector<int>& tetBody,
                                     const std::vector<uint8_t>& kind, int bodies, const TetForceOptions& options = {});
} // namespace omfdm::d3
