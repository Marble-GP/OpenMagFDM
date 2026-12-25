#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

// Surfaces of revolution about the z axis, given by their section in the (r, z) half plane: the sliding surfaces of
// rotating machines (gmsh_machine.h, tet_machine.h). A cylinder (radial gap) is a line along z, a plane (axial gap) a line
// along r, a cone an inclined one; any polyline of them works alike.
namespace omfdm::d3 {
using ProfilePoint = std::array<double, 2>; // (r, z) [m]
struct ProfileSegment {
    ProfilePoint a, b;
};
struct ProfileFoot {
    double distance = std::numeric_limits<double>::infinity();
    ProfilePoint at{0, 0}; // the nearest point of the surface's section
};
// The distance of a point (r, z) from the surface, and its foot there.
inline ProfileFoot profileFoot(const std::vector<ProfileSegment>& segments, const ProfilePoint& x) {
    ProfileFoot best;
    for (const ProfileSegment& s : segments) {
        const double dr = s.b[0] - s.a[0], dz = s.b[1] - s.a[1], l2 = dr * dr + dz * dz;
        const double t = l2 > 0 ? std::clamp(((x[0] - s.a[0]) * dr + (x[1] - s.a[1]) * dz) / l2, 0.0, 1.0) : 0.0;
        const ProfilePoint at{s.a[0] + t * dr, s.a[1] + t * dz};
        const double d = std::hypot(x[0] - at[0], x[1] - at[1]);
        if (d < best.distance) best = {d, at};
    }
    return best;
}
} // namespace omfdm::d3
