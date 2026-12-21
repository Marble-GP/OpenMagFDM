#pragma once
// Image-based 2D FEM mesh pipeline (Phase 0).
// Produces a constrained Delaunay triangulation of the material regions
// described by a colour-coded model image.
#ifndef FEMMESH_H
#define FEMMESH_H

#define _USE_MATH_DEFINES
#include <cmath>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#include <opencv2/opencv.hpp>
#include <Eigen/Dense>

#include <array>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace omfdm {
namespace fem {

struct Point2D {
    double x = 0.0;
    double y = 0.0;
};

struct MeshVertex {
    Point2D p;
    int material = 0;     // index into the material list
    bool boundary = false;
    int contourId = -1;
};

struct MeshTriangle {
    int v[3] = {0, 0, 0};
    int material = 0;
};

struct Contour {
    std::vector<Point2D> points; // metres, CCW outer / CW hole
    int materialInside = 0;
    int materialOutside = 0;
    bool isHole = false;
};

struct MeshQuality {
    double minAngleDeg = 0.0;
    double maxAngleDeg = 0.0;
    int invertedCount = 0;
    int nonConformingCount = 0;
    // (sum of triangle areas - domain area) / domain area.
    // Negative: uncovered hole; positive: overlapping triangles.
    double coverageError = 0.0;
    bool passed = false;
    std::string failureReason;
    // The element sizes need more than MeshBuildOptions::maxNodes nodes.
    bool tooLarge = false;
};

// Rectangle covered by the mesh. Pixel (i, j) is the point (i*dx, j*dy). A
// nonperiodic direction spans the pixel points [0, (n-1)*d], so its edge pixels
// are half cells; a periodic one spans the full cells [-d/2, (n-1/2)*d], so its
// period is n*d, as in the FDM.
struct DomainRect {
    double x0 = 0.0, x1 = 0.0, y0 = 0.0, y1 = 0.0;
};
inline DomainRect domainRect(int nx, int ny, double dx, double dy, bool periodicX, bool periodicY) {
    DomainRect d;
    d.x0 = periodicX ? -0.5 * dx : 0.0;
    d.x1 = periodicX ? (nx - 0.5) * dx : (nx - 1) * dx;
    d.y0 = periodicY ? -0.5 * dy : 0.0;
    d.y1 = periodicY ? (ny - 0.5) * dy : (ny - 1) * dy;
    return d;
}

// Polar image lattice (coordinate_system: polar), as the FDM: pixel (i, j),
// j counted from the bottom row, is the point at radius r = rStart + a*dr and
// angle theta = thetaOffset + b*dtheta about the origin, where (a, b) = (i, j)
// when r runs along the columns (r_orientation horizontal) and (j, i) when it
// runs along the rows. Lattice coordinates are in pixel units.
struct PolarLattice {
    bool enabled = false;
    bool rOnColumns = true;
    double rStart = 0.0, dr = 0.0, dtheta = 0.0, thetaOffset = 0.0;
    // theta is periodic over the full turn: the two theta sides are one ray
    // and the domain is an annulus (or a disc) without theta sides.
    bool fullTurn = false;
    // Lower end of the angular index range [branchLow, branchLow + 2 pi/dtheta)
    // that toLattice returns (set by the mesh builder from the domain).
    double branchLow = -0.5;
    Point2D toPhysical(double i, double j) const {
        const double a = rOnColumns ? i : j, b = rOnColumns ? j : i;
        const double r = rStart + a * dr, th = thetaOffset + b * dtheta;
        return {r * std::cos(th), r * std::sin(th)};
    }
    Point2D toLattice(const Point2D& p) const {
        const double a = (std::hypot(p.x, p.y) - rStart) / dr;
        const double turn = 2.0 * M_PI / dtheta;
        double b = (std::atan2(p.y, p.x) - thetaOffset) / dtheta;
        b -= turn * std::floor((b - branchLow) / turn);
        return rOnColumns ? Point2D{a, b} : Point2D{b, a};
    }
    // Area of pixel (i, j): its radial cell clipped to [rStart, rEnd] with
    // half cells at the two radial ends, as the FDM integrates.
    double pixelArea(int i, int j, int nx, int ny) const {
        const int a = rOnColumns ? i : j, na = rOnColumns ? nx : ny;
        const double lo = std::max(0.0, a - 0.5), hi = std::min(na - 1.0, a + 0.5);
        const double r0 = rStart + lo * dr, r1 = rStart + hi * dr;
        return 0.5 * (r1 * r1 - r0 * r0) * dtheta;
    }
};

struct FemMesh {
    std::vector<MeshVertex> vertices;
    std::vector<MeshTriangle> triangles;
    std::vector<Contour> contours; // per-material pixel-edge loops (unsimplified)
    int nx = 0;
    int ny = 0;
    double dx = 0.0;
    double dy = 0.0;
    // Polar lattice: vertices are in metres, dx = dy = 1 (lattice units).
    PolarLattice polar;
    MeshQuality quality;
    // Interior nodes added for narrow gaps between bodies (gap_layers).
    int gapNodes = 0;
    std::string hash() const;
    // Lattice coordinates (pixel units) of a point in metres.
    Point2D lattice(const Point2D& p) const {
        return polar.enabled ? polar.toLattice(p) : Point2D{p.x / dx, p.y / dy};
    }
};

// Options for the mesh pipeline. All lengths are in metres.
struct MeshBuildOptions {
    double boundaryTolerance = 0.0; // 0 -> 0.5*min(dx,dy)
    double minSpacing = 0.0;        // 0 -> dx
    double maxSpacing = 0.0;        // 0 -> 10*dx
    double minAngleDeg = 25.0;
    // solver.fem.mesh.max_growth_ratio g: the target element size grows by at
    // most (g - 1) times the distance from the interfaces and the walls (where
    // it is minSpacing) and from a finer material. 0: no grading (the sizes
    // change at the interfaces; the angle refinement grades the mesh).
    double maxGrowthRatio = 0.0;
    // Node budget: a guard against sizes far finer than intended. 1.1 million
    // nodes peak at about 3 GB.
    int maxNodes = 2000000;
    bool subpixelBoundaries = false;
    // Opposite sides get identical node positions (left/right, bottom/top).
    // With a polar lattice these are the lattice directions (the theta one).
    bool periodicX = false;
    bool periodicY = false;
    // Polar image lattice; the lengths above stay in metres.
    PolarLattice polar;
    // solver.fem.mesh.gap_layers: an air gap between two different bodies
    // (connected regions of MaterialDesc::body pixels) narrower than
    // gapLayers * minSpacing gets extra interior nodes, about gapLayers
    // element layers across. 0 disables.
    int gapLayers = 0;
};

// Material descriptor used by the mask builder.
struct MaterialDesc {
    std::string name;
    std::array<uint8_t, 3> rgb = {255, 255, 255};
    bool antiAliasing = false;
    // A body: a current, a magnetization or mu_r != 1 (the gap mesh and the
    // force clusters); air and source-free mu_r = 1 regions are not.
    bool body = false;
    // materials.<name>.fem_max_spacing [m]: the target element size inside
    // the material in place of MeshBuildOptions::maxSpacing; 0: that one.
    double maxSpacing = 0.0;
};

// Material index used for pixels whose RGB matches no configured material.
// Such pixels are implicit air (mu_r = 1, no source); they are part of the
// physical domain and are meshed, but never alias material 0.
constexpr int kImplicitAirMaterial = -1;

// Maximum |coverageError| accepted by the mesh quality gate.
constexpr double kCoverageTolerance = 1e-6;

// Ruppert refinement target. Measured on rectangle, circle, L-shape, thin
// coil, slanted bar and touching-material images at 128/256 px: the CDT
// refinement reaches its target angle (within ~1 deg) up to 32 deg, while a
// 35 deg target does not terminate before max_nodes (FEM_MESH_TOO_LARGE).
// The target therefore sits 1 deg above the gate, never below the 20 deg
// Ruppert range (cheap and well-shaped) and never above 32 deg.
constexpr double kRefineTargetFloorDeg = 20.0;
constexpr double kRefineTargetCapDeg = 32.0;
// Largest accepted min_angle_deg gate (its target, gate + 1, stays <= cap).
constexpr double kMaxMinAngleGateDeg = 30.0;
inline double refinementTargetDeg(double minAngleGateDeg) {
    double t = minAngleGateDeg + 1.0;
    if (t < kRefineTargetFloorDeg) t = kRefineTargetFloorDeg;
    if (t > kRefineTargetCapDeg) t = kRefineTargetCapDeg;
    return t;
}

class MeshBuilder {
public:
    // Build a per-pixel material index mask (nx*ny) from an already-flipped
    // RGB image. Unmatched pixels get kImplicitAirMaterial. Exact RGB equality,
    // matching MagneticFieldAnalyzer::setupMaterialProperties.
    static std::vector<int> buildMask(const cv::Mat& imageRgb,
                                      const std::vector<MaterialDesc>& materials);

    // Extract closed per-material boundary loops (in metres) along pixel
    // edges, halfway between pixel centres (the FDM interface position),
    // clamped to the domain (domainRect). Outer boundaries are CCW, holes CW.
    // The mesh itself is constrained by shared interface chains (build()).
    static std::vector<Contour> extractContours(const std::vector<int>& mask,
                                                int nx, int ny,
                                                double dx, double dy,
                                                bool periodicX = false,
                                                bool periodicY = false);

    // Douglas-Peucker + arc-length resampling. Returns the simplified contour.
    static std::vector<Point2D> simplifyContour(const std::vector<Point2D>& in,
                                                double tolerance,
                                                double minSpacing,
                                                double maxSpacing);

    // Full pipeline. On failure returns a mesh with quality.passed==false and
    // quality.failureReason set; never throws for quality failures.
    static FemMesh build(const cv::Mat& imageRgb,
                         const std::vector<MaterialDesc>& materials,
                         double dx, double dy,
                         const MeshBuildOptions& opts,
                         const std::vector<Point2D>& extraInterior = {});

    // Fill mesh.quality (angles, inversion, conformity, domain coverage) and
    // set quality.passed. The domain is domainRect(mesh.nx/ny/dx/dy, opts).
    static void evaluateQuality(FemMesh& mesh, const MeshBuildOptions& opts,
                                bool refinementFailed = false);
};

} // namespace fem
} // namespace omfdm

#endif // FEMMESH_H
