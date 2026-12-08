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
};

struct FemMesh {
    std::vector<MeshVertex> vertices;
    std::vector<MeshTriangle> triangles;
    std::vector<Contour> contours; // per-material pixel-edge loops (unsimplified)
    int nx = 0;
    int ny = 0;
    double dx = 0.0;
    double dy = 0.0;
    MeshQuality quality;
    std::string hash() const;
};

// Options for the mesh pipeline. All lengths are in metres.
struct MeshBuildOptions {
    double boundaryTolerance = 0.0; // 0 -> 0.5*dx
    double minSpacing = 0.0;        // 0 -> dx
    double maxSpacing = 0.0;        // 0 -> 10*dx
    double boundaryAttraction = 0.6;
    double minAngleDeg = 25.0;
    double maxGrowthRatio = 1.4;
    int maxNodes = 200000;
    bool subpixelBoundaries = false;
    // Opposite sides get identical node positions (left/right, bottom/top).
    bool periodicX = false;
    bool periodicY = false;
};

// Material descriptor used by the mask builder.
struct MaterialDesc {
    std::string name;
    std::array<uint8_t, 3> rgb = {255, 255, 255};
    bool antiAliasing = false;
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
    // clamped to the nodal domain. Outer boundaries are CCW, holes are CW.
    // The mesh itself is constrained by shared interface chains (build()).
    static std::vector<Contour> extractContours(const std::vector<int>& mask,
                                                int nx, int ny,
                                                double dx, double dy);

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
    // set quality.passed. Uses mesh.nx/ny/dx/dy for the domain rectangle.
    static void evaluateQuality(FemMesh& mesh, const MeshBuildOptions& opts,
                                bool refinementFailed = false);
};

} // namespace fem
} // namespace omfdm

#endif // FEMMESH_H
