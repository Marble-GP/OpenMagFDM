#pragma once

#include "voxelizer.h"

namespace omfdm::voxel {
// The cross-section of a model in the plane z = zMm, written as a polygon section: the input of the 3D
// solver's section geometry kernel (solver3d/section_geometry.h, polygonSection). Every solid that the plane
// cuts becomes one part, in solid order (a later part covers an earlier one where they overlap), with its
// section loops: straight segments as plain vertices [x, y], circular arcs as [x, y, bulge] (DXF bulge,
// tan(sweep / 4), counter-clockwise positive, arcs over half a turn split in two), whole circles as
// {"center", "radius"}, any other curve as a polyline within deflectionMm. Lengths in millimetres.
// STL models (Model::sourceFormat "stl") are cut triangle by triangle and their chords fitted (meshSections, stl.h).
struct SectionOptions {
    double zMm = 0;
    double deflectionMm = 2e-4;        // polylines of curves that are neither lines nor circles
    bool hasBox = false;               // the domain box; default: the model's x-y bounds and 5 % more on each side
    std::array<double, 4> boxMm{};     // x0, y0, x1, y1
    double fitToleranceMm = 1e-4;      // STL: largest distance of a section point from its fitted line or arc
    double cornerDeg = 20;             // STL: a larger turn between two chords is a corner, never inside an arc
};
struct SectionSummary {
    int parts = 0, loops = 0, circles = 0, lines = 0, arcs = 0, polylines = 0;
};

// partData: null, or an array with one object per solid whose keys are copied into its part (role, phase, ...).
// Throws when the plane cuts no solid, lies on a face of a solid, or leaves an open loop.
nlohmann::json sectionJson(const Model& model, const SectionOptions& options, const nlohmann::json& partData,
                           SectionSummary* summary = nullptr);
} // namespace omfdm::voxel
