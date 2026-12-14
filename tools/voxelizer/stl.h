#pragma once

#include "section.h"

namespace omfdm::voxel {
// An STL model (binary or ASCII) as closed solids. Vertices with equal coordinates are one vertex; triangles
// joined across edges that exactly two triangles share form patches, and where more triangles meet at an edge
// (solids touching each other, coincident faces triangulated differently), the open patches are joined by the
// pairing of their faces around the edge that leaves every solid the widest wedge. Every closed shell of positive
// volume is a solid (in the order of its first triangle); a shell of negative volume inside a solid is its cavity.
// A model whose total volume is negative is turned inside out. Throws on open meshes, inconsistent orientation
// and shells that do not close. unitMm: the length of one STL unit in millimetres.
Model readStl(const std::filesystem::path& path, double unitMm = 1);
bool isStlPath(const std::filesystem::path& path);

// The section of one solid: polygon section loops and circles, and the x-y range they cover.
struct SectionLoops {
    nlohmann::json loops = nlohmann::json::array(), circles = nlohmann::json::array();
    std::array<double, 4> xy{1e300, 1e300, -1e300, -1e300};
};

// Sections of the mesh solids of an STL model at z = options.zMm (one entry per solid, empty when not cut). The
// chord polylines become lines and arcs: collinear points (triangle diagonals) are dropped, a run of at least three
// chords turning the same way by less than options.cornerDeg whose points lie on one circle within
// options.fitToleranceMm is an arc, every other chord a line. Circles of different solids within the fit tolerance
// are made one, and arc ends move onto their circle, so boundaries shared by two solids coincide.
std::vector<SectionLoops> meshSections(const Model& model, const SectionOptions& options, double tolerance,
                                       SectionSummary& summary);
} // namespace omfdm::voxel
