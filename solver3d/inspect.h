#pragma once
#include "core.h"

// What a model file holds, for writing a case around it (MagFEM3D --inspect): the parts of a polygon section, the solids
// of a CAD file or the physical groups of a Gmsh mesh, with their extents.
namespace omfdm::d3 {
// `file` by its extension, all lengths in metres:
//   .json  a polygon section: {"kind": "polygons", "domain", "parts": [{"part", the part's own data, "min", "max",
//          "r_min", "r_max", "area_m2"}], "free_annuli_m": [[r0, r1], ...]}. The annuli about the axis no part reaches
//          into are where the air-gap band can lie; the area is the part's visible one.
//   .step .stp .iges .igs .brep  {"kind": "cad", "solids": [{"solid": n, "min", "max", "volume_m3", "centroid",
//          "vertex_r_min", "vertex_r_max"}]}: the solids in file order, as mesh_3d.parts numbers them, with the radii
//          between which their vertices lie. Runs Gmsh (`gmsh` as findGmsh's hint) in a temporary folder.
//   .msh   {"kind": "msh", "nodes", "tetrahedra", "volumes": [{"name", "tetrahedra", "volume_m3", "min", "max", "r_min",
//          "r_max"}], "surfaces": [{"name", "triangles", "min", "max", "r_min", "r_max"}]}: the named physical groups.
// Throws for anything else, .geo scripts included (they are programs, not data).
Json inspectModel(const fs::path& file, const std::string& gmsh = {});

// The model as a picture (MagFEM3D --preview): writes `vtu` with the cell array `part` and returns {"kind", "cells":
// "triangles" | "tetrahedra", "parts": [{"part", "name"}]}. A polygon section gives its triangles in the plane z = 0
// (part -1: air), a CAD file the triangulated surface of every solid (Gmsh; a face between two solids comes twice), a
// .msh its tetrahedra by their first named volume.
Json previewModel(const fs::path& file, const fs::path& vtu, const std::string& gmsh = {});
} // namespace omfdm::d3
