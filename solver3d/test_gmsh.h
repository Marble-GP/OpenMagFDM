#pragma once
#include "gmsh_machine.h"
#include <cstdlib>
#include <stdexcept>

// The gmsh executable for the tests that mesh with it, empty when there is none (they skip those parts). With
// OMFDM_REQUIRE_GMSH set (CI installs Gmsh) a missing one fails the test instead of passing it half done.
inline omfdm::d3::fs::path testGmsh() {
    const auto gmsh = omfdm::d3::findGmsh();
    const char* required = std::getenv("OMFDM_REQUIRE_GMSH");
    if (gmsh.empty() && required && *required) throw std::runtime_error("OMFDM_REQUIRE_GMSH is set, but gmsh was not found");
    return gmsh;
}
