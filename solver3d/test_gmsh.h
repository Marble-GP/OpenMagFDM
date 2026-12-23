#pragma once
#include "gmsh_machine.h"
#include <cstdlib>
#include <stdexcept>
#include <string>

// Sets an environment variable until it goes out of scope (then the variable is unset).
class ScopedEnvironment {
public:
    ScopedEnvironment(const char* name, const std::string& value) : name_(name) { set(value); }
    ~ScopedEnvironment() { set(""); }
    ScopedEnvironment(const ScopedEnvironment&) = delete;
    ScopedEnvironment& operator=(const ScopedEnvironment&) = delete;

private:
    void set(const std::string& value) {
#ifdef _WIN32
        _putenv_s(name_, value.c_str()); // an empty value unsets it
#else
        if (value.empty()) unsetenv(name_);
        else setenv(name_, value.c_str(), 1);
#endif
    }
    const char* name_;
};

// The gmsh executable for the tests that mesh with it, empty when there is none (they skip those parts). With
// OMFDM_REQUIRE_GMSH set (CI installs Gmsh) a missing one fails the test instead of passing it half done.
inline omfdm::d3::fs::path testGmsh() {
    const auto gmsh = omfdm::d3::findGmsh();
    const char* required = std::getenv("OMFDM_REQUIRE_GMSH");
    if (gmsh.empty() && required && *required) throw std::runtime_error("OMFDM_REQUIRE_GMSH is set, but gmsh was not found");
    return gmsh;
}
