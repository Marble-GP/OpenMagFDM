#pragma once
#include <cstddef>
#include <string>

// Process and machine memory, for the size estimate before a solve and the measured peak after it, the process's
// children and its environment.
namespace omfdm::d3 {
// The process's peak resident memory so far [bytes] (Windows: peak working set; elsewhere: max RSS); 0 if unknown.
std::size_t peakMemoryBytes();
// The machine's physical memory [bytes]; 0 if unknown.
std::size_t physicalMemoryBytes();
// Windows: the programs this process starts from now on (Gmsh) end with it, however it ends. Elsewhere nothing: there a
// caller that stops the solver stops its process group.
void endChildrenWithProcess();
// An environment variable; empty if it is not set.
std::string environment(const char* name);
} // namespace omfdm::d3
