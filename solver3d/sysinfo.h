#pragma once
#include <cstddef>

// Process and machine memory, for the size estimate before a solve and the measured peak after it.
namespace omfdm::d3 {
// The process's peak resident memory so far [bytes] (Windows: peak working set; elsewhere: max RSS); 0 if unknown.
std::size_t peakMemoryBytes();
// The machine's physical memory [bytes]; 0 if unknown.
std::size_t physicalMemoryBytes();
} // namespace omfdm::d3
