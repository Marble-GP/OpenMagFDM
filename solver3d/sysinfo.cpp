#include "sysinfo.h"
#include <cstdlib>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#pragma comment(lib, "psapi.lib")
#else
#include <sys/resource.h>
#include <unistd.h>
#ifdef __APPLE__
#include <sys/sysctl.h>
#include <sys/types.h>
#endif
#endif

namespace omfdm::d3 {
std::size_t peakMemoryBytes() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS c{};
    if (!GetProcessMemoryInfo(GetCurrentProcess(), &c, sizeof c)) return 0;
    return std::size_t(c.PeakWorkingSetSize);
#else
    rusage u{};
    if (getrusage(RUSAGE_SELF, &u) != 0) return 0;
#ifdef __APPLE__
    return std::size_t(u.ru_maxrss); // bytes
#else
    return std::size_t(u.ru_maxrss) * 1024; // kilobytes
#endif
#endif
}

void endChildrenWithProcess() {
#ifdef _WIN32
    // a job that kills its processes when its last handle closes: this process keeps the only one until it ends
    const HANDLE job = CreateJobObjectW(nullptr, nullptr);
    if (!job) return;
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION info{};
    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (!SetInformationJobObject(job, JobObjectExtendedLimitInformation, &info, sizeof info) || !AssignProcessToJobObject(job, GetCurrentProcess()))
        CloseHandle(job);
#endif
}

std::string environment(const char* name) {
#ifdef _MSC_VER
    char* value = nullptr;
    size_t size = 0;
    if (_dupenv_s(&value, &size, name) != 0 || !value) return {};
    std::string out(value);
    std::free(value);
    return out;
#else
    const char* value = std::getenv(name);
    return value ? value : "";
#endif
}

std::size_t physicalMemoryBytes() {
#ifdef _WIN32
    MEMORYSTATUSEX s{};
    s.dwLength = sizeof s;
    if (!GlobalMemoryStatusEx(&s)) return 0;
    return std::size_t(s.ullTotalPhys);
#elif defined(__APPLE__)
    int64_t bytes = 0;
    size_t size = sizeof bytes;
    if (sysctlbyname("hw.memsize", &bytes, &size, nullptr, 0) != 0) return 0;
    return std::size_t(bytes);
#else
    const long pages = sysconf(_SC_PHYS_PAGES), page = sysconf(_SC_PAGE_SIZE);
    return pages > 0 && page > 0 ? std::size_t(pages) * std::size_t(page) : 0;
#endif
}
} // namespace omfdm::d3
