#include "sysinfo.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <sstream>
#include <stdexcept>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#pragma comment(lib, "psapi.lib")
#else
#include <sys/resource.h>
#include <sys/wait.h>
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

int runCommand(const std::string& command, double memoryGB) {
#ifdef _WIN32
    // as _wsystem does, but the shell starts suspended, inside a job of its own when there is a limit
    wchar_t* comspec = nullptr;
    size_t length = 0;
    std::wstring shell;
    if (_wdupenv_s(&comspec, &length, L"COMSPEC") == 0 && comspec) shell = comspec;
    std::free(comspec);
    if (shell.empty()) { // a caller with a reduced environment
        wchar_t system[MAX_PATH];
        const UINT n = GetSystemDirectoryW(system, MAX_PATH);
        if (n == 0 || n >= MAX_PATH) throw std::runtime_error("The system's shell was not found");
        shell = std::wstring(system, n) + L"\\cmd.exe";
    }
    std::wstring line = L"\"" + shell + L"\" /c \"" + std::filesystem::u8path(command).wstring() + L"\""; // /c strips the outer quotes
    HANDLE job = nullptr;
    if (memoryGB > 0) {
        job = CreateJobObjectW(nullptr, nullptr);
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION info{};
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_JOB_MEMORY;
        info.JobMemoryLimit = SIZE_T(memoryGB * 1073741824.0);
        if (!job || !SetInformationJobObject(job, JobObjectExtendedLimitInformation, &info, sizeof info)) {
            if (job) CloseHandle(job);
            throw std::runtime_error("The memory of a program could not be limited (error " + std::to_string(GetLastError()) + ")");
        }
    }
    STARTUPINFOW start{};
    start.cb = sizeof start;
    PROCESS_INFORMATION process{};
    if (!CreateProcessW(shell.c_str(), line.data(), nullptr, nullptr, TRUE, CREATE_SUSPENDED, nullptr, nullptr, &start, &process)) {
        const DWORD error = GetLastError();
        if (job) CloseHandle(job);
        throw std::runtime_error("The system's shell could not be started (error " + std::to_string(error) + ")");
    }
    DWORD code = 1;
    if (job && !AssignProcessToJobObject(job, process.hProcess)) {
        const DWORD error = GetLastError();
        TerminateProcess(process.hProcess, 1);
        CloseHandle(process.hThread);
        CloseHandle(process.hProcess);
        CloseHandle(job);
        throw std::runtime_error("The memory of a program could not be limited (error " + std::to_string(error) + ")");
    }
    ResumeThread(process.hThread);
    WaitForSingleObject(process.hProcess, INFINITE);
    GetExitCodeProcess(process.hProcess, &code);
    CloseHandle(process.hThread);
    CloseHandle(process.hProcess);
    if (job) CloseHandle(job);
    return int(code);
#else
    std::string line = command;
#ifdef __linux__
    // the data segment counts what a program really allocates, unlike its address space; a lower limit in force stays
    rlimit now{};
    if (memoryGB > 0 && getrlimit(RLIMIT_DATA, &now) == 0 && (now.rlim_cur == RLIM_INFINITY || double(now.rlim_cur) > memoryGB * 1073741824.0)) {
        char limit[64];
        std::snprintf(limit, sizeof limit, "ulimit -d %.0f && ", std::ceil(memoryGB * 1048576.0));
        line = limit + line;
    }
#else
    (void)memoryGB;
#endif
    const int status = std::system(line.c_str());
    return status != -1 && WIFEXITED(status) ? WEXITSTATUS(status) : status;
#endif
}

double limitOfEnvironment(const char* name) {
    const std::string text = environment(name);
    if (text.empty()) return 0;
    std::istringstream in(text);
    double value = 0;
    if (!(in >> value) || !(in >> std::ws).eof() || !(value > 0) || !std::isfinite(value)) throw std::runtime_error(std::string(name) + ": a number above 0");
    return value;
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
