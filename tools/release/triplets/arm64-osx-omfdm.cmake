# The libraries of the release packages. They are linked into the programs,
# except Open CASCADE (LGPL 2.1), which stays in files of its own.
set(VCPKG_TARGET_ARCHITECTURE arm64)
set(VCPKG_CRT_LINKAGE dynamic)
set(VCPKG_LIBRARY_LINKAGE static)
set(VCPKG_CMAKE_SYSTEM_NAME Darwin)
set(VCPKG_OSX_ARCHITECTURES arm64)
set(VCPKG_OSX_DEPLOYMENT_TARGET 13.5) # as Node.js in the WebUI
set(VCPKG_BUILD_TYPE release)
if(PORT STREQUAL "opencascade")
    set(VCPKG_LIBRARY_LINKAGE dynamic)
endif()
