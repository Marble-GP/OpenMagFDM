# The libraries of the release packages. They are linked into the programs,
# except Open CASCADE (LGPL 2.1), which stays in files of its own.
set(VCPKG_TARGET_ARCHITECTURE x64)
set(VCPKG_CRT_LINKAGE dynamic)
set(VCPKG_LIBRARY_LINKAGE static)
set(VCPKG_CMAKE_SYSTEM_NAME Linux)
set(VCPKG_BUILD_TYPE release)
if(PORT STREQUAL "opencascade")
    set(VCPKG_LIBRARY_LINKAGE dynamic)
    # nothing is drawn: a server without X11 must be able to start the solver
    list(APPEND VCPKG_CMAKE_CONFIGURE_OPTIONS -DUSE_XLIB=OFF)
endif()
