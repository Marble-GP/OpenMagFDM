OpenMagFDM is published under the MIT licence (the file LICENCE).
Its source is at https://github.com/Marble-GP/OpenMagFDM

This folder holds the licences of the libraries in the solver programs.

Open CASCADE Technology
    The 3D solver MagFEM3D and MagVoxelizer read CAD models with Open CASCADE
    Technology, which is covered by the GNU Lesser General Public License
    version 2.1 with an additional exception (opencascade.txt).
    The programs use it as separate shared libraries, whose names begin with
    TK or libTK. You may replace them by your own build of the same version.
    The source from which they were built, with the changes made for that
    build, is offered beside this package on the release page of OpenMagFDM:
    OpenCASCADE-source.tar.gz

Eigen
    The Mozilla Public License 2.0 covers most of this library (eigen3.txt).
    Its source is at https://gitlab.com/libeigen/eigen

CDT
    The Mozilla Public License 2.0 covers this triangulation library (cdt.txt).
    Its source is in the OpenMagFDM repository, in third_party/CDT.

Visual C++ runtime (Windows packages only)
    The files vcruntime140*.dll, msvcp140*.dll, concrt140.dll and vcomp140.dll
    are redistributable parts of Microsoft Visual Studio.

Gmsh is not a part of OpenMagFDM. The 3D solver starts it as a separate
program when you have installed it.
