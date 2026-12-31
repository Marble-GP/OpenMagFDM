# TEAM benchmark problems

Two problems of the [TEAM workshops](https://www.compumag.org/wp/team/) for 3D
magnetostatic codes, solved with whole 3D models (`mesh_3d`, models without a
rotor), and the comparison with published values.

| File | Problem |
|---|---|
| `team13.yaml`, `team13.geo` | 13, a 3D non-linear magnetostatic model: a steel plate between two steel channels in a square coil, 1000 ampere turns. The half above the symmetry plane |
| `team20.yaml`, `team20.geo` | 20, a 3D static force problem: the pull on the centre pole of a steel yoke, 5000 ampere turns. A quarter of the model |

They need [Gmsh](../../docs/CONFIGURATION_3D.md#gmsh). Run them like any other analysis:

```text
MagFEM3D benchmarks/team/team20.yaml --output FOLDER
```

The test program `solver3d_team_tests` of a build with `-DOMFDM_BUILD_3D=ON` runs them and
prints the comparison; `ctest -R solver3d_team` does both. A third argument
names a configuration of your own, for example with a finer mesh:

```text
solver3d_team_tests WORK_FOLDER 13 my_team13.yaml
```

## Problem 13

The average flux density over 25 sections of the steel, numbered as in the
definition of the problem, against the measurements given there. The gap between
the plate and the channels is 0.5 mm in the model; the measurements are for
0.52 mm and 0.47 mm. "Coarse" is the mesh of `team13.yaml` (167,000 tetrahedra,
29 s), "fine" one with elements of about 0.6 times the size (404,000
tetrahedra, 75 s; both on 10 threads).

| No. | Section | Measured, 0.52 mm [T] | 0.47 mm [T] | Coarse [T] | Fine [T] |
|---:|---|---:|---:|---:|---:|
| 1 | plate, z = 0 | 1.333 | 1.354 | 1.346 | 1.359 |
| 2 | z = 10 mm | 1.329 | 1.339 | 1.335 | 1.348 |
| 3 | z = 20 mm | 1.286 | 1.304 | 1.302 | 1.315 |
| 4 | z = 30 mm | 1.225 | 1.245 | 1.245 | 1.258 |
| 5 | z = 40 mm | 1.129 | 1.138 | 1.158 | 1.170 |
| 6 | z = 50 mm | 0.985 | 0.982 | 1.025 | 1.036 |
| 7 | z = 60 mm | 0.655 | 0.674 | 0.681 | 0.689 |
| 8 | channel's arm, x = 2.1 mm | 0.259 | 0.263 | 0.270 | 0.276 |
| 9 | x = 10 mm | 0.453 | 0.451 | 0.480 | 0.486 |
| 10 | x = 20 mm | 0.554 | 0.563 | 0.576 | 0.583 |
| 11 | x = 30 mm | 0.637 | 0.641 | 0.648 | 0.655 |
| 12 | x = 40 mm | 0.698 | 0.706 | 0.709 | 0.716 |
| 13 | x = 50 mm | 0.755 | 0.763 | 0.764 | 0.771 |
| 14 | x = 60 mm | 0.809 | 0.819 | 0.815 | 0.822 |
| 15 | x = 80 mm | 0.901 | 0.907 | 0.898 | 0.906 |
| 16 | x = 100 mm | 0.945 | 0.958 | 0.942 | 0.950 |
| 17 | x = 110 mm | 0.954 | 0.968 | 0.951 | 0.958 |
| 18 | x = 122.1 mm | 0.956 | 0.968 | 0.955 | 0.963 |
| 19 | channel's wall, z = 60 mm | 0.960 | 0.971 | 0.957 | 0.964 |
| 20 | z = 50 mm | 0.965 | 0.973 | 0.961 | 0.969 |
| 21 | z = 40 mm | 0.970 | 0.982 | 0.967 | 0.974 |
| 22 | z = 30 mm | 0.974 | 0.985 | 0.972 | 0.980 |
| 23 | z = 20 mm | 0.981 | 0.991 | 0.976 | 0.984 |
| 24 | z = 10 mm | 0.984 | 0.995 | 0.979 | 0.987 |
| 25 | z = 0 | 0.985 | 0.995 | 0.980 | 0.988 |

Against the mean of the two measurements the difference is 2.0 % (coarse) and
2.7 % (fine) root mean square. In the channel's wall and the outer half of its arm
(15 to 25) it is below 1.2 %. Near the gap the computed flux density is above the
measured one on both meshes, most at x = 10 mm: by 6 % and 7.5 %.

## Problem 20

| | Reference | `team20.yaml` (49,000 tetrahedra, 8 s) | Fine (173,000, 27 s) |
|---|---:|---:|---:|
| Force on the centre pole | 80.1 N | 81.6 N (+1.9 %) | 81.0 N (+1.1 %) |
| Flux density in the centre pole, z = 75 mm | 2.05 T | 2.042 T | 2.043 T |
| Flux density in the yoke's leg, z = 75 mm | 0.46 T | 0.462 T | 0.463 T |

The force is four times that on the quarter's pole (`Forces/forces.csv`), the
virtual work of `calc_force`.

## Sources

- Problem 13: the definition with the B-H curve and the measured values,
  [problem13.pdf](https://www.compumag.org/wp/wp-content/uploads/2018/06/problem13.pdf).
- Problem 20: the definition with the B-H curve,
  [problem20.pdf](https://www.compumag.org/wp/wp-content/uploads/2018/06/problem20.pdf). The
  reference values are the targets of test case
  [VM233](https://ansyshelp.ansys.com/public/Views/Secured/corp/v271/en/ans_vm/Hlp_V_VM233.html)
  in the verification manual of Ansys Mechanical APDL, which names M. Gyimesi and
  D. F. Ostergaard, "Analysis of Benchmark Problem TEAM20 with Various Formulations",
  Proceedings of TEAM Workshop, COMPUMAG, Rio, 1997. They are not marked as measured there.
  The test case gives 2.05 T for the "arm" and 0.46 T for the "pole" without saying in words which
  parts these are; here the arm is taken for the centre pole, whose section is a fifth of
  that of the yoke's two legs together.
