// TEAM problem 20, the quarter x >= 0, y >= 0, in metres. 1 the yoke, 2 the centre pole, 4 the coil.
SetFactory("OpenCASCADE");
mm = 1e-3;
// 1: the yoke
Box(11) = {0, 0, 0, 63.5*mm, 12.5*mm, 25*mm};
Box(12) = {38.5*mm, 0, 25*mm, 25*mm, 12.5*mm, 100*mm};
Box(13) = {13.5*mm, 0, 125*mm, 50*mm, 12.5*mm, 25*mm};
BooleanUnion(1) = { Volume{11}; Delete; }{ Volume{12, 13}; Delete; };
// 2: the centre pole
Box(2) = {0, 0, 26.5*mm, 12.5*mm, 5*mm, 98.5*mm};
// 4: the coil, 18 mm by 96.6 mm, corners of 5 and 23 mm radius
Rectangle(1001) = {-37.5*mm, -37.5*mm, 26.7*mm, 75*mm, 75*mm, 23*mm};
Rectangle(1002) = {-19.5*mm, -19.5*mm, 26.7*mm, 39*mm, 39*mm, 5*mm};
BooleanDifference(1003) = { Surface{1001}; Delete; }{ Surface{1002}; Delete; };
e() = Extrude {0, 0, 96.6*mm} { Surface{1003}; };
Recursive Delete { Surface{1003}; }
Box(14) = {0, 0, 0, 50*mm, 50*mm, 150*mm};
BooleanIntersection(4) = { Volume{e(1)}; Delete; }{ Volume{14}; Delete; };
