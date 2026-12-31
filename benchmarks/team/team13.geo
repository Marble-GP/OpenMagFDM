// TEAM problem 13, the half above the symmetry plane z = 0, in metres (OpenCASCADE factory).
// 1 the centre plate, 2 and 3 the channels, 4 the coil. The gaps between the plate and the channels are 0.5 mm.
mm = 1e-3;
Box(1) = {-1.6 * mm, -25 * mm, 0, 3.2 * mm, 50 * mm, 63.2 * mm};
// a channel's profile in the plane y = 15 mm: the arm over the coil and the wall at its end
p = newp;
Point(p) = {2.1 * mm, 15 * mm, 60 * mm};
Point(p + 1) = {122.1 * mm, 15 * mm, 60 * mm};
Point(p + 2) = {122.1 * mm, 15 * mm, 0};
Point(p + 3) = {125.3 * mm, 15 * mm, 0};
Point(p + 4) = {125.3 * mm, 15 * mm, 63.2 * mm};
Point(p + 5) = {2.1 * mm, 15 * mm, 63.2 * mm};
l = newl;
For k In {0:5}
  Line(l + k) = {p + k, p + (k + 1) % 6};
EndFor
c = newll;
Curve Loop(c) = {l:l+5};
s = news;
Plane Surface(s) = {c};
right() = Extrude {0, 50 * mm, 0} { Surface{s}; };
left() = Rotate {{0, 0, 1}, {0, 0, 0}, Pi} { Duplicata { Volume{right(1)}; } };
Recursive Delete { Surface{s}; }
// the coil: a square ring with rounded corners
sc = news;
Rectangle(sc) = {-100 * mm, -100 * mm, 0, 200 * mm, 200 * mm, 50 * mm};
Rectangle(sc + 1) = {-75 * mm, -75 * mm, 0, 150 * mm, 150 * mm, 25 * mm};
BooleanDifference(sc + 2) = { Surface{sc}; Delete; }{ Surface{sc + 1}; Delete; };
Extrude {0, 0, 50 * mm} { Surface{sc + 2}; }
Recursive Delete { Surface{sc + 2}; }
