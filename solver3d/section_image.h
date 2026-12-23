#pragma once
#include "section_geometry.h"

// Machine section from a label image (one part per pixel): the boundaries between labels are traced along the
// pixel edges, cut at the points where three or more labels meet, and each chain is fitted with straight lines
// and circular arcs (corners where neighbouring lines and arcs meet, arcs about the rotation centre concentric,
// arcs of one radius about it given that radius). The result goes through the geometry kernel like any other
// outline; each face takes the label that covers most of its area.
namespace omfdm::d3 {
// A part index per pixel (-1: air), row 0 at the top; square pixels of `pixel` metres, the bottom-left corner of
// the image at `origin`. A pixel holds the label found at its centre.
struct LabelImage {
    int width = 0, height = 0;
    std::vector<int> label; // row-major
    double pixel = 0;
    std::array<double, 2> origin{};
    int at(int column, int row) const { return label[size_t(row) * size_t(width) + size_t(column)]; }
};

// Labels from 8-bit RGB pixels (row-major from the top row, 3 bytes a pixel): part k has colour colours[k],
// air has airColour. A pixel of any other colour is an error.
LabelImage labelImage(int width, int height, const unsigned char* rgb, const std::vector<std::array<int, 3>>& colours,
                      const std::array<int, 3>& airColour, double pixel, const std::array<double, 2>& origin);

struct ImageFitOptions {
    bool fit = true;          // false: boundaries along the pixel edges (the staircase), except within 3 pixels of the band's circles
    double tolerance = 0.75;  // largest distance of a pixel-edge midpoint from its line or arc [pixels]
    int minRun = 4;           // fewest pixel edges of a fitted line or arc; shorter runs join their neighbours straight
    int minArc = 6;           // fewest pixel edges of an arc
    double minRadius = 3;     // smallest radius of an open arc [pixels] (a smaller one is a corner the pixels round)
    double maxMove = 4;       // farthest a corner may move from the pixel edges [pixels]
    std::array<double, 2> centre{}; // rotation centre [m]
    double snapCentre = 2;    // arcs centred this close to `centre` (or 15 % of their radius) that fit about it become concentric [pixels]
    double snapRadius = 0.5;  // concentric arcs whose radii differ by less share one radius; arcs and lines within the tolerance
                              // plus this of a band circle follow it [pixels]
    std::array<double, 2> band{}; // air-gap band radii about the centre [m] (0, 0: none): its circles exact, no boundary between them
};

struct ImageFitReport {
    int chains = 0, cycles = 0, junctions = 0;
    int lines = 0, arcs = 0, circles = 0, concentric = 0, short_ = 0;
    double worstDeviation = 0;      // [pixels]
    std::vector<double> rasterArea; // per part: pixel count times the pixel area [m^2]
};

// A label image on the polar lattice of the 2D solver (coordinate_system: polar), the full turn: pixel (a, b), a along
// r and b along theta, is centred at radius rStart + a dr and angle thetaOffset + b dtheta about the origin, with
// dr = (rEnd - rStart) / (nr - 1) and dtheta = 2 pi / ntheta. r runs along the columns (2D r_orientation horizontal)
// or along the rows (vertical); rows count from the bottom.
struct PolarGrid {
    double rStart = 0, rEnd = 0, thetaOffset = 0;
    bool rOnColumns = true;
};

// The polar image on square pixels of `pixel` metres centred on the origin: each takes the label of the polar
// pixel nearest to its centre, air (-1) where its centre is outside rStart..rEnd. The square image covers the disc
// of radius rEnd and two pixels more. (The pixel size and origin of `polar` are not used.)
LabelImage squareFromPolar(const LabelImage& polar, const PolarGrid& grid, double pixel);

// The outline: the image box as the domain, `parts` (role and data of each label; their loops stay empty) and the
// fitted (or staircase) chains as boundaries; faces take the label covering most of their area.
SectionOutline imageSection(const LabelImage& image, std::vector<SectionPart> parts, const ImageFitOptions& options = {},
                            ImageFitReport* report = nullptr);
} // namespace omfdm::d3
