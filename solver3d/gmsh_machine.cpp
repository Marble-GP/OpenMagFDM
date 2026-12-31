#include "gmsh_machine.h"
#include "sysinfo.h"
#include <algorithm>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <iomanip>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>

namespace omfdm::d3 {
namespace {
constexpr double kPi = 3.14159265358979323846;

struct Air {
    double radius = 0, z0 = 0, z1 = 0;
    bool box = false;
    double x0 = 0, x1 = 0, y0 = 0, y1 = 0; // of a box
    double size() const { return box ? std::max({x1 - x0, y1 - y0, z1 - z0}) : radius; }
};
constexpr const char* kSides[6] = {"x0", "x1", "y0", "y1", "z0", "z1"};

// The solids' largest extent; a sector's that of the whole machine.
double solidsRadius(const GmshMachineSpec& spec, const std::vector<GmshSolid>& solids);
double largestExtent(const GmshMachineSpec& spec, const std::vector<GmshSolid>& solids) {
    double most = spec.sector > 0 ? 2 * solidsRadius(spec, solids) : 0;
    for (size_t i = 0; i < 3; ++i) {
        double lo = INFINITY, hi = -INFINITY;
        for (const auto& s : solids) {
            lo = std::min(lo, s.lo[i]);
            hi = std::max(hi, s.hi[i]);
        }
        most = std::max(most, hi - lo);
    }
    return most;
}

// The solids' radius about the axis, by their boxes; a sector's boxes may stay short of it, its solids' vertices do not.
double solidsRadius(const GmshMachineSpec& spec, const std::vector<GmshSolid>& solids) {
    double r = 0;
    for (const auto& s : solids) {
        r = std::max({r, std::abs(s.lo[0]), std::abs(s.hi[0]), std::abs(s.lo[1]), std::abs(s.hi[1])});
        if (spec.sector > 0) r = std::max(r, s.vertexR1);
    }
    return r;
}

// Whether a point lies in the spec's sector (a whole machine: anywhere).
bool inSector(const GmshMachineSpec& spec, double x, double y) {
    if (spec.sector == 0) return true;
    double angle = std::atan2(y, x) - spec.sectorStart;
    angle -= 2 * kPi * std::floor(angle / (2 * kPi));
    return angle <= spec.sectorAngle();
}

Air boxOf(const GmshMachineSpec& spec, const std::vector<GmshSolid>& solids) {
    Vec lo = solids[0].lo, hi = solids[0].hi;
    for (const auto& s : solids)
        for (size_t i = 0; i < 3; ++i) {
            lo[i] = std::min(lo[i], s.lo[i]);
            hi[i] = std::max(hi[i], s.hi[i]);
        }
    const double pad = spec.padding > 0 ? spec.padding : largestExtent(spec, solids);
    const auto side = [](double given, double otherwise) { return std::isnan(given) ? otherwise : given; };
    Air a;
    a.box = true;
    a.x0 = side(spec.airX0, lo[0] - pad);
    a.x1 = side(spec.airX1, hi[0] + pad);
    a.y0 = side(spec.airY0, lo[1] - pad);
    a.y1 = side(spec.airY1, hi[1] + pad);
    a.z0 = side(spec.airZ0, lo[2] - pad);
    a.z1 = side(spec.airZ1, hi[2] + pad);
    require(a.x1 > a.x0 && a.y1 > a.y0 && a.z1 > a.z0, "The air box: x0 < x1, y0 < y1, z0 < z1");
    for (const auto& s : solids)
        require(s.lo[0] < a.x1 && s.hi[0] > a.x0 && s.lo[1] < a.y1 && s.hi[1] > a.y0 && s.lo[2] < a.z1 && s.hi[2] > a.z0,
                "Solid " + std::to_string(s.number()) + " lies outside the air: enlarge the air");
    return a;
}

Air airOf(const GmshMachineSpec& spec, const std::vector<GmshSolid>& solids) {
    require(!solids.empty(), "The geometry has no solids");
    if (spec.airBox) return boxOf(spec, solids);
    double zlo = solids[0].lo[2], zhi = solids[0].hi[2];
    for (const auto& s : solids) {
        zlo = std::min(zlo, s.lo[2]);
        zhi = std::max(zhi, s.hi[2]);
    }
    const double R = solidsRadius(spec, solids), pad = spec.padding > 0 ? spec.padding : .5 * R;
    Air a;
    a.radius = spec.airRadius > 0 ? spec.airRadius : R + pad;
    a.z0 = std::isnan(spec.airZ0) ? zlo - pad : spec.airZ0;
    a.z1 = std::isnan(spec.airZ1) ? zhi + pad : spec.airZ1;
    require(a.z1 > a.z0, "The air's top must lie above its bottom");
    // a solid that lies wholly outside is not cut by the air's cylinder: machineGeo's check of the cuts would not see it.
    // Boxes tell only some of them (not a ring round the air): the script looks at the solids themselves
    for (const auto& s : solids) {
        const auto nearest = [&](size_t c) { return s.lo[c] > 0 ? s.lo[c] : s.hi[c] < 0 ? -s.hi[c] : 0.0; };
        require(std::hypot(nearest(0), nearest(1)) < a.radius && s.lo[2] < a.z1 && s.hi[2] > a.z0,
                "Solid " + std::to_string(s.number()) + " lies outside the air: enlarge the air");
    }
    return a;
}

std::vector<ProfileSegment> segmentsOf(const std::vector<ProfilePoint>& line) {
    std::vector<ProfileSegment> s;
    for (size_t k = 0; k + 1 < line.size(); ++k) s.push_back({line[k], line[k + 1]});
    return s;
}

// The angular step at the line's largest radius within the solids' extent (a cylinder's radius; a plane runs on to the
// air's side, where its step matters to nobody).
double gapSizeOf(const GmshMachineSpec& spec, const std::vector<ProfilePoint>& line, const std::vector<GmshSolid>& solids) {
    if (spec.gapSize > 0) return spec.gapSize;
    double inner = INFINITY, outer = 0;
    for (const ProfilePoint& p : line) {
        inner = std::min(inner, p[0]);
        outer = std::max(outer, p[0]);
    }
    return 2 * kPi * std::max(inner, std::min(outer, solidsRadius(spec, solids))) / spec.sectors;
}

// The part of a refinement box that lies in the air's extent [m^3], and in the sector: only that is meshed.
double refinedVolume(const GmshMachineSpec& spec, const Air& air, const GmshRefinement& b) {
    const double R = air.radius;
    const Vec lo{air.box ? air.x0 : -R, air.box ? air.y0 : -R, air.z0}, hi{air.box ? air.x1 : R, air.box ? air.y1 : R, air.z1};
    double v = 1;
    for (size_t i = 0; i < 3; ++i) v *= std::max(0., std::min(hi[i], b.hi[i]) - std::max(lo[i], b.lo[i]));
    if (spec.sector == 0) return v;
    constexpr int kSamples = 32;
    int inside = 0;
    for (int i = 0; i < kSamples; ++i)
        for (int j = 0; j < kSamples; ++j) {
            const auto at = [&](size_t axis, int k) {
                const double from = std::max(lo[axis], b.lo[axis]), to = std::min(hi[axis], b.hi[axis]);
                return from + (to - from) * (k + .5) / kSamples;
            };
            inside += inSector(spec, at(0, i), at(1, j)) ? 1 : 0;
        }
    return v * inside / (kSamples * kSamples);
}

// the largest element
double maxSizeOf(const GmshMachineSpec& spec, const std::vector<GmshSolid>& solids) {
    if (spec.maxSize > 0) return spec.maxSize;
    return spec.hasSliding() ? 16 * gapSizeOf(spec, slidingLine(spec, solids), solids) : largestExtent(spec, solids) / 4;
}

std::string num(double v) {
    std::ostringstream o;
    o << std::setprecision(17) << v;
    return o.str();
}

// A Gmsh string. Gmsh knows no escapes: a quote ends the string (what follows would run as commands), and so does its
// 1024 character limit.
std::string quoted(const std::string& s) {
    require(s.size() < 1000 && std::none_of(s.begin(), s.end(), [](unsigned char c) { return c == '"' || c == '\\' || c < 32 || c == 127; }),
            "A name or path for gmsh must be shorter than 1000 bytes, without double quotes, backslashes and control characters: " + s.substr(0, 200));
    return "\"" + s + "\"";
}

// a command-line argument (paths: no quotes inside on Windows; single quotes elsewhere)
std::string shellQuote(const std::string& s) {
#ifdef _WIN32
    require(s.find('"') == std::string::npos, "A path with a double quote cannot be passed to gmsh: " + s);
    return "\"" + s + "\"";
#else
    std::string out = "'";
    for (char c : s) out += c == '\'' ? std::string("'\\''") : std::string(1, c);
    return out + "'";
#endif
}

std::string list(const std::vector<int>& v) {
    std::string s;
    for (size_t i = 0; i < v.size(); ++i) s += (i ? ", " : "") + std::to_string(v[i]);
    return s;
}
std::string list(const std::vector<double>& v) {
    std::string s;
    for (size_t i = 0; i < v.size(); ++i) s += (i ? ", " : "") + num(v[i]);
    return s;
}

// The commands that create the solids, leaving their tags in v().
std::string geometryCommands(const GmshGeometry& g) {
    require(g.step.empty() != g.script.empty(), "The geometry needs exactly one of a STEP file and a script");
    if (!g.step.empty()) return "v() = ShapeFromFile(" + quoted(fs::absolute(g.step).generic_u8string()) + ");\n";
    return g.script + "\nv() = Volume{:};\n";
}

// Gmsh tells the format by the extension, in lower or upper case only (.step, .STEP): another spelling (.Step) gets a
// copy in workDir that it knows.
GmshGeometry readable(GmshGeometry g, const fs::path& workDir) {
    const std::string extension = g.step.extension().u8string();
    const auto any = [&](char a, char b) { return std::any_of(extension.begin(), extension.end(), [=](char c) { return c >= a && c <= b; }); };
    if (!any('a', 'z') || !any('A', 'Z')) return g;
    std::string lower = extension;
    for (char& c : lower)
        if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
    const fs::path copy = workDir / ("model" + lower);
    fs::copy_file(g.step, copy, fs::copy_options::overwrite_existing);
    fs::permissions(copy, fs::perms::owner_write, fs::perm_options::add); // of a read-only file: the next step copies again
    g.step = copy;
    return g;
}

std::string header() {
    return "SetFactory(\"OpenCASCADE\");\n"
           "Geometry.OCCTargetUnit = \"M\";\n"
           "Geometry.OCCBooleanPreserveNumbering = 1;\n";
}
} // namespace

std::vector<GmshSolid> movedSolids(const GmshMachineSpec& spec, std::vector<GmshSolid> solids) {
    for (const auto& p : spec.parts)
        for (auto& s : solids)
            if (std::find(p.solids.begin(), p.solids.end(), s.tag) != p.solids.end())
                for (size_t i = 0; i < 3; ++i) {
                    s.lo[i] += p.offset[i];
                    s.hi[i] += p.offset[i];
                    s.centroid[i] += p.offset[i];
                }
    return solids;
}

double partSize(const GmshMachineSpec& spec, const std::vector<GmshSolid>& solids) { return largestExtent(spec, solids) / 20; }

std::vector<ProfilePoint> slidingLine(const GmshMachineSpec& spec, const std::vector<GmshSolid>& solids) {
    const Air air = airOf(spec, solids);
    const bool plane = !std::isnan(spec.slidingZ);
    require((spec.slidingRadius > 0) + plane + !spec.slidingProfile.empty() == 1, "The sliding surface needs a radius, a z or a profile (one of them)");
    std::vector<ProfilePoint> line = spec.slidingProfile;
    if (spec.slidingRadius > 0) line = {{spec.slidingRadius, air.z0}, {spec.slidingRadius, air.z1}};
    if (plane) line = {{0, spec.slidingZ}, {air.radius, spec.slidingZ}};
    require(line.size() >= 2, "The sliding surface's profile needs at least two points (r, z)");
    const double tol = 1e-6 * air.radius;
    for (ProfilePoint& p : line) {
        require(p[0] >= 0 && std::isfinite(p[0]) && std::isfinite(p[1]), "The sliding surface's profile: r must not be negative");
        require(p[0] < air.radius + tol && p[1] > air.z0 - tol && p[1] < air.z1 + tol, "The sliding surface must lie inside the air cylinder");
        if (p[0] < tol) p[0] = 0;
        if (std::abs(p[0] - air.radius) < tol) p[0] = air.radius;
        for (double z : {air.z0, air.z1})
            if (std::abs(p[1] - z) < tol) p[1] = z;
    }
    for (size_t k = 0; k + 1 < line.size(); ++k)
        require(std::hypot(line[k + 1][0] - line[k][0], line[k + 1][1] - line[k][1]) > 10 * tol, "The sliding surface's profile has the same point twice");
    // the ends run on to the axis or the air's boundary
    const auto atEdge = [&](const ProfilePoint& p) { return p[0] == 0 || p[0] == air.radius || p[1] == air.z0 || p[1] == air.z1; };
    const auto runOn = [&](const ProfilePoint& before, const ProfilePoint& end) {
        const double dr = end[0] - before[0], dz = end[1] - before[1];
        double t = INFINITY;
        if (dr < 0) t = std::min(t, -end[0] / dr);
        if (dr > 0) t = std::min(t, (air.radius - end[0]) / dr);
        if (dz < 0) t = std::min(t, (air.z0 - end[1]) / dz);
        if (dz > 0) t = std::min(t, (air.z1 - end[1]) / dz);
        ProfilePoint p{end[0] + t * dr, end[1] + t * dz};
        // exactly on what it reached
        if (std::abs(p[0]) < tol) p[0] = 0;
        if (std::abs(p[0] - air.radius) < tol) p[0] = air.radius;
        for (double z : {air.z0, air.z1})
            if (std::abs(p[1] - z) < tol) p[1] = z;
        return p;
    };
    const auto extend = [&] { // the last end; in place where that makes no short piece, as the direction stays
        if (atEdge(line.back())) return;
        line.back() = runOn(line[line.size() - 2], line.back());
    };
    extend();
    std::reverse(line.begin(), line.end());
    extend();
    std::reverse(line.begin(), line.end());
    for (size_t k = 0; k + 1 < line.size(); ++k) {
        const ProfilePoint mid{(line[k][0] + line[k + 1][0]) / 2, (line[k][1] + line[k + 1][1]) / 2};
        require((k == 0 || !atEdge(line[k])) && mid[0] > tol && mid[0] < air.radius - tol && mid[1] > air.z0 + tol && mid[1] < air.z1 - tol,
                "The sliding surface must lie inside the air cylinder: only its ends may meet the axis and the air's boundary");
    }
    // no two of its segments touch, but for neighbours at their common point
    const auto cross = [](const ProfilePoint& o, const ProfilePoint& a, const ProfilePoint& b) {
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    };
    const std::vector<ProfileSegment> s = segmentsOf(line);
    for (size_t i = 0; i < s.size(); ++i)
        for (size_t j = i + 1; j < s.size(); ++j) {
            bool touch;
            if (j == i + 1) { // folded back onto itself
                touch = std::min(profileFoot({s[i]}, s[j].b).distance, profileFoot({s[j]}, s[i].a).distance) < 10 * tol;
            } else {
                touch = std::min({profileFoot({s[i]}, s[j].a).distance, profileFoot({s[i]}, s[j].b).distance, profileFoot({s[j]}, s[i].a).distance,
                                  profileFoot({s[j]}, s[i].b).distance}) < 10 * tol ||
                        ((cross(s[i].a, s[i].b, s[j].a) > 0) != (cross(s[i].a, s[i].b, s[j].b) > 0) &&
                         (cross(s[j].a, s[j].b, s[i].a) > 0) != (cross(s[j].a, s[j].b, s[i].b) > 0));
            }
            require(!touch, "The sliding surface's profile crosses or touches itself");
        }
    return line;
}

std::vector<ProfilePoint> slidingRings(const GmshMachineSpec& spec, const std::vector<GmshSolid>& solids) {
    const std::vector<ProfilePoint> line = slidingLine(spec, solids);
    const double h = spec.ringSize > 0 ? spec.ringSize : 2 * gapSizeOf(spec, line, solids);
    std::vector<ProfilePoint> rings{line[0]};
    for (const ProfileSegment& s : segmentsOf(line)) {
        const double dr = s.b[0] - s.a[0], dz = s.b[1] - s.a[1], length = std::hypot(dr, dz);
        // the breaks by their distance along the segment
        std::vector<double> breaks{0, length};
        const auto add = [&](double t) {
            if (t > 0 && t < 1) breaks.push_back(t * length);
        };
        for (const auto& x : solids) {
            if (dz != 0)
                for (double z : {x.lo[2], x.hi[2]}) add((z - s.a[1]) / dz);
            if (dr != 0 && x.vertexR1 > 0)
                for (double r : {x.vertexR0, x.vertexR1}) add((r - s.a[0]) / dr);
        }
        std::sort(breaks.begin(), breaks.end());
        // clusters of breaks less than a quarter ring step apart become one ring: the segment's end in its cluster, else the
        // cluster's middle
        std::vector<double> kept;
        for (size_t i = 0; i < breaks.size();) {
            size_t j = i + 1;
            while (j < breaks.size() && breaks[j] - breaks[j - 1] < .25 * h) ++j;
            const double lo = breaks[i], hi = breaks[j - 1];
            kept.push_back(lo == 0 ? 0 : hi == length ? length : .5 * (lo + hi));
            i = j;
        }
        if (kept.back() != length) kept.push_back(length); // a segment shorter than that: its two ends
        for (size_t k = 0; k + 1 < kept.size(); ++k) {
            const double a = kept[k], b = kept[k + 1];
            const int n = std::max(1, int(std::lround((b - a) / h)));
            for (int i = 1; i <= n; ++i) {
                const double t = (i == n ? b : a + (b - a) * i / n) / length;
                rings.push_back(t == 1 ? s.b : ProfilePoint{s.a[0] + t * dr, s.a[1] + t * dz});
            }
        }
    }
    return rings;
}

double expectedTetrahedra(const GmshMachineSpec& spec, const std::vector<GmshSolid>& solids) {
    const Air air = airOf(spec, solids);
    if (!spec.hasSliding()) {
        const double most = maxSizeOf(spec, solids), grow = spec.growth - 1;
        const auto count = [&](double volume, double h) { return volume * 6 * std::sqrt(2.) / std::pow(std::min(h, most), 3); };
        // the parts and the boxes at their own sizes, the air within a solid's bounding box at that of a place inside it
        struct Source {
            Vec lo, hi;
            double size;
        };
        std::vector<Source> sources;
        double n = 0;
        for (const auto& p : spec.parts)
            for (const auto& s : solids)
                if (std::find(p.solids.begin(), p.solids.end(), s.tag) != p.solids.end()) {
                    const double h = p.size > 0 ? p.size : partSize(spec, solids);
                    const Vec e{s.hi[0] - s.lo[0], s.hi[1] - s.lo[1], s.hi[2] - s.lo[2]};
                    sources.push_back({s.lo, s.hi, h});
                    n += count(s.volume, h) + count(std::max(0., e[0] * e[1] * e[2] - s.volume), h + grow * std::min({e[0], e[1], e[2]}) / 8);
                }
        for (const auto& b : spec.refine) {
            sources.push_back({b.lo, b.hi, b.size});
            n += count(refinedVolume(spec, air, b), b.size);
        }
        // the rest of the air: the size grows with the distance from them. Cells halved until they are no larger than it
        struct Cell {
            Vec lo, d;
        };
        const double R = air.radius;
        std::vector<Cell> cells{air.box ? Cell{{air.x0, air.y0, air.z0}, {air.x1 - air.x0, air.y1 - air.y0, air.z1 - air.z0}} : Cell{{-R, -R, air.z0}, {2 * R, 2 * R, air.z1 - air.z0}}};
        const double least = std::max({cells[0].d[0], cells[0].d[1], cells[0].d[2]}) / 200;
        while (!cells.empty()) {
            const Cell c = cells.back();
            cells.pop_back();
            const size_t axis = size_t(std::max_element(c.d.begin(), c.d.end()) - c.d.begin());
            double h = most;
            bool inside = false;
            for (const Source& s : sources) {
                double d2 = 0;
                for (size_t i = 0; i < 3; ++i) {
                    const double x = c.lo[i] + c.d[i] / 2;
                    d2 += std::pow(std::max({0., s.lo[i] - x, x - s.hi[i]}), 2);
                }
                inside = inside || d2 == 0;
                h = std::min(h, s.size + grow * std::sqrt(d2));
            }
            if (c.d[axis] > least && (inside || c.d[axis] > h)) {
                Cell half = c;
                half.d[axis] /= 2;
                cells.push_back(half);
                half.lo[axis] += half.d[axis];
                cells.push_back(half);
                continue;
            }
            const double x = c.lo[0] + c.d[0] / 2, y = c.lo[1] + c.d[1] / 2;
            if (!inside && (air.box || std::hypot(x, y) < R) && inSector(spec, x, y)) n += count(c.d[0] * c.d[1] * c.d[2], h);
        }
        return n;
    }
    const std::vector<ProfilePoint> line = slidingLine(spec, solids);
    const std::vector<ProfileSegment> segments = segmentsOf(line);
    const double hg = gapSizeOf(spec, line, solids), hmax = spec.maxSize > 0 ? spec.maxSize : 16 * hg;
    const auto inverseVolume = [](double h) { return 6 * std::sqrt(2.) / (h * h * h); };
    // the field: the size grows with the distance from the sliding surface. The (r, z) section in cells, halved until they
    // are smaller than half the local size (at least 1/1000 of the section)
    double field = 0;
    struct Cell {
        double r, z, dr, dz;
    };
    std::vector<Cell> cells{{0, air.z0, air.radius, air.z1 - air.z0}};
    const double least = std::max(air.radius, air.z1 - air.z0) / 1000;
    while (!cells.empty()) {
        const Cell c = cells.back();
        cells.pop_back();
        const double rc = c.r + c.dr / 2, zc = c.z + c.dz / 2, size = std::max(c.dr, c.dz);
        // the smallest size in the cell, for the split: of the point of it next to the surface
        const double d = profileFoot(segments, {rc, zc}).distance, near = std::max(0.0, d - std::hypot(c.dr, c.dz) / 2);
        if (spec.growth > 1 && size > least && size > .5 * (hg + (spec.growth - 1) * near) && hg + (spec.growth - 1) * near < hmax) {
            if (c.dr > c.dz) {
                cells.push_back({c.r, c.z, c.dr / 2, c.dz});
                cells.push_back({c.r + c.dr / 2, c.z, c.dr / 2, c.dz});
            } else {
                cells.push_back({c.r, c.z, c.dr, c.dz / 2});
                cells.push_back({c.r, c.z + c.dz / 2, c.dr, c.dz / 2});
            }
            continue;
        }
        field += 2 * kPi * rc * c.dr * c.dz * inverseVolume(std::min(hmax, hg + (spec.growth - 1) * d));
    }
    double parts = 0;
    for (const auto& p : spec.parts)
        if (p.size > 0)
            for (const auto& s : solids)
                if (std::find(p.solids.begin(), p.solids.end(), s.tag) != p.solids.end()) parts += s.volume * inverseVolume(std::min(p.size, hmax));
    double refined = 0;
    for (const auto& b : spec.refine) refined += refinedVolume(spec, air, b) * inverseVolume(std::min(b.size, hmax));
    // the structured sliding surface: two triangles per sector and ring step, a tetrahedron on each side of them
    double length = 0;
    for (const ProfileSegment& s : segments) length += std::hypot(s.b[0] - s.a[0], s.b[1] - s.a[1]);
    const double sliding = 4. * spec.sectors * length / (spec.ringSize > 0 ? spec.ringSize : 2 * hg);
    const double whole = std::max(1, spec.sector); // of the whole turn; the parts are the sector's
    return std::max({field / whole, parts, refined, sliding / whole});
}

namespace {
// Every solid in exactly one part.
void checkParts(const GmshMachineSpec& spec, const std::vector<GmshSolid>& solids) {
    std::map<int, std::string> owner;
    std::set<std::string> names;
    for (const auto& p : spec.parts) {
        require(!p.name.empty() && p.name.find('"') == std::string::npos, "A part needs a name (without quotes)");
        require(p.name != spec.airName && p.name != spec.slidingName, "Part name " + p.name + " is reserved");
        require(std::isfinite(p.offset[0] + p.offset[1] + p.offset[2]), "Part " + p.name + ": the displacement is not finite");
        require(names.insert(p.name).second, "Part " + p.name + " is listed twice");
        require(!p.solids.empty(), "Part " + p.name + " has no solids");
        for (int s : p.solids) {
            require(std::any_of(solids.begin(), solids.end(), [s](const GmshSolid& x) { return x.tag == s; }),
                    "Part " + p.name + ": the geometry has no solid " + std::to_string(s));
            const auto [at, fresh] = owner.emplace(s, p.name);
            require(fresh, "Solid " + std::to_string(s) + " is in parts " + at->second + " and " + p.name);
        }
    }
    for (const auto& s : solids)
        require(owner.count(s.tag), "Solid " + std::to_string(s.tag) + " is in no part (every solid needs one)");
}
} // namespace

std::string machineGeo(const GmshMachineSpec& spec, const std::vector<GmshSolid>& solids) {
    const bool sliding = spec.hasSliding(), sector = spec.sector > 0;
    const int multiple = sectorMultiple(spec), quarters = spec.quarters();
    require(!sliding || (spec.sectors >= 8 && spec.sectors % multiple == 0),
            "The sliding surface's sectors must be a multiple of " + std::to_string(multiple) + " (at least 8)");
    require(!sliding || !spec.airBox, "A sliding surface needs an air cylinder about its axis, not a box");
    require(!sector || (spec.sector >= 2 && !spec.airBox), "A sector: two or more to the turn, in an air cylinder about the axis");
    require(spec.growth >= 1, "The element size growth must be at least 1");
    checkParts(spec, solids);
    const Air air = airOf(spec, solids);
    const std::vector<ProfilePoint> line = sliding ? slidingLine(spec, solids) : std::vector<ProfilePoint>{};
    const double hg = sliding ? gapSizeOf(spec, line, solids) : 0, hmax = maxSizeOf(spec, solids);
    // the surface's pieces: evenly spaced rings on one straight line
    const std::vector<ProfilePoint> rings = sliding ? slidingRings(spec, solids) : std::vector<ProfilePoint>{{0, 0}};
    std::vector<double> prs{rings[0][0]}, pzs{rings[0][1]};
    std::vector<int> ns;
    for (size_t i = 0; i + 1 < rings.size();) {
        const double dr = rings[i + 1][0] - rings[i][0], dz = rings[i + 1][1] - rings[i][1], h = std::hypot(dr, dz);
        size_t j = i + 1;
        while (j + 1 < rings.size() && std::hypot(rings[j + 1][0] - rings[j][0] - dr, rings[j + 1][1] - rings[j][1] - dz) < 1e-9 * h) ++j;
        prs.push_back(rings[j][0]);
        pzs.push_back(rings[j][1]);
        ns.push_back(int(j - i));
        i = j;
    }
    const double tol = 1e-6 * air.size();

    std::ostringstream g;
    if (sliding)
        g << "// A rotating machine for OpenMagFDM's tetrahedral path (generated): the solids in an air cylinder, a structured\n"
             "// sliding surface with " << spec.sectors << " sectors and " << rings.size() << " rings, the line (pr, pz) turned about z.\n";
    else if (sector)
        g << "// A model for OpenMagFDM's tetrahedral path (generated): the solids in an air cylinder.\n";
    else
        g << "// A model for OpenMagFDM's tetrahedral path (generated): the solids in the air.\n";
    if (sector) g << "// One of " << spec.sector << " sectors.\n";
    g << header();
    g << geometryCommands(spec.geometry);
    g << "If (#v() != " << solids.size() << ")\n  Error(\"OMFDM: the geometry has %g solids, the parts list " << solids.size()
      << "\", #v());\n  Exit;\nEndIf\n";
    g << "sol() = {" << list([&] {
        std::vector<int> t;
        for (const auto& s : solids) t.push_back(s.tag);
        return t;
    }()) << "};\n";
    // a solid's bounding box moves by its OpenCASCADE tolerance when fragmentation glues it to its neighbours; a cut
    // moves it far more
    const double pitch = spec.sectorAngle(), ca = std::cos(spec.sectorStart), sa = std::sin(spec.sectorStart);
    if (sliding) // a face of the sliding surface: its angle and steps
        g << "S = " << spec.sectors << ";\nturn = " << num(pitch / quarters) << ";\nsteps = " << spec.sectors / multiple << ";\n";
    g << "tol = " << num(tol) << ";\ncutTol = " << num(100 * tol) << ";\n";
    for (const auto& p : spec.parts)
        if (p.offset != Vec{0, 0, 0})
            g << "Translate {" << list(std::vector<double>(p.offset.begin(), p.offset.end())) << "} { Volume{" << list(p.solids) << "}; }\n";
    for (const auto& s : solids) g << "volume" << s.tag << " = Mass Volume{" << s.tag << "};\n";
    g << "air = newv;\n";
    if (air.box)
        g << "Box(air) = {" << list(std::vector<double>{air.x0, air.y0, air.z0, air.x1 - air.x0, air.y1 - air.y0, air.z1 - air.z0}) << "};\n";
    else
        g << "Cylinder(air) = {0, 0, " << num(air.z0) << ", 0, 0, " << num(air.z1 - air.z0) << ", " << num(air.radius) << (sector ? ", " + num(pitch) : "") << "};\n";
    if (sector) g << "Rotate {{0, 0, 1}, {0, 0, 0}, " << num(spec.sectorStart) << "} { Volume{air}; }\n";
    if (!sliding) g << "f() = BooleanFragments{ Volume{air}; Delete; }{ Volume{v()}; Delete; };\n";
    else g << "pr() = {" << list(prs) << "};\npz() = {" << list(pzs) << "};\nns() = {" << list(ns) << "};\n"
         "pts() = {};\n"
         "For k In {0:#pr()-1}\n"
         "  p = newp;\n"
         "  Point(p) = {" << (sector ? "pr(k) * (" + num(ca) + "), pr(k) * (" + num(sa) + ")" : std::string("pr(k), 0")) << ", pz(k)};\n"
         "  pts() += p;\n"
         "EndFor\n"
         "sl() = {};\n"
         "For k In {0:#ns()-1}\n"
         "  l = newl;\n"
         "  Line(l) = {pts(k), pts(k+1)};\n"
         "  cur = l;\n"
         "  For q In {1:" << quarters << "}\n"
         "    out() = Extrude {{0, 0, 1}, {0, 0, 0}, turn} { Curve{cur}; };\n"
         "    cur = out(0);\n"
         "    sl() += out(1);\n"
         "  EndFor\n"
         "EndFor\n"
         "f() = BooleanFragments{ Volume{air}; Delete; }{ Volume{v()}; Surface{sl()}; Delete; };\n";
    // every solid unchanged: its tag kept, its bounding box the same and no volume lost (of a ring cut along its length the
    // outer piece keeps the tag and the box). OpenCASCADE's volume of a solid with free-form faces changes when neighbours
    // divide its faces (3e-4 seen), so smaller changes count only for a solid with a vertex on the sliding surface or the air's
    // side, where these cut off a thin layer. A solid in the air has no vertex outside it.
    // how far a point lies inside the air box, by its nearest side
    const std::string boxDistance = "xyz(0) - (" + num(air.x0) + "), Min(" + num(air.x1) + " - xyz(0), Min(xyz(1) - (" + num(air.y0) + "), Min(" + num(air.y1) +
                                    " - xyz(1), Min(xyz(2) - (" + num(air.z0) + "), " + num(air.z1) + " - xyz(2)))))";
    g << "av() = Volume{:};\n";
    for (const auto& s : solids) {
        g << "found = 0;\nFor j In {0:#av()-1}\n  If (av(j) == " << s.tag << ")\n    found = 1;\n  EndIf\nEndFor\n";
        g << "If (found == 1)\n  bb() = BoundingBox Volume{" << s.tag << "};\n  d = 0;\n";
        for (int c = 0; c < 3; ++c)
            g << "  d = Max(d, Max(Fabs(bb(" << c << ") - (" << num(s.lo[size_t(c)]) << ")), Fabs(bb(" << c + 3 << ") - (" << num(s.hi[size_t(c)]) << "))));\n";
        g << "  limit = 1e-3;\n  pp() = PointsOf{ Volume{" << s.tag << "}; };\n  For j In {0:#pp()-1}\n    xyz() = Point{pp(j)};\n";
        if (air.box)
            g << "    If (Min(" << boxDistance << ") < tol)\n      limit = 1e-6;\n    EndIf\n";
        else
            g << "    rp = Sqrt(xyz(0)^2 + xyz(1)^2);\n    If (Fabs(rp - " << num(air.radius) << ") < tol)\n      limit = 1e-6;\n    EndIf\n";
        if (sliding) g <<
             "    For k In {0:#ns()-1}\n"
             "      dr = pr(k+1) - pr(k);\n"
             "      dz = pz(k+1) - pz(k);\n"
             "      t = Max(0, Min(1, ((rp - pr(k)) * dr + (xyz(2) - pz(k)) * dz) / (dr^2 + dz^2)));\n"
             "      If (Sqrt((rp - pr(k) - t * dr)^2 + (xyz(2) - pz(k) - t * dz)^2) < tol)\n        limit = 1e-6;\n      EndIf\n"
             "    EndFor\n";
        g << "  EndFor\n"
          << "  m = Mass Volume{" << s.tag << "};\n"
          << "  If (d > cutTol || Fabs(m - volume" << s.tag << ") > limit * Fabs(volume" << s.tag << "))\n    found = 0;\n  EndIf\nEndIf\n";
        g << "If (found == 0)\n  Error(\"OMFDM: solid " << s.number()
          << (sliding ? " was cut (by the sliding surface, another solid or the end of the air): the sliding surface must lie in air, the "
                        "solids must not overlap and must lie within the air"
                      : " was cut (by another solid or the end of the air): the solids must not overlap and must lie within the air")
          << "\");\n  Exit;\nEndIf\n";
        g << "outside = 0;\npp() = PointsOf{ Volume{" << s.tag << "}; };\nFor j In {0:#pp()-1}\n  xyz() = Point{pp(j)};\n"
          << "  If (" << (air.box ? "Min(" + boxDistance + ") < -cutTol" : "Sqrt(xyz(0)^2 + xyz(1)^2) > " + num(air.radius) + " + cutTol")
          << ")\n    outside = 1;\n  EndIf\nEndFor\n"
          << "If (outside == 1)\n  Error(\"OMFDM: solid " << s.number() << " lies outside the air: enlarge the air\");\n  Exit;\nEndIf\n";
    }
    // the sliding faces: the centre of mass of the line's piece k over a face's turn (radius sin(turn / 2) / (turn / 2) times
    // int r^2 ds / int r ds) and every vertex at its ends. Their curves: arcs of a face's steps, and the pieces with their ring
    // counts. A face with a vertex on the axis is a fan round it (the first of its three corners). The corners are named, counter-
    // clockwise about z at both ends, so that the diagonals run the same way in all faces: a turn by a step keeps the mesh.
    const double slack = 1e-4 * air.size();
    if (sliding) g << "sf() = {};\n"
         "ss() = Surface{:};\n"
         "For i In {0:#ss()-1}\n"
         "  c() = CenterOfMass Surface{ss(i)};\n"
         "  cr = Sqrt(c(0)^2 + c(1)^2);\n"
         "  For k In {0:#ns()-1}\n"
         "    a = pr(k);\n"
         "    b = pr(k+1);\n"
         "    If (Fabs(cr - 4 * Sin(turn / 2) / (3 * turn) * (a^2 + a * b + b^2) / (a + b)) < " << num(slack) << " && Fabs(c(2) - (pz(k) * (2 * a + b) + pz(k+1) * (a + 2 * b)) / (3 * (a + b))) < " << num(slack) << ")\n"
         "      ok = 1;\n"
         "      axis = 0;\n"
         "      ends() = {};\n"
         "      other() = {};\n"
         "      pp() = PointsOf{ Surface{ss(i)}; };\n"
         "      For j In {0:#pp()-1}\n"
         "        xyz() = Point{pp(j)};\n"
         "        rp = Sqrt(xyz(0)^2 + xyz(1)^2);\n"
         "        If (rp < 10 * tol)\n"
         "          axis = pp(j);\n"
         "        ElseIf (Fabs(rp - a) + Fabs(xyz(2) - pz(k)) < 10 * tol)\n"
         "          ends() += pp(j);\n"
         "        ElseIf (Fabs(rp - b) + Fabs(xyz(2) - pz(k+1)) < 10 * tol)\n"
         "          other() += pp(j);\n"
         "        Else\n"
         "          ok = 0;\n"
         "        EndIf\n"
         "      EndFor\n"
         "      If (#ends() != 2 && #other() != 2 || axis == 0 && #ends() != #other())\n"
         "        ok = 0;\n"
         "      EndIf\n"
         "      If (ok == 1)\n"
         "        sf() += ss(i);\n"
         "        bc() = Boundary{ Surface{ss(i)}; };\n"
         "        For j In {0:#bc()-1}\n"
         "          curve = Abs(bc(j));\n"
         "          e() = PointsOf{ Curve{curve}; };\n"
         "          x0() = Point{e(0)};\n"
         "          x1() = Point{e(#e()-1)};\n"
         "          If (Fabs(Sqrt(x0(0)^2 + x0(1)^2) - Sqrt(x1(0)^2 + x1(1)^2)) + Fabs(x0(2) - x1(2)) < 10 * tol)\n"
         "            Transfinite Curve{curve} = steps + 1;\n"
         "          Else\n"
         "            Transfinite Curve{curve} = ns(k) + 1;\n"
         "          EndIf\n"
         "        EndFor\n"
         "        If (#ends() == 0)\n"
         "          ends() = other();\n"
         "        EndIf\n"
         "        x0() = Point{ends(0)};\n"
         "        x1() = Point{ends(1)};\n"
         "        n = x0(0) * x1(1) > x1(0) * x0(1) ? 0 : 1;\n"
         "        If (axis > 0)\n"
         "          Transfinite Surface{ss(i)} = {axis, ends(n), ends(1-n)};\n"
         "        Else\n"
         "          x0() = Point{other(0)};\n"
         "          x1() = Point{other(1)};\n"
         "          m = x0(0) * x1(1) > x1(0) * x0(1) ? 0 : 1;\n"
         "          Transfinite Surface{ss(i)} = {ends(n), other(m), other(1-m), ends(1-n)};\n"
         "        EndIf\n"
         "      EndIf\n"
         "    EndIf\n"
         "  EndFor\n"
         "EndFor\n"
         "If (#sf() != " << quarters << " * #ns())\n"
         "  Error(\"OMFDM: %g sliding faces found after the fragmentation, expected %g\", #sf(), " << quarters << " * #ns());\n"
         "  Exit;\n"
         "EndIf\n";
    // the sector's sides: the faces whose centre of mass lies on one (the wedge lies on one side of each), in pairs with the same
    // mesh, the second side's the first one's turned
    if (sector) {
        const double cb = std::cos(spec.sectorStart + pitch), sb = std::sin(spec.sectorStart + pitch);
        const auto side = [&](const char* name, double c, double s) {
            return std::string("  If (Fabs(c(1) * (") + num(c) + ") - c(0) * (" + num(s) + ")) < 10 * tol && c(0) * (" + num(c) + ") + c(1) * (" + num(s) + ") > 0)\n    " + name +
                   "() += ts(i);\n  EndIf\n";
        };
        const std::string unlike = "\"OMFDM: the sector's two sides are not alike: the parts do not repeat every " + num(360. / spec.sector) +
                                   " degrees, or a part drawn for the sector alone does not reach both sides\"";
        g << "first() = {};\nsecond() = {};\nts() = Surface{:};\nFor i In {0:#ts()-1}\n  c() = CenterOfMass Surface{ts(i)};\n"
          << side("first", ca, sa) << side("second", cb, sb) << "EndFor\n"
          << "If (#first() == 0 || #first() != #second())\n  Error(" << unlike << ");\n  Exit;\nEndIf\n"
          << "For i In {0:#first()-1}\n"
             "  c() = CenterOfMass Surface{first(i)};\n"
             "  m = Mass Surface{first(i)};\n"
             "  best = 1e22;\n"
             "  For j In {0:#second()-1}\n"
             "    e() = CenterOfMass Surface{second(j)};\n"
             "    n = Mass Surface{second(j)};\n"
             "    d = Sqrt((e(0) - c(0) * (" << num(std::cos(pitch)) << ") + c(1) * (" << num(std::sin(pitch)) << "))^2 + (e(1) - c(0) * ("
          << num(std::sin(pitch)) << ") - c(1) * (" << num(std::cos(pitch)) << "))^2 + (e(2) - c(2))^2) + Fabs(Sqrt(n) - Sqrt(m));\n"
             "    If (d < best)\n"
             "      best = d;\n"
             "      other = second(j);\n"
             "    EndIf\n"
             "  EndFor\n"
             "  If (best > cutTol)\n    Error(" << unlike << ");\n    Exit;\n  EndIf\n"
             "  Periodic Surface {other} = {first(i)} Rotate {{0, 0, 1}, {0, 0, 0}, " << num(pitch) << "};\n"
             "EndFor\n";
    }
    // sizes: the distance from every piece of the sliding surface, the parts' own limits
    std::vector<int> fields;
    for (const ProfileSegment& s : segmentsOf(line)) {
        const int f = int(fields.size()) + 1;
        fields.push_back(f);
        const double dr = s.b[0] - s.a[0], dz = s.b[1] - s.a[1], l2 = dr * dr + dz * dz;
        const std::string r = "(Sqrt(x * x + y * y) - (" + num(s.a[0]) + "))", z = "(z - (" + num(s.a[1]) + "))";
        std::string distance;
        if (line.size() == 2 && dr == 0) distance = "Fabs(" + r + ")";      // a cylinder and a plane through the whole air
        else if (line.size() == 2 && dz == 0) distance = "Fabs(" + z + ")";
        else {
            const std::string t = "Max(0, Min(1, (" + r + " * (" + num(dr) + ") + " + z + " * (" + num(dz) + ")) / " + num(l2) + "))";
            distance = "Sqrt((" + r + " - " + t + " * (" + num(dr) + "))^2 + (" + z + " - " + t + " * (" + num(dz) + "))^2)";
        }
        g << "Field[" << f << "] = MathEval;\nField[" << f << "].F = \"Min(" << num(hmax) << ", " << num(hg) << " + " << num(spec.growth - 1) << " * " << distance
          << ")\";\n";
    }
    int number = int(fields.size()); // of the last field
    for (const auto& p : spec.parts) {
        const double size = p.size > 0 || sliding ? p.size : partSize(spec, solids);
        if (!(size > 0)) continue;
        const int f = ++number;
        fields.push_back(f);
        g << "Field[" << f << "] = Constant;\nField[" << f << "].VolumesList = {" << list(p.solids) << "};\nField[" << f
          << "].VIn = " << num(size) << ";\nField[" << f << "].VOut = 1e22;\n";
        if (sliding) continue;
        // the air next to the part: as fine as the part at its faces, coarser with the distance from them. Without this a gap
        // between a part and the air's side (a symmetry plane) would be meshed at the largest size, as far as from the parts
        double extent = 0;
        for (const auto& s : solids)
            if (std::find(p.solids.begin(), p.solids.end(), s.tag) != p.solids.end()) extent = std::max(extent, std::hypot(s.hi[0] - s.lo[0], s.hi[1] - s.lo[1], s.hi[2] - s.lo[2]));
        fields.push_back(f + 2);
        g << "faces() = Abs(Boundary{ Volume{" << list(p.solids) << "}; });\n"
          << "Field[" << f + 1 << "] = Distance;\nField[" << f + 1 << "].SurfacesList = {faces()};\nField[" << f + 1
          << "].Sampling = " << int(std::clamp(std::ceil(extent / size), 20., 200.)) << ";\n"
          << "Field[" << f + 2 << "] = MathEval;\nField[" << f + 2 << "].F = \"Min(" << num(hmax) << ", " << num(size) << " + " << num(spec.growth - 1) << " * F" << f + 1 << ")\";\n";
        number += 2;
    }
    for (const auto& b : spec.refine) {
        require(b.size > 0 && b.hi[0] > b.lo[0] && b.hi[1] > b.lo[1] && b.hi[2] > b.lo[2], "A refinement box needs x0 < x1, y0 < y1, z0 < z1 and a positive size");
        const int f = ++number;
        fields.push_back(f);
        std::string d; // the distance from the box
        for (size_t i = 0; i < 3; ++i) {
            const std::string x(1, "xyz"[i]);
            d += (i ? " + " : "") + std::string("Max(0, Max(") + num(b.lo[i]) + " - " + x + ", " + x + " - (" + num(b.hi[i]) + ")))^2";
        }
        g << "Field[" << f << "] = MathEval;\nField[" << f << "].F = \"Min(" << num(hmax) << ", " << num(b.size) << " + " << num(spec.growth - 1) << " * Sqrt(" << d << "))\";\n";
    }
    const int minField = number + 1;
    g << "Field[" << minField << "] = Min;\nField[" << minField << "].FieldsList = {" << list(fields) << "};\n";
    // without the sliding surface's field no element of the air is much larger than its neighbours at a part's curved face
    g << "Background Field = " << minField << ";\n"
         "Mesh.MeshSizeExtendFromBoundary = " << (sliding ? 0 : 1) << ";\n"
         "Mesh.MeshSizeFromPoints = 0;\n"
         "Mesh.MeshSizeFromCurvature = " << spec.curvaturePoints << ";\n"
         "Mesh.MeshSizeMax = " << num(hmax) << ";\n"
         "Mesh.OptimizeNetgen = " << (spec.optimizeNetgen ? 1 : 0) << ";\n";
    // physical groups
    for (const auto& p : spec.parts) g << "Physical Volume(" << quoted(p.name) << ") = {" << list(p.solids) << "};\n";
    g << "air() = {};\n"
         "For i In {0:#av()-1}\n"
         "  isSolid = 0;\n"
         "  For j In {0:#sol()-1}\n"
         "    If (av(i) == sol(j))\n"
         "      isSolid = 1;\n"
         "    EndIf\n"
         "  EndFor\n"
         "  If (isSolid == 0)\n"
         "    air() += av(i);\n"
         "  EndIf\n"
         "EndFor\n";
    g << "Physical Volume(" << quoted(spec.airName) << ") = air();\n";
    if (sliding) g << "Physical Surface(" << quoted(spec.slidingName) << ") = sf();\n";
    for (const auto& name : spec.sides) {
        const size_t k = size_t(std::find(std::begin(kSides), std::end(kSides), name) - std::begin(kSides));
        require(k < 6 && (air.box || k >= 4), "The air has no flat side " + name + (air.box ? " (x0, x1, y0, y1, z0, z1)" : " (a cylinder has z0 and z1)"));
        double lo[3] = {air.box ? air.x0 : -air.radius, air.box ? air.y0 : -air.radius, air.z0}, hi[3] = {air.box ? air.x1 : air.radius, air.box ? air.y1 : air.radius, air.z1};
        (k % 2 ? lo : hi)[k / 2] = (k % 2 ? hi : lo)[k / 2];
        g << "side() = Surface In BoundingBox {" << list(std::vector<double>{lo[0] - 100 * tol, lo[1] - 100 * tol, lo[2] - 100 * tol, hi[0] + 100 * tol, hi[1] + 100 * tol, hi[2] + 100 * tol}) << "};\n"
          << "If (#side() == 0)\n  Error(\"OMFDM: no face found on the air's side " << name << "\");\n  Exit;\nEndIf\n"
          << "Physical Surface(" << quoted(name) << ") = side();\n";
    }
    return g.str();
}

fs::path findGmsh(const std::string& hint) {
    if (!hint.empty()) return fs::exists(hint) ? fs::path(hint) : fs::path();
    if (const std::string env = environment("OMFDM_GMSH"); !env.empty() && fs::exists(env)) return env;
#ifdef _WIN32
    const char sep = ';';
    const char* exe = "gmsh.exe";
#else
    const char sep = ':';
    const char* exe = "gmsh";
#endif
    if (const std::string path = environment("PATH"); !path.empty()) {
        std::stringstream in(path);
        std::string dir;
        while (std::getline(in, dir, sep)) {
            if (dir.empty()) continue;
            std::error_code ec;
            const fs::path p = fs::path(dir) / exe;
            if (fs::is_regular_file(p, ec)) return p;
        }
    }
    // a FreeCAD installation's copy (the newest by name)
    std::vector<fs::path> found;
#ifdef _WIN32
    for (const char* root : {"C:/Program Files", "C:/Program Files (x86)"}) {
        std::error_code ec;
        if (!fs::is_directory(root, ec)) continue;
        for (const auto& e : fs::directory_iterator(root, ec))
            if (e.path().filename().u8string().rfind("FreeCAD", 0) == 0 && fs::exists(e.path() / "bin" / exe)) found.push_back(e.path() / "bin" / exe);
    }
#elif defined(__APPLE__)
    if (fs::exists("/Applications/FreeCAD.app/Contents/Resources/bin/gmsh")) found.push_back("/Applications/FreeCAD.app/Contents/Resources/bin/gmsh");
#endif
    std::sort(found.begin(), found.end());
    return found.empty() ? fs::path() : found.back();
}

void runGmsh(const fs::path& gmsh, const fs::path& dir, const std::vector<std::string>& args, const std::string& logName) {
    // gmsh reads its own command line in the ANSI code page on Windows: it runs inside `dir`, on plain names
    for (const auto& a : args)
        require(std::all_of(a.begin(), a.end(), [](char c) { return c > 0 && c < 127; }), "gmsh argument not ASCII: " + a);
    // One thread for OpenBLAS, which Gmsh may be linked to: it takes about 140 MB for every further thread when it starts, so
    // a memory limit would end Gmsh before it reads anything
#ifdef _WIN32
    std::string cmd = "cd /d " + shellQuote(fs::absolute(dir).u8string()) + " && set \"OPENBLAS_NUM_THREADS=1\" && " + shellQuote(gmsh.u8string());
#else
    std::string cmd = "cd " + shellQuote(fs::absolute(dir).u8string()) + " && OPENBLAS_NUM_THREADS=1 " + shellQuote(gmsh.u8string());
#endif
    for (const auto& a : args) cmd += " " + shellQuote(a);
    const fs::path log = dir / logName;
#ifdef _WIN32
    // gmsh.info's Gmsh 4.15.2 for Windows writes nothing into redirected output, but into a log file of its own
    const std::string ownName = logName + ".own";
    const fs::path own = dir / ownName;
    std::error_code ec;
    fs::remove(own, ec);
    cmd += " -log " + shellQuote(ownName);
#endif
    cmd += " > " + shellQuote(logName) + " 2>&1";
    const double memoryGB = limitOfEnvironment("OMFDM_MAX_MEMORY_GB");
    const int status = runCommand(cmd, memoryGB);
#ifdef _WIN32
    if (fs::is_empty(log, ec) && !ec && fs::exists(own, ec)) fs::copy_file(own, log, fs::copy_options::overwrite_existing, ec);
    fs::remove(own, ec);
#endif
    if (status == 0) return;
    std::ifstream in(log);
    std::string line, errors, ending;
    std::deque<std::string> last;
    int n = 0;
    while (std::getline(in, line)) {
        if (line.find("Error") != std::string::npos && n++ < 8) errors += "\n  " + line;
        if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
        last.push_back(line);
        if (last.size() > 3) last.pop_front();
    }
    if (errors.empty()) // the log's last lines tell how far it came, or what a library of Gmsh said
        for (const auto& l : last) ending += "\n  " + l;
    // out of memory, Gmsh says so or just ends
    if (memoryGB > 0 && (errors.empty() || errors.find("memory") != std::string::npos || errors.find("alloc") != std::string::npos)) {
        std::ostringstream limit;
        limit << "; this server allows it " << memoryGB << " GB of memory: coarsen the mesh if it needs more";
        errors = limit.str() + errors;
    }
    throw std::runtime_error("gmsh failed (exit " + std::to_string(status) + ", log " + log.u8string() + ")" + errors + ending);
}

namespace {
// Prints the solids v() for readSolids.
std::string solidCommands(bool details) {
    std::ostringstream out;
    out << "For k In {0:#v()-1}\n"
               "  bb() = BoundingBox Volume{v(k)};\n"
               "  Printf(\"OMFDM solid %g %.17g %.17g %.17g %.17g %.17g %.17g\", v(k), bb(0), bb(1), bb(2), bb(3), bb(4), bb(5));\n";
        if (details)
            out << "  m = Mass Volume{v(k)};\n"
                   "  c() = CenterOfMass Volume{v(k)};\n"
                   "  r0 = 1e22;\n"
                   "  r1 = 0;\n"
                   "  pp() = PointsOf{ Volume{v(k)}; };\n"
                   "  For j In {0:#pp()-1}\n"
                   "    xyz() = Point{pp(j)};\n"
                   "    r0 = Min(r0, Sqrt(xyz(0)^2 + xyz(1)^2));\n"
                   "    r1 = Max(r1, Sqrt(xyz(0)^2 + xyz(1)^2));\n"
                   "  EndFor\n"
                   "  Printf(\"OMFDM details %.17g %.17g %.17g %.17g %.17g %.17g\", m, c(0), c(1), c(2), r0, r1);\n";
        out << "EndFor\n";
    return out.str();
}
std::vector<GmshSolid> readSolids(const fs::path& log) {
    std::ifstream in(log);
    std::string line;
    std::vector<GmshSolid> solids;
    while (std::getline(in, line)) {
        if (const size_t d = line.find("OMFDM details "); d != std::string::npos && !solids.empty()) {
            std::istringstream s(line.substr(d + 14));
            GmshSolid& x = solids.back();
            s >> x.volume >> x.centroid[0] >> x.centroid[1] >> x.centroid[2] >> x.vertexR0 >> x.vertexR1;
            require(bool(s), "Cannot read gmsh's details line: " + line);
            continue;
        }
        const size_t at = line.find("OMFDM solid ");
        if (at == std::string::npos) continue;
        std::istringstream s(line.substr(at + 12));
        GmshSolid x;
        double tag = 0;
        s >> tag >> x.lo[0] >> x.lo[1] >> x.lo[2] >> x.hi[0] >> x.hi[1] >> x.hi[2];
        require(bool(s), "Cannot read gmsh's solid line: " + line);
        x.tag = int(tag);
        solids.push_back(x);
    }
    require(!solids.empty(), "The geometry has no solids (log " + log.u8string() + ")");
    return solids;
}
} // namespace

std::vector<GmshSolid> probeGmsh(const fs::path& gmsh, const GmshGeometry& geometry, const fs::path& workDir, bool details) {
    fs::create_directories(workDir);
    const fs::path geo = workDir / "probe.geo";
    {
        std::ofstream out(geo);
        out << header() << geometryCommands(readable(geometry, workDir)) << solidCommands(details);
        require(bool(out), "Cannot write " + geo.u8string());
    }
    runGmsh(gmsh, workDir, {"probe.geo", "-parse_and_exit"}, "probe.log");
    return readSolids(workDir / "probe.log");
}

SectorGeometry cutSector(const fs::path& gmsh, const GmshGeometry& geometry, int count, double start, const fs::path& workDir) {
    require(count >= 2, "A sector: two or more to the turn");
    fs::create_directories(workDir);
    const fs::path geo = workDir / "sector.geo", brep = workDir / "sector.brep";
    std::error_code ec;
    fs::remove(brep, ec);
    {
        std::ofstream out(geo);
        out << header() << geometryCommands(readable(geometry, workDir)) << solidCommands(true)
            << "all() = v();\n"
               "size = 0;\n"
               "For k In {0:#all()-1}\n"
               "  volume~{k} = Mass Volume{all(k)};\n"
               "  bb() = BoundingBox Volume{all(k)};\n"
               "  For i In {0:5}\n"
               "    size = Max(size, Fabs(bb(i)));\n"
               "  EndFor\n"
               "EndFor\n"
               "For k In {0:#all()-1}\n"
               "  wedge = newv;\n"
               "  Cylinder(wedge) = {0, 0, -2 * size, 0, 0, 4 * size, 2 * size, " << num(2 * kPi / count) << "};\n"
               "  Rotate {{0, 0, 1}, {0, 0, 0}, " << num(start) << "} { Volume{wedge}; }\n"
               "  r() = BooleanIntersection{ Volume{all(k)}; Delete; }{ Volume{wedge}; Delete; };\n"
               "  For j In {0:#r()-1}\n"
               "    m = Mass Volume{r(j)};\n"
               "    If (m > 1e-6 * volume~{k})\n"
               "      c() = CenterOfMass Volume{r(j)};\n"
               "      Printf(\"OMFDM piece %g %.17g %.17g %.17g %.17g\", all(k), m, c(0), c(1), c(2));\n"
               "    Else\n"
               "      Recursive Delete { Volume{r(j)}; }\n"
               "    EndIf\n"
               "  EndFor\n"
               "EndFor\n"
               "Save \"sector.brep\";\n";
        require(bool(out), "Cannot write " + geo.u8string());
    }
    runGmsh(gmsh, workDir, {"sector.geo", "-parse_and_exit"}, "sector.log");
    SectorGeometry cut;
    cut.whole = readSolids(workDir / "sector.log");
    std::vector<GmshSolid> pieces; // their source, volume and centroid
    {
        std::ifstream in(workDir / "sector.log");
        std::string line;
        while (std::getline(in, line)) {
            const size_t at = line.find("OMFDM piece ");
            if (at == std::string::npos) continue;
            std::istringstream s(line.substr(at + 12));
            GmshSolid x;
            double source = 0;
            s >> source >> x.volume >> x.centroid[0] >> x.centroid[1] >> x.centroid[2];
            require(bool(s), "Cannot read gmsh's piece line: " + line);
            x.source = int(source);
            pieces.push_back(x);
        }
    }
    require(!pieces.empty(), "No solid of the geometry lies in the sector");
    require(fs::exists(brep), "gmsh wrote no sector (log " + (workDir / "sector.log").u8string() + ")");
    cut.geometry.step = brep;
    cut.solids = probeGmsh(gmsh, cut.geometry, workDir, true);
    // the file's solids have numbers of their own: found by their volume and centroid
    double size = 0;
    for (const GmshSolid& s : cut.whole)
        for (size_t i = 0; i < 3; ++i) size = std::max({size, std::abs(s.lo[i]), std::abs(s.hi[i])});
    std::vector<uint8_t> taken(pieces.size(), 0);
    for (GmshSolid& s : cut.solids) {
        double nearest = 1e-6;
        size_t found = pieces.size();
        for (size_t k = 0; k < pieces.size(); ++k) {
            if (taken[k]) continue;
            const Vec &a = pieces[k].centroid, &b = s.centroid;
            const double d = std::hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) / size + std::abs(pieces[k].volume - s.volume) / s.volume;
            if (d < nearest) {
                nearest = d;
                found = k;
            }
        }
        require(found < pieces.size(), "gmsh's sector.brep has a solid that is no piece of the geometry (log " + (workDir / "sector.log").u8string() + ")");
        taken[found] = 1;
        s.source = pieces[found].source;
    }
    require(cut.solids.size() == pieces.size(), "gmsh's sector.brep lacks pieces of the geometry (log " + (workDir / "sector.log").u8string() + ")");
    return cut;
}

GmshMachineSpec sectorSpec(GmshMachineSpec spec, const SectorGeometry& cut) {
    checkParts(spec, cut.whole);
    spec.geometry = cut.geometry;
    std::vector<GmshPart> parts;
    for (GmshPart p : spec.parts) {
        std::vector<int> pieces;
        for (const GmshSolid& s : cut.solids)
            if (std::find(p.solids.begin(), p.solids.end(), s.source) != p.solids.end()) pieces.push_back(s.tag);
        if (pieces.empty()) continue;
        p.solids = pieces;
        parts.push_back(p);
    }
    spec.parts = parts;
    return spec;
}

void writeSurfaceMesh(const fs::path& gmsh, const GmshGeometry& geometry, const std::vector<GmshSolid>& solids, const fs::path& workDir) {
    require(!solids.empty(), "The geometry has no solids");
    Vec lo = solids[0].lo, hi = solids[0].hi;
    for (const auto& s : solids)
        for (size_t k = 0; k < 3; ++k) {
            lo[k] = std::min(lo[k], s.lo[k]);
            hi[k] = std::max(hi[k], s.hi[k]);
        }
    const double diagonal = std::hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
    {
        std::ofstream out(workDir / "surface.geo");
        out << header() << geometryCommands(readable(geometry, workDir));
        for (size_t k = 0; k < solids.size(); ++k)
            out << "b() = Abs(Boundary{ Volume{" << solids[k].tag << "}; });\nPhysical Surface(" << k + 1 << ") = {b()};\n";
        out << "Mesh.MeshSizeFromPoints = 0;\nMesh.MeshSizeFromCurvature = 36;\nMesh.MeshSizeMax = " << num(diagonal / 10)
            << ";\nMesh.MshFileVersion = 2.2;\nMesh.Binary = 0;\nMesh.SaveAll = 0;\n";
        require(bool(out), "Cannot write surface.geo");
    }
    runGmsh(gmsh, workDir, {"surface.geo", "-2", "-o", "surface.msh"}, "surface.log");
}

bool gmshHasNetgen(const fs::path& gmsh, const fs::path& workDir) {
    runGmsh(gmsh, workDir, {"-info"}, "gmsh_info.log");
    std::ifstream in(workDir / "gmsh_info.log");
    std::string line;
    while (std::getline(in, line))
        if (line.find("Build options") != std::string::npos) return line.find(" Netgen") != std::string::npos;
    return true; // no list: as the official builds
}

bool meshMachine(const fs::path& gmsh, GmshMachineSpec spec, const std::vector<GmshSolid>& solids, const fs::path& workDir,
                 const fs::path& msh) {
    fs::create_directories(workDir);
    spec.optimizeNetgen = spec.optimizeNetgen && gmshHasNetgen(gmsh, workDir);
    spec.geometry = readable(spec.geometry, workDir);
    const fs::path geo = workDir / "machine.geo";
    {
        std::ofstream out(geo);
        out << machineGeo(spec, movedSolids(spec, solids));
        require(bool(out), "Cannot write " + geo.u8string());
    }
    const fs::path written = workDir / "machine.msh";
    std::error_code ec;
    fs::remove(written, ec);
    runGmsh(gmsh, workDir, {"machine.geo", "-3", "-format", "msh41", "-bin", "-o", "machine.msh"}, "gmsh.log");
    require(fs::exists(written), "gmsh wrote no mesh (log " + (workDir / "gmsh.log").u8string() + ")");
    if (!fs::equivalent(written, msh, ec)) {
        fs::copy_file(written, msh, fs::copy_options::overwrite_existing);
        fs::remove(written, ec);
    }
    return spec.optimizeNetgen;
}

void checkMachineGeometry(const fs::path& gmsh, GmshMachineSpec spec, const std::vector<GmshSolid>& solids, const fs::path& workDir) {
    fs::create_directories(workDir);
    spec.geometry = readable(spec.geometry, workDir);
    {
        std::ofstream out(workDir / "check.geo");
        out << machineGeo(spec, movedSolids(spec, solids));
        require(bool(out), "Cannot write " + (workDir / "check.geo").u8string());
    }
    runGmsh(gmsh, workDir, {"check.geo", "-parse_and_exit"}, "check.log");
}
} // namespace omfdm::d3
