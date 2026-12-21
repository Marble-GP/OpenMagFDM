#include "inspect.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <random>
#include "gmsh_machine.h"
#include "section_geometry.h"
#include "tet_mesh.h"

namespace omfdm::d3 {
namespace {
constexpr double kPi = 3.14159265358979323846;

// The extent of a set of points and its radii about the z axis.
struct Extent {
    Vec lo{INFINITY, INFINITY, INFINITY}, hi{-INFINITY, -INFINITY, -INFINITY};
    double rMin = INFINITY, rMax = 0;
    void add(const Vec& x) {
        for (size_t k = 0; k < 3; ++k) {
            lo[k] = std::min(lo[k], x[k]);
            hi[k] = std::max(hi[k], x[k]);
        }
        const double r = std::hypot(x[0], x[1]);
        rMin = std::min(rMin, r);
        rMax = std::max(rMax, r);
    }
    void write(Json& j) const {
        j["min"] = lo;
        j["max"] = hi;
        j["r_min"] = rMin;
        j["r_max"] = rMax;
    }
};

// The curve's points that can be extreme in x, y or r: its ends, an arc's axis-parallel points and those on the line
// through the origin and its centre, a segment's foot of the perpendicular from the origin.
void addCurve(Extent& e, const Curve& c) {
    auto add = [&](const std::array<double, 2>& p) { e.add({p[0], p[1], 0}); };
    add(c.p);
    add(c.q);
    if (!c.arc) {
        const double dx = c.q[0] - c.p[0], dy = c.q[1] - c.p[1], l2 = dx * dx + dy * dy;
        const double s = l2 > 0 ? -(c.p[0] * dx + c.p[1] * dy) / l2 : 0;
        if (s > 0 && s < 1) add({c.p[0] + s * dx, c.p[1] + s * dy});
        return;
    }
    const double toCentre = std::atan2(c.c[1], c.c[0]);
    for (const double t : {0., .5 * kPi, kPi, 1.5 * kPi, toCentre, toCentre + kPi}) {
        double turn = std::fmod(c.sweep >= 0 ? t - c.t0 : c.t0 - t, 2 * kPi);
        if (turn < 0) turn += 2 * kPi;
        if (turn <= std::abs(c.sweep)) add({c.c[0] + c.r * std::cos(t), c.c[1] + c.r * std::sin(t)});
    }
}

Json inspectPolygons(const fs::path& file) {
    const Json json = readJson(file);
    require(isPolygonSection(json), "Not a polygon section (units, domain, parts): " + file.filename().u8string());
    const SectionOutline outline = polygonSection(json);
    const Arrangement arr = buildArrangement(outline, nullptr);
    std::vector<double> area(outline.parts.size(), 0);
    for (const auto& f : arr.faces)
        if (f.part >= 0) area[size_t(f.part)] += f.area;
    Extent domain;
    for (const auto& c : outline.domain) addCurve(domain, c);
    Json parts = Json::array();
    std::vector<std::array<double, 2>> covered; // the parts' radial ranges
    for (size_t k = 0; k < outline.parts.size(); ++k) {
        const SectionPart& p = outline.parts[k];
        Extent e;
        for (const auto& loop : p.loops)
            for (const auto& c : loop) addCurve(e, c);
        // around the origin: from the axis, unless a hole of its own is there
        SectionOutline alone;
        alone.domain = outline.domain;
        alone.parts = {p};
        if (partAt(alone, {0, 0}) == 0) e.rMin = 0;
        covered.push_back({e.rMin, e.rMax});
        Json j = p.data.is_object() ? p.data : Json::object();
        j["part"] = k;
        j["area_m2"] = area[k];
        j["min"] = {e.lo[0], e.lo[1]};
        j["max"] = {e.hi[0], e.hi[1]};
        j["r_min"] = e.rMin;
        j["r_max"] = e.rMax;
        parts.push_back(j);
    }
    std::sort(covered.begin(), covered.end());
    Json annuli = Json::array();
    double reached = 0;
    for (const auto& [lo, hi] : covered) {
        if (lo > reached * (1 + 1e-9)) annuli.push_back({reached, lo});
        reached = std::max(reached, hi);
    }
    return {{"kind", "polygons"},
            {"domain", {{"min", {domain.lo[0], domain.lo[1]}}, {"max", {domain.hi[0], domain.hi[1]}}}},
            {"parts", parts},
            {"free_annuli_m", annuli}};
}

// The z axis meets the tetrahedron: the origin lies in one of its faces seen along z.
bool onAxis(const std::array<Vec, 4>& x) {
    for (size_t skip = 0; skip < 4; ++skip) {
        const Vec &a = x[(skip + 1) % 4], &b = x[(skip + 2) % 4], &c = x[(skip + 3) % 4];
        const double ab = a[0] * b[1] - a[1] * b[0], bc = b[0] * c[1] - b[1] * c[0], ca = c[0] * a[1] - c[1] * a[0];
        if ((ab >= 0 && bc >= 0 && ca >= 0 && ab + bc + ca > 0) || (ab <= 0 && bc <= 0 && ca <= 0 && ab + bc + ca < 0)) return true;
    }
    return false;
}

Json inspectMesh(const fs::path& file) {
    const TetMesh m = readGmsh(file);
    std::map<int, Extent> volumes, surfaces;
    std::map<int, size_t> tets, triangles;
    std::map<int, double> volume;
    for (size_t t = 0; t < m.tetrahedra(); ++t)
        for (int g : m.groupsOfTet(t)) {
            ++tets[g];
            volume[g] += m.volume(t);
            std::array<Vec, 4> x;
            for (size_t k = 0; k < 4; ++k) volumes[g].add(x[k] = m.nodes[size_t(m.tets[t][k])]);
            if (onAxis(x)) volumes[g].rMin = 0;
        }
    for (size_t f = 0; f < m.faces.size(); ++f)
        for (int g : m.groupsOfFace(f)) {
            ++triangles[g];
            for (int v : m.faces[f]) surfaces[g].add(m.nodes[size_t(v)]);
        }
    Json vol = Json::array(), sur = Json::array();
    for (const auto& [g, name] : m.volumeNames) {
        Json j = {{"name", name}, {"tetrahedra", tets[g]}, {"volume_m3", volume[g]}};
        if (tets[g] > 0) volumes[g].write(j);
        vol.push_back(j);
    }
    for (const auto& [g, name] : m.surfaceNames) {
        Json j = {{"name", name}, {"triangles", triangles[g]}};
        if (triangles[g] > 0) surfaces[g].write(j);
        sur.push_back(j);
    }
    return {{"kind", "msh"}, {"nodes", m.nodes.size()}, {"tetrahedra", m.tetrahedra()}, {"volumes", vol}, {"surfaces", sur}};
}

// A temporary folder of its own, removed with everything in it.
struct TemporaryFolder {
    fs::path path;
    TemporaryFolder() {
        std::random_device random;
        const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
        path = fs::temp_directory_path() / ("omfdm-inspect-" + std::to_string(now) + "-" + std::to_string(random()));
        require(fs::create_directory(path), "Cannot create a temporary folder");
    }
    ~TemporaryFolder() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
    TemporaryFolder(const TemporaryFolder&) = delete;
    TemporaryFolder& operator=(const TemporaryFolder&) = delete;
};

Json inspectCad(const fs::path& file, const std::string& hint) {
    const fs::path gmsh = findGmsh(hint);
    require(!gmsh.empty(), "gmsh was not found: set OMFDM_GMSH, or put gmsh on the PATH");
    GmshGeometry geometry;
    geometry.step = file;
    TemporaryFolder work;
    Json solids = Json::array();
    for (const GmshSolid& s : probeGmsh(gmsh, geometry, work.path, true))
        solids.push_back({{"solid", s.tag}, {"min", s.lo}, {"max", s.hi}, {"volume_m3", s.volume}, {"centroid", s.centroid},
                          {"vertex_r_min", s.vertexR0}, {"vertex_r_max", s.vertexR1}});
    return {{"kind", "cad"}, {"solids", solids}};
}
} // namespace

Json inspectModel(const fs::path& file, const std::string& gmsh) {
    require(fs::is_regular_file(file), "No such file: " + file.u8string());
    std::string ext = file.extension().u8string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    if (ext == ".json") return inspectPolygons(file);
    if (ext == ".msh") return inspectMesh(file);
    for (const char* cad : {".step", ".stp", ".iges", ".igs", ".brep"})
        if (ext == cad) return inspectCad(file, gmsh);
    throw std::runtime_error("Cannot inspect " + file.filename().u8string() + ": expected a polygon section (.json), a CAD file (.step, .stp, .iges, .igs, .brep) or a Gmsh mesh (.msh)");
}
} // namespace omfdm::d3
