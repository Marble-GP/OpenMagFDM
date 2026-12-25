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
};

double solidsRadius(const std::vector<GmshSolid>& solids) {
    double r = 0;
    for (const auto& s : solids) r = std::max({r, std::abs(s.lo[0]), std::abs(s.hi[0]), std::abs(s.lo[1]), std::abs(s.hi[1])});
    return r;
}

Air airOf(const GmshMachineSpec& spec, const std::vector<GmshSolid>& solids) {
    require(!solids.empty(), "The geometry has no solids");
    double zlo = solids[0].lo[2], zhi = solids[0].hi[2];
    for (const auto& s : solids) {
        zlo = std::min(zlo, s.lo[2]);
        zhi = std::max(zhi, s.hi[2]);
    }
    const double R = solidsRadius(solids), pad = spec.padding > 0 ? spec.padding : .5 * R;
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
                "Solid " + std::to_string(s.tag) + " lies outside the air: enlarge the air");
    }
    return a;
}

double gapSizeOf(const GmshMachineSpec& spec) {
    return spec.gapSize > 0 ? spec.gapSize : 2 * kPi * spec.slidingRadius / spec.sectors;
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

std::vector<double> slidingRings(const GmshMachineSpec& spec, const std::vector<GmshSolid>& solids) {
    const Air air = airOf(spec, solids);
    const double hz = spec.axialSize > 0 ? spec.axialSize : 2 * gapSizeOf(spec);
    std::vector<double> breaks{air.z0, air.z1};
    for (const auto& s : solids)
        for (double z : {s.lo[2], s.hi[2]})
            if (z > air.z0 && z < air.z1) breaks.push_back(z);
    std::sort(breaks.begin(), breaks.end());
    // clusters of breaks less than a quarter ring step apart become one ring level: the air's end in its cluster, else
    // the cluster's middle
    std::vector<double> kept;
    for (size_t i = 0; i < breaks.size();) {
        size_t j = i + 1;
        while (j < breaks.size() && breaks[j] - breaks[j - 1] < .25 * hz) ++j;
        const double lo = breaks[i], hi = breaks[j - 1];
        kept.push_back(lo == air.z0 ? air.z0 : hi == air.z1 ? air.z1 : .5 * (lo + hi));
        i = j;
    }
    require(kept.size() >= 2, "The air is too short for the sliding surface's ring spacing");
    std::vector<double> rings{kept[0]};
    for (size_t k = 0; k + 1 < kept.size(); ++k) {
        const double a = kept[k], b = kept[k + 1];
        const int n = std::max(1, int(std::lround((b - a) / hz)));
        for (int i = 1; i <= n; ++i) rings.push_back(i == n ? b : a + (b - a) * i / n);
    }
    return rings;
}

double expectedTetrahedra(const GmshMachineSpec& spec, const std::vector<GmshSolid>& solids) {
    const Air air = airOf(spec, solids);
    const double hg = gapSizeOf(spec), hmax = spec.maxSize > 0 ? spec.maxSize : 16 * hg;
    const auto inverseVolume = [](double h) { return 6 * std::sqrt(2.) / (h * h * h); };
    // the field: the size grows with the distance from the sliding surface. Steps of h / 4, at most 1/200 of the radius
    double field = 0;
    for (double r = 0; r < air.radius;) {
        const auto size = [&](double at) { return std::min(hmax, hg + (spec.growth - 1) * std::abs(at - spec.slidingRadius)); };
        const double dr = std::min({std::max(size(r) / 4, air.radius * 1e-5), air.radius / 200, air.radius - r});
        field += 2 * kPi * (r + dr / 2) * dr * (air.z1 - air.z0) * inverseVolume(size(r + dr / 2));
        if (r + dr <= r) break;
        r += dr;
    }
    double parts = 0;
    for (const auto& p : spec.parts)
        if (p.size > 0)
            for (const auto& s : solids)
                if (std::find(p.solids.begin(), p.solids.end(), s.tag) != p.solids.end()) parts += s.volume * inverseVolume(std::min(p.size, hmax));
    // the structured sliding surface: two triangles per sector and ring step, a tetrahedron on each side of them
    const double hz = spec.axialSize > 0 ? spec.axialSize : 2 * hg;
    const double sliding = 4. * spec.sectors * (air.z1 - air.z0) / hz;
    return std::max({field, parts, sliding});
}

std::string machineGeo(const GmshMachineSpec& spec, const std::vector<GmshSolid>& solids) {
    require(spec.slidingRadius > 0, "The sliding surface needs a radius");
    require(spec.sectors >= 8 && spec.sectors % 4 == 0, "The sliding surface's sectors must be a multiple of 4 (at least 8)");
    require(spec.growth >= 1, "The element size growth must be at least 1");
    // every solid in exactly one part
    std::map<int, std::string> owner;
    std::set<std::string> names;
    for (const auto& p : spec.parts) {
        require(!p.name.empty() && p.name.find('"') == std::string::npos, "A part needs a name (without quotes)");
        require(p.name != spec.airName && p.name != spec.slidingName, "Part name " + p.name + " is reserved");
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
    const Air air = airOf(spec, solids);
    const double Rs = spec.slidingRadius;
    require(Rs < air.radius, "The sliding surface must lie inside the air cylinder");
    const double hg = gapSizeOf(spec), hmax = spec.maxSize > 0 ? spec.maxSize : 16 * hg;
    // ring segments: the breaks of slidingRings with their ring counts
    const std::vector<double> rings = slidingRings(spec, solids);
    std::vector<double> zs{rings[0]};
    std::vector<int> ns;
    {
        // consecutive rings evenly spaced belong to one segment
        size_t i = 0;
        while (i + 1 < rings.size()) {
            const double h = rings[i + 1] - rings[i];
            size_t j = i + 1;
            while (j + 1 < rings.size() && std::abs((rings[j + 1] - rings[j]) - h) < 1e-9 * h) ++j;
            zs.push_back(rings[j]);
            ns.push_back(int(j - i));
            i = j;
        }
    }
    const double tol = 1e-6 * air.radius;

    std::ostringstream g;
    g << "// A rotating machine for OpenMagFDM's tetrahedral path (generated): the solids in an air cylinder, a structured\n"
         "// sliding surface r = " << num(Rs) << " m with " << spec.sectors << " sectors and " << rings.size() << " rings.\n";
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
    g << "Rs = " << num(Rs) << ";\nS = " << spec.sectors << ";\ntol = " << num(tol) << ";\ncutTol = " << num(100 * tol) << ";\n";
    for (const auto& s : solids) g << "volume" << s.tag << " = Mass Volume{" << s.tag << "};\n";
    g << "zs() = {" << list(zs) << "};\nns() = {" << list(ns) << "};\n";
    g << "air = newv;\nCylinder(air) = {0, 0, " << num(air.z0) << ", 0, 0, " << num(air.z1 - air.z0) << ", " << num(air.radius) << "};\n";
    g << "pts() = {};\n"
         "For k In {0:#zs()-1}\n"
         "  p = newp;\n"
         "  Point(p) = {Rs, 0, zs(k)};\n"
         "  pts() += p;\n"
         "EndFor\n"
         "sl() = {};\n"
         "For k In {0:#zs()-2}\n"
         "  l = newl;\n"
         "  Line(l) = {pts(k), pts(k+1)};\n"
         "  cur = l;\n"
         "  For q In {0:3}\n"
         "    out() = Extrude {{0, 0, 1}, {0, 0, 0}, Pi/2} { Curve{cur}; };\n"
         "    cur = out(0);\n"
         "    sl() += out(1);\n"
         "  EndFor\n"
         "EndFor\n"
         "f() = BooleanFragments{ Volume{air}; Delete; }{ Volume{v()}; Surface{sl()}; Delete; };\n";
    // every solid unchanged: its tag kept, its bounding box the same and no volume lost (of a ring cut along its length the
    // outer piece keeps the tag and the box). OpenCASCADE's volume of a solid with free-form faces changes when neighbours
    // divide its faces (3e-4 seen), so smaller changes count only for a solid with a vertex on the sliding surface or the air's
    // side, where these cut off a thin layer. A solid in the air has no vertex outside it.
    g << "av() = Volume{:};\n";
    for (const auto& s : solids) {
        g << "found = 0;\nFor j In {0:#av()-1}\n  If (av(j) == " << s.tag << ")\n    found = 1;\n  EndIf\nEndFor\n";
        g << "If (found == 1)\n  bb() = BoundingBox Volume{" << s.tag << "};\n  d = 0;\n";
        for (int c = 0; c < 3; ++c)
            g << "  d = Max(d, Max(Fabs(bb(" << c << ") - (" << num(s.lo[size_t(c)]) << ")), Fabs(bb(" << c + 3 << ") - (" << num(s.hi[size_t(c)]) << "))));\n";
        g << "  limit = 1e-3;\n  pp() = PointsOf{ Volume{" << s.tag << "}; };\n  For j In {0:#pp()-1}\n    xyz() = Point{pp(j)};\n"
             "    rp = Sqrt(xyz(0)^2 + xyz(1)^2);\n    If (Fabs(rp - Rs) < tol || Fabs(rp - " << num(air.radius) << ") < tol)\n      limit = 1e-6;\n    EndIf\n  EndFor\n"
          << "  m = Mass Volume{" << s.tag << "};\n"
          << "  If (d > cutTol || Fabs(m - volume" << s.tag << ") > limit * Fabs(volume" << s.tag << "))\n    found = 0;\n  EndIf\nEndIf\n";
        g << "If (found == 0)\n  Error(\"OMFDM: solid " << s.tag
          << " was cut (by the sliding surface, another solid or the end of the air): the sliding surface must lie in air, the "
             "solids must not overlap and must lie within the air\");\n  Exit;\nEndIf\n";
        g << "outside = 0;\npp() = PointsOf{ Volume{" << s.tag << "}; };\nFor j In {0:#pp()-1}\n  xyz() = Point{pp(j)};\n"
          << "  If (Sqrt(xyz(0)^2 + xyz(1)^2) > " << num(air.radius) << " + cutTol)\n    outside = 1;\n  EndIf\nEndFor\n"
          << "If (outside == 1)\n  Error(\"OMFDM: solid " << s.tag << " lies outside the air: enlarge the air\");\n  Exit;\nEndIf\n";
    }
    // the sliding faces: every vertex on r = Rs, vertical extent, centre of mass at 2 sqrt(2) / pi Rs (a quarter turn)
    g << "sf() = {};\n"
         "ss() = Surface In BoundingBox {-Rs - 10 * tol, -Rs - 10 * tol, zs(0) - 10 * tol, Rs + 10 * tol, Rs + 10 * tol, zs(#zs()-1) + 10 * tol};\n"
         "For i In {0:#ss()-1}\n"
         "  s = ss(i);\n"
         "  bb() = BoundingBox Surface{s};\n"
         "  If (bb(5) - bb(2) > 10 * tol)\n"
         "    ok = 1;\n"
         "    pp() = PointsOf{ Surface{s}; };\n"
         "    For j In {0:#pp()-1}\n"
         "      xyz() = Point{pp(j)};\n"
         "      If (Fabs(Sqrt(xyz(0)^2 + xyz(1)^2) - Rs) > tol)\n"
         "        ok = 0;\n"
         "      EndIf\n"
         "    EndFor\n"
         "    c() = CenterOfMass Surface{s};\n"
         "    If (ok == 1 && Fabs(Sqrt(c(0)^2 + c(1)^2) - 2 * Sqrt(2) / Pi * Rs) < 1e-4 * Rs)\n"
         "      sf() += s;\n"
         "    EndIf\n"
         "  EndIf\n"
         "EndFor\n"
         "If (#sf() != 4 * #ns())\n"
         "  Error(\"OMFDM: %g sliding faces found after the fragmentation, expected %g\", #sf(), 4 * #ns());\n"
         "  Exit;\n"
         "EndIf\n";
    // structured: arcs S/4 segments, vertical edges their segment's ring count
    g << "For i In {0:#sf()-1}\n"
         "  bc() = Boundary{ Surface{sf(i)}; };\n"
         "  For j In {0:#bc()-1}\n"
         "    c = Abs(bc(j));\n"
         "    bb() = BoundingBox Curve{c};\n"
         "    If (bb(5) - bb(2) > 10 * tol)\n"
         "      zc = (bb(2) + bb(5)) / 2;\n"
         "      For k In {0:#ns()-1}\n"
         "        If (zc > zs(k) && zc < zs(k+1))\n"
         "          Transfinite Curve{c} = ns(k) + 1;\n"
         "        EndIf\n"
         "      EndFor\n"
         "    Else\n"
         "      Transfinite Curve{c} = S / 4 + 1;\n"
         "    EndIf\n"
         "  EndFor\n"
         "  Transfinite Surface{sf(i)};\n"
         "EndFor\n";
    // sizes: the distance from the sliding cylinder, the parts' own limits
    std::vector<int> fields{1};
    g << "Field[1] = MathEval;\nField[1].F = \"Min(" << num(hmax) << ", " << num(hg) << " + " << num(spec.growth - 1)
      << " * Fabs(Sqrt(x * x + y * y) - " << num(Rs) << "))\";\n";
    for (const auto& p : spec.parts)
        if (p.size > 0) {
            const int f = int(fields.size()) + 1;
            fields.push_back(f);
            g << "Field[" << f << "] = Constant;\nField[" << f << "].VolumesList = {" << list(p.solids) << "};\nField[" << f
              << "].VIn = " << num(p.size) << ";\nField[" << f << "].VOut = 1e22;\n";
        }
    const int minField = int(fields.size()) + 1;
    g << "Field[" << minField << "] = Min;\nField[" << minField << "].FieldsList = {" << list(fields) << "};\n";
    g << "Background Field = " << minField << ";\n"
         "Mesh.MeshSizeExtendFromBoundary = 0;\n"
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
    g << "Physical Surface(" << quoted(spec.slidingName) << ") = sf();\n";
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

std::vector<GmshSolid> probeGmsh(const fs::path& gmsh, const GmshGeometry& geometry, const fs::path& workDir, bool details) {
    fs::create_directories(workDir);
    const fs::path geo = workDir / "probe.geo", log = workDir / "probe.log";
    {
        std::ofstream out(geo);
        out << header() << geometryCommands(readable(geometry, workDir))
            << "For k In {0:#v()-1}\n"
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
        require(bool(out), "Cannot write " + geo.u8string());
    }
    runGmsh(gmsh, workDir, {"probe.geo", "-parse_and_exit"}, "probe.log");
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
        out << machineGeo(spec, solids);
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
} // namespace omfdm::d3
