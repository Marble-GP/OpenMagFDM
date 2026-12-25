// Meshes a whole 3D rotating machine with Gmsh (gmsh_machine.h) and checks the result (tet_mesh.h, tet_machine.h).
//
//   tet_machine_mesh (step=FILE | script=FILE.geo) out=DIR [probe=1]
//       part.NAME=1,2,5-8 ... [size.NAME=m] rs=m [sectors=360] [hz=m] [hgap=m] [hmax=m] [growth=1.25]
//       [air=R,z0,z1] [pad=m] [curv=12] [netgen=0|1] [gmsh=EXE] [rotor=NAME,NAME]
//
// Without parts (or with probe=1) it lists the solids (tag, bounding box) and stops. Lengths in metres (STEP files are
// converted). Writes DIR/machine.geo, DIR/machine.msh and gmsh's log; prints per physical volume its tetrahedra and
// volume, the shape quality and, with rotor=, the sliding surface as the solver sees it.
#include "gmsh_machine.h"
#include "tet_machine.h"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>

using namespace omfdm::d3;
namespace {
std::vector<std::string> split(const std::string& s, char sep = ',') {
    std::vector<std::string> out;
    std::stringstream in(s);
    std::string part;
    while (std::getline(in, part, sep)) out.push_back(part);
    return out;
}
std::vector<int> tags(const std::string& s) {
    std::vector<int> out;
    for (const auto& p : split(s)) {
        const size_t dash = p.find('-');
        if (dash == std::string::npos) out.push_back(std::stoi(p));
        else
            for (int k = std::stoi(p.substr(0, dash)); k <= std::stoi(p.substr(dash + 1)); ++k) out.push_back(k);
    }
    return out;
}
double seconds(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}
} // namespace

int main(int argc, char** argv) {
    try {
        std::map<std::string, std::string> kv;
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            const size_t eq = a.find('=');
            if (eq == std::string::npos) throw std::runtime_error("expected key=value: " + a);
            kv[a.substr(0, eq)] = a.substr(eq + 1);
        }
        if (!kv.count("out") || (!kv.count("step") && !kv.count("script"))) {
            std::cerr << "usage: tet_machine_mesh (step=FILE | script=FILE.geo) out=DIR [probe=1] part.NAME=1,2,5-8 .. [size.NAME=m] rs=m\n"
                         "       [sectors=360] [hz=m] [hgap=m] [hmax=m] [growth=1.25] [air=R,z0,z1] [pad=m] [curv=12] [netgen=0|1] [gmsh=EXE] [rotor=NAME,..]\n";
            return 2;
        }
        static const std::set<std::string> known{"step", "script", "out", "probe", "rs", "sectors", "hz", "hgap", "hmax", "growth", "air", "pad", "curv", "netgen", "gmsh", "rotor"};
        for (const auto& [k, v] : kv) {
            if (!known.count(k) && k.rfind("part.", 0) != 0 && k.rfind("size.", 0) != 0) throw std::runtime_error("unknown key " + k);
            if (k.rfind("size.", 0) == 0 && !kv.count("part." + k.substr(5))) throw std::runtime_error(k + ": there is no part." + k.substr(5));
            if ((k == "probe" || k == "netgen") && v != "0" && v != "1") throw std::runtime_error(k + "=0 or 1");
        }
        if (kv.count("step") && kv.count("script")) throw std::runtime_error("give step= or script=, not both");
        const fs::path gmsh = findGmsh(kv.count("gmsh") ? kv["gmsh"] : "");
        if (gmsh.empty()) throw std::runtime_error("gmsh not found (give gmsh=EXE or set OMFDM_GMSH)");
        std::cout << "gmsh: " << gmsh.u8string() << "\n";
        GmshMachineSpec spec;
        if (kv.count("step")) spec.geometry.step = kv["step"];
        else {
            std::ifstream in(kv["script"]);
            if (!in) throw std::runtime_error("cannot read " + kv["script"]);
            std::stringstream s;
            s << in.rdbuf();
            spec.geometry.script = s.str();
        }
        const fs::path out = kv["out"];
        auto t0 = std::chrono::steady_clock::now();
        const std::vector<GmshSolid> solids = probeGmsh(gmsh, spec.geometry, out, true);
        std::cout << solids.size() << " solids (" << seconds(t0) << " s)\n";
        bool anyPart = false;
        for (const auto& [k, v] : kv) anyPart = anyPart || k.rfind("part.", 0) == 0;
        if (!anyPart || kv["probe"] == "1") {
            for (const auto& s : solids)
                std::cout << "  solid " << s.tag << ": x " << s.lo[0] << " .. " << s.hi[0] << ", y " << s.lo[1] << " .. " << s.hi[1] << ", z "
                          << s.lo[2] << " .. " << s.hi[2] << "\n";
            return 0;
        }
        for (const auto& [k, v] : kv)
            if (k.rfind("part.", 0) == 0) {
                GmshPart p;
                p.name = k.substr(5);
                p.solids = tags(v);
                if (kv.count("size." + p.name)) p.size = std::stod(kv["size." + p.name]);
                spec.parts.push_back(p);
            }
        if (kv.count("rs") + kv.count("zs") + kv.count("line") != 1) throw std::runtime_error("the sliding surface: one of rs=RADIUS, zs=Z and line=r,z,r,z,...");
        if (kv.count("rs")) spec.slidingRadius = std::stod(kv["rs"]);
        if (kv.count("zs")) spec.slidingZ = std::stod(kv["zs"]);
        if (kv.count("line")) {
            const auto v = split(kv["line"]);
            if (v.size() < 4 || v.size() % 2) throw std::runtime_error("line=r,z,r,z,...: two points or more");
            for (size_t k = 0; k < v.size(); k += 2) spec.slidingProfile.push_back({std::stod(v[k]), std::stod(v[k + 1])});
        }
        if (kv.count("sectors")) spec.sectors = std::stoi(kv["sectors"]);
        if (kv.count("hz")) spec.ringSize = std::stod(kv["hz"]);
        if (kv.count("hgap")) spec.gapSize = std::stod(kv["hgap"]);
        if (kv.count("hmax")) spec.maxSize = std::stod(kv["hmax"]);
        if (kv.count("growth")) spec.growth = std::stod(kv["growth"]);
        if (kv.count("pad")) spec.padding = std::stod(kv["pad"]);
        if (kv.count("curv")) spec.curvaturePoints = std::stoi(kv["curv"]);
        if (kv.count("netgen")) spec.optimizeNetgen = kv["netgen"] == "1";
        if (kv.count("air")) {
            const auto a = split(kv["air"]);
            if (a.size() != 3) throw std::runtime_error("air=R,z0,z1");
            spec.airRadius = std::stod(a[0]);
            spec.airZ0 = std::stod(a[1]);
            spec.airZ1 = std::stod(a[2]);
        }
        const std::vector<ProfilePoint> rings = slidingRings(spec, solids);
        std::cout << "sliding surface: " << spec.sectors << " sectors, " << rings.size() << " rings; (r, z)";
        for (const ProfilePoint& p : slidingLine(spec, solids)) std::cout << " (" << p[0] << ", " << p[1] << ")";
        std::cout << " m\n";
        const fs::path msh = out / "machine.msh";
        t0 = std::chrono::steady_clock::now();
        meshMachine(gmsh, spec, solids, out, msh);
        std::cout << "meshed in " << seconds(t0) << " s\n";
        t0 = std::chrono::steady_clock::now();
        const TetMesh mesh = readGmsh(msh);
        std::cout << "mesh: " << mesh.nodes.size() << " nodes, " << mesh.tetrahedra() << " tetrahedra, " << mesh.edges.size() << " edges (read "
                  << seconds(t0) << " s)\n";
        for (const auto& [g, name] : mesh.volumeNames) {
            size_t n = 0;
            double V = 0;
            for (size_t t = 0; t < mesh.tetrahedra(); ++t) {
                const auto& gs = mesh.groupsOfTet(t);
                if (std::find(gs.begin(), gs.end(), g) == gs.end()) continue;
                ++n;
                V += mesh.volume(t);
            }
            std::cout << "  " << name << ": " << n << " tetrahedra, " << V << " m^3\n";
        }
        std::vector<double> q(mesh.tetrahedra());
        for (size_t t = 0; t < q.size(); ++t) q[t] = mesh.shape(t);
        std::vector<double> sorted = q;
        std::sort(sorted.begin(), sorted.end());
        const auto below = [&](double x) { return size_t(std::lower_bound(sorted.begin(), sorted.end(), x) - sorted.begin()); };
        std::cout << "shape quality: min " << sorted.front() << ", 0.1 % " << sorted[sorted.size() / 1000] << ", median " << sorted[sorted.size() / 2]
                  << "; below 0.1: " << below(.1) << ", below 0.2: " << below(.2) << "\n";
        if (kv.count("rotor")) {
            std::vector<int> rotor;
            for (const auto& name : split(kv["rotor"])) {
                const int g = mesh.volumeGroup(name);
                if (g < 0) throw std::runtime_error("no physical volume named " + name);
                rotor.push_back(g);
            }
            const MachineMesh mm = machineMesh(mesh, mesh.surfaceGroup(spec.slidingName), rotor);
            size_t rt = 0;
            for (auto x : mm.rotorTet) rt += x;
            std::cout << "sliding surface in the mesh: " << mm.sliding.sectors << " sectors, " << mm.sliding.rings << " rings, "
                      << mm.sliding.faces.size() << " triangles; rotor side " << rt << " tetrahedra\n";
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
