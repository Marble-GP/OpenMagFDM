#include "machine_case.h"
#include "section_geometry.h"
#include "case_loss.h"
#include "tet_case.h"
#include "sysinfo.h"
#include "tinyexpr/tinyexpr.h"
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <functional>
#include <iomanip>
#include <map>
#include <numeric>
#include <optional>
#include <ostream>
#include <regex>
#include <sstream>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace omfdm::d3 {
namespace {
constexpr double kPi = 3.14159265358979323846;
constexpr double kMu0 = 4e-7 * kPi;
// the memory estimate [bytes]: a base and a size per edge off the end levels (caseSize); measured peaks were 1 to 1.6
// times below it (kMemoryOverestimate)
constexpr double kMemoryBase = 60e6, kMemoryPerEdge = 1450, kMemoryPerEdgeNonlinear = 1700, kMemoryOverestimate = 1.6;
using P2 = std::array<double, 2>;

std::string readText(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    require(bool(in), "Cannot read " + path.u8string());
    std::ostringstream s;
    s << in.rdbuf();
    return s.str();
}

YAML::Node loadYaml(const fs::path& path) {
    try {
        return YAML::Load(readText(path));
    } catch (const YAML::Exception& e) {
        throw std::runtime_error("Cannot parse " + path.u8string() + ": " + e.what());
    }
}

// Keys of a map: `allowed` are read, `ignored` (2D settings with no 3D meaning) give a warning, others an error.
void checkKeys(const YAML::Node& n, const std::string& where, const std::set<std::string>& allowed, const std::set<std::string>& ignored,
               std::vector<std::string>& warnings) {
    require(n.IsMap(), (where.empty() ? std::string("The YAML") : where) + " must be a map");
    for (const auto& p : n) {
        const std::string key = p.first.as<std::string>(), path = where.empty() ? key : where + "." + key;
        if (allowed.count(key)) continue;
        if (ignored.count(key)) {
            warnings.push_back(path + " is not used by the 3D solver (ignored)");
            continue;
        }
        std::string list;
        for (const auto& a : allowed) list += (list.empty() ? "" : ", ") + a;
        throw std::runtime_error("Unknown key " + path + " (3D reads " + list + ")");
    }
}

YAML::Node merge(const YAML::Node& base, const YAML::Node& over) {
    YAML::Node out = YAML::Clone(base);
    for (const auto& p : over) {
        const std::string key = p.first.as<std::string>();
        out[key] = p.second.IsMap() && out[key].IsMap() ? merge(out[key], p.second) : YAML::Clone(p.second);
    }
    return out;
}

std::string str(const YAML::Node& n, const std::string& what) {
    require(n && n.IsScalar(), what + " must be a single value");
    return n.as<std::string>();
}

// The magnetisation of a magnet material in the 2D patterns (MagneticFieldAnalyzer), evaluated at a point with the rotor
// at angle 0; cx, cy are section coordinates (the rotation axis is the origin). A whole 3D model (`whole`) also has parts
// along z: the patterns axial and axial_array, elevation, and Mz.
// remanence: the magnet's demagnetisation curve's [T] (CaseMaterial::curveBr), NaN for none; used without Br and Hc
std::function<Vec(const Vec&)> magnetizationPattern(const YAML::Node& n, double mur, const Expressions& ex, const std::string& where,
                                                    std::vector<std::string>& warnings, double remanence, bool whole) {
    checkKeys(n, where, {"Br", "Hc", "pattern", "angle", "p", "cx", "cy", "direction", "orientation_offset", "R_pc", "Mx", "My", "Mz", "elevation", "field_side"}, {}, warnings);
    auto num = [&](const char* key, double fallback) { return n[key] ? ex.value(n[key], {}, where + "." + key) : fallback; };
    double m0 = 0;
    if (n["Br"]) {
        m0 = num("Br", 0) / (kMu0 * mur); // linear recoil: B = mu0 mur (H + M0), Br at H = 0
    } else if (n["Hc"]) {
        m0 = num("Hc", 0);
    } else {
        require(!std::isnan(remanence), where + ": Br or Hc is required (or a demagnetisation B-H curve)");
        m0 = remanence / (kMu0 * mur);
    }
    const std::string pattern = n["pattern"] ? str(n["pattern"], where + ".pattern") : "parallel";
    const double cx = num("cx", 0), cy = num("cy", 0), off = num("orientation_offset", 0) * kPi / 180;
    const bool axial = pattern == "axial" || pattern == "axial_array";
    double dir = 1;
    if (n["direction"]) {
        const std::string d = str(n["direction"], where + ".direction");
        if (axial) require(d == "+z" || d == "-z", where + ".direction: +z or -z");
        else require(d == "outward" || d == "inward", where + ".direction: outward or inward");
        dir = d == "inward" || d == "-z" ? -1 : 1;
    }
    require(whole || (!axial && !n["elevation"] && !n["Mz"]), where + ": a magnetisation along z (axial, axial_array, elevation, Mz) needs a whole 3D model (mesh_3d)");
    require(!n["Mz"] || pattern == "custom", where + ".Mz: with the custom pattern only");
    // the patterns with a direction in the section leave it by `elevation` towards +z (a reversed pole: the opposite vector)
    require(!n["elevation"] || pattern == "parallel" || pattern == "radial" || pattern == "radial_array" || pattern == "parallel_array",
            where + ".elevation: with parallel, radial, radial_array or parallel_array only");
    const double elevation = num("elevation", 0) * kPi / 180;
    const double flat = axial ? 0 : m0 * std::cos(elevation), up = axial ? m0 : m0 * std::sin(elevation);
    if (pattern == "parallel" || pattern == "axial") {
        const double a = num("angle", 0) * kPi / 180;
        const Vec v{flat * std::cos(a), flat * std::sin(a), axial ? dir * up : up};
        return [v](const Vec&) { return v; };
    }
    if (pattern == "radial")
        return [=](const Vec& x) {
            const double t = std::atan2(x[1] - cy, x[0] - cx);
            return Vec{dir * flat * std::cos(t), dir * flat * std::sin(t), dir * up};
        };
    if (pattern == "tangential")
        return [=](const Vec& x) {
            const double t = std::atan2(x[1] - cy, x[0] - cx);
            return Vec{-dir * m0 * std::sin(t), dir * m0 * std::cos(t), 0};
        };
    const double pv = num("p", pattern == "halbach_continuous" ? 2 : 4);
    require(pv >= 1 && pv == std::floor(pv), where + ".p: the number of poles");
    const int p = int(pv);
    if (pattern == "halbach_continuous") {
        const std::string side = n["field_side"] ? str(n["field_side"], where + ".field_side") : "inside";
        require(side == "inside" || side == "outside", where + ".field_side: inside or outside");
        if (!n["field_side"])
            warnings.push_back(where + ".field_side is not given, so the field is inside the ring (outside for an inner rotor); "
                                       "since version 2.1.0 the field has p poles (before: p - 2)");
        // M turns by p/2 rounds against the radius over a full turn, forwards for a field inside the ring, backwards for
        // one outside; it is radial at the middle of the first pole, which begins at orientation_offset
        const double turn = (side == "inside" ? 1 : -1) * p / 2.0, middle = off + kPi / p;
        return [=](const Vec& x) {
            const double t = std::atan2(x[1] - cy, x[0] - cx), a = t + turn * (t - middle);
            return Vec{dir * m0 * std::cos(a), dir * m0 * std::sin(a), 0};
        };
    }
    if (pattern == "radial_array" || pattern == "parallel_array" || pattern == "axial_array") {
        const bool parallel = pattern == "parallel_array";
        const double extra = num("angle", 0) * kPi / 180;
        return [=](const Vec& x) {
            const double t = std::atan2(x[1] - cy, x[0] - cx), span = 2 * kPi / p;
            double tp = std::fmod(t - off, 2 * kPi);
            if (tp < 0) tp += 2 * kPi;
            const int k = std::clamp(int(std::floor(tp / span)), 0, p - 1);
            const double sign = k % 2 == 0 ? dir : -dir, a = parallel ? (k + .5) * span + off + extra : t;
            return Vec{sign * flat * std::cos(a), sign * flat * std::sin(a), sign * up};
        };
    }
    if (pattern == "polar_anisotropy") {
        const double rpc = num("R_pc", .05);
        return [=](const Vec& x) {
            double bx = 0, by = 0;
            for (int k = 0; k < p; ++k) {
                const double tk = 2 * kPi * k / p + off, sign = k % 2 == 0 ? 1 : -1;
                const double dx = x[0] - cx - rpc * std::cos(tk), dy = x[1] - cy - rpc * std::sin(tk), r2 = dx * dx + dy * dy;
                if (r2 < 1e-20) continue;
                bx += sign * -dy / r2;
                by += sign * dx / r2;
            }
            const double b = std::hypot(bx, by) + 1e-20;
            return Vec{m0 * bx / b, m0 * by / b, 0};
        };
    }
    if (pattern == "custom") {
        require(n["Mx"] && n["My"], where + ": the custom pattern needs Mx and My");
        // As in 2D, the text Hc stands for the magnetisation magnitude; x, y, r, theta are section coordinates (z in a
        // whole 3D model).
        struct Custom {
            te_parser px, py, pz;
            double x = 0, y = 0, z = 0, r = 0, theta = 0, mu0 = kMu0;
        };
        auto s = std::make_shared<Custom>();
        auto prepare = [&](te_parser& parser, const char* key) {
            std::string text = ex.substitute(str(n[key], where + "." + key), {}, where + "." + key);
            std::ostringstream hc;
            hc.precision(17);
            hc << '(' << m0 << ')';
            for (size_t pos = 0; (pos = text.find("Hc", pos)) != std::string::npos; pos += hc.str().size()) text.replace(pos, 2, hc.str());
            for (auto& [name, ptr] : std::vector<std::pair<const char*, double*>>{{"x", &s->x}, {"y", &s->y}, {"r", &s->r}, {"theta", &s->theta}, {"mu0", &s->mu0}})
                parser.add_variable_or_function({name, ptr});
            if (whole) parser.add_variable_or_function({"z", &s->z});
            require(parser.compile(text), where + "." + key + ": invalid expression " + text);
        };
        prepare(s->px, "Mx");
        prepare(s->py, "My");
        const bool along = bool(n["Mz"]);
        if (along) prepare(s->pz, "Mz");
        return [s, where, along](const Vec& x) {
            s->x = x[0];
            s->y = x[1];
            s->z = x[2];
            s->r = std::hypot(x[0], x[1]);
            s->theta = std::atan2(x[1], x[0]);
            const Vec M{s->px.evaluate(), s->py.evaluate(), along ? s->pz.evaluate() : 0.0};
            for (size_t i = 0; i < 3; ++i)
                if (!std::isfinite(M[i])) {
                    std::ostringstream at;
                    at << where << ": " << (i == 0 ? "Mx" : i == 1 ? "My" : "Mz") << " is not a number at x = " << x[0] << " m, y = " << x[1] << " m";
                    throw std::runtime_error(at.str());
                }
            return M;
        };
    }
    throw std::runtime_error(where + ".pattern: unknown pattern " + pattern +
                             " (parallel, radial, tangential, halbach_continuous, radial_array, parallel_array, polar_anisotropy, custom" +
                             (whole ? ", axial, axial_array)" : ")"));
}

// whole: for a whole 3D model (mesh_3d), where magnets and sheets may point along any direction
CaseMaterial readMaterial(const std::string& name, const YAML::Node& n, const Expressions& ex, bool whole, std::vector<std::string>& warnings) {
    CaseMaterial m;
    m.name = name;
    const std::string where = "materials." + name;
    checkKeys(n, where, {"rgb", "preset", "mu_r", "B-H", "bh_type", "jz", "magnetization", "lamination", "calc_force", "iron_loss"},
              {"fem_max_spacing", "coarsen", "coarsen_ratio", "dmu_r_extrapolation"}, warnings);
    if (n["rgb"]) {
        require(n["rgb"].IsSequence() && n["rgb"].size() == 3, where + ".rgb: three integers 0..255");
        for (size_t k = 0; k < 3; ++k) {
            const double v = ex.value(n["rgb"][k], {}, where + ".rgb");
            require(v >= 0 && v <= 255 && v == std::floor(v), where + ".rgb: three integers 0..255");
            m.rgb[k] = int(v);
        }
        m.hasRgb = true;
    }
    // H-dependence: $H itself, also through a user variable ($Hsat, a variable named H..., is not $H)
    auto usesH = [&](const std::string& text, const std::string& w) {
        return ex.substitute(text, {{"H", 1.0}}, w) != ex.substitute(text, {{"H", 2.0}}, w);
    };
    // bh_type as in 2D: auto (a B-H formula with B(0) != 0 is a magnet), magnet (demagnetization, demag) or soft
    // (magnetization, symmetric: a B(0) != 0 of a formula is a bias of soft iron)
    std::string bhType = "auto";
    if (n["bh_type"]) {
        bhType = str(n["bh_type"], where + ".bh_type");
        if (bhType == "demagnetization" || bhType == "demag") bhType = "magnet";
        if (bhType == "magnetization" || bhType == "symmetric") bhType = "soft";
        if (bhType != "magnet" && bhType != "soft") {
            if (bhType != "auto") warnings.push_back(where + ".bh_type: " + bhType + " is not magnet, soft or auto (auto used, as in 2D)");
            bhType = "auto";
        }
    }
    if (n["B-H"]) {
        if (n["mu_r"]) warnings.push_back(where + ": both B-H and mu_r given, B-H used");
        const YAML::Node bh = n["B-H"];
        if (bh.IsScalar()) {
            const std::string text = bh.as<std::string>();
            require(usesH(text, where + ".B-H"), where + ".B-H: a formula of $H (B in T, H in A/m) or [[H...], [B...]]");
            const auto curve = [&](double h) { return ex.value(text, {{"H", h}}, where + ".B-H"); };
            // the probes at H <= 0 (a soft formula need not be defined there; fromFunction samples H > 0 only): NaN
            // where the formula is not finite
            const auto probe = [&](double h) {
                try {
                    return curve(h);
                } catch (const std::exception&) {
                    return std::numeric_limits<double>::quiet_NaN();
                }
            };
            const double br = probe(0.0);
            if (bhType == "magnet" || (bhType == "auto" && std::isfinite(br) && std::abs(br) > 1e-9)) {
                require(std::isfinite(br), where + ".B-H: the demagnetisation formula is not finite at H = 0");
                // the recoil slope from H = -1 A/m to 0 (2D); Hcb by bisection where B changes sign in [-1e8, 0] A/m
                const double below = probe(-1.0);
                m.mur = std::isfinite(below) ? std::max(1.0, (br - below) / kMu0) : 1.05;
                m.demagnetisation = true;
                m.curveBr = br;
                double lo = -1e8, hi = 0;
                const double blo = probe(lo);
                if (std::isfinite(blo) && (blo < 0) != (br < 0)) {
                    for (int k = 0; k < 200 && hi - lo > 1e-6; ++k) {
                        const double mid = .5 * (lo + hi);
                        ((probe(mid) < 0) == (blo < 0) ? lo : hi) = mid;
                    }
                    m.curveHcb = -.5 * (lo + hi);
                }
            } else {
                m.bh = std::make_shared<const BHCurve>(BHCurve::fromFunction(curve));
            }
        } else {
            require(bh.IsSequence() && bh.size() == 2 && bh[0].IsSequence() && bh[1].IsSequence() && bh[0].size() == bh[1].size() && bh[0].size() >= 2,
                    where + ".B-H: a formula of $H or [[H...], [B...]] of equal length (at least 2)");
            std::vector<double> H, B;
            for (size_t k = 0; k < bh[0].size(); ++k) {
                H.push_back(ex.value(bh[0][k], {}, where + ".B-H"));
                B.push_back(ex.value(bh[1][k], {}, where + ".B-H"));
            }
            std::vector<std::pair<double, double>> pts;
            for (size_t k = 0; k < H.size(); ++k) pts.push_back({H[k], B[k]});
            std::sort(pts.begin(), pts.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            bool demag = bhType != "soft" && std::any_of(H.begin(), H.end(), [](double h) { return h < -1e-12; });
            if (demag && bhType == "auto" && pts.back().first > 1e-12) {
                // a table through both quadrants: a symmetric soft curve when it passes through B = 0 at H = 0
                size_t k = 0;
                while (k + 2 < pts.size() && pts[k + 1].first < 0) ++k;
                const double dH0 = pts[k + 1].first - pts[k].first;
                const double b0 = dH0 > 1e-12 ? pts[k].second - (pts[k + 1].second - pts[k].second) / dH0 * pts[k].first : pts[k].second;
                if (std::abs(b0) <= 1e-9) {
                    warnings.push_back(where + ".B-H: a symmetric curve through B = 0 at H = 0, read as soft iron (its H >= 0 half); "
                                               "give bh_type: magnet for a magnet");
                    demag = false;
                }
            }
            if (!demag && std::any_of(H.begin(), H.end(), [](double h) { return h < -1e-12; })) {
                // soft iron given through both quadrants (bh_type: soft or a symmetric curve): its H >= 0 half
                H.clear();
                B.clear();
                for (const auto& [h, b] : pts)
                    if (h >= -1e-12) {
                        H.push_back(std::max(0.0, h));
                        B.push_back(b);
                    }
                require(H.size() >= 2, where + ".B-H: soft iron needs at least 2 points with H >= 0");
            }
            if (demag) {
                // a demagnetisation curve, as in 2D: sorted by H, the remanence and recoil slope from the segment next to
                // H = 0 (the one across it, else the last one, extended to it), Hcb where B first reaches 0
                const size_t q = pts.size();
                for (size_t k = 0; k + 1 < q; ++k)
                    if (pts[k + 1].second < pts[k].second - 1e-9) {
                        warnings.push_back(where + ".B-H: the demagnetisation curve does not rise with H (B from 0 at -Hcb to Br at 0); Br and "
                                                   "the recoil mu_r may be off");
                        break;
                    }
                size_t s = 0; // the segment (s, s + 1) next to H = 0
                while (s + 2 < q && pts[s + 1].first < -1e-12) ++s;
                const double dH = pts[s + 1].first - pts[s].first, dB = pts[s + 1].second - pts[s].second;
                require(dH > 1e-12, where + ".B-H: the two points nearest to H = 0 have the same H");
                m.curveBr = std::abs(pts[s + 1].first) < 1e-12 ? pts[s + 1].second : pts[s + 1].second - dB / dH * pts[s + 1].first;
                m.mur = std::max(1.0, dB / (kMu0 * dH));
                m.demagnetisation = true;
                for (size_t k = 0; k + 1 < q; ++k)
                    if (pts[k].second <= 1e-9 && pts[k + 1].second >= 0) {
                        const double rise = pts[k + 1].second - pts[k].second, f = rise > 1e-12 ? -pts[k].second / rise : 0.0;
                        m.curveHcb = std::abs(pts[k].first + f * (pts[k + 1].first - pts[k].first));
                        break;
                    }
            } else {
                require(!(std::abs(H[0]) <= 1e-12 && std::abs(B[0]) > 1e-9),
                        where + ".B-H: B != 0 at H = 0 (a remanent curve): give a magnet a demagnetisation curve (H < 0) or Br and mu_r, "
                                "as the 2D FEM does");
                m.bh = std::make_shared<const BHCurve>(H, B);
            }
        }
    } else if (n["mu_r"]) {
        // mu_r is the secant permeability B / (mu0 H), as in 2D: a constant, a formula of $H or a table
        // [[H...], [mu_r...]]; an H-dependent one becomes the B-H curve B = mu0 mu_r(H) H (above the table
        // B continues with slope mu0, as BHCurve and the 2D table do).
        const YAML::Node mu = n["mu_r"];
        if (mu.IsScalar() && !usesH(mu.as<std::string>(), where + ".mu_r")) {
            m.mur = ex.value(mu.as<std::string>(), {}, where + ".mu_r");
            require(m.mur > 0, where + ".mu_r must be positive");
        } else if (mu.IsScalar()) {
            const std::string text = mu.as<std::string>();
            // mu_r below 1 is taken as 1 (as the 2D solvers do); a non-finite value is an error, not 1
            m.bh = std::make_shared<const BHCurve>(BHCurve::fromFunction([&](double h) {
                const double mr = ex.value(text, {{"H", h}}, where + ".mu_r");
                require(std::isfinite(mr), where + ".mu_r is not finite at H = " + std::to_string(h) + " A/m");
                return kMu0 * std::max(1.0, mr) * h;
            }));
        } else {
            require(mu.IsSequence() && mu.size() == 2 && mu[0].IsSequence() && mu[1].IsSequence() && mu[0].size() == mu[1].size() && mu[0].size() >= 2,
                    where + ".mu_r: a number, a formula of $H or [[H...], [mu_r...]] of equal length (at least 2)");
            std::vector<double> H, B;
            for (size_t k = 0; k < mu[0].size(); ++k) {
                const double h = ex.value(mu[0][k], {}, where + ".mu_r"), mr = ex.value(mu[1][k], {}, where + ".mu_r");
                require(h >= 0 && (H.empty() || h > H.back()), where + ".mu_r: the H values must be nonnegative and increasing");
                require(mr > 0, where + ".mu_r: the mu_r values must be positive");
                if (h == 0) continue; // B = 0 there; the curve starts at the origin
                H.push_back(h);
                B.push_back(kMu0 * std::max(1.0, mr) * h); // mu_r below 1 is taken as 1, as in 2D
                require(B.size() < 2 || B.back() > B[B.size() - 2],
                        where + ".mu_r: B = mu0 mu_r H must increase with H (mu_r falls faster than 1/H near H = " + std::to_string(h) + " A/m)");
            }
            require(!H.empty(), where + ".mu_r: the table needs a point with H > 0");
            // one point besides H = 0 is still a curve: above it B rises with slope mu0
            if (H.size() == 1) m.bh = std::make_shared<const BHCurve>(std::vector<double>{0.0, H[0]}, std::vector<double>{0.0, B[0]});
            else m.bh = std::make_shared<const BHCurve>(H, B);
        }
    }
    if (n["jz"]) m.jz = str(n["jz"], where + ".jz");
    if (const YAML::Node l = n["iron_loss"]) {
        const std::string at = where + ".iron_loss";
        checkKeys(l, at, {"c1", "c2", "k", "unit", "density"}, {}, warnings);
        const auto number = [&](const char* key) {
            require(bool(l[key]), at + ": c1, c2 and k are needed (" + key + " is missing)");
            return ex.value(l[key], {}, at + "." + key);
        };
        const double c1 = number("c1"), c2 = number("c2"), k = number("k");
        m.loss = ironLossLaw(name, c1, c2, k, l["unit"] ? str(l["unit"], at + ".unit") : "W/m3", l["density"] ? ex.value(l["density"], {}, at + ".density") : 0);
    }
    if (n["calc_force"]) {
        bool v = false;
        require(n["calc_force"].IsScalar() && YAML::convert<bool>::decode(n["calc_force"], v), where + ".calc_force must be true or false");
        m.calcForce = v;
    }
    if (n["magnetization"]) {
        require(!m.bh, where + ": a magnet needs a linear mu_r (its recoil permeability) or a demagnetisation curve, not a soft B-H curve");
        m.magnetization = magnetizationPattern(n["magnetization"], m.mur, ex, where + ".magnetization", warnings,
                                               m.demagnetisation ? m.curveBr : std::numeric_limits<double>::quiet_NaN(), whole);
    } else if (m.demagnetisation) {
        // as in 2D: parallel along x
        std::ostringstream text;
        text << where << ": a demagnetisation curve (Br " << m.curveBr << " T) without magnetization: parallel along x (angle 0), as in 2D; "
             << "give magnetization for the direction";
        warnings.push_back(text.str());
        const double m0 = m.curveBr / (kMu0 * m.mur);
        m.magnetization = [m0](const Vec&) { return Vec{m0, 0, 0}; };
    }
    if (const YAML::Node lam = n["lamination"]) {
        checkKeys(lam, where + ".lamination", {"stacking_factor", "in_plane", "normal"}, {}, warnings);
        require(bool(lam["stacking_factor"]), where + ".lamination.stacking_factor is required");
        m.stackingFactor = ex.value(lam["stacking_factor"], {}, where + ".lamination.stacking_factor");
        require(m.stackingFactor > 0 && m.stackingFactor <= 1, where + ".lamination.stacking_factor must be in (0, 1]");
        if (lam["in_plane"]) {
            bool v = true;
            require(lam["in_plane"].IsScalar() && YAML::convert<bool>::decode(lam["in_plane"], v), where + ".lamination.in_plane must be true or false");
            m.laminateInPlane = v;
        }
        if (const YAML::Node normal = lam["normal"]) {
            const std::string at = where + ".lamination.normal";
            require(whole, at + ": needs a whole 3D model (mesh_3d); an extruded machine's sheets are stacked along z");
            if (normal.IsSequence()) {
                require(normal.size() == 3, at + ": [nx, ny, nz]");
                double length = 0;
                for (size_t i = 0; i < 3; ++i) length += std::pow(m.sheetNormal[i] = ex.value(normal[i], {}, at), 2);
                require(std::isfinite(length) && length > 0, at + " must not be zero");
                for (double& v : m.sheetNormal) v /= std::sqrt(length);
            } else {
                const std::string v = str(normal, at);
                require(v == "z" || v == "radial", at + ": z (sheets stacked along the axis), radial (a wound core) or [nx, ny, nz]");
                if (v == "radial") m.sheets = CaseMaterial::Sheets::Radial;
            }
        }
        // a winding (jz expression or flux_linkage) is rejected once the windings are known (readMachineCase)
        require(!m.magnetization, where + ".lamination: only iron (or a linear mu_r) can be laminated");
    }
    return m;
}

bool sameValue(const Json& v, const std::string& s) {
    if (v.is_string()) return v.get<std::string>() == s;
    if (v.is_boolean()) return (v.get<bool>() ? "true" : "false") == s;
    if (v.is_number()) {
        try {
            size_t used = 0;
            const double x = std::stod(s, &used), y = v.get<double>();
            return used == s.size() && std::abs(x - y) <= 1e-12 * std::max(1.0, std::abs(y));
        } catch (...) {
            return false;
        }
    }
    return false;
}

std::string clip(const std::string& s, size_t n = 160) { return s.size() <= n ? s : s.substr(0, n) + "..."; }
} // namespace

std::string Expressions::substitute(const std::string& text, const std::map<std::string, double>& runtime, const std::string& what) const {
    static const std::regex variable(R"(\$([A-Za-z_][A-Za-z_0-9]*))");
    const std::string label = what.empty() ? "" : " in " + what;
    std::string out;
    size_t last = 0;
    for (auto it = std::sregex_iterator(text.begin(), text.end(), variable); it != std::sregex_iterator(); ++it) {
        const std::string name = (*it)[1].str();
        double v = 0;
        if (const auto r = runtime.find(name); r != runtime.end()) {
            v = r->second;
        } else if (name == "pi") {
            v = kPi;
        } else if (name == "e") {
            v = std::exp(1.0);
        } else if (name == "mu0") {
            v = kMu0;
        } else if (const auto t = text_.find(name); t != text_.end()) {
            // user variables go in as text, so that they may use runtime values such as $step (as in 2D)
            require(resolving_.insert(name).second, "Variable $" + name + " depends on itself");
            std::string inner;
            try {
                inner = substitute(t->second, runtime, "variable $" + name);
            } catch (...) {
                resolving_.erase(name);
                throw;
            }
            resolving_.erase(name);
            out += text.substr(last, size_t(it->position()) - last) + "(" + inner + ")";
            last = size_t(it->position() + it->length());
            continue;
        } else {
            throw std::runtime_error("Undefined variable $" + name + label + (name == "N" ? " ($N, a pixel count, is 2D only)" : ""));
        }
        out += text.substr(last, size_t(it->position()) - last);
        std::ostringstream s;
        s.precision(17);
        s << '(' << v << ')';
        out += s.str();
        last = size_t(it->position() + it->length());
    }
    return out + text.substr(last);
}

Expressions::Expressions(const YAML::Node& variables) {
    if (!variables) return;
    require(variables.IsMap(), "variables must be a map");
    static const std::set<std::string> reserved{"step", "rotor_angle", "H", "A", "N", "dx", "dy", "dr", "dtheta", "pi", "e", "mu0"};
    for (const auto& p : variables) {
        const std::string name = p.first.as<std::string>();
        require(std::regex_match(name, std::regex("[A-Za-z_][A-Za-z_0-9]*")), "Invalid variable name " + name);
        require(!reserved.count(name), "Variable name $" + name + " is reserved");
        require(p.second.IsScalar(), "Variable $" + name + " must be a number or an expression");
        text_[name] = p.second.as<std::string>();
    }
}

double Expressions::value(const std::string& text, const std::map<std::string, double>& runtime, const std::string& what) const {
    const std::string label = what.empty() ? "" : " in " + what;
    te_parser parser;
    require(parser.compile(substitute(text, runtime, what)), "Invalid expression" + label + ": " + text);
    const double v = parser.evaluate();
    require(std::isfinite(v), "The expression" + label + " is not finite: " + text);
    return v;
}

double Expressions::value(const YAML::Node& node, const std::map<std::string, double>& runtime, const std::string& what) const {
    return value(str(node, what), runtime, what);
}

Vec linearOffset(const MachineCase& c, const LinearSlide& slide, int step) {
    Vec d{};
    for (size_t k = 0; k < 3; ++k) d[k] = c.expressions.value(slide.displacement[k], {{"step", step}}, "transient.slides " + slide.name + ".displacement");
    return d;
}

GmshRefinement refineBox(const MachineCase& c, size_t k, int step) {
    const RefineBox& b = c.tet.refine[k];
    const std::string where = "mesh_3d.sizes.refine[" + std::to_string(k) + "].box";
    GmshRefinement r;
    r.size = b.size;
    for (size_t i = 0; i < 3; ++i) {
        r.lo[i] = c.expressions.value(b.box[i], {{"step", step}}, where);
        r.hi[i] = c.expressions.value(b.box[i + 3], {{"step", step}}, where);
        require(r.hi[i] > r.lo[i], where + ": [x0, y0, z0, x1, y1, z1] with x0 < x1, y0 < y1, z0 < z1");
    }
    return r;
}

int MachineCase::material(const std::string& name) const {
    for (size_t i = 0; i < materials.size(); ++i)
        if (materials[i].name == name) return int(i);
    return -1;
}

void setBandSectors(MachineCase& c, int sectors) {
    c.band.sectors = sectors;
    require(c.band.sectors >= 8, "gap_band: layers >= 2 and sectors >= 8");
    if (c.sector.count > 0) {
        require(c.band.sectors % c.sector.count == 0, "gap_band.sectors must be a multiple of section.sector.count");
        const double js = c.sector.start / (2 * kPi / c.band.sectors);
        require(std::abs(js - std::round(js)) < 1e-6, "section.sector.start_deg must be a whole number of band steps (360 / gap_band.sectors)");
    }
    if (!c.slides) return;
    // the turn per step and the angle at step 0, whole band steps
    const auto bandSteps = [&](double a, const std::string& what) {
        const double steps = a / (2 * kPi / c.band.sectors);
        std::ostringstream m;
        m << "transient.slides[0]: " << what << " must be a whole number of band steps (360 / " << c.band.sectors << " = " << 360.0 / c.band.sectors << " deg)";
        require(std::abs(steps - std::round(steps)) < 1e-6, m.str());
        return int(std::lround(steps));
    };
    c.bandStepsPerStep = bandSteps(c.slideAngle, "the rotor turn per step");
    c.initialBandSteps = bandSteps(c.initialAngle, "the rotor angle at step 0");
}

std::vector<std::string> copyIssues(const SectorSpec& sector, const CaseMaterial& a, const CaseMaterial& b, int m, const Vec& x, const std::string& what, bool losses) {
    std::vector<std::string> out;
    const double angle = 2 * kPi * m / sector.count, ca = std::cos(angle), sa = std::sin(angle);
    const bool sameCurve = a.bh == b.bh || (a.bh && b.bh && a.bh->tableH() == b.bh->tableH() && a.bh->tableB() == b.bh->tableB() &&
                                            a.bh->interpolation() == b.bh->interpolation());
    bool sameSheets = a.stackingFactor == b.stackingFactor;
    if (sameSheets && a.stackingFactor < 1) {
        sameSheets = a.laminateInPlane == b.laminateInPlane && a.sheets == b.sheets;
        if (sameSheets && a.sheets == CaseMaterial::Sheets::Flat) { // the same planes, whichever way the normals point
            const Vec n = turnedAboutZ(a.sheetNormal, ca, sa);
            sameSheets = std::abs(std::abs(n[0] * b.sheetNormal[0] + n[1] * b.sheetNormal[1] + n[2] * b.sheetNormal[2]) - 1) < 1e-9;
        }
    }
    if (a.mur != b.mur || !sameCurve || !sameSheets || a.winding != b.winding || bool(a.magnetization) != bool(b.magnetization))
        out.push_back("a different material law or source");
    const bool sameLoss = bool(a.loss) == bool(b.loss) && (!a.loss || (a.loss->c1 == b.loss->c1 && a.loss->c2 == b.loss->c2 && a.loss->k == b.loss->k));
    if (losses && !sameLoss) out.push_back("other iron_loss coefficients: the loss is that of the " + what + "'s");
    if (a.magnetization && b.magnetization) {
        const double sign = sector.anti && m % 2 != 0 ? -1 : 1;
        const Vec Ma = a.magnetization(x), Mb = b.magnetization(turnedAboutZ(x, ca, sa)), want = turnedAboutZ(Ma, ca, sa);
        double off = 0, scale = 1e-300;
        for (size_t i = 0; i < 3; ++i) {
            off += std::pow(Mb[i] - sign * want[i], 2);
            scale += std::max(Ma[i] * Ma[i], Mb[i] * Mb[i]);
        }
        if (off > 1e-12 * scale) out.push_back("its magnetisation is not the " + what + "'s turned" + (sector.anti ? " and reversed" : ""));
    }
    return out;
}

int bandSectorMultiple(const MachineCase& c) {
    // the fewest sectors n of the turn with angle a whole number of steps 2 pi / n, 0 if none up to 10^5 (to 1e-9 of a step:
    // rounding only; any angle is within 1e-6 of a step for some n up to 10^6)
    const auto divisor = [](double a) {
        const double f = a / (2 * kPi);
        for (int n = 1; n <= 100000; ++n)
            if (std::abs(n * f - std::round(n * f)) < 1e-9) return n;
        return 0;
    };
    int64_t multiple = 1;
    const auto need = [&](int n, const std::string& what) {
        require(n > 0, "gap_band.sectors: auto needs " + what + " to be a whole fraction of the turn (360 / n deg): give gap_band.sectors");
        multiple = std::lcm(multiple, int64_t(n));
        require(multiple <= 10000000, "gap_band.sectors: auto: the band steps of " + what + " need more than 10^7 sectors: give gap_band.sectors");
    };
    if (c.sector.count > 0) {
        need(c.sector.count, "section.sector.count");
        need(divisor(c.sector.start), "section.sector.start_deg");
    }
    if (c.slides) {
        need(divisor(c.slideAngle), "the rotor turn per step (transient.slides[0])");
        need(divisor(c.initialAngle), "the rotor angle at step 0 (transient.slides[0])");
    }
    return int(multiple);
}

namespace {
// transient.slides of a machine: the rotor's turn
void readRotorSlide(MachineCase& c, const YAML::Node& slides) {
    const std::string where = "transient.slides[0]";
    require(slides && slides.IsSequence() && slides.size() >= 1, "transient.slides: the rotor slide {kind: band, angle_deg}");
    const YAML::Node r = slides[0];
    const std::string kind = r["kind"] ? str(r["kind"], where + ".kind") : "band";
    require(kind != "linear", where + ".kind: linear moves the parts of a whole 3D model without a rotor (mesh_3d without rotor and sliding_surface)");
    checkKeys(r, where, {"name", "kind", "angle_deg", "angle_rad", "initial_angle_deg", "initial_angle_rad"},
              {"direction", "region_start", "region_end", "pixels_per_step", "wrap_mode"}, c.warnings);
    require(kind == "band", where + ".kind: the 3D rotor slide is a band");
    // an angle in radians or, else, in degrees
    const auto angle = [&](const std::string& name) {
        if (r[name + "_rad"]) return c.expressions.value(r[name + "_rad"], {}, where + "." + name + "_rad");
        return r[name + "_deg"] ? c.expressions.value(r[name + "_deg"], {}, where + "." + name + "_deg") * kPi / 180 : 0.0;
    };
    require(r["angle_rad"] || r["angle_deg"], where + ": angle_deg (the rotor turn per step) is required");
    c.slides = true;
    c.slideAngle = angle("angle");
    c.initialAngle = angle("initial_angle");
    if (slides.size() > 1) c.warnings.push_back("transient.slides: only the first slide (the rotor) is used");
}

// transient.slides of a model without a rotor: parts that move along lines
void readLinearSlides(MachineCase& c, const YAML::Node& slides) {
    if (!slides) return; // the parts stand still
    require(slides.IsSequence(), "transient.slides must be a list");
    for (const auto& s : slides) {
        const std::string where = "transient.slides[" + std::to_string(c.tet.slides.size()) + "]";
        require(s.IsMap(), where + ": {kind: linear, parts, displacement: [x, y, z]}");
        require(s["kind"] && str(s["kind"], where + ".kind") == "linear",
                where + ".kind: linear in a model without a rotor (to turn parts, give mesh_3d.rotor and mesh_3d.sliding_surface)");
        checkKeys(s, where, {"name", "kind", "parts", "displacement"}, {}, c.warnings);
        require(!c.tet.cad.empty(), where + ": moving parts need mesh_3d.cad (a finished mesh stands still)");
        LinearSlide l;
        l.name = s["name"] ? str(s["name"], where + ".name") : "slide_" + std::to_string(c.tet.slides.size());
        require(std::regex_match(l.name, std::regex("[A-Za-z0-9_.+-]+")), where + ".name: letters, digits, _ . + -");
        for (const LinearSlide& other : c.tet.slides) require(other.name != l.name, where + ": two slides have the name " + l.name);
        require(bool(s["parts"]), where + ".parts: the names of mesh_3d.parts that move");
        if (s["parts"].IsSequence())
            for (const auto& p : s["parts"]) l.parts.push_back(str(p, where + ".parts"));
        else
            l.parts.push_back(str(s["parts"], where + ".parts"));
        require(!l.parts.empty(), where + ".parts: the names of mesh_3d.parts that move");
        for (size_t k = 0; k < l.parts.size(); ++k) {
            const std::string& p = l.parts[k];
            const auto& parts = c.tet.mesher.parts;
            require(std::any_of(parts.begin(), parts.end(), [&](const GmshPart& g) { return g.name == p; }), where + ".parts: " + p + " is not in mesh_3d.parts");
            bool twice = std::find(l.parts.begin(), l.parts.begin() + std::ptrdiff_t(k), p) != l.parts.begin() + std::ptrdiff_t(k);
            for (const LinearSlide& other : c.tet.slides) twice = twice || std::find(other.parts.begin(), other.parts.end(), p) != other.parts.end();
            require(!twice, where + ".parts: " + p + " moves twice");
        }
        const YAML::Node d = s["displacement"];
        require(d && d.IsSequence() && d.size() == 3, where + ".displacement: [x, y, z] [m] from where the CAD file has the parts, expressions of $step");
        for (size_t k = 0; k < 3; ++k) l.displacement[k] = str(d[k], where + ".displacement");
        c.tet.slides.push_back(l);
    }
}
} // namespace

MachineCase readMachineCase(const fs::path& yamlPath) {
    MachineCase c;
    c.source = fs::absolute(yamlPath);
    const YAML::Node y = loadYaml(c.source);
    require(y.IsMap(), "The YAML must be a map");
    require(y["dimension"] && y["dimension"].IsScalar() && y["dimension"].as<std::string>() == "3",
            "MagFEM3D reads analyses with dimension: 3 (2D analyses run in MagFDMsolver)");
    require(!y["model_3d"], "model_3d describes a voxel model (MagFDM3D), not a machine section");
    auto& w = c.warnings;
    checkKeys(y, "",
              {"dimension", "variables", "omp", "section", "gap_band", "section_mesh", "stack", "mesh_3d", "material_presets", "materials",
               "flux_linkage", "transient", "iron_loss", "solver_3d", "torque", "export"},
              {"coordinate_system", "mesh", "polar_domain", "boundary_conditions", "polar_boundary_conditions", "nonlinear_solver",
               "domain_decomposition", "solver"},
              w);
    c.expressions = Expressions(y["variables"]);
    const Expressions& ex = c.expressions;
    auto num = [&](const YAML::Node& n, const std::string& what) {
        require(bool(n), what + " is required");
        return ex.value(n, {}, what);
    };
    auto numOr = [&](const YAML::Node& n, double fallback, const std::string& what) { return n ? ex.value(n, {}, what) : fallback; };
    auto integer = [&](const YAML::Node& n, int fallback, const std::string& what) {
        if (!n) return fallback;
        const double v = ex.value(n, {}, what);
        require(v == std::floor(v) && std::abs(v) < 1e9, what + " must be an integer");
        return int(v);
    };
    auto flag = [&](const YAML::Node& n, bool fallback, const std::string& what) {
        if (!n) return fallback;
        bool v = false;
        require(n.IsScalar() && YAML::convert<bool>::decode(n, v), what + " must be true or false");
        return v;
    };
    auto file = [&](const YAML::Node& n, const std::string& what) {
        return (c.source.parent_path() / fs::u8path(str(n, what))).lexically_normal();
    };
    // field names of the VTU arrays (MachineCase::fieldArrays); the 2D names map to theirs, B is always written, and the
    // 2D-only Forces, InputImg and BoundaryImg write nothing (forces.csv follows calc_force)
    // strict: an unknown name is an error (export.fields), else a warning (transient.export_fields: 2D ignores them)
    auto fieldList = [&](const YAML::Node& n, const std::string& what, bool strict) {
        require(n.IsSequence(), what + " must be a list of field names");
        static const std::map<std::string, std::string> names = {
            {"B", ""},           {"H", "H"},           {"A", "A"},
            {"Az", "A"},         {"J", "J"},           {"Jz", "J"},
            {"M", "M"},          {"mu_r", "mu_r"},     {"Mu", "mu_r"},
            {"energy_density", "energy_density"},      {"EnergyDensity", "energy_density"},
            {"Forces", ""},      {"InputImg", ""},     {"BoundaryImg", ""}};
        std::set<std::string> out;
        for (const auto& v : n) {
            const std::string s = str(v, what);
            const auto it = names.find(s);
            if (it == names.end()) {
                const std::string msg = what + ": unknown field " + s +
                                        " (B, H, A, J, M, mu_r, energy_density; the 2D names Az, Mu, Jz, EnergyDensity, and Forces, "
                                        "InputImg, BoundaryImg, which write no field)";
                require(!strict, msg);
                w.push_back(msg + ", ignored as in 2D");
                continue;
            }
            if (!it->second.empty()) out.insert(it->second);
        }
        return out;
    };
    std::optional<std::set<std::string>> twoDFields;
    auto list = [&](const YAML::Node& n, size_t size, const std::string& what) {
        require(n && n.IsSequence() && (size == 0 || n.size() == size), what + " must be a list" + (size ? " of " + std::to_string(size) + " numbers" : ""));
        std::vector<double> v;
        for (const auto& x : n) v.push_back(ex.value(x, {}, what));
        return v;
    };

    // the machine as one of its equal sectors
    auto readSector = [&](const YAML::Node& n, const std::string& where) {
        if (!n) return;
        require(n.IsMap(), where + ": a map of count, anti_periodic and start_deg");
        checkKeys(n, where, {"count", "anti_periodic", "start_deg"}, {}, w);
        c.sector.count = integer(n["count"], 0, where + ".count");
        c.sector.anti = flag(n["anti_periodic"], false, where + ".anti_periodic");
        c.sector.start = numOr(n["start_deg"], 0, where + ".start_deg") * kPi / 180;
        require(c.sector.count >= 2, where + ".count must be 2 or more");
        require(!c.sector.anti || c.sector.count % 2 == 0, where + ": an anti-periodic sector needs an even count");
    };

    if (const YAML::Node o = y["omp"]) {
        checkKeys(o, "omp", {"threads"}, {}, w);
        c.threads = integer(o["threads"], 0, "omp.threads");
        require(c.threads >= 0 && c.threads <= 1024, "omp.threads must be 0..1024");
    }

    c.tetModel = bool(y["mesh_3d"]);
    if (c.tetModel) {
        // the whole 3D model in tetrahedra
        for (const char* k : {"section", "gap_band", "section_mesh", "stack"})
            require(!y[k], std::string("mesh_3d (a whole 3D model) replaces ") + k);
        const YAML::Node t = y["mesh_3d"];
        require(t.IsMap(), "mesh_3d must be a map: cad or msh, parts, rotor, sliding_surface, ...");
        checkKeys(t, "mesh_3d", {"cad", "msh", "gmsh", "parts", "rotor", "sliding_surface", "sector", "sizes", "air", "natural", "coils", "torque_radii"}, {}, w);
        // with a rotor the model turns on a sliding surface; without one it stands still, or its parts move along lines
        const bool rotor = bool(t["rotor"]);
        require((t["cad"] ? 1 : 0) + (t["msh"] ? 1 : 0) == 1, "mesh_3d needs exactly one of cad (a CAD file Gmsh meshes) and msh (a Gmsh mesh)");
        TetCaseSpec& ts = c.tet;
        GmshMachineSpec& gs = ts.mesher;
        const bool cad = bool(t["cad"]);
        if (cad) ts.cad = file(t["cad"], "mesh_3d.cad");
        else ts.msh = file(t["msh"], "mesh_3d.msh");
        if (t["gmsh"]) ts.gmsh = file(t["gmsh"], "mesh_3d.gmsh").u8string();
        auto cadOnly = [&](const char* key) { require(cad || !t[key], std::string("mesh_3d.") + key + ": with cad only (a mesh brings its own)"); };
        for (const char* k : {"gmsh", "parts", "sizes", "air"}) cadOnly(k);
        // the parts: names (materials) -> solids in the CAD file's order (1-based), "1,2,5-8", a list, or {solids, max_size}
        if (cad) {
            const YAML::Node p = t["parts"];
            require(p && p.IsMap() && p.size() > 0, "mesh_3d.parts: a map of names (materials) to the CAD file's solids is required with cad");
            for (const auto& kv : p) {
                GmshPart part;
                part.name = kv.first.as<std::string>();
                const std::string where = "mesh_3d.parts." + part.name;
                const bool withSize = kv.second.IsMap();
                if (withSize) {
                    checkKeys(kv.second, where, {"solids", "max_size"}, {}, w);
                    part.size = numOr(kv.second["max_size"], 0, where + ".max_size");
                    require(part.size >= 0, where + ".max_size must not be negative");
                }
                // (a new node, not an assignment: yaml-cpp assigns through a node to what it refers to)
                const YAML::Node solids = withSize ? kv.second["solids"] : kv.second;
                require(bool(solids), where + ": the solids (numbers in the CAD file's order from 1)");
                std::vector<std::string> items;
                if (solids.IsSequence())
                    for (const auto& v : solids) items.push_back(str(v, where));
                else {
                    std::stringstream in(str(solids, where));
                    for (std::string item; std::getline(in, item, ',');) items.push_back(item);
                }
                for (std::string item : items) {
                    item.erase(std::remove_if(item.begin(), item.end(), [](unsigned char ch) { return std::isspace(ch) != 0; }), item.end());
                    std::smatch mt;
                    require(std::regex_match(item, mt, std::regex("([0-9]+)(?:-([0-9]+))?")), where + ": solids as numbers and ranges (1,2,5-8), not " + item);
                    const int a = std::stoi(mt[1].str()), b = mt[2].matched ? std::stoi(mt[2].str()) : a;
                    require(a >= 1 && b >= a && b - a < 1000000, where + ": a range from low to high, from 1");
                    for (int k = a; k <= b; ++k) part.solids.push_back(k);
                }
                gs.parts.push_back(part);
            }
        }
        if (rotor) {
            require(t["rotor"].IsSequence() && t["rotor"].size() > 0, "mesh_3d.rotor: the list of the parts that turn (left out: a model without a rotor)");
            for (const auto& r : t["rotor"]) ts.rotor.push_back(str(r, "mesh_3d.rotor[]"));
        }
        readSector(t["sector"], "mesh_3d.sector");
        const bool sector = c.sector.count > 0;
        gs.sector = c.sector.count;
        gs.sectorStart = c.sector.start;
        const YAML::Node ss = t["sliding_surface"];
        require(rotor || !ss, "mesh_3d.sliding_surface: only for a rotor (mesh_3d.rotor: the list of the parts that turn)");
        require(rotor || !t["torque_radii"], "mesh_3d.torque_radii: only for a rotor (the forces on the parts come from calc_force)");
        require(!rotor || !cad || (ss && ss.IsMap()), "mesh_3d.sliding_surface is required with cad: in the air gap, radius [m] (a radial gap), z [m] (an axial gap) or "
                                            "profile [[r, z], ...] (any other), with sectors and ring_size");
        if (ss) {
            require(ss.IsMap(), "mesh_3d.sliding_surface must be a map");
            checkKeys(ss, "mesh_3d.sliding_surface", {"radius", "z", "profile", "sectors", "ring_size", "axial_size", "name"}, {}, w);
            if (ss["name"]) ts.sliding = str(ss["name"], "mesh_3d.sliding_surface.name");
            if (cad) {
                gs.slidingName = ts.sliding;
                require((ss["radius"] ? 1 : 0) + (ss["z"] ? 1 : 0) + (ss["profile"] ? 1 : 0) == 1,
                        "mesh_3d.sliding_surface needs exactly one of radius [m] (a radial gap), z [m] (an axial gap) and profile [[r, z], ...] (any other)");
                if (ss["radius"]) {
                    gs.slidingRadius = num(ss["radius"], "mesh_3d.sliding_surface.radius");
                    require(gs.slidingRadius > 0, "mesh_3d.sliding_surface.radius must be positive");
                } else if (ss["z"]) {
                    gs.slidingZ = num(ss["z"], "mesh_3d.sliding_surface.z");
                } else {
                    require(ss["profile"].IsSequence() && ss["profile"].size() >= 2, "mesh_3d.sliding_surface.profile: two points [r, z] or more");
                    for (const auto& p : ss["profile"]) {
                        const auto v = list(p, 2, "mesh_3d.sliding_surface.profile[]");
                        require(v[0] >= 0, "mesh_3d.sliding_surface.profile: points [r, z] with r >= 0");
                        gs.slidingProfile.push_back({v[0], v[1]});
                    }
                }
                gs.sectors = integer(ss["sectors"], gs.sectors, "mesh_3d.sliding_surface.sectors");
                // axial_size: the name while the surface was always a cylinder
                require(!ss["ring_size"] || !ss["axial_size"], "mesh_3d.sliding_surface: ring_size and axial_size are the same, give one");
                gs.ringSize = numOr(ss["ring_size"] ? ss["ring_size"] : ss["axial_size"], 0, "mesh_3d.sliding_surface.ring_size");
                require(gs.sectors >= 8 && gs.sectors % sectorMultiple(gs) == 0 && gs.ringSize >= 0,
                        "mesh_3d.sliding_surface: sectors a multiple of " + std::to_string(sectorMultiple(gs)) + (sector ? " with this mesh_3d.sector" : "") +
                            " (at least 8), ring_size >= 0");
            } else {
                for (const char* k : {"radius", "z", "profile", "sectors", "ring_size", "axial_size"})
                    require(!ss[k], "mesh_3d.sliding_surface: a mesh brings its own (only its name is read)");
            }
        }
        if (const YAML::Node sz = t["sizes"]) {
            checkKeys(sz, "mesh_3d.sizes", {"gap", "max", "growth", "curvature_points", "netgen", "refine"}, {}, w);
            require(rotor || !sz["gap"], "mesh_3d.sizes.gap: the element size at the sliding surface of a rotor; without one use mesh_3d.sizes.refine and the parts' max_size");
            if (const YAML::Node boxes = sz["refine"]) {
                require(boxes.IsSequence(), "mesh_3d.sizes.refine: a list of {box: [x0, y0, z0, x1, y1, z1], size} [m]");
                for (const auto& b : boxes) {
                    const std::string where = "mesh_3d.sizes.refine[" + std::to_string(ts.refine.size()) + "]";
                    require(b.IsMap(), where + ": {box: [x0, y0, z0, x1, y1, z1], size} [m]");
                    checkKeys(b, where, {"box", "size"}, {}, w);
                    require(b["box"] && b["box"].IsSequence() && b["box"].size() == 6, where + ".box: [x0, y0, z0, x1, y1, z1] [m]");
                    RefineBox r;
                    for (size_t k = 0; k < 6; ++k) r.box[k] = str(b["box"][k], where + ".box");
                    r.size = num(b["size"], where + ".size");
                    require(r.size > 0, where + ".size must be positive");
                    ts.refine.push_back(r);
                }
            }
            gs.gapSize = numOr(sz["gap"], gs.gapSize, "mesh_3d.sizes.gap");
            gs.maxSize = numOr(sz["max"], gs.maxSize, "mesh_3d.sizes.max");
            gs.growth = numOr(sz["growth"], gs.growth, "mesh_3d.sizes.growth");
            gs.curvaturePoints = integer(sz["curvature_points"], gs.curvaturePoints, "mesh_3d.sizes.curvature_points");
            gs.optimizeNetgen = flag(sz["netgen"], gs.optimizeNetgen, "mesh_3d.sizes.netgen");
            require(gs.gapSize >= 0 && gs.maxSize >= 0 && gs.growth >= 1 && gs.curvaturePoints >= 0,
                    "mesh_3d.sizes: gap >= 0, max >= 0, growth >= 1, curvature_points >= 0");
        }
        if (const YAML::Node a = t["air"]) {
            checkKeys(a, "mesh_3d.air", {"radius", "x0", "x1", "y0", "y1", "z0", "z1", "padding"}, {}, w);
            gs.airRadius = numOr(a["radius"], 0, "mesh_3d.air.radius");
            gs.airZ0 = numOr(a["z0"], NAN, "mesh_3d.air.z0");
            gs.airZ1 = numOr(a["z1"], NAN, "mesh_3d.air.z1");
            gs.airX0 = numOr(a["x0"], NAN, "mesh_3d.air.x0");
            gs.airX1 = numOr(a["x1"], NAN, "mesh_3d.air.x1");
            gs.airY0 = numOr(a["y0"], NAN, "mesh_3d.air.y0");
            gs.airY1 = numOr(a["y1"], NAN, "mesh_3d.air.y1");
            gs.padding = numOr(a["padding"], 0, "mesh_3d.air.padding");
            const bool sides = a["x0"] || a["x1"] || a["y0"] || a["y1"];
            require(!sides || !(rotor || sector), std::string("mesh_3d.air: the air of a ") + (rotor ? "model with a rotor" : "sector") +
                                                      " is a cylinder about the z axis (radius, z0, z1)");
            require(!sides || !a["radius"], "mesh_3d.air: radius makes a cylinder, x0, x1, y0 and y1 a box: give one of them");
            require(gs.airRadius >= 0 && gs.padding >= 0, "mesh_3d.air: radius >= 0, padding >= 0");
            require(!(gs.airX1 <= gs.airX0) && !(gs.airY1 <= gs.airY0) && !(gs.airZ1 <= gs.airZ0), "mesh_3d.air: x0 < x1, y0 < y1, z0 < z1");
            require(!rotor || std::isnan(gs.airZ0) == std::isnan(gs.airZ1), "mesh_3d.air: z0 and z1, both or neither");
        }
        gs.airBox = cad && !rotor && !sector && gs.airRadius == 0;
        if (const YAML::Node n = t["natural"]) {
            require(n.IsSequence(), "mesh_3d.natural: a list of the air's sides (z0, z1, of a box also x0, x1, y0, y1), or of a mesh's physical surfaces (msh)");
            for (const auto& v : n) {
                const std::string s = str(v, "mesh_3d.natural[]");
                if (cad) {
                    require(s == "z0" || s == "z1" || (gs.airBox && (s == "x0" || s == "x1" || s == "y0" || s == "y1")),
                            "mesh_3d.natural: " + s + " is no flat side of the air (z0, z1" + std::string(gs.airBox ? ", x0, x1, y0, y1" : "; a box has x0, x1, y0 and y1 too") + ")");
                    require(std::find(gs.sides.begin(), gs.sides.end(), s) == gs.sides.end(), "mesh_3d.natural: " + s + " is listed twice");
                    gs.sides.push_back(s);
                }
                ts.natural.push_back(s);
            }
        }
        if (const YAML::Node co = t["coils"]) {
            checkKeys(co, "mesh_3d.coils", {"stranded", "axis"}, {}, w);
            ts.coils.stranded = flag(co["stranded"], true, "mesh_3d.coils.stranded");
            if (co["axis"]) {
                const auto v = list(co["axis"], 3, "mesh_3d.coils.axis");
                ts.coils.reference = {v[0], v[1], v[2]};
                require(std::hypot(v[0], v[1], v[2]) > 0, "mesh_3d.coils.axis must not be zero");
                require(!sector || std::hypot(v[0], v[1]) <= 1e-9 * std::abs(v[2]),
                        "mesh_3d.coils.axis: along z in a sector model (another direction is not the same in every sector)");
            }
        }
        if (t["torque_radii"]) {
            const auto r = list(t["torque_radii"], 2, "mesh_3d.torque_radii");
            ts.torqueR1 = r[0];
            ts.torqueR2 = r[1];
            require(r[0] > 0 && r[1] > r[0], "mesh_3d.torque_radii: [r1, r2] with 0 < r1 < r2 (the weight's ramp in the air gap)");
            require(!cad || gs.slidingRadius > 0, "mesh_3d.torque_radii: with sliding_surface.radius only (across another gap the weight falls between the parts nearest to it)");
        }
    } else {
        // the section
        const YAML::Node s = y["section"];
        require(s && s.IsMap(), "section is required: polygons, image or cad");
        checkKeys(s, "section", {"polygons", "image", "cad", "parts", "sector"}, {}, w);
        require((s["polygons"] ? 1 : 0) + (s["image"] ? 1 : 0) + (s["cad"] ? 1 : 0) == 1, "section needs exactly one of polygons, image and cad");
        if (s["polygons"]) {
            c.sectionKind = "polygons";
            c.sectionFile = file(s["polygons"], "section.polygons");
        } else if (const YAML::Node im = s["image"]) {
            c.sectionKind = "image";
            checkKeys(im, "section.image", {"file", "pixel_size", "origin", "air_rgb", "fit", "fit_tolerance", "polar"}, {}, w);
            c.sectionFile = file(im["file"], "section.image.file");
            if (const YAML::Node pg = im["polar"]) {
                // the polar lattice of the 2D solver (polar_domain), the full turn
                checkKeys(pg, "section.image.polar", {"r_start", "r_end", "r_orientation", "theta_range", "theta_offset"}, {}, w);
                c.polar = true;
                c.polarGrid.rStart = num(pg["r_start"], "section.image.polar.r_start");
                c.polarGrid.rEnd = num(pg["r_end"], "section.image.polar.r_end");
                require(c.polarGrid.rStart >= 0 && c.polarGrid.rEnd > c.polarGrid.rStart, "section.image.polar: 0 <= r_start < r_end");
                const std::string orientation = pg["r_orientation"] ? str(pg["r_orientation"], "section.image.polar.r_orientation") : "horizontal";
                require(orientation == "horizontal" || orientation == "vertical", "section.image.polar.r_orientation: horizontal or vertical");
                c.polarGrid.rOnColumns = orientation == "horizontal";
                const double range = numOr(pg["theta_range"], 2 * kPi, "section.image.polar.theta_range");
                require(std::abs(range - 2 * kPi) <= 1e-9 * 2 * kPi,
                        "section.image.polar.theta_range: the 3D machine needs the whole turn (2*pi); a sector image is not supported");
                c.polarGrid.thetaOffset = numOr(pg["theta_offset"], 0, "section.image.polar.theta_offset");
                require(!im["origin"], "section.image.origin: a polar image is centred on the rotation axis");
                c.pixel = numOr(im["pixel_size"], 0, "section.image.pixel_size");
                require(c.pixel >= 0, "section.image.pixel_size must not be negative (0: the polar pixel at the band)");
            } else {
                c.pixel = num(im["pixel_size"], "section.image.pixel_size");
                require(c.pixel > 0, "section.image.pixel_size must be positive");
            }
            if (im["origin"]) {
                const auto o = list(im["origin"], 2, "section.image.origin");
                c.hasOrigin = true;
                c.origin = {o[0], o[1]};
            }
            if (im["air_rgb"]) {
                const auto v = list(im["air_rgb"], 3, "section.image.air_rgb");
                for (size_t k = 0; k < 3; ++k) {
                    require(v[k] >= 0 && v[k] <= 255 && v[k] == std::floor(v[k]), "section.image.air_rgb: three integers 0..255");
                    c.airRgb[k] = int(v[k]);
                }
            }
            c.fit.fit = flag(im["fit"], true, "section.image.fit");
            c.fit.tolerance = numOr(im["fit_tolerance"], c.fit.tolerance, "section.image.fit_tolerance");
            require(c.fit.tolerance > 0, "section.image.fit_tolerance must be positive");
        } else {
            const YAML::Node cd = s["cad"];
            c.sectionKind = "cad";
            checkKeys(cd, "section.cad", {"file", "z", "box", "part_data", "deflection", "fit_tolerance", "corner_deg", "stl_unit"}, {}, w);
            c.sectionFile = file(cd["file"], "section.cad.file");
            c.cadZ = num(cd["z"], "section.cad.z");
            if (cd["box"]) {
                const auto b = list(cd["box"], 4, "section.cad.box");
                require(b[2] > b[0] && b[3] > b[1], "section.cad.box: [x0, y0, x1, y1] with x1 > x0 and y1 > y0");
                c.hasBox = true;
                c.box = {b[0], b[1], b[2], b[3]};
            }
            if (cd["part_data"]) c.partData = file(cd["part_data"], "section.cad.part_data");
            c.deflection = numOr(cd["deflection"], c.deflection, "section.cad.deflection");
            c.fitTolerance = numOr(cd["fit_tolerance"], c.fitTolerance, "section.cad.fit_tolerance");
            c.cornerDeg = numOr(cd["corner_deg"], c.cornerDeg, "section.cad.corner_deg");
            c.stlUnit = numOr(cd["stl_unit"], c.stlUnit, "section.cad.stl_unit");
            require(c.deflection > 0 && c.fitTolerance > 0 && c.stlUnit > 0, "section.cad: deflection, fit_tolerance and stl_unit must be positive");
            require(c.cornerDeg > 0 && c.cornerDeg < 90, "section.cad.corner_deg must be between 0 and 90");
        }
        if (const YAML::Node parts = s["parts"]) {
            require(c.sectionKind != "image", "section.parts: the parts of an image are the materials with rgb");
            require(parts.IsSequence(), "section.parts must be a list of {match: {key: value}, material: name}");
            for (const auto& r : parts) {
                checkKeys(r, "section.parts[]", {"match", "material"}, {}, w);
                PartRule rule;
                rule.material = str(r["material"], "section.parts[].material");
                require(r["match"] && r["match"].IsMap() && r["match"].size() > 0, "section.parts[].match must be a map of part keys and values");
                for (const auto& m : r["match"]) rule.match.emplace_back(m.first.as<std::string>(), str(m.second, "section.parts[].match"));
                c.partRules.push_back(rule);
            }
        }

        readSector(s["sector"], "section.sector");

        // the air-gap band and the section mesh
        const YAML::Node g = y["gap_band"];
        require(g && g.IsMap(), "gap_band is required: r_inner, r_outer [m] of the air-gap band about the rotation axis");
        checkKeys(g, "gap_band", {"r_inner", "r_outer", "layers", "sectors", "torque_tolerance", "rotor"}, {}, w);
        c.band.rInner = num(g["r_inner"], "gap_band.r_inner");
        c.band.rOuter = num(g["r_outer"], "gap_band.r_outer");
        require(c.band.rInner > 0 && c.band.rOuter > c.band.rInner, "gap_band: 0 < r_inner < r_outer");
        c.band.layers = integer(g["layers"], c.band.layers, "gap_band.layers");
        c.autoSectors = !g["sectors"] || (g["sectors"].IsScalar() && g["sectors"].Scalar() == "auto");
        c.band.sectors = c.autoSectors ? 0 : integer(g["sectors"], c.band.sectors, "gap_band.sectors");
        require(c.band.layers >= 2 && (c.autoSectors || c.band.sectors >= 8), "gap_band: layers >= 2 and sectors >= 8");
        if (g["torque_tolerance"]) {
            c.sectorTolerance = num(g["torque_tolerance"], "gap_band.torque_tolerance");
            require(c.sectorTolerance > 0 && c.sectorTolerance < 1, "gap_band.torque_tolerance: a relative torque error in (0, 1)");
            if (!c.autoSectors) w.push_back("gap_band.torque_tolerance is used with gap_band.sectors: auto only");
        }
        if (g["rotor"]) {
            const std::string side = str(g["rotor"], "gap_band.rotor");
            require(side == "inner" || side == "outer", "gap_band.rotor: inner or outer");
            c.band.outerRotor = side == "outer";
        }
        if (const YAML::Node m = y["section_mesh"]) {
            checkKeys(m, "section_mesh", {"gap_size", "max_size", "growth", "min_angle_deg", "deflection", "max_nodes", "parts"}, {}, w);
            if (const YAML::Node parts = m["parts"]) {
                require(parts.IsMap(), "section_mesh.parts: a map of material names (or air) to {max_size, edge_size} [m]");
                for (const auto& kv : parts) {
                    const std::string name = kv.first.as<std::string>(), where = "section_mesh.parts." + name;
                    require(kv.second.IsMap(), where + ": {max_size, edge_size} [m]");
                    checkKeys(kv.second, where, {"max_size", "edge_size"}, {}, w);
                    const std::array<double, 2> h{numOr(kv.second["max_size"], 0, where + ".max_size"), numOr(kv.second["edge_size"], 0, where + ".edge_size")};
                    require(h[0] >= 0 && h[1] >= 0 && h[0] + h[1] > 0, where + ": max_size or edge_size > 0 [m]");
                    c.meshParts.emplace_back(name, h);
                }
            }
            c.mesh.gapSize = numOr(m["gap_size"], c.mesh.gapSize, "section_mesh.gap_size");
            c.mesh.maxSize = numOr(m["max_size"], c.mesh.maxSize, "section_mesh.max_size");
            c.mesh.growth = numOr(m["growth"], c.mesh.growth, "section_mesh.growth");
            c.mesh.minAngleDeg = numOr(m["min_angle_deg"], c.mesh.minAngleDeg, "section_mesh.min_angle_deg");
            c.mesh.deflection = numOr(m["deflection"], c.mesh.deflection, "section_mesh.deflection");
            c.mesh.maxNodes = integer(m["max_nodes"], c.mesh.maxNodes, "section_mesh.max_nodes");
            require(c.mesh.gapSize >= 0 && c.mesh.maxSize >= 0 && c.mesh.growth > 1 && c.mesh.deflection > 0 && c.mesh.maxNodes > 0,
                    "section_mesh: sizes >= 0, growth > 1, deflection > 0, max_nodes > 0");
            require(c.mesh.minAngleDeg > 0 && c.mesh.minAngleDeg <= 33, "section_mesh.min_angle_deg must be in (0, 33]");
        }

        // the stack
        const YAML::Node st = y["stack"];
        require(st && st.IsMap(), "stack is required: z0, z1 [m]");
        checkKeys(st, "stack", {"z0", "z1", "layers", "grading", "air", "part_ends", "coil_ends", "extra_levels"}, {}, w);
        c.z0 = num(st["z0"], "stack.z0");
        c.z1 = num(st["z1"], "stack.z1");
        require(c.z1 > c.z0, "stack: z1 > z0");
        c.layers = integer(st["layers"], c.layers, "stack.layers");
        require(c.layers >= 1, "stack.layers must be at least 1");
        if (const YAML::Node gr = st["grading"]) {
            require(!st["layers"], "stack: layers or grading, not both");
            checkKeys(gr, "stack.grading", {"first", "ratio"}, {}, w);
            c.gradeFirst = num(gr["first"], "stack.grading.first");
            c.gradeRatio = numOr(gr["ratio"], 1.25, "stack.grading.ratio");
            require(c.gradeFirst > 0 && c.gradeRatio >= 1, "stack.grading: first > 0 and ratio >= 1");
        }
        if (const YAML::Node air = st["air"]) {
            checkKeys(air, "stack.air", {"layers", "ratio", "length"}, {}, w);
            c.airLayers = integer(air["layers"], 0, "stack.air.layers");
            c.airRatio = numOr(air["ratio"], c.airRatio, "stack.air.ratio");
            c.airLength = c.airLayers > 0 ? num(air["length"], "stack.air.length") : 0;
            require(c.airLayers >= 0 && c.airRatio > 0 && (c.airLayers == 0 || c.airLength > 0), "stack.air: layers >= 0, ratio > 0, length > 0");
        }
        if (st["part_ends"]) {
            const std::string e = str(st["part_ends"], "stack.part_ends");
            require(e == "extended" || e == "actual", "stack.part_ends: extended (every part spans the stack) or actual (the parts' own z range)");
            c.actualEnds = e == "actual";
            require(!c.actualEnds || c.sectionKind != "image", "stack.part_ends: actual needs parts with a z range (polygons or cad)");
        }
        if (const YAML::Node ce = st["coil_ends"]) {
            checkKeys(ce, "stack.coil_ends", {"type", "overhang", "ring_length"}, {}, w);
            const std::string t = str(ce["type"], "stack.coil_ends.type");
            require(t == "extended" || t == "confined" || t == "ring", "stack.coil_ends.type: extended, confined or ring");
            c.coilEnds = t == "ring" ? MachineModel::CoilEnds::Ring : t == "confined" ? MachineModel::CoilEnds::Confined : MachineModel::CoilEnds::Extended;
            c.coilOverhang = numOr(ce["overhang"], 0, "stack.coil_ends.overhang");
            c.ringLength = numOr(ce["ring_length"], c.ringLength, "stack.coil_ends.ring_length");
            require(c.coilOverhang >= 0 && c.ringLength > 0, "stack.coil_ends: overhang >= 0, ring_length > 0");
            if (t == "extended" && (ce["overhang"] || ce["ring_length"])) w.push_back("stack.coil_ends: overhang and ring_length are not used with type extended");
            if (t == "confined" && ce["ring_length"]) w.push_back("stack.coil_ends: ring_length is not used with type confined");
        }
        if (st["extra_levels"]) c.extraLevels = list(st["extra_levels"], 0, "stack.extra_levels");
    }

    // materials (2D format)
    const YAML::Node presets = y["material_presets"];
    require(!presets || presets.IsMap(), "material_presets must be a map");
    const YAML::Node mats = y["materials"];
    require(mats && mats.IsMap() && mats.size() > 0, "materials is required");
    for (const auto& p : mats) {
        const std::string name = p.first.as<std::string>();
        require(c.material(name) < 0, "Duplicate material " + name);
        YAML::Node v = p.second;
        require(v.IsMap(), "materials." + name + " must be a map");
        if (v["preset"]) {
            const std::string preset = str(v["preset"], "materials." + name + ".preset");
            require(presets && presets[preset] && presets[preset].IsMap(), "materials." + name + ": unknown preset " + preset);
            v = merge(presets[preset], v);
        }
        c.materials.push_back(readMaterial(name, v, ex, c.tetModel, w));
    }
    for (const auto& r : c.partRules) require(c.material(r.material) >= 0, "section.parts: unknown material " + r.material);

    // flux linkage (the material form of 2D) and the windings
    if (const YAML::Node fl = y["flux_linkage"]) {
        require(fl.IsSequence(), "flux_linkage must be a list");
        for (const auto& e : fl) {
            require(e.IsMap() && !e["path"] && !e["points"] && !e["point_a"] && !e["point_b"],
                    "flux_linkage: the 3D solver reads the material form {name, material_a, material_b}");
            checkKeys(e, "flux_linkage[]", {"name", "material_a", "material_b"}, {}, w);
            FluxEntry f;
            f.name = str(e["name"], "flux_linkage[].name");
            require(std::regex_match(f.name, std::regex("[A-Za-z0-9_.+-]+")), "flux_linkage: name " + f.name + " (letters, digits, _ . + -)");
            if (e["material_a"]) f.a = str(e["material_a"], "flux_linkage[].material_a");
            if (e["material_b"]) f.b = str(e["material_b"], "flux_linkage[].material_b");
            require(!f.a.empty() || !f.b.empty(), "flux_linkage " + f.name + ": material_a or material_b is required");
            for (const std::string* m : {&f.a, &f.b})
                if (!m->empty()) {
                    const int i = c.material(*m);
                    require(i >= 0, "flux_linkage " + f.name + ": unknown material " + *m);
                    c.materials[size_t(i)].winding = true;
                }
            for (const auto& other : c.flux) require(other.name != f.name, "flux_linkage: duplicate name " + f.name);
            c.flux.push_back(f);
        }
    }
    for (auto& m : c.materials) {
        if (m.jz.empty()) continue;
        // a constant zero current density makes no winding (2D files give jz: 0 to air)
        const double j0 = ex.value(m.jz, {{"step", 0}, {"rotor_angle", 0}, {"A", 1}}, "materials." + m.name + ".jz");
        if (j0 != 0 || m.jz.find('$') != std::string::npos) m.winding = true;
    }
    for (const auto& m : c.materials) {
        require(!m.winding || m.stackingFactor == 1, "materials." + m.name + ".lamination: a winding or flux_linkage material cannot be laminated");
        if (m.calcForce && m.air()) w.push_back("materials." + m.name + ".calc_force: an air material is no body (no force reported)");
    }

    // rotor steps
    if (const YAML::Node t = y["transient"]) {
        checkKeys(t, "transient", {"enabled", "total_steps", "enable_sliding", "slides", "export_fields"},
                  {"parallel_chunks", "slide_direction", "slide_region_start", "slide_region_end", "slide_pixels_per_step"}, w);
        // as in 2D, an empty list exports every field
        if (t["export_fields"] && !(t["export_fields"].IsSequence() && t["export_fields"].size() == 0))
            twoDFields = fieldList(t["export_fields"], "transient.export_fields", false);
        if (flag(t["enabled"], false, "transient.enabled")) {
            c.totalSteps = integer(t["total_steps"], 0, "transient.total_steps");
            require(c.totalSteps >= 1, "transient.total_steps must be at least 1");
            if (flag(t["enable_sliding"], bool(t["slides"]), "transient.enable_sliding")) {
                const YAML::Node sl = t["slides"];
                if (c.tetModel && c.tet.rotor.empty()) readLinearSlides(c, sl);
                else readRotorSlide(c, sl);
            }
        }
    }

    if (const YAML::Node l = y["iron_loss"]) {
        checkKeys(l, "iron_loss", {"period", "steps", "max_harmonic"}, {}, w);
        require(std::any_of(c.materials.begin(), c.materials.end(), [](const CaseMaterial& m) { return m.loss.has_value(); }),
                "iron_loss: no material has coefficients (materials.<name>.iron_loss with c1, c2 and k)");
        if (y["transient"] && flag(y["transient"]["enabled"], false, "transient.enabled")) {
            IronLossSettings s;
            s.totalSteps = c.totalSteps;
            s.period = num(l["period"], "iron_loss.period");
            s.steps = integer(l["steps"], c.totalSteps, "iron_loss.steps");
            s.maxHarmonic = integer(l["max_harmonic"], 0, "iron_loss.max_harmonic");
            checkIronLoss(s);
            c.ironLoss = s;
        } else {
            w.push_back("iron_loss: not calculated; it needs a transient analysis over one period (transient.enabled)");
        }
    }

    if (const YAML::Node sv = y["solver_3d"]) {
        checkKeys(sv, "solver_3d", {"linear", "newton", "warm_start", "memory_limit_gb"}, {}, w);
        if (sv["memory_limit_gb"]) {
            c.memoryLimitGB = num(sv["memory_limit_gb"], "solver_3d.memory_limit_gb");
            require(c.memoryLimitGB >= 0, "solver_3d.memory_limit_gb must be >= 0 (0: no limit)");
        }
        if (const YAML::Node l = sv["linear"]) {
            checkKeys(l, "solver_3d.linear", {"preconditioner", "tolerance", "max_iterations"}, {}, w);
            if (l["preconditioner"]) {
                const std::string pc = str(l["preconditioner"], "solver_3d.linear.preconditioner");
                require(pc == "hx" || pc == "jacobi", "solver_3d.linear.preconditioner: hx or jacobi");
                c.linear.preconditioner = pc == "jacobi" ? Preconditioner::Jacobi : Preconditioner::HiptmairXu;
            }
            c.linear.tolerance = numOr(l["tolerance"], c.linear.tolerance, "solver_3d.linear.tolerance");
            c.linear.maxIterations = integer(l["max_iterations"], c.linear.maxIterations, "solver_3d.linear.max_iterations");
            require(c.linear.tolerance > 0 && c.linear.maxIterations > 0, "solver_3d.linear: tolerance > 0, max_iterations > 0");
            if (c.linear.tolerance < 1e-11)
                w.push_back("solver_3d.linear.tolerance below 1e-11: CG on the singular edge system stalls near 1e-12, steps may not converge");
        }
        if (const YAML::Node nw = sv["newton"]) {
            checkKeys(nw, "solver_3d.newton", {"tolerance", "max_iterations", "eta_max", "line_search_sigma", "max_step", "step_splits"}, {}, w);
            c.newton.tolerance = numOr(nw["tolerance"], c.newton.tolerance, "solver_3d.newton.tolerance");
            c.newton.maxIterations = integer(nw["max_iterations"], c.newton.maxIterations, "solver_3d.newton.max_iterations");
            c.newtonIterationsGiven = bool(nw["max_iterations"]);
            c.newton.etaMax = numOr(nw["eta_max"], c.newton.etaMax, "solver_3d.newton.eta_max");
            c.newton.lineSearchSigma = numOr(nw["line_search_sigma"], c.newton.lineSearchSigma, "solver_3d.newton.line_search_sigma");
            c.newton.maxStep = numOr(nw["max_step"], c.newton.maxStep, "solver_3d.newton.max_step");
            c.stepSplits = integer(nw["step_splits"], c.stepSplits, "solver_3d.newton.step_splits");
            require(c.stepSplits >= 0 && c.stepSplits <= 10, "solver_3d.newton.step_splits: 0 to 10");
            require(c.newton.tolerance > 0 && c.newton.maxIterations > 0 && c.newton.etaMax > 0 && c.newton.lineSearchSigma > 0 && c.newton.maxStep >= 1,
                    "solver_3d.newton: positive tolerance, max_iterations, eta_max, line_search_sigma; max_step >= 1");
        }
        c.warmStart = flag(sv["warm_start"], true, "solver_3d.warm_start");
    }
    if (const YAML::Node tq = y["torque"]) {
        checkKeys(tq, "torque", {"partition_virtual_work"}, {}, w);
        c.virtualWork = flag(tq["partition_virtual_work"], false, "torque.partition_virtual_work");
    }
    if (twoDFields) c.fieldArrays = *twoDFields;
    if (const YAML::Node e = y["export"]) {
        checkKeys(e, "export", {"fields", "field_every"}, {"format", "precision", "async", "async_queue_depth", "tiff"}, w);
        if (e["fields"] && e["fields"].IsSequence()) c.fieldArrays = fieldList(e["fields"], "export.fields", true);
        else c.fields = flag(e["fields"], true, "export.fields");
        c.fieldEvery = integer(e["field_every"], 1, "export.field_every");
        require(c.fieldEvery >= 1, "export.field_every must be at least 1");
    }
    for (const auto& [name, h] : c.meshParts)
        require(c.material(name) >= 0 || name == "air", "section_mesh.parts: unknown material " + name + " (a material name, or air)");
    if (c.tetModel) {
        // with cad the parts are known before Gmsh runs: check their materials and the rotor list here
        if (!c.tet.cad.empty()) {
            const auto& parts = c.tet.mesher.parts;
            const auto isRotor = [&](const std::string& n) { return std::find(c.tet.rotor.begin(), c.tet.rotor.end(), n) != c.tet.rotor.end(); };
            for (const auto& p : parts)
                require(c.material(p.name) >= 0 || isRotor(p.name), "mesh_3d.parts." + p.name + " has no material (materials." + p.name + ")");
            for (const auto& r : c.tet.rotor)
                require(std::any_of(parts.begin(), parts.end(), [&](const GmshPart& p) { return p.name == r; }), "mesh_3d.rotor: " + r + " is not in mesh_3d.parts");
        }
        // the positions of every step: an expression that fails does so here
        for (int step = 0; step < c.totalSteps; ++step) {
            for (const LinearSlide& s : c.tet.slides) linearOffset(c, s, step);
            for (size_t k = 0; k < c.tet.refine.size(); ++k) refineBox(c, k, step);
        }
        if (c.virtualWork)
            w.push_back(c.tet.rotor.empty() ? "torque.partition_virtual_work: a model without a rotor reports the forces and torques of calc_force"
                                            : "torque.partition_virtual_work: mesh_3d's torque is always by virtual work");
        // measured on the test machine split from prisms (gap tetrahedra 0.125 x 0.18 x 5 mm): CG's true residual stops
        // near 5e-10, and a warm start begins some 50 times above the source
        if (c.linear.tolerance < 1e-9)
            w.push_back("solver_3d.linear.tolerance below 1e-9: CG on tetrahedra (long thin ones in the air gap) stops near its rounding floor, steps may not converge");
        return c;
    }
    if (c.autoSectors)
        bandSectorMultiple(c); // the angles must allow a band (the count follows from the section in the run)
    else
        setBandSectors(c, c.band.sectors);
    return c;
}

namespace {
// The prism model's size before the solve. Unknowns: its edges, the section's edges on every z level and the vertical
// edges at every node and layer (the band's two copies of the sliding circle and periodic sides counted apart: a
// slight overestimate). Memory: a base and a size per edge off the end levels, linear or nonlinear, above the peaks
// measured on IEEJ-D (2 to 16 layers, air layers, 0.37 to 6.5 million edges, 0.2 to 7.5 GB) by 5 to 55 % (the most
// with 2 layers, where most edges lie on the end levels; kMemoryOverestimate).
struct CaseSize {
    size_t edges = 0, nodes = 0, prisms = 0;
    double memoryGB = 0;
};
CaseSize caseSize(const TriMesh2D& section, size_t layers, bool nonlinear) {
    std::vector<uint64_t> keys;
    keys.reserve(3 * section.triangles.size());
    for (const auto& t : section.triangles)
        for (size_t k = 0; k < 3; ++k) {
            const uint64_t a = uint64_t(t[k]), b = uint64_t(t[(k + 1) % 3]);
            keys.push_back(std::min(a, b) << 32 | std::max(a, b));
        }
    std::sort(keys.begin(), keys.end());
    const size_t sectionEdges = size_t(std::unique(keys.begin(), keys.end()) - keys.begin()), n = section.nodes.size();
    CaseSize s;
    s.edges = sectionEdges * (layers + 1) + n * layers;
    s.nodes = n * (layers + 1);
    s.prisms = section.triangles.size() * layers;
    const double interior = double(sectionEdges) * double(layers - 1) + double(n) * double(layers);
    s.memoryGB = (kMemoryBase + (nonlinear ? kMemoryPerEdgeNonlinear : kMemoryPerEdge) * interior) / 1073741824.0;
    return s;
}

// The folder's input snapshot: the YAML as given, the section's files, and config.yaml naming the copies; the
// run reads config.yaml.
fs::path snapshotInputs(const MachineCase& c, const fs::path& out) {
    const fs::path dir = out / ".inputs";
    fs::create_directories(dir);
    Json files = Json::array();
    auto copy = [&](const fs::path& source, const std::string& name) {
        const std::string hash = digest(source);
        fs::copy_file(source, dir / name);
        require(digest(dir / name) == hash, "The input " + source.u8string() + " changed while it was copied");
        files.push_back({{"path", ".inputs/" + name}, {"sha256", hash}, {"source", source.u8string()}});
        return name;
    };
    copy(c.source, "source-config.yaml");
    YAML::Node y = loadYaml(dir / "source-config.yaml");
    if (c.tetModel) {
        const bool cad = !c.tet.cad.empty();
        const fs::path& f = cad ? c.tet.cad : c.tet.msh;
        y["mesh_3d"][cad ? "cad" : "msh"] = copy(f, (cad ? "model" : "mesh") + f.extension().u8string());
        // the gmsh executable is not copied: name it absolutely, else config.yaml resolves it inside .inputs/
        if (!c.tet.gmsh.empty()) y["mesh_3d"]["gmsh"] = fs::absolute(fs::u8path(c.tet.gmsh)).lexically_normal().u8string();
    } else {
        const std::string section = copy(c.sectionFile, "section" + c.sectionFile.extension().u8string());
        if (c.sectionKind == "polygons")
            y["section"]["polygons"] = section;
        else
            y["section"][c.sectionKind]["file"] = section;
        if (!c.partData.empty()) y["section"]["cad"]["part_data"] = copy(c.partData, "part_data" + c.partData.extension().u8string());
    }
    const fs::path config = dir / "config.yaml";
    {
        YAML::Emitter e;
        e << y;
        std::ofstream f(config, std::ios::binary);
        f << e.c_str() << '\n';
        require(bool(f), "Cannot write " + config.u8string());
    }
    writeJson(out / "run-inputs.json",
              {{"version", 1}, {"solver", "MagFEM3D"}, {"files", files}, {"effectiveConfig", ".inputs/config.yaml"}, {"effectiveConfigHash", digest(config)}});
    return config;
}

int materialOfPart(const MachineCase& c, const Json& data, size_t k) {
    if (data.contains("material") && data["material"].is_string()) {
        const int i = c.material(data["material"].get<std::string>());
        require(i >= 0, "Section part " + std::to_string(k) + " names the material " + data["material"].get<std::string>() + ", which materials does not define");
        return i;
    }
    for (const auto& r : c.partRules) {
        bool all = true;
        for (const auto& [key, value] : r.match) all = all && data.contains(key) && sameValue(data[key], value);
        if (all) return c.material(r.material);
    }
    throw std::runtime_error("No material for section part " + std::to_string(k) + " " + clip(data.dump()) + ": add a section.parts rule");
}

// z levels [m]: graded air below, the stack (uniform or graded from both ends), graded air above; extra levels move
// the nearest inner level onto them.
std::vector<double> zLevels(const MachineCase& c) {
    std::vector<double> stack;
    if (c.gradeFirst > 0) {
        std::vector<double> half{0};
        double w = c.gradeFirst;
        const double h = .5 * (c.z1 - c.z0);
        while (half.back() + w < h - .5 * w) {
            half.push_back(half.back() + w);
            w *= c.gradeRatio;
        }
        const double scale = h / (half.back() + w);
        for (double& v : half) v *= scale;
        for (double v : half) stack.push_back(c.z0 + v);
        for (size_t i = half.size(); i-- > 0;) stack.push_back(c.z1 - half[i]);
    } else {
        for (int i = 0; i <= c.layers; ++i) stack.push_back(c.z0 + (c.z1 - c.z0) * i / c.layers);
    }
    std::vector<double> pad; // widths from the stack outwards
    if (c.airLayers > 0) {
        double sum = 0;
        for (int i = 0; i < c.airLayers; ++i) sum += std::pow(c.airRatio, i);
        for (int i = 0; i < c.airLayers; ++i) pad.push_back(c.airLength * std::pow(c.airRatio, i) / sum);
    }
    std::vector<double> z;
    double zb = c.z0;
    for (double w : pad) zb -= w;
    z.push_back(zb);
    for (size_t i = pad.size(); i-- > 0;) z.push_back(z.back() + pad[i]);
    z.insert(z.end(), stack.begin() + 1, stack.end());
    for (double w : pad) z.push_back(z.back() + w);
    const size_t first = pad.size(), last = pad.size() + stack.size() - 1; // stack end levels
    std::vector<uint8_t> moved(z.size(), 0);
    for (double e : c.extraLevels) {
        size_t best = 0;
        for (size_t i = 1; i < z.size(); ++i)
            if (std::abs(z[i] - e) < std::abs(z[best] - e)) best = i;
        if (z[best] == e) continue; // already a level
        require(best > 0 && best + 1 < z.size() && e > z[best - 1] && e < z[best + 1], "stack.extra_levels: a level outside the mesh");
        require(best != first && best != last, "stack.extra_levels: a level would move a stack end");
        require(!moved[best], "stack.extra_levels: two levels would move the same mesh level (use more stack layers)");
        moved[best] = 1;
        z[best] = e;
    }
    return z;
}

std::string colourOf(const CaseMaterial& m, size_t index) {
    static const char* palette[] = {"#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f", "#edc948", "#b07aa1", "#ff9da7", "#9c755f", "#bab0ac"};
    if (m.hasRgb) {
        char s[8];
        std::snprintf(s, sizeof s, "#%02x%02x%02x", m.rgb[0], m.rgb[1], m.rgb[2]);
        return s;
    }
    return palette[index % (sizeof palette / sizeof *palette)];
}

std::string xml(const std::string& s) {
    std::string o;
    for (char ch : s) {
        if (ch == '&') o += "&amp;";
        else if (ch == '<') o += "&lt;";
        else if (ch == '>') o += "&gt;";
        else if (ch == '"') o += "&quot;";
        else o += ch;
    }
    return o;
}

// The section check figure: the mesh triangles filled by material, the arrangement's edges, the face numbers and a
// table of the materials (exact area, largest relative area error of the meshed faces).
void writeSectionSvg(const fs::path& path, const Arrangement& arr, const SectionMesh& sm, const std::vector<int>& faceMaterial, const MachineCase& c,
                     const std::vector<double>& faceError) {
    double x0 = 1e300, y0 = 1e300, x1 = -1e300, y1 = -1e300;
    for (const auto& p : sm.mesh.nodes) {
        x0 = std::min(x0, p[0]);
        y0 = std::min(y0, p[1]);
        x1 = std::max(x1, p[0]);
        y1 = std::max(y1, p[1]);
    }
    const double mm = 1e3, W = (x1 - x0) * mm, H = (y1 - y0) * mm, font = W / 120, rows = double(c.materials.size()) + 2;
    const double tableH = rows * font * 1.6 + font;
    std::ofstream f(path, std::ios::binary);
    require(bool(f), "Cannot write " + path.u8string());
    f << std::fixed << std::setprecision(4);
    f << "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"" << x0 * mm << ' ' << -y1 * mm << ' ' << W << ' ' << H + tableH << "\" width=\"1000\" height=\""
      << 1000 * (H + tableH) / W << "\">\n<rect x=\"" << x0 * mm << "\" y=\"" << -y1 * mm << "\" width=\"" << W << "\" height=\"" << H + tableH
      << "\" fill=\"white\"/>\n";
    // triangles grouped by colour (air faces are left white, the band light grey)
    std::map<int, std::string> paths; // material index (-2 band) -> path data
    for (size_t t = 0; t < sm.mesh.triangles.size(); ++t) {
        const int face = sm.mesh.region[t];
        const int m = face == sm.bandFace ? -2 : faceMaterial[size_t(face)];
        if (m == -1) continue;
        std::ostringstream d;
        d << std::fixed << std::setprecision(4);
        for (int k = 0; k < 3; ++k) {
            const auto& p = sm.mesh.nodes[size_t(sm.mesh.triangles[t][size_t(k)])];
            d << (k ? 'L' : 'M') << p[0] * mm << ' ' << -p[1] * mm;
        }
        d << 'Z';
        paths[m] += d.str();
    }
    for (const auto& [m, d] : paths)
        f << "<path fill=\"" << (m == -2 ? std::string("#d9d9d9") : colourOf(c.materials[size_t(m)], size_t(m))) << "\" d=\"" << d << "\"/>\n";
    f << "<g fill=\"none\" stroke=\"black\" stroke-width=\"" << W / 2000 << "\">\n";
    for (const auto& e : arr.edges) {
        f << "<polyline points=\"";
        for (const auto& p : e.points) f << p[0] * mm << ',' << -p[1] * mm << ' ';
        f << "\"/>\n";
    }
    f << "</g>\n<g font-family=\"sans-serif\" font-size=\"" << font << "\" text-anchor=\"middle\">\n";
    for (size_t k = 0; k < arr.faces.size(); ++k) {
        if (int(k) == sm.bandFace) continue;
        f << "<text x=\"" << arr.faces[k].sample[0] * mm << "\" y=\"" << -arr.faces[k].sample[1] * mm << "\">" << k << "</text>\n";
    }
    f << "</g>\n<g font-family=\"sans-serif\" font-size=\"" << font << "\">\n";
    const double tx = x0 * mm + font, ty = -y0 * mm + font * 1.8;
    f << "<text x=\"" << tx << "\" y=\"" << ty << "\">material: faces, area [mm^2], largest mesh area error (faces numbered in the drawing)</text>\n";
    std::vector<int> faces(c.materials.size(), 0);
    std::vector<double> area(c.materials.size(), 0), worst(c.materials.size(), 0);
    for (size_t k = 0; k < arr.faces.size(); ++k) {
        const int m = faceMaterial[k];
        if (m < 0) continue;
        ++faces[size_t(m)];
        area[size_t(m)] += arr.faces[k].area;
        worst[size_t(m)] = std::max(worst[size_t(m)], faceError[k]);
    }
    int row = 1;
    for (size_t m = 0; m < c.materials.size(); ++m) {
        if (!faces[m]) continue;
        const double y = ty + row++ * font * 1.6;
        f << "<rect x=\"" << tx << "\" y=\"" << y - font << "\" width=\"" << font << "\" height=\"" << font << "\" fill=\"" << colourOf(c.materials[m], m)
          << "\" stroke=\"black\" stroke-width=\"" << font / 20 << "\"/>\n<text x=\"" << tx + 1.5 * font << "\" y=\"" << y << "\">" << xml(c.materials[m].name)
          << ": " << faces[m] << ", " << std::setprecision(6) << area[m] * mm * mm << ", " << std::scientific << std::setprecision(2) << worst[m]
          << std::fixed << std::setprecision(4) << "</text>\n";
    }
    f << "</g>\n</svg>\n";
    require(bool(f), "Cannot write " + path.u8string());
}

std::ofstream openCsv(const fs::path& path) {
    std::ofstream f(path, std::ios::binary);
    require(bool(f), "Cannot write " + path.u8string());
    f.precision(12);
    return f;
}
} // namespace

void ForceTable::open(const fs::path& output) {
    fs::create_directories(output / "Forces");
    csv_ = openCsv(output / "Forces" / "forces.csv");
    csv_ << "step,rotor_angle_deg,body,force_x_N,force_y_N,force_z_N,torque_x_Nm,torque_y_Nm,torque_z_Nm\n";
}
void ForceTable::write(int step, double angle, const std::vector<BodyForce>& rows) {
    auto row = [&](const std::string& name, const Vec& f, const Vec& t) {
        csv_ << step << ',' << angle * 180 / kPi << ',' << name;
        for (double x : f) csv_ << ',' << x;
        for (double x : t) csv_ << ',' << x;
        csv_ << '\n';
    };
    Vec otherForce{0, 0, 0}, otherTorque{0, 0, 0};
    for (size_t k = 0; k < rows.size(); ++k) {
        const BodyForce& b = rows[k];
        if (k < names.size() && reported[k]) {
            row(names[k], b.force, b.torque);
            continue;
        }
        for (size_t i = 0; i < 3; ++i) {
            otherForce[i] += b.force[i];
            otherTorque[i] += b.torque[i];
        }
    }
    row("_other", otherForce, otherTorque);
    csv_ << std::flush;
}
Json ForceTable::report() const {
    Json own = Json::array(), other = Json::array();
    for (size_t k = 0; k < names.size(); ++k) (reported[k] ? own : other).push_back(names[k]);
    return {{"bodies", own},
            {"other_bodies", other},
            {"method", "virtual work (partition of unity; contacts as a vanishing air gap, moved with the lower-permeability part; "
                       "coils take their Lorentz force; the boundary under a body moves with it)"},
            {"details", "Forces/forces.csv"}};
}

void checkMemory(const MachineCase& c, Json size, double high, double low, const std::string& coarsen, bool meshOnly, Json& report, std::ostream& log) {
    // a limit given: the estimate's high end must stay below it; by default the run stops only when even its low end is
    // above the physical memory, and warns when the high end is above 80 % of it
    const double physical = double(physicalMemoryBytes()) / 1073741824.0;
    const bool given = c.memoryLimitGB >= 0;
    // the caller's limits hold whatever the case says
    const double most = limitOfEnvironment("OMFDM_MAX_MEMORY_GB"), mostElements = limitOfEnvironment("OMFDM_MAX_ELEMENTS");
    const bool own = given && c.memoryLimitGB > 0 && !(most > 0 && most < c.memoryLimitGB);
    const double limit = own ? c.memoryLimitGB : most;
    const char* kind = size.contains("prisms") ? "prisms" : "tetrahedra";
    const size_t elements = size[kind].get<size_t>();
    const auto gigabytes = [](double v) { std::ostringstream s; s << std::setprecision(3) << v << " GB"; return s.str(); };
    const std::string unknowns = std::to_string(size["unknowns"].get<size_t>()) + " unknowns",
                      what = "the estimated memory " + gigabytes(low) + " to " + gigabytes(high) + " (" + unknowns + ")";
    size["memory_gb"] = high;
    size["memory_low_gb"] = low;
    size["memory_limit_gb"] = limit > 0 ? Json(limit) : Json(nullptr);
    size["element_limit"] = mostElements > 0 ? Json(mostElements) : Json(nullptr);
    size["physical_memory_gb"] = physical > 0 ? Json(physical) : Json(nullptr);
    report["estimate"] = size;
    log << "estimate: " << unknowns << ", " << gigabytes(low) << " to " << gigabytes(high) << " (limit "
        << (limit > 0 ? gigabytes(limit) : given ? "none" : "physical memory " + gigabytes(physical)) << ")\n";
    std::string stop, warn;
    if (mostElements > 0 && double(elements) > mostElements)
        stop = "the mesh has " + std::to_string(elements) + " " + kind + ", above the " + std::to_string(size_t(mostElements)) + " elements this server allows: " + coarsen;
    else if (!own && limit > 0 && high > limit)
        stop = what + " is above the " + gigabytes(limit) + " this server allows: " + coarsen;
    else if (own && high > limit)
        stop = what + " is above solver_3d.memory_limit_gb " + gigabytes(c.memoryLimitGB) + ": " + coarsen + ", or raise the limit";
    else if (!given && physical > 0 && low > physical)
        stop = what + " is above the physical memory " + gigabytes(physical) + ": " + coarsen + " (solver_3d.memory_limit_gb: 0 runs it anyway)";
    else if (!given && physical > 0 && high > .8 * physical)
        warn = what + " reaches above 80 % of the physical memory " + gigabytes(physical) + "; the run may swap";
    if (!stop.empty()) {
        stop = "FEM3D_TOO_LARGE: " + stop;
        if (!meshOnly) throw std::runtime_error(stop);
        warn = stop;
    }
    if (!warn.empty()) {
        report["warnings"].push_back(warn);
        log << "warning: " << warn << '\n';
    }
}

Json checkMachineCase(const fs::path& yaml, const CaseHooks& hooks) {
    const MachineCase c = readMachineCase(yaml);
    const bool cadMesh = c.tetModel && !c.tet.cad.empty();
    Json files = Json::array(), problems = Json::array();
    bool allThere = true;
    auto file = [&](const std::string& key, const fs::path& path) {
        std::error_code ec;
        const bool exists = fs::is_regular_file(path, ec);
        files.push_back({{"key", key}, {"file", path.u8string()}, {"exists", exists}});
        if (!exists) problems.push_back(key + ": no such file: " + path.u8string());
        allThere = allThere && exists;
    };
    if (c.tetModel) {
        file(cadMesh ? "mesh_3d.cad" : "mesh_3d.msh", cadMesh ? c.tet.cad : c.tet.msh);
        if (cadMesh && findGmsh(c.tet.gmsh).empty()) problems.push_back("mesh_3d.cad: gmsh was not found (set OMFDM_GMSH, or put gmsh on the PATH)");
    } else {
        file(c.sectionKind == "polygons" ? "section.polygons" : "section." + c.sectionKind + ".file", c.sectionFile);
        if (!c.partData.empty()) file("section.cad.part_data", c.partData);
        if (c.sectionKind == "image" && !hooks.readImage) problems.push_back("section.image: this build reads no images (OpenCV was not found)");
        if (c.sectionKind == "cad" && !hooks.cadSection) problems.push_back("section.cad: this build reads no CAD files (use section.polygons)");
    }
    // the parts of a polygon section and the volumes of a mesh, by material
    std::vector<size_t> parts(c.materials.size(), 0);
    bool partsKnown = false;
    if (allThere && (c.sectionKind == "polygons" || (c.tetModel && !cadMesh))) {
        try {
            if (c.tetModel) {
                for (const auto& [g, m] : caseGroups(c, readGmsh(c.tet.msh)).material)
                    if (m >= 0) ++parts[size_t(m)];
            } else {
                const SectionOutline outline = polygonSection(readJson(c.sectionFile));
                for (size_t k = 0; k < outline.parts.size(); ++k) ++parts[size_t(materialOfPart(c, outline.parts[k].data, k))];
            }
            partsKnown = true;
        } catch (const std::exception& e) {
            problems.push_back(e.what());
        }
    }
    Json materials = Json::array(), warnings = c.warnings;
    bool nonlinear = false;
    for (size_t i = 0; i < c.materials.size(); ++i) {
        const CaseMaterial& m = c.materials[i];
        Json j = {{"name", m.name},
                  {"kind", m.winding ? "winding" : m.magnetization ? "magnet" : m.air() ? "air" : "iron"},
                  {"nonlinear", m.bh != nullptr}};
        if (!m.bh) j["mu_r"] = m.mur;
        if (partsKnown) {
            j["parts"] = parts[i];
            if (parts[i] == 0 && !m.air()) warnings.push_back("materials." + m.name + ": no part uses it");
        }
        materials.push_back(j);
        nonlinear = nonlinear || m.bh;
    }
    return {{"model", c.tetModel ? "mesh_3d" : "section"},
            {"source", c.tetModel ? (cadMesh ? "cad" : "msh") : c.sectionKind},
            {"steps", c.totalSteps},
            {"nonlinear", nonlinear},
            {"files", files},
            {"materials", materials},
            {"warnings", warnings},
            {"problems", problems}};
}

int runMachineCase(const fs::path& yaml, const fs::path& output, const CaseHooks& hooks, bool meshOnly, std::ostream& log) {
    const auto start = std::chrono::steady_clock::now();
    auto since = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(); };
    const MachineCase given = readMachineCase(yaml); // a bad case stops here, before any output
    std::error_code absent;
    const bool prepared = fs::equivalent(yaml, output / ".inputs" / "config.yaml", absent); // the caller's snapshot
    if (fs::exists(output)) {
        require(fs::is_directory(output), "The output is not a folder: " + output.u8string());
        for (const auto& e : fs::directory_iterator(output)) {
            const fs::path name = e.path().filename();
            require(prepared && (name == ".inputs" || name == "run-inputs.json"),
                    "The output folder must be new or empty" + std::string(prepared ? " (but for its .inputs and run-inputs.json)" : "") + ": " + output.u8string());
        }
    }
    fs::create_directories(output);
    Json report = {{"engine", "fem3d"}, {"dimension", 3}, {"solver", "MagFEM3D"}, {"status", "running"}};
    auto finish = [&](const std::string& status, int code, const std::string& error) {
        report["status"] = status;
        report["exit_code"] = code;
        report["error"] = error.empty() ? Json(nullptr) : Json(error);
        report["seconds"] = since();
        if (const size_t peak = peakMemoryBytes()) report["peak_memory_gb"] = double(peak) / 1073741824.0;
        writeJson(output / "fem_report.json", report);
        return code;
    };
    try {
        MachineCase c = prepared ? given : readMachineCase(snapshotInputs(given, output));
        report["warnings"] = c.warnings;
        c.newton.progress = [&log](int iteration, double residual) {
            std::ostringstream line; // the server reads these lines for the state of a run
            line << "  newton " << iteration << ": residual " << residual << '\n';
            log << line.str();
        };
        for (const CaseMaterial& m : c.materials) report["materials"].push_back(m.name); // the field files' material numbers
        for (const auto& w : c.warnings) log << "warning: " << w << '\n';
        for (const CaseMaterial& m : c.materials)
            if (m.demagnetisation) {
                log << "materials." << m.name << ": demagnetisation curve, Br " << m.curveBr << " T, recoil mu_r " << m.mur;
                if (m.curveHcb > 0) log << ", Hcb " << m.curveHcb * 1e-3 << " kA/m";
                log << '\n';
                report["demagnetisation_curves"][m.name] = {{"Br_T", m.curveBr}, {"recoil_mu_r", m.mur}, {"Hcb_A_per_m", m.curveHcb > 0 ? Json(m.curveHcb) : Json(nullptr)}};
            }
#ifdef _OPENMP
        if (c.threads > 0) omp_set_num_threads(c.threads);
#endif
        if (c.tetModel) {
            const int code = runTetCase(c, output, meshOnly, report, log);
            log << "done in " << since() << " s" << (code == 0 ? "" : " (some steps did not converge)") << '\n';
            return code == 0 ? finish(meshOnly ? "mesh_only" : "ok", 0, "") : finish("not_converged", 2, "");
        }
        // the section and its parts' materials
        SectionOutline outline;
        std::vector<int> partMaterial;
        double zUnit = 1e-3; // length unit of the parts' z range (polygon section units)
        Json sectionReport = {{"source", c.sectionKind}};
        if (c.sectionKind == "image") {
            require(bool(hooks.readImage), "This build reads no images (OpenCV was not found)");
            int width = 0, height = 0;
            std::vector<unsigned char> rgb = hooks.readImage(c.sectionFile, width, height);
            require(width > 0 && height > 0 && rgb.size() == size_t(width) * size_t(height) * 3, "Cannot read the image " + c.sectionFile.u8string());
            std::vector<std::array<int, 3>> colours, airColours;
            std::vector<SectionPart> parts;
            for (size_t i = 0; i < c.materials.size(); ++i) {
                const CaseMaterial& m = c.materials[i];
                if (!m.hasRgb) continue;
                if (m.air()) {
                    airColours.push_back(m.rgb);
                    continue;
                }
                require(m.rgb != c.airRgb, "materials." + m.name + ": its rgb is the air colour (section.image.air_rgb)");
                colours.push_back(m.rgb);
                SectionPart sp;
                sp.role = m.name;
                sp.data = {{"material", m.name}};
                parts.push_back(sp);
                partMaterial.push_back(int(i));
            }
            for (const auto& a : airColours)
                require(std::find(colours.begin(), colours.end(), a) == colours.end(),
                        "materials: an air material and a part material share the rgb (" + std::to_string(a[0]) + ", " + std::to_string(a[1]) + ", " +
                            std::to_string(a[2]) + ")");
            for (size_t p = 0; p < rgb.size(); p += 3)
                for (const auto& a : airColours)
                    if (rgb[p] == a[0] && rgb[p + 1] == a[1] && rgb[p + 2] == a[2]) {
                        rgb[p] = (unsigned char)c.airRgb[0];
                        rgb[p + 1] = (unsigned char)c.airRgb[1];
                        rgb[p + 2] = (unsigned char)c.airRgb[2];
                    }
            LabelImage image;
            double pixel = c.pixel, coarsest = c.pixel; // the square pixel, and the coarsest pixel size across the band
            Json polarReport;
            if (c.polar) {
                const PolarGrid& g = c.polarGrid;
                const int nr = g.rOnColumns ? width : height, nt = g.rOnColumns ? height : width;
                require(nr >= 2 && nt >= 8, "section.image.polar: too few pixels along r or theta");
                const double dr = (g.rEnd - g.rStart) / (nr - 1), dt = 2 * kPi / nt, rBand = .5 * (c.band.rInner + c.band.rOuter);
                require(g.rStart < c.band.rInner && g.rEnd > c.band.rOuter, "section.image.polar: r_start..r_end must contain the gap band");
                if (pixel == 0) pixel = std::min(dr, rBand * dt);
                coarsest = std::max({pixel, dr, rBand * dt});
                image = squareFromPolar(labelImage(width, height, rgb.data(), colours, c.airRgb, 1, {0, 0}), g, pixel);
                polarReport = {{"nr", nr}, {"ntheta", nt}, {"dr", dr}, {"dtheta", dt}, {"square_pixel_size", pixel}, {"square_width", image.width}};
                log << "polar image " << nr << " x " << nt << " (dr " << dr << " m, dtheta " << dt << " rad) on square pixels of " << pixel << " m\n";
            } else {
                const P2 origin = c.hasOrigin ? c.origin : P2{-.5 * width * c.pixel, -.5 * height * c.pixel};
                image = labelImage(width, height, rgb.data(), colours, c.airRgb, c.pixel, origin);
            }
            ImageFitOptions fo = c.fit;
            fo.centre = {0, 0};
            fo.band = {c.band.rInner, c.band.rOuter};
            ImageFitReport rep;
            outline = imageSection(image, parts, fo, &rep);
            log << "image " << image.width << " x " << image.height << " pixels of " << pixel << " m: " << rep.lines << " lines, " << rep.arcs << " arcs, " << rep.circles
                << " circles, worst deviation " << rep.worstDeviation << " px\n";
            sectionReport["image"] = {{"width", width},          {"height", height},       {"pixel_size", pixel},    {"fitted", fo.fit},
                                      {"lines", rep.lines},      {"arcs", rep.arcs},       {"circles", rep.circles}, {"junctions", rep.junctions},
                                      {"worst_deviation_px", rep.worstDeviation}};
            if (c.polar) sectionReport["image"]["polar"] = polarReport;
            const double gapPixels = (c.band.rOuter - c.band.rInner) / coarsest;
            if (gapPixels < 16) {
                std::ostringstream m;
                m << "section.image: " << gapPixels << " pixels across the gap band; for torque within 0.5 % use pixels of 1/16 of the air gap or finer";
                report["warnings"].push_back(m.str());
                log << "warning: " << m.str() << '\n';
            }
        } else {
            Json j;
            if (c.sectionKind == "cad") {
                require(bool(hooks.cadSection), "This build reads no CAD files: run MagVoxelizer --section-z and give the result as section.polygons");
                j = hooks.cadSection(c);
                fs::create_directories(output / "Mesh");
                writeJson(output / "Mesh" / "section_polygons.json", j);
            } else {
                j = readJson(c.sectionFile);
            }
            require(isPolygonSection(j), "The section file is not a polygon section (units, domain, parts)");
            const std::string units = j.value("units", std::string("mm"));
            zUnit = units == "m" ? 1 : 1e-3;
            outline = polygonSection(j);
            for (size_t k = 0; k < outline.parts.size(); ++k) partMaterial.push_back(materialOfPart(c, outline.parts[k].data, k));
        }
        // the gap between the magnetic parts nearest to the band (the band's sectors and error bound below)
        const std::array<double, 2> magneticRadii = nearestPartRadii(outline, c.band.rInner, c.band.rOuter, [&](int part) {
            const int m = part < int(partMaterial.size()) ? partMaterial[size_t(part)] : -1;
            if (m < 0) return false;
            const CaseMaterial& cm = c.materials[size_t(m)];
            return cm.mur != 1 || cm.bh != nullptr || bool(cm.magnetization);
        });
        const double magneticGap = magneticRadii[1] - magneticRadii[0];
        // a sector: the section cut to it (the full section stays for the materials of the other sectors)
        const bool sector = c.sector.count > 0;
        SectionOutline fullOutline;
        if (sector) {
            fullOutline = outline;
            outline = sectorOutline(fullOutline, c.sector);
        }
        const Arrangement arr = buildArrangement(outline, &c.band);
        log << "section (" << c.sectionKind << "): " << outline.parts.size() << " parts, " << arr.faces.size() << " faces (" << since() << " s)\n";
        // the band's sectors (auto: from the gap, the deflection and the vertices on its circles) and the error bound
        {
            const std::vector<double> onBand = bandVertexAngles(arr, c.band);
            Json band = {{"r_inner", c.band.rInner}, {"r_outer", c.band.rOuter}, {"layers", c.band.layers}, {"magnetic_gap_m", magneticGap},
                         {"magnetic_radii_m", {magneticRadii[0], magneticRadii[1]}}};
            if (c.autoSectors) {
                const int multiple = bandSectorMultiple(c);
                const BandSectorEstimate e = estimateBandSectors(c.band, magneticGap, c.sectorTolerance, c.mesh.deflection, multiple, onBand);
                setBandSectors(c, e.sectors);
                band["auto"] = {{"torque_tolerance", c.sectorTolerance},
                                {"sectors_for_error", e.forError},
                                {"sectors_for_deflection", e.forDeflection},
                                {"multiple_of", multiple}};
            }
            const double step = 2 * kPi * .5 * (c.band.rInner + c.band.rOuter) / c.band.sectors,
                         bound = bandTorqueErrorBound(c.band, magneticGap, c.band.sectors), snap = bandSnap(onBand, c.band.sectors);
            band["sectors"] = c.band.sectors;
            band["step_over_gap"] = step / magneticGap;
            band["torque_error_bound"] = bound;
            band["vertex_snap_steps"] = snap;
            report["band"] = band;
            log << "band: " << c.band.sectors << " sectors" << (c.autoSectors ? " (auto)" : "") << ", magnetic gap " << magneticGap * 1e3
                << " mm, step / gap " << step / magneticGap << ", torque error bound " << 100 * bound << " %, vertices on its circles within " << snap
                << " steps of its nodes\n";
        }
        std::vector<int> faceMaterial(arr.faces.size(), -1);
        std::vector<double> materialArea(c.materials.size(), 0);
        for (size_t f = 0; f < arr.faces.size(); ++f) {
            if (arr.faces[f].part < 0) continue;
            faceMaterial[f] = partMaterial.at(size_t(arr.faces[f].part));
            materialArea[size_t(faceMaterial[f])] += arr.faces[f].area;
        }
        sectionReport["parts"] = outline.parts.size();
        sectionReport["faces"] = arr.faces.size();
        Json areas = Json::object();
        for (size_t m = 0; m < c.materials.size(); ++m)
            if (materialArea[m] > 0) areas[c.materials[m].name] = materialArea[m];
        sectionReport["material_area_m2"] = areas;
        report["section"] = sectionReport;
        auto warnEmptyWindings = [&] {
            for (size_t m = 0; m < c.materials.size(); ++m)
                if (c.materials[m].winding && materialArea[m] <= 0) {
                    const std::string text = "materials." + c.materials[m].name + ": a winding or flux_linkage material with no area in the section (its linkage is 0)";
                    report["warnings"].push_back(text);
                    log << "warning: " << text << '\n';
                }
        };
        if (!sector) warnEmptyWindings(); // a sector's: once the other sectors' materials are known

        SectionMeshOptions meshOptions = c.mesh;
        meshOptions.sector = c.sector;
        for (const auto& [name, h] : c.meshParts) {
            const int m = c.material(name);
            meshOptions.faceMaxSize.resize(arr.faces.size(), 0.0);
            meshOptions.faceEdgeSize.resize(arr.faces.size(), 0.0);
            size_t matched = 0;
            for (size_t f = 0; f < arr.faces.size(); ++f)
                if (arr.faces[f].role != "band" && (faceMaterial[f] == m || (name == "air" && faceMaterial[f] < 0))) {
                    ++matched;
                    if (h[0] > 0) meshOptions.faceMaxSize[f] = meshOptions.faceMaxSize[f] > 0 ? std::min(meshOptions.faceMaxSize[f], h[0]) : h[0];
                    if (h[1] > 0) meshOptions.faceEdgeSize[f] = meshOptions.faceEdgeSize[f] > 0 ? std::min(meshOptions.faceEdgeSize[f], h[1]) : h[1];
                }
            if (matched == 0) {
                const std::string text = "section_mesh.parts." + name + ": the material has no face in the section (the sizes do nothing)";
                report["warnings"].push_back(text);
                log << "warning: " << text << '\n';
            }
        }
        const SectionMesh sm = buildSectionMesh(arr, c.band, meshOptions);
        // mesh check: each face's meshed area against its exact area
        std::vector<double> meshArea(arr.faces.size(), 0), faceError(arr.faces.size(), 0);
        for (size_t t = 0; t < sm.mesh.triangles.size(); ++t) {
            const auto &a = sm.mesh.nodes[size_t(sm.mesh.triangles[t][0])], &b = sm.mesh.nodes[size_t(sm.mesh.triangles[t][1])],
                       &q = sm.mesh.nodes[size_t(sm.mesh.triangles[t][2])];
            meshArea[size_t(sm.mesh.region[t])] += .5 * ((b[0] - a[0]) * (q[1] - a[1]) - (q[0] - a[0]) * (b[1] - a[1]));
        }
        double worstError = 0;
        Json faces = Json::array();
        for (size_t f = 0; f < arr.faces.size(); ++f) {
            faceError[f] = std::abs(meshArea[f] / arr.faces[f].area - 1);
            worstError = std::max(worstError, faceError[f]);
            faces.push_back({{"face", f},
                             {"part", arr.faces[f].part},
                             {"material", faceMaterial[f] >= 0 ? Json(c.materials[size_t(faceMaterial[f])].name) : Json(nullptr)},
                             {"role", arr.faces[f].role},
                             {"area_m2", arr.faces[f].area},
                             {"mesh_area_m2", meshArea[f]},
                             {"relative_error", faceError[f]}});
        }
        fs::create_directories(output / "Mesh");
        writeJson(output / "Mesh" / "mesh_check.json",
                  {{"section_nodes", sm.mesh.nodes.size()},
                   {"section_triangles", sm.mesh.triangles.size()},
                   {"cdt_triangles", sm.cdtTriangles},
                   {"band_triangles", sm.bandTriangles},
                   {"min_angle_deg", sm.minAngleDeg},
                   {"max_relative_area_error", worstError},
                   {"band", {{"r_inner", c.band.rInner}, {"r_outer", c.band.rOuter}, {"layers", c.band.layers}, {"sectors", c.band.sectors}, {"rotor", c.band.outerRotor ? "outer" : "inner"}}},
                   {"faces", faces}});
        writeSectionVtu(output / "Mesh" / "section.vtu", sm.mesh);
        writeSectionSvg(output / "Mesh" / "section_check.svg", arr, sm, faceMaterial, c, faceError);
        // A sector: the material of every face's copy in each sector (the full section's, by area over the face's
        // triangles turned there), the full machine's material areas, and the checks that the section is periodic (or
        // anti-periodic) as stated. copyMaterial[m][f]: copy m of face f (copy 0 the face itself); a full section has one.
        const int copies = sector ? c.sector.count : 1;
        std::vector<std::vector<int>> copyMaterial{faceMaterial};
        auto copySign = [&](int m) { return c.sector.anti && m % 2 ? -1.0 : 1.0; };
        // The face's material as drawn with the rotor turned by `steps`: past whole sectors the rotor's faces stand for the
        // copies that have turned into the model's window.
        std::vector<uint8_t> rotorFace(arr.faces.size(), 0);
        for (size_t t = 0; t < sm.cdtTriangles; ++t) {
            const auto& v = sm.mesh.triangles[t];
            if (sm.rotorSide[size_t(v[0])] && sm.rotorSide[size_t(v[1])] && sm.rotorSide[size_t(v[2])]) rotorFace[size_t(sm.mesh.region[t])] = 1;
        }
        const auto drawnMaterial = [&](int face, int steps) {
            if (copies == 1 || !rotorFace[size_t(face)]) return faceMaterial[size_t(face)];
            const int back = int(std::floor(double(steps) / sm.steps));
            return copyMaterial[size_t(((-back) % copies + copies) % copies)][size_t(face)];
        };
        std::set<std::string> periodicIssues;
        if (sector) {
            const auto materialAt = [&](const P2& x) {
                const int p = fullOutline.labelAt ? fullOutline.labelAt(x) : partAt(fullOutline, x);
                return p >= 0 ? partMaterial.at(size_t(p)) : -1;
            };
            std::vector<double> largest(arr.faces.size(), 0);
            std::vector<P2> inside(arr.faces.size(), P2{0, 0}); // centroid of the face's largest triangle
            for (int m = 1; m < copies; ++m) {
                const double a = 2 * kPi * m / copies, ca = std::cos(a), sa = std::sin(a);
                std::vector<std::map<int, double>> vote(arr.faces.size());
                for (size_t t = 0; t < sm.cdtTriangles; ++t) {
                    const int f = sm.mesh.region[t];
                    const auto &p0 = sm.mesh.nodes[size_t(sm.mesh.triangles[t][0])], &p1 = sm.mesh.nodes[size_t(sm.mesh.triangles[t][1])],
                               &p2 = sm.mesh.nodes[size_t(sm.mesh.triangles[t][2])];
                    const P2 x{(p0[0] + p1[0] + p2[0]) / 3, (p0[1] + p1[1] + p2[1]) / 3};
                    const double w = .5 * std::abs((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]));
                    vote[size_t(f)][materialAt({ca * x[0] - sa * x[1], sa * x[0] + ca * x[1]})] += w;
                    if (m == 1 && w > largest[size_t(f)]) {
                        largest[size_t(f)] = w;
                        inside[size_t(f)] = x;
                    }
                }
                std::vector<int> mats(arr.faces.size(), -1);
                for (size_t f = 0; f < arr.faces.size(); ++f) {
                    double best = -1;
                    for (const auto& [mat, w] : vote[f])
                        if (w > best) best = w, mats[f] = mat;
                }
                copyMaterial.push_back(mats);
            }
            // the full machine's material areas
            std::fill(materialArea.begin(), materialArea.end(), 0.0);
            for (int m = 0; m < copies; ++m)
                for (size_t f = 0; f < arr.faces.size(); ++f)
                    if (copyMaterial[size_t(m)][f] >= 0) materialArea[size_t(copyMaterial[size_t(m)][f])] += arr.faces[f].area;
            Json full = Json::object();
            for (size_t m = 0; m < c.materials.size(); ++m)
                if (materialArea[m] > 0) full[c.materials[m].name] = materialArea[m];
            report["section"]["material_area_m2"] = full;
            report["section"]["sector"] = {{"count", c.sector.count},
                                           {"anti_periodic", c.sector.anti},
                                           {"start_deg", c.sector.start * 180 / kPi},
                                           {"sector_material_area_m2", areas}};
            warnEmptyWindings();
            // the copies' materials against the face's: the same law, magnetisation turned (and of the other sign), windings
            // (their currents are checked at every step); rotor windings would need their current turned with the rotor
            for (size_t f = 0; f < arr.faces.size(); ++f) {
                const int a = faceMaterial[f];
                if (int(f) == sm.bandFace) continue;
                for (int m = 1; m < copies; ++m) {
                    const int b = copyMaterial[size_t(m)][f];
                    const std::string na = a >= 0 ? c.materials[size_t(a)].name : "air", nb = b >= 0 ? c.materials[size_t(b)].name : "air";
                    const std::string pair = "a face of " + na + " is " + nb + " in sector " + std::to_string(m);
                    if ((a < 0) != (b < 0)) {
                        periodicIssues.insert(pair);
                        continue;
                    }
                    if (a < 0) continue;
                    const P2 x = inside[f];
                    for (const std::string& issue : copyIssues(c.sector, c.materials[size_t(a)], c.materials[size_t(b)], m, {x[0], x[1], 0}, "face", c.ironLoss.has_value()))
                        periodicIssues.insert(pair + " (" + issue + ")");
                }
            }
            for (size_t t = 0; t < sm.cdtTriangles; ++t) {
                const int f = sm.mesh.region[t];
                if (faceMaterial[size_t(f)] < 0 || !c.materials[size_t(faceMaterial[size_t(f)])].winding) continue;
                const auto& v = sm.mesh.triangles[t];
                require(!(sm.rotorSide[size_t(v[0])] && sm.rotorSide[size_t(v[1])] && sm.rotorSide[size_t(v[2])]),
                        "section.sector: rotor windings are not supported in a sector model");
            }
            for (const auto& issue : periodicIssues) {
                const std::string text = std::string("section.sector: the section is not ") + (c.sector.anti ? "anti-periodic" : "periodic") + " as stated: " + issue;
                report["warnings"].push_back(text);
                log << "warning: " << text << '\n';
            }
        }
        const std::vector<double> levels = zLevels(c);
        report["mesh"] = {{"section_nodes", sm.mesh.nodes.size()},
                          {"section_triangles", sm.mesh.triangles.size()},
                          {"band_triangles", sm.bandTriangles},
                          {"min_angle_deg", sm.minAngleDeg},
                          {"max_relative_area_error", worstError},
                          {"z_levels", levels},
                          {"details", "Mesh/mesh_check.json"},
                          {"figure", "Mesh/section_check.svg"}};
        log << "section mesh: " << sm.mesh.nodes.size() << " nodes, " << sm.mesh.triangles.size() << " triangles, min angle " << sm.minAngleDeg
            << " deg, largest face area error " << worstError << "; " << levels.size() - 1 << " z layers (" << since() << " s)\n";
        {
            const bool nonlinear = std::any_of(c.materials.begin(), c.materials.end(), [](const CaseMaterial& m) { return m.bh != nullptr; });
            const CaseSize size = caseSize(sm.mesh, levels.size() - 1, nonlinear);
            // with the iron loss's record: at most every layer of the lossy faces
            std::vector<int> lossy;
            for (int f : sm.mesh.region) lossy.push_back(f == sm.bandFace ? -1 : faceMaterial[size_t(f)]);
            const double loss = CaseIronLoss::memoryGB(c, lossy) * double(levels.size() - 1);
            checkMemory(c, {{"unknowns", size.edges}, {"nodes", size.nodes}, {"prisms", size.prisms}}, size.memoryGB + loss, size.memoryGB / kMemoryOverestimate + loss,
                        "coarsen the section mesh (section_mesh), the band (gap_band.sectors) or the z layers (stack)", meshOnly, report, log);
        }

        // the model: materials per face, a winding group per current-carrying material
        std::vector<int> groupOf(c.materials.size(), -1);
        std::vector<int> groups;
        for (size_t m = 0; m < c.materials.size(); ++m)
            if (c.materials[m].winding) {
                groupOf[m] = int(groups.size());
                groups.push_back(int(m));
            }
        MachineModel model;
        model.section = &sm;
        model.levels = levels;
        model.virtualWork = c.virtualWork;
        model.stepSplits = c.stepSplits;
        model.coilEnds = c.coilEnds;
        model.coilOverhang = c.coilOverhang;
        model.ringLength = c.ringLength;
        model.materials.resize(arr.faces.size());
        for (size_t f = 0; f < arr.faces.size(); ++f) {
            MachineMaterial& mm = model.materials[f];
            if (faceMaterial[f] < 0) continue;
            const CaseMaterial& cm = c.materials[size_t(faceMaterial[f])];
            mm.mur = cm.mur;
            mm.bh = cm.bh;
            if (cm.magnetization)
                mm.magnetization = [M0 = cm.magnetization](const P2& x) {
                    const Vec v = M0({x[0], x[1], 0});
                    return P2{v[0], v[1]};
                };
            mm.stackingFactor = cm.stackingFactor;
            mm.laminateInPlane = cm.laminateInPlane;
            mm.phase = groupOf[size_t(faceMaterial[f])];
            mm.z0 = c.z0;
            mm.z1 = c.z1;
            if (c.actualEnds) {
                const Json& d = arr.parts.at(size_t(arr.faces[f].part));
                if (d.contains("z_range_mm")) {
                    mm.z0 = d["z_range_mm"].at(0).get<double>() * 1e-3;
                    mm.z1 = d["z_range_mm"].at(1).get<double>() * 1e-3;
                } else {
                    require(d.contains("z0") && d.contains("z1"), "stack.part_ends: actual, but section part " + std::to_string(arr.faces[f].part) +
                                                                       " has no z range (z_range_mm or z0, z1)");
                    mm.z0 = d["z0"].get<double>() * zUnit;
                    mm.z1 = d["z1"].get<double>() * zUnit;
                }
                require(mm.z1 > mm.z0, "stack.part_ends: actual, section part " + std::to_string(arr.faces[f].part) + ": the z range needs z0 < z1");
            }
        }
        // the material law of a prism (null: air, the band, or beyond the part's ends)
        const auto prismMaterial = [&](const PrismMesh& mesh, size_t p) -> const MachineMaterial* {
            const size_t T = mesh.sectionTriangles();
            const int face = mesh.section.region[p % T];
            if (face == sm.bandFace) return nullptr;
            const MachineMaterial& mm = model.materials[size_t(face)];
            const double zc = .5 * (mesh.z[p / T] + mesh.z[p / T + 1]);
            return zc > mm.z0 && zc < mm.z1 ? &mm : nullptr;
        };
        if (meshOnly || !c.fields) { // else the field files hold the mesh
            const PrismMesh mesh(rotatedSection(sm, c.initialBandSteps), levels);
            std::vector<double> material(mesh.prisms());
            for (size_t p = 0; p < material.size(); ++p) material[p] = prismMaterial(mesh, p) ? drawnMaterial(mesh.section.region[p % mesh.sectionTriangles()], c.initialBandSteps) : -1;
            writePrismVtu(output / "Mesh" / "mesh.vtu", mesh, {}, {{"material", &material}});
        }
        if (meshOnly) return finish("mesh_only", 0, "");
        // forces: a body per solid material and side of the band, every solid in one (so a material's row does not
        // depend on which other materials report theirs); the calc_force ones are written, the rest summed in _other
        ForceTable table;
        std::vector<std::string>& bodyName = table.names;
        std::vector<uint8_t>& bodyReported = table.reported;
        bool forces = std::any_of(c.materials.begin(), c.materials.end(), [](const CaseMaterial& m) { return m.calcForce && !m.air(); });
        if (forces) {
            std::vector<int> faceSide(arr.faces.size(), -1); // 1 rotor side, 0 stator side
            for (size_t t = 0; t < sm.mesh.triangles.size(); ++t) {
                const int f = sm.mesh.region[t];
                if (f == sm.bandFace || faceSide[size_t(f)] >= 0) continue;
                const auto& v = sm.mesh.triangles[t];
                faceSide[size_t(f)] = sm.rotorSide[size_t(v[0])] && sm.rotorSide[size_t(v[1])] && sm.rotorSide[size_t(v[2])] ? 1 : 0;
            }
            std::vector<std::array<uint8_t, 2>> has(c.materials.size(), {0, 0});
            for (size_t f = 0; f < arr.faces.size(); ++f)
                if (faceMaterial[f] >= 0 && faceSide[f] >= 0 && !c.materials[size_t(faceMaterial[f])].air())
                    has[size_t(faceMaterial[f])][size_t(faceSide[f])] = 1;
            std::vector<std::array<int, 2>> bodyOf(c.materials.size(), {-1, -1});
            for (size_t m = 0; m < c.materials.size(); ++m) {
                const CaseMaterial& cm = c.materials[m];
                if (!sector && cm.calcForce && !cm.air() && !has[m][0] && !has[m][1]) { // a sector's: once the copies are known
                    const std::string text = "materials." + cm.name + ".calc_force: the material has no face in the section (no force reported)";
                    report["warnings"].push_back(text);
                    log << "warning: " << text << '\n';
                }
                for (int side : {1, 0})
                    if (has[m][size_t(side)]) bodyOf[m][size_t(side)] = table.add(cm, side == 1, has[m][0] && has[m][1]);
            }
            // a sector's body is the material with its copies in every sector, named by all their materials. Bodies whose
            // copies hold each other's materials (a coil side A+ whose copy is A-, and A-'s A+) are one body of the whole
            // machine: merged (else two rows of the same name, each a part of it), reported when any of them is calc_force.
            if (sector) {
                const size_t B = bodyName.size();
                std::vector<size_t> root(B);
                std::iota(root.begin(), root.end(), size_t(0));
                const std::function<size_t(size_t)> findRoot = [&](size_t b) { return root[b] == b ? b : root[b] = findRoot(root[b]); };
                std::vector<std::set<int>> members(B); // the materials of every body's faces and their copies
                std::vector<int> sideOf(B, 0);
                for (size_t m = 0; m < c.materials.size(); ++m)
                    for (int side : {1, 0})
                        if (const int b = bodyOf[m][size_t(side)]; b >= 0) {
                            members[size_t(b)].insert(int(m));
                            sideOf[size_t(b)] = side;
                        }
                for (size_t f = 0; f < arr.faces.size(); ++f) {
                    if (faceMaterial[f] < 0 || faceSide[f] < 0) continue;
                    const int b = bodyOf[size_t(faceMaterial[f])][size_t(faceSide[f])];
                    if (b < 0) continue;
                    for (int k = 1; k < copies; ++k) {
                        const int mk = copyMaterial[size_t(k)][f];
                        if (mk < 0 || c.materials[size_t(mk)].air()) continue;
                        members[size_t(b)].insert(mk);
                        if (const int bk = bodyOf[size_t(mk)][size_t(faceSide[f])]; bk >= 0) root[findRoot(size_t(b))] = findRoot(size_t(bk));
                    }
                }
                std::vector<int> index(B, -1);
                std::vector<std::set<int>> merged;
                std::vector<int> mergedSide;
                for (size_t b = 0; b < B; ++b) {
                    const size_t r = findRoot(b);
                    if (index[r] < 0) {
                        index[r] = int(merged.size());
                        merged.emplace_back();
                        mergedSide.push_back(sideOf[r]);
                    }
                    index[b] = index[r];
                    merged[size_t(index[b])].insert(members[b].begin(), members[b].end());
                }
                std::vector<uint8_t> inBody(c.materials.size(), 0);
                bodyName.assign(merged.size(), "");
                bodyReported.assign(merged.size(), 0);
                for (size_t b = 0; b < merged.size(); ++b) {
                    std::set<std::string> names;
                    bool bothSides = false;
                    for (int m : merged[b]) {
                        names.insert(c.materials[size_t(m)].name);
                        bothSides = bothSides || (has[size_t(m)][0] && has[size_t(m)][1]);
                        bodyReported[b] = bodyReported[b] || c.materials[size_t(m)].calcForce;
                        inBody[size_t(m)] = 1;
                    }
                    for (const auto& n : names) bodyName[b] += (bodyName[b].empty() ? "" : "+") + n;
                    if (bothSides) bodyName[b] += mergedSide[b] ? "@rotor" : "@stator";
                }
                for (auto& sides : bodyOf)
                    for (int& b : sides)
                        if (b >= 0) b = index[size_t(b)];
                for (size_t m = 0; m < c.materials.size(); ++m) {
                    const CaseMaterial& cm = c.materials[m];
                    if (cm.calcForce && !cm.air() && !inBody[m]) {
                        const std::string text = "materials." + cm.name + ".calc_force: the material has no face in the section (no force reported)";
                        report["warnings"].push_back(text);
                        log << "warning: " << text << '\n';
                    }
                }
            }
            // no calc_force material has a face (warned above): no bodies, no Forces output
            forces = table.any();
            if (forces) {
                model.faceBody.assign(arr.faces.size(), -1);
                for (size_t f = 0; f < arr.faces.size(); ++f)
                    if (faceMaterial[f] >= 0 && faceSide[f] >= 0) model.faceBody[f] = bodyOf[size_t(faceMaterial[f])][size_t(faceSide[f])];
                model.bodies = int(bodyName.size());
            }
        }
        QuasiStaticMachine machine(model, c.linear, c.newton);
        const bool nonlinear = std::any_of(c.materials.begin(), c.materials.end(), [](const CaseMaterial& m) { return m.bh != nullptr; });
        const double length = c.z1 - c.z0, dphi = 2 * kPi / c.band.sectors;

        // results
        fs::create_directories(output / "Torque");
        std::ofstream torque = openCsv(output / "Torque" / "torque.csv");
        torque << "step,rotor_angle_deg,torque_Nm,torque_Nm_per_m,band_layer_min_Nm,band_layer_max_Nm" << (c.virtualWork ? ",puvw_torque_Nm" : "")
               << ",coenergy_J,energy_J,gap_rms_Br_T,converged,newton_iterations,cg_iterations,residual,seconds,step_splits\n";
        if (forces) table.open(output);
        std::ofstream flux, windings;
        if (!c.flux.empty() || !groups.empty()) {
            fs::create_directories(output / "FluxLinkage");
            if (!c.flux.empty()) {
                flux = openCsv(output / "FluxLinkage" / "flux_linkage.csv");
                flux << "step";
                for (const auto& e : c.flux) flux << ',' << e.name;
                flux << '\n';
            }
            if (!groups.empty()) {
                windings = openCsv(output / "FluxLinkage" / "winding_linkage.csv");
                windings << "step";
                for (int m : groups) windings << ",J_" << c.materials[size_t(m)].name << "_A_per_m2";
                for (int m : groups) windings << ",psi_" << c.materials[size_t(m)].name << "_Wb_m2";
                windings << '\n';
            }
        }
        if (c.fields) fs::create_directories(output / "Fields");
        // the prisms' numbers stay theirs while the rotor turns; so does the side of the band they are on
        CaseIronLoss ironLoss;
        std::vector<uint8_t> rotorTriangle;
        if (c.ironLoss) {
            const PrismMesh mesh(rotatedSection(sm, c.initialBandSteps), levels);
            const size_t T = mesh.sectionTriangles();
            std::vector<int> material(mesh.prisms());
            for (size_t p = 0; p < material.size(); ++p) material[p] = prismMaterial(mesh, p) ? faceMaterial[size_t(mesh.section.region[p % T])] : -1;
            for (const auto& v : sm.mesh.triangles)
                rotorTriangle.push_back(sm.rotorSide[size_t(v[0])] && sm.rotorSide[size_t(v[1])] && sm.rotorSide[size_t(v[2])]);
            std::vector<std::vector<int>> faceCopies(arr.faces.size());
            for (size_t f = 0; f < faceCopies.size(); ++f)
                for (const auto& m : copyMaterial) faceCopies[f].push_back(m[f]);
            ironLoss.open(c, material, [&](size_t p) {
                const auto& v = mesh.section.triangles[p % T];
                const P2 &a = mesh.section.nodes[size_t(v[0])], &b = mesh.section.nodes[size_t(v[1])], &d = mesh.section.nodes[size_t(v[2])];
                return .5 * std::abs((b[0] - a[0]) * (d[1] - a[1]) - (d[0] - a[0]) * (b[1] - a[1])) * (mesh.z[p / T + 1] - mesh.z[p / T]);
            }, log, copies, [&](size_t p) { return &faceCopies[size_t(mesh.section.region[p % T])]; });
        }
        // side linkage -> mean of int A_z dz over a material's coil sides
        const std::vector<int>& coilFaces = machine.coilFaces();
        bool allConverged = true;
        int solved = 0, convergedSteps = 0, splitSteps = 0, maxNewton = 0, maxCg = 0;
        double maxResidual = 0;
        for (int step = 0; step < c.totalSteps; ++step) {
            MachineState state;
            state.steps = c.initialBandSteps + step * c.bandStepsPerStep;
            for (int m : groups)
                state.phaseCurrentDensity.push_back(c.expressions.value(c.materials[size_t(m)].jz.empty() ? "0" : c.materials[size_t(m)].jz,
                                                                         {{"step", step}, {"rotor_angle", state.steps * dphi}, {"A", materialArea[size_t(m)]}},
                                                                         "materials." + c.materials[size_t(m)].name + ".jz"));
            if (sector) { // the copies' currents: the faces' times the sign of their sector
                const double jmax = std::accumulate(state.phaseCurrentDensity.begin(), state.phaseCurrentDensity.end(), 0.0,
                                                    [](double s, double j) { return std::max(s, std::abs(j)); });
                for (size_t f = 0; f < arr.faces.size(); ++f) {
                    const int a = faceMaterial[f];
                    if (a < 0 || groupOf[size_t(a)] < 0) continue;
                    for (int m = 1; m < copies; ++m) {
                        const int b = copyMaterial[size_t(m)][f];
                        if (b < 0 || groupOf[size_t(b)] < 0) continue;
                        const double ja = state.phaseCurrentDensity[size_t(groupOf[size_t(a)])], jb = state.phaseCurrentDensity[size_t(groupOf[size_t(b)])];
                        if (std::abs(jb - copySign(m) * ja) > 1e-9 * jmax && periodicIssues.insert("current" + c.materials[size_t(a)].name).second) {
                            std::ostringstream text;
                            text << "section.sector: the currents are not " << (c.sector.anti ? "anti-periodic" : "periodic") << " at step " << step << ": "
                                 << c.materials[size_t(a)].name << " carries " << ja << " A/m^2, its copy " << c.materials[size_t(b)].name << " in sector " << m
                                 << ' ' << jb;
                            report["warnings"].push_back(text.str());
                            log << "warning: " << text.str() << '\n';
                        }
                    }
                }
            }
            const MachineSolution r = machine.solve(state, c.warmStart);
            ++solved;
            convergedSteps += r.converged ? 1 : 0;
            splitSteps += r.splits > 0 ? 1 : 0;
            allConverged = allConverged && r.converged;
            maxNewton = std::max(maxNewton, r.newtonIterations);
            maxCg = std::max(maxCg, r.iterations);
            maxResidual = std::max(maxResidual, r.relativeResidual);
            const PrismMesh& mesh = machine.mesh();
            double br2 = 0, hz = 0;
            for (size_t l = 0; l < mesh.layers(); ++l) {
                br2 += r.torque.gapBrSquared[l] * (mesh.z[l + 1] - mesh.z[l]);
                hz += mesh.z[l + 1] - mesh.z[l];
            }
            const auto [lo, hi] = std::minmax_element(r.torque.perBandLayer.begin(), r.torque.perBandLayer.end());
            torque << step << ',' << r.angle * 180 / kPi << ',' << r.torque.total << ',' << r.torque.total / length << ',' << *lo << ',' << *hi;
            if (c.virtualWork) torque << ',' << r.virtualWork[0].torque[2];
            torque << ',' << r.coenergy << ',' << r.energy << ',' << std::sqrt(br2 / hz) << ',' << (r.converged ? 1 : 0) << ',' << r.newtonIterations << ','
                   << r.iterations << ',' << r.relativeResidual << ',' << r.seconds << ',' << r.splits << '\n'
                   << std::flush;
            if (forces) table.write(step, r.angle, r.bodyForces);
            if (ironLoss.records(step)) {
                // The rotor's flux density turned back with it. A sector model shows the rotor turned past its last whole
                // sector: the copy that is there has the field of the sector's own part, turned and, when anti-periodic,
                // reversed by the whole sectors.
                const int whole = sector ? int(std::floor(double(state.steps) / sm.steps)) : 0;
                const double turn = dphi * (state.steps - whole * (sector ? sm.steps : 0)), ca = std::cos(turn), sa = std::sin(turn);
                const double sign = sector && c.sector.anti && whole % 2 != 0 ? -1 : 1;
                const std::vector<Vec>& B = machine.field().B;
                const size_t T = mesh.sectionTriangles();
                ironLoss.record(step, [&](size_t p, Vec& b, Vec&) { // sheets stacked along z
                    b = B[p];
                    if (rotorTriangle[p % T]) b = {sign * (ca * b[0] + sa * b[1]), sign * (ca * b[1] - sa * b[0]), sign * b[2]};
                    return true;
                });
            }
            if (flux.is_open() || windings.is_open()) {
                std::vector<double> psiSum(c.materials.size(), 0), areaSum(c.materials.size(), 0), groupPsi(groups.size(), 0);
                // every coil side and (a sector) its copies: A_z there is the side's times the sign of their sector
                for (size_t k = 0; k < coilFaces.size(); ++k)
                    for (int cp = 0; cp < copies; ++cp) {
                        const int m = copyMaterial[size_t(cp)][size_t(coilFaces[k])];
                        if (m < 0) continue;
                        psiSum[size_t(m)] += copySign(cp) * r.sideLinkage[k];
                        areaSum[size_t(m)] += machine.faceArea()[size_t(coilFaces[k])];
                        if (groupOf[size_t(m)] >= 0) groupPsi[size_t(groupOf[size_t(m)])] += copySign(cp) * r.sideLinkage[k];
                    }
                auto mean = [&](const std::string& name) {
                    if (name.empty()) return 0.0;
                    const int m = c.material(name);
                    return areaSum[size_t(m)] > 0 ? psiSum[size_t(m)] / areaSum[size_t(m)] : 0.0;
                };
                if (flux.is_open()) {
                    flux << step;
                    for (const auto& e : c.flux) flux << ',' << mean(e.a) - mean(e.b);
                    flux << '\n' << std::flush;
                }
                if (windings.is_open()) {
                    windings << step;
                    for (double j : state.phaseCurrentDensity) windings << ',' << j;
                    for (double p : groupPsi) windings << ',' << p;
                    windings << '\n' << std::flush;
                }
            }
            if (c.fields && step % c.fieldEvery == 0) {
                const PrismResult& fld = machine.field();
                const size_t P = mesh.prisms(), T = mesh.sectionTriangles();
                const auto wants = [&](const char* a) { return c.fieldArrays.count(a) != 0; };
                const auto norms = [](const std::vector<Vec>& v) {
                    std::vector<double> n(v.size());
                    for (size_t p = 0; p < v.size(); ++p) n[p] = std::sqrt(v[p][0] * v[p][0] + v[p][1] * v[p][1] + v[p][2] * v[p][2]);
                    return n;
                };
                const std::vector<double> bmag = norms(fld.B);
                std::vector<double> mur(wants("mu_r") ? P : 0), hmag, material(P);
                for (size_t p = 0; p < P; ++p) {
                    const MachineMaterial* mm = prismMaterial(mesh, p);
                    material[p] = mm ? drawnMaterial(mesh.section.region[p % T], state.steps) : -1;
                    if (!mur.empty()) mur[p] = !fld.nu.empty() ? 1 / (kMu0 * fld.nu[p]) : mm ? mm->mur : 1.0;
                }
                const bool more = wants("H") || wants("A") || wants("J") || wants("M") || wants("energy_density");
                const QuasiStaticMachine::Fields more3 = more ? machine.fields() : QuasiStaticMachine::Fields{};
                if (wants("H")) hmag = norms(more3.H);
                std::vector<std::pair<std::string, const std::vector<Vec>*>> vectors{{"B", &fld.B}};
                std::vector<std::pair<std::string, const std::vector<double>*>> scalars{{"B_magnitude", &bmag}, {"material", &material}};
                if (wants("H")) {
                    vectors.push_back({"H", &more3.H});
                    scalars.push_back({"H_magnitude", &hmag});
                }
                if (wants("A")) vectors.push_back({"A", &more3.A});
                if (wants("J")) vectors.push_back({"J", &more3.J});
                if (wants("M")) vectors.push_back({"M", &more3.M});
                if (wants("mu_r")) scalars.push_back({"mu_r", &mur});
                if (wants("energy_density")) scalars.push_back({"energy_density", &more3.energyDensity});
                char name[32];
                std::snprintf(name, sizeof name, "step_%04d.vtu", step);
                writePrismVtu(output / "Fields" / name, mesh, vectors, scalars);
            }
            log << "step " << step + 1 << "/" << c.totalSteps << ": rotor " << r.angle * 180 / kPi << " deg, torque " << r.torque.total << " N*m ("
                << r.torque.total / length << " N*m/m)" << (r.converged ? "" : " NOT converged")
                << (r.splits > 0 ? ", step halved " + std::to_string(r.splits) + "x" : "") << ", "
                << (nonlinear ? "Newton " + std::to_string(r.newtonIterations) + ", " : "")
                << "CG " << r.iterations << ", " << r.seconds << " s\n";
        }
        ironLoss.finish(output, report, log, [&](const fs::path& file, const CaseIronLoss::Densities& densities) {
            const PrismMesh mesh(rotatedSection(sm, c.initialBandSteps), levels);
            std::vector<double> material(mesh.prisms());
            for (size_t p = 0; p < material.size(); ++p) material[p] = prismMaterial(mesh, p) ? drawnMaterial(mesh.section.region[p % mesh.sectionTriangles()], c.initialBandSteps) : -1;
            auto scalars = densities;
            scalars.push_back({"material", &material});
            writePrismVtu(file, mesh, {}, scalars);
        });
        report["mesh"]["layers"] = machine.mesh().layers();
        report["mesh"]["prisms"] = machine.mesh().prisms();
        report["mesh"]["edges"] = machine.mesh().edges();
        report["solver"] = {{"nonlinear", nonlinear},      {"converged", allConverged}, {"max_newton_iterations", maxNewton},
                            {"max_cg_iterations", maxCg}, {"max_residual", maxResidual}};
        if (forces) report["forces"] = table.report();
        report["steps"] = {{"total", c.totalSteps},
                           {"solved", solved},
                           {"converged", convergedSteps},
                           {"split", splitSteps},
                           {"band_steps_per_step", c.bandStepsPerStep},
                           {"initial_angle_deg", c.initialBandSteps * dphi * 180 / kPi},
                           {"step_angle_deg", c.bandStepsPerStep * dphi * 180 / kPi},
                           {"details", "Torque/torque.csv"}};
        log << "done in " << since() << " s" << (allConverged ? "" : " (some steps did not converge)") << '\n';
        return allConverged ? finish("ok", 0, "") : finish("not_converged", 2, "");
    } catch (const std::exception& e) {
        log << "error: " << e.what() << '\n';
        return finish("error", 1, e.what());
    }
}
} // namespace omfdm::d3
