#include "case_loss.h"
#include <algorithm>
#include <cmath>
#include <map>
#include <ostream>

namespace omfdm::d3 {
namespace {
double dot(const Vec& a, const Vec& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
Vec minus(const Vec& a, const Vec& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
Vec cross(const Vec& a, const Vec& b) { return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; }
} // namespace

double CaseIronLoss::memoryGB(const MachineCase& c, const std::vector<int>& material) {
    if (!c.ironLoss) return 0;
    size_t points = 0;
    for (int m : material) points += m >= 0 && c.materials[size_t(m)].loss ? 1 : 0;
    return IronLossRecord::bytes(*c.ironLoss, points, 3) / 1073741824.0;
}

void CaseIronLoss::open(const MachineCase& c, const std::vector<int>& material, const std::function<double(size_t)>& volume, std::ostream& log, int sectors,
                        const Copies& copies) {
    if (!c.ironLoss) return;
    sectors_ = sectors;
    std::vector<IronLossLaw> laws;
    std::vector<int> lawOf(c.materials.size(), -1);
    for (size_t m = 0; m < c.materials.size(); ++m)
        if (c.materials[m].loss) {
            lawOf[m] = int(laws.size());
            laws.push_back(*c.materials[m].loss);
        }
    materials_ = laws.size();
    elements_ = material.size();
    std::map<std::vector<int>, int> partOf; // the laws of the copies -> the part's own law in the record
    // a copy without coefficients (checkCopies warns) counts as the part itself
    const auto lawAt = [&](size_t e) {
        const int own = lawOf[size_t(material[e])];
        const std::vector<int>* list = copies ? copies(e) : nullptr;
        if (!list) return own;
        std::vector<int> of{own};
        for (size_t m = 1; m < list->size(); ++m) {
            const int copy = (*list)[m] < 0 ? -1 : lawOf[size_t((*list)[m])];
            of.push_back(copy < 0 ? own : copy);
        }
        if (std::all_of(of.begin(), of.end(), [&](int l) { return l == own; })) return own;
        const auto [it, added] = partOf.emplace(of, int(laws.size()));
        if (added) {
            laws.push_back(IronLossLaw(laws[size_t(own)]));
            parts_.push_back(of);
        }
        return it->second;
    };
    std::vector<int> law;
    std::vector<double> measure;
    for (size_t e = 0; e < material.size(); ++e) {
        if (material[e] < 0 || lawOf[size_t(material[e])] < 0) continue;
        const double kf = c.materials[size_t(material[e])].stackingFactor;
        element_.push_back(e);
        stacking_.push_back(kf);
        law.push_back(lawAt(e));
        measure.push_back(kf * volume(e));
    }
    log << "iron loss: " << element_.size() << " elements over " << c.ironLoss->steps << " steps\n";
    record_ = std::make_unique<IronLossRecord>(*c.ironLoss, std::move(laws), std::move(law), std::move(measure), 3);
}

void CaseIronLoss::record(int step, const Field& field) {
    if (!records(step)) return;
#pragma omp parallel for schedule(static)
    for (std::int64_t p = 0; p < std::int64_t(element_.size()); ++p) {
        Vec b{0, 0, 0}, normal{0, 0, 1};
        if (!field(element_[size_t(p)], b, normal)) continue;
        if (const double kf = stacking_[size_t(p)]; kf < 1) {
            const double across = dot(b, normal);
            for (size_t i = 0; i < 3; ++i) b[i] = (b[i] - across * normal[i]) / kf + across * normal[i];
        }
        record_->set(step, size_t(p), b.data());
    }
}

void CaseIronLoss::wholeMachine(IronLossResult& result) const {
    result.multiply(sectors_);
    if (parts_.empty()) return;
    const auto valid = [](const IronLossResult::Row& r) { return r.measure - r.leftOutMeasure; };
    // harmonics' amplitudes: the sums of volume times their squares while the parts are added
    for (size_t l = 0; l < result.rows.size(); ++l)
        for (auto& h : result.harmonics[l]) h.amplitude *= h.amplitude * valid(result.rows[l]);
    for (size_t k = 0; k < parts_.size(); ++k) {
        const IronLossResult::Row& from = result.rows[materials_ + k];
        const auto& harmonics = result.harmonics[materials_ + k];
        const double share = 1. / double(parts_[k].size()); // the row is all copies'
        for (const int l : parts_[k]) {
            IronLossResult::Row& to = result.rows[size_t(l)];
            to.measure += share * from.measure;
            to.leftOutMeasure += share * from.leftOutMeasure;
            to.hysteresis += share * from.hysteresis;
            to.eddy += share * from.eddy;
            to.maxDensity = std::max(to.maxDensity, from.maxDensity);
            for (size_t n = 0; n < harmonics.size(); ++n) {
                auto& h = result.harmonics[size_t(l)][n];
                h.hysteresis += share * harmonics[n].hysteresis;
                h.eddy += share * harmonics[n].eddy;
                h.amplitude += share * harmonics[n].amplitude;
            }
        }
        // the elements are the model's: those of the material they are meshed as
        IronLossResult::Row& own = result.rows[size_t(parts_[k][0])];
        own.points += from.points;
        own.leftOut += from.leftOut;
    }
    result.rows.resize(materials_);
    result.harmonics.resize(materials_);
    for (size_t l = 0; l < materials_; ++l) {
        const IronLossResult::Row& row = result.rows[l];
        for (auto& h : result.harmonics[l]) h.amplitude = valid(row) > 0 ? std::sqrt(h.amplitude / valid(row)) : 0;
        // a material that the model holds as a copy only, or only in parts with other copies
        if (row.measure > 0) {
            const std::string none = "iron loss: the model has no part of the material " + row.material;
            result.warnings.erase(std::remove(result.warnings.begin(), result.warnings.end(), none), result.warnings.end());
        }
    }
}

void CaseIronLoss::finish(const fs::path& output, Json& report, std::ostream& log,
                          const std::function<void(const fs::path& file, const Densities&)>& writeDensity) {
    if (!record_) return;
    IronLossResult result = omfdm::ironLoss(*record_);
    wholeMachine(result);
    const fs::path folder = output / "IronLoss";
    writeIronLoss(folder, *record_, result, false);
    std::vector<double> hysteresis(elements_, 0.0), eddy(elements_, 0.0), total(elements_, 0.0);
    for (size_t p = 0; p < element_.size(); ++p) {
        // per volume of the part, as drawn: the sheets are kf of it
        hysteresis[element_[p]] = stacking_[p] * result.hysteresisDensity[p];
        eddy[element_[p]] = stacking_[p] * result.eddyDensity[p];
        total[element_[p]] = hysteresis[element_[p]] + eddy[element_[p]];
    }
    writeDensity(folder / "density.vtu", {{"loss_density", &total}, {"hysteresis_density", &hysteresis}, {"eddy_density", &eddy}});
    const IronLossResult::Row sum = result.sum();
    Json materials = Json::array();
    for (const auto& r : result.rows) materials.push_back({{"material", r.material}, {"hysteresis_W", r.hysteresis}, {"eddy_W", r.eddy}, {"total_W", r.total()}});
    report["iron_loss"] = {{"period_s", record_->settings().period}, {"steps", record_->settings().steps}, {"hysteresis_W", sum.hysteresis}, {"eddy_W", sum.eddy},
                           {"total_W", sum.total()},                 {"materials", materials},             {"details", "IronLoss/iron_loss.json"}};
    log << ironLossText(*record_, result, false);
    for (const std::string& w : result.warnings) {
        log << "warning: " << w << '\n';
        report["warnings"].push_back(w);
    }
}

TetFluxSampler::TetFluxSampler(const TetMesh& mesh, const std::vector<int>& material, const std::vector<uint8_t>& wanted, const std::vector<Vec>& B)
    : mesh_(mesh), material_(material), slot_(wanted.size(), -1) {
    for (size_t m = 0; m < wanted.size(); ++m)
        if (wanted[m]) slot_[m] = int(slots_++);
    const auto slot = [&](size_t t) { return material_[t] < 0 ? -1 : slot_[size_t(material_[t])]; };
    mean_.assign(mesh.nodes.size() * slots_, {0, 0, 0, 0});
    lo_ = {INFINITY, INFINITY, INFINITY};
    hi_ = {-INFINITY, -INFINITY, -INFINITY};
    size_t count = 0;
    double size = 0; // the tetrahedra's boxes, for the cells
    const auto box = [&](size_t t, Vec& lo, Vec& hi) {
        lo = hi = mesh_.nodes[size_t(mesh_.tets[t][0])];
        for (int v : mesh_.tets[t])
            for (size_t i = 0; i < 3; ++i) {
                lo[i] = std::min(lo[i], mesh_.nodes[size_t(v)][i]);
                hi[i] = std::max(hi[i], mesh_.nodes[size_t(v)][i]);
            }
    };
    for (size_t t = 0; t < mesh.tetrahedra(); ++t) {
        const int s = slot(t);
        if (s < 0) continue;
        const double volume = mesh.volume(t);
        for (int v : mesh.tets[t]) {
            auto& m = mean_[size_t(v) * slots_ + size_t(s)];
            for (size_t i = 0; i < 3; ++i) m[i] += volume * B[t][i];
            m[3] += volume;
        }
        Vec a, b;
        box(t, a, b);
        for (size_t i = 0; i < 3; ++i) {
            lo_[i] = std::min(lo_[i], a[i]);
            hi_[i] = std::max(hi_[i], b[i]);
            size += (b[i] - a[i]) / 3;
        }
        ++count;
    }
    for (auto& m : mean_)
        if (m[3] > 0) m = {m[0] / m[3], m[1] / m[3], m[2] / m[3], 1};
    if (count == 0) return;
    // cells of about a tetrahedron, not more of them than a few per tetrahedron
    cell_ = size / double(count);
    const double cells = (hi_[0] - lo_[0]) * (hi_[1] - lo_[1]) * (hi_[2] - lo_[2]) / (cell_ * cell_ * cell_), most = 4.0 * double(count) + 64;
    if (cells > most) cell_ *= std::cbrt(cells / most);
    for (size_t i = 0; i < 3; ++i) n_[i] = std::max(1, int(std::ceil((hi_[i] - lo_[i]) / cell_)));
    const auto cellOf = [&](double x, size_t i) { return std::clamp(int(std::floor((x - lo_[i]) / cell_)), 0, n_[i] - 1); };
    const auto each = [&](size_t t, const auto& visit) {
        Vec a, b;
        box(t, a, b);
        for (int k = cellOf(a[2], 2); k <= cellOf(b[2], 2); ++k)
            for (int j = cellOf(a[1], 1); j <= cellOf(b[1], 1); ++j)
                for (int i = cellOf(a[0], 0); i <= cellOf(b[0], 0); ++i) visit((size_t(k) * size_t(n_[1]) + size_t(j)) * size_t(n_[0]) + size_t(i));
    };
    start_.assign(size_t(n_[0]) * size_t(n_[1]) * size_t(n_[2]) + 1, 0);
    for (size_t t = 0; t < mesh.tetrahedra(); ++t)
        if (slot(t) >= 0) each(t, [&](size_t cell) { ++start_[cell + 1]; });
    for (size_t cell = 1; cell < start_.size(); ++cell) start_[cell] += start_[cell - 1];
    list_.resize(size_t(start_.back()));
    std::vector<int> next(start_.begin(), start_.end() - 1);
    for (size_t t = 0; t < mesh.tetrahedra(); ++t)
        if (slot(t) >= 0) each(t, [&](size_t cell) { list_[size_t(next[cell]++)] = int(t); });
}

bool TetFluxSampler::at(const Vec& x, int material, Vec& b) const {
    const int slot = material < 0 ? -1 : slot_[size_t(material)];
    if (slot < 0 || list_.empty()) return false;
    std::array<int, 3> at;
    for (size_t i = 0; i < 3; ++i) {
        const double u = (x[i] - lo_[i]) / cell_;
        if (!(u > -2 && u < n_[i] + 2)) return false;
        at[i] = std::clamp(int(std::floor(u)), 0, n_[i] - 1);
    }
    // the tetrahedron that holds x, else the one it is least outside of, by the barycentric coordinates
    std::array<double, 4> weight{};
    double best = -INFINITY;
    int found = -1;
    const auto look = [&](int i, int j, int k) {
        const size_t cell = (size_t(k) * size_t(n_[1]) + size_t(j)) * size_t(n_[0]) + size_t(i);
        for (int q = start_[cell]; q < start_[cell + 1]; ++q) {
            const int t = list_[size_t(q)];
            if (material_[size_t(t)] != material) continue;
            const auto& v = mesh_.tets[size_t(t)];
            const Vec &p0 = mesh_.nodes[size_t(v[0])], e1 = minus(mesh_.nodes[size_t(v[1])], p0), e2 = minus(mesh_.nodes[size_t(v[2])], p0),
                      e3 = minus(mesh_.nodes[size_t(v[3])], p0), r = minus(x, p0);
            const double d = dot(e1, cross(e2, e3));
            if (!(d > 0)) continue;
            std::array<double, 4> w;
            w[1] = dot(r, cross(e2, e3)) / d;
            w[2] = dot(e1, cross(r, e3)) / d;
            w[3] = dot(e1, cross(e2, r)) / d;
            w[0] = 1 - w[1] - w[2] - w[3];
            const double worst = *std::min_element(w.begin(), w.end());
            if (worst > best) {
                best = worst;
                weight = w;
                found = t;
            }
        }
    };
    look(at[0], at[1], at[2]);
    if (best < -1e-9)
        for (int k = std::max(0, at[2] - 1); k <= std::min(n_[2] - 1, at[2] + 1); ++k)
            for (int j = std::max(0, at[1] - 1); j <= std::min(n_[1] - 1, at[1] + 1); ++j)
                for (int i = std::max(0, at[0] - 1); i <= std::min(n_[0] - 1, at[0] + 1); ++i)
                    if (i != at[0] || j != at[1] || k != at[2]) look(i, j, k);
    if (found < 0) return false;
    double sum = 0;
    b = {0, 0, 0};
    for (size_t k = 0; k < 4; ++k) {
        const double w = std::max(0.0, weight[k]);
        const auto& m = mean_[size_t(mesh_.tets[size_t(found)][k]) * slots_ + size_t(slot)];
        for (size_t i = 0; i < 3; ++i) b[i] += w * m[i];
        sum += w;
    }
    for (double& v : b) v /= sum;
    return true;
}
} // namespace omfdm::d3
