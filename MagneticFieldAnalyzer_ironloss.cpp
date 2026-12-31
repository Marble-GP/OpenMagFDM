// Iron loss of a transient analysis (IronLoss.h): the configuration, the flux
// density of the lossy pixels in the frame that moves with their material, and
// the result files. The FEM engine records and writes through the same code.
#include "MagneticFieldAnalyzer.h"
#include "IronLoss.h"

#include <iostream>
#include <set>

struct omfdm::IronLossGrid {
    IronLossRecord record;
    std::vector<int> point; // per grid point (row j, column i) of the first step: its point in the record, or -1
};

namespace {
void onlyKeys(const YAML::Node& node, const std::string& at, const std::set<std::string>& known) {
    if (!node.IsMap()) throw std::runtime_error(at + ": a block with keys is needed");
    for (const auto& entry : node) {
        const std::string key = entry.first.as<std::string>();
        if (known.count(key)) continue;
        std::string list;
        for (const auto& k : known) list += (list.empty() ? "" : ", ") + k;
        throw std::runtime_error(at + ": unknown key " + key + " (known: " + list + ")");
    }
}
} // namespace

MagneticFieldAnalyzer::SlideOrigins MagneticFieldAnalyzer::slideOrigins() const {
    const bool is_polar = coordinate_system == "polar", theta_on_rows = r_orientation == "horizontal";
    auto antiperiodic = [](const BoundaryCondition& lo, const BoundaryCondition& hi) {
        return lo.type == "periodic" && hi.type == "periodic" && (lo.value < 0.0 || hi.value < 0.0);
    };
    const bool anti_theta = is_polar && antiperiodic(bc_theta_min, bc_theta_max);
    SlideOrigins o{slide_shift_map, slide_sign_map, image.rows, image.cols};
    o.anti_rows = is_polar ? (anti_theta && theta_on_rows) : antiperiodic(bc_bottom, bc_top);
    o.anti_cols = is_polar ? (anti_theta && !theta_on_rows) : antiperiodic(bc_left, bc_right);
    o.moved = slide_shift_map.rows == image.rows && slide_shift_map.cols == image.cols;
    o.has_signs = slide_sign_map.rows == image.rows && slide_sign_map.cols == image.cols;
    return o;
}

void MagneticFieldAnalyzer::beginIronLoss() {
    iron_loss_grid_.reset();
    std::vector<omfdm::IronLossLaw> laws;
    std::map<std::string, int> law_of;
    if (config["materials"]) {
        for (const auto& entry : config["materials"]) {
            const YAML::Node material = withMaterialPreset(entry.second); // the coefficients may stand in the preset
            const YAML::Node loss = material.IsMap() ? material["iron_loss"] : YAML::Node(YAML::NodeType::Undefined);
            if (!loss || loss.IsNull()) continue;
            const std::string name = entry.first.as<std::string>(), at = "materials." + name + ".iron_loss";
            onlyKeys(loss, at, {"c1", "c2", "k", "unit", "density"});
            for (const char* key : {"c1", "c2", "k"})
                if (!loss[key]) throw std::runtime_error(at + ": c1, c2 and k are needed (" + key + " is missing)");
            law_of[name] = static_cast<int>(laws.size());
            laws.push_back(omfdm::ironLossLaw(name, requireScalarAsDouble(loss["c1"], 0.0, at + ".c1"),
                                              requireScalarAsDouble(loss["c2"], 0.0, at + ".c2"),
                                              requireScalarAsDouble(loss["k"], 0.0, at + ".k"),
                                              loss["unit"] ? loss["unit"].as<std::string>() : std::string("W/m3"),
                                              requireScalarAsDouble(loss["density"], 0.0, at + ".density")));
        }
    }
    const YAML::Node block = config["iron_loss"];
    if (!block || block.IsNull()) {
        if (!laws.empty())
            std::cout << "Iron loss: not calculated; it needs the block iron_loss with the period of the field" << std::endl;
        return;
    }
    onlyKeys(block, "iron_loss", {"period", "steps", "max_harmonic"});
    if (!transient_config.enabled) {
        std::cout << "[WARNING] iron_loss: not calculated; it needs a transient analysis over one period (transient.enabled)" << std::endl;
        return;
    }
    if (laws.empty())
        throw std::runtime_error("iron_loss: no material has coefficients (materials.<name>.iron_loss with c1, c2 and k)");
    omfdm::IronLossSettings settings;
    settings.totalSteps = transient_config.total_steps;
    settings.period = requireScalarAsDouble(block["period"], 0.0, "iron_loss.period");
    settings.steps = static_cast<int>(std::lround(requireScalarAsDouble(block["steps"], settings.totalSteps, "iron_loss.steps")));
    settings.maxHarmonic = static_cast<int>(std::lround(requireScalarAsDouble(block["max_harmonic"], 0.0, "iron_loss.max_harmonic")));
    omfdm::checkIronLoss(settings);

    cv::Mat grid_image;
    cv::flip(image, grid_image, 0);
    const int H = grid_image.rows, W = grid_image.cols;
    std::vector<int> point(static_cast<size_t>(H) * W, -1), law;
    std::vector<double> area;
    std::unordered_map<int, int> law_of_colour;
    for (const auto& [rgb, material] : rgb_to_material) {
        const auto it = law_of.find(material.name);
        if (it != law_of.end()) law_of_colour[rgb] = it->second;
    }
    const bool is_polar = coordinate_system == "polar", r_on_columns = r_orientation == "horizontal";
    // The pixels at the ends of an axis have their centres on the sides of the
    // model: the half beyond is no part of it, except where the sides are periodic.
    auto share = [](const BoundaryCondition& lo, const BoundaryCondition& hi, int k, int n) {
        const bool seam = lo.type == "periodic" && hi.type == "periodic";
        return !seam && (k == 0 || k == n - 1) ? 0.5 : 1.0;
    };
    for (int j = 0; j < H; ++j) {
        for (int i = 0; i < W; ++i) {
            const cv::Vec3b pixel = grid_image.at<cv::Vec3b>(j, i);
            const auto it = law_of_colour.find((pixel[0] << 16) | (pixel[1] << 8) | pixel[2]);
            if (it == law_of_colour.end()) continue;
            point[static_cast<size_t>(j) * W + i] = static_cast<int>(law.size());
            law.push_back(it->second);
            if (!is_polar) {
                area.push_back(share(bc_left, bc_right, i, W) * share(bc_bottom, bc_top, j, H) * dx * dy);
                continue;
            }
            const int ir = r_on_columns ? i : j, it_theta = r_on_columns ? j : i;
            const double inner = r_start + std::max(0.0, ir - 0.5) * dr, outer = r_start + std::min(nr - 1.0, ir + 0.5) * dr;
            area.push_back(share(bc_theta_min, bc_theta_max, it_theta, r_on_columns ? H : W) * 0.5 * (outer * outer - inner * inner) * dtheta);
        }
    }
    std::cout << "Iron loss: " << law.size() << " pixels over " << settings.steps << " steps, "
              << omfdm::IronLossRecord::bytes(settings, law.size(), 2) / 1e6 << " MB" << std::endl;
    iron_loss_grid_ = std::make_shared<omfdm::IronLossGrid>(
        omfdm::IronLossGrid{omfdm::IronLossRecord(settings, laws, std::move(law), std::move(area), 2), std::move(point)});
}

std::vector<std::string> MagneticFieldAnalyzer::ironLossMaterials() const {
    std::vector<std::string> names;
    if (iron_loss_grid_)
        for (const omfdm::IronLossLaw& law : iron_loss_grid_->record.laws()) names.push_back(law.material);
    return names;
}

void MagneticFieldAnalyzer::recordIronLoss(int step, const IronLossField& field) {
    if (!iron_loss_grid_ || !iron_loss_grid_->record.records(step)) return;
    omfdm::IronLossGrid& grid = *iron_loss_grid_;
    cv::Mat grid_image;
    cv::flip(image, grid_image, 0);
    const int H = grid_image.rows, W = grid_image.cols;
    std::unordered_map<int, int> law_of_colour;
    for (const auto& [rgb, material] : rgb_to_material)
        for (size_t l = 0; l < grid.record.laws().size(); ++l)
            if (grid.record.laws()[l].material == material.name) law_of_colour[rgb] = static_cast<int>(l);
    const SlideOrigins origins = slideOrigins();
    #pragma omp parallel for schedule(dynamic, 8)
    for (int j = 0; j < H; ++j) {
        for (int i = 0; i < W; ++i) {
            const cv::Vec3b pixel = grid_image.at<cv::Vec3b>(j, i);
            const auto it = law_of_colour.find((pixel[0] << 16) | (pixel[1] << 8) | pixel[2]);
            if (it == law_of_colour.end()) continue;
            int j0 = j, i0 = i;
            const bool reversed = origins.find(j, i, j0, i0);
            const int p = grid.point[static_cast<size_t>(j0) * W + i0];
            // A pixel of a slide's vacated or covered place holds no content of the first step.
            if (p < 0 || grid.record.law(static_cast<size_t>(p)) != it->second) continue;
            double b[2] = {0.0, 0.0};
            if (!field(j, i, it->second, b)) continue;
            if (reversed) { b[0] = -b[0]; b[1] = -b[1]; }
            grid.record.set(step, static_cast<size_t>(p), b);
        }
    }
}

void MagneticFieldAnalyzer::recordIronLoss(int step) {
    if (!iron_loss_grid_ || !iron_loss_grid_->record.records(step)) return;
    const bool is_polar = coordinate_system == "polar";
    if (current_field_step != step) {
        if (is_polar) calculateMagneticFieldPolar();
        else calculateMagneticField();
        current_field_step = step;
    }
    // Br, Btheta turn with the material of a polar slide by themselves.
    const Eigen::MatrixXd &first = is_polar ? Br : Bx, &second = is_polar ? Btheta : By;
    recordIronLoss(step, [&](int j, int i, int, double* b) {
        b[0] = first(j, i);
        b[1] = second(j, i);
        return true;
    });
}

void MagneticFieldAnalyzer::finishIronLoss(const std::string& output_dir) {
    if (!iron_loss_grid_) return;
    const omfdm::IronLossGrid& grid = *iron_loss_grid_;
    const omfdm::IronLossResult result = omfdm::ironLoss(grid.record);
    const std::filesystem::path folder = std::filesystem::path(output_dir) / "IronLoss";
    omfdm::writeIronLoss(folder, grid.record, result, true);
    // the parts where they are in the first step
    Eigen::MatrixXd density = Eigen::MatrixXd::Zero(image.rows, image.cols);
    for (int j = 0; j < image.rows; ++j)
        for (int i = 0; i < image.cols; ++i) {
            const int p = grid.point[static_cast<size_t>(j) * image.cols + i];
            if (p >= 0) density(j, i) = static_cast<double>(result.hysteresisDensity[p]) + result.eddyDensity[p];
        }
    ExportConfig options = export_config;
    options.async = false;
    writeMatrix(density, (folder / "density").string(), options);
    std::cout << '\n' << omfdm::ironLossText(grid.record, result, true);
    for (const std::string& warning : result.warnings) std::cout << "[WARNING] " << warning << '\n';
    std::cout << std::flush;
}
