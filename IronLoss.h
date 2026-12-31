#pragma once
// Iron loss of a transient analysis from Steinmetz coefficients, shared by the
// 2D solvers (FDM, FEM) and the 3D solver.
//
// The last `steps` steps of the run are one period T of the field. At every
// point of a material with coefficients the flux density over that period,
// taken in the frame that moves with the material, is split into harmonics
// n = 1, 2, ... of the frequency f_n = n / T, and the loss density is
//
//   p = sum_n c1 f_n (Ba^k + Bb^k) + c2 f_n^2 (Ba^2 + Bb^2)   [W/m^3]
//
// Ba, Bb: the half axes [T] of the ellipse that the n-th harmonic of the flux
// density vector describes. A field along one line has Bb = 0 and gives
// c1 f B^k + c2 (f B)^2; a field that turns at a constant strength has
// Ba = Bb and gives twice that. The mean over the period has no loss.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <new>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace omfdm {

struct IronLossLaw {
    std::string material;
    // for frequencies in Hz and flux densities in T, giving W/m^3
    double c1 = 0, c2 = 0, k = 2;
};

struct IronLossSettings {
    double period = 0;   // T [s]
    int steps = 0;       // steps in one period: the last ones of the run
    int totalSteps = 0;  // steps of the run
    int maxHarmonic = 0; // 0: every harmonic that the steps resolve
    int harmonics() const { return maxHarmonic > 0 ? std::min(maxHarmonic, steps / 2) : steps / 2; }
    int firstStep() const { return totalSteps - steps; } // counted from 0
    // the first and the last step of the period as the results number them: from 1 in 2D, from 0 in 3D
    std::array<int, 2> numbers(bool twoD) const { return {firstStep() + (twoD ? 1 : 0), totalSteps - (twoD ? 0 : 1)}; }
};

inline void checkIronLoss(const IronLossSettings& s) {
    if (!(s.period > 0) || !std::isfinite(s.period))
        throw std::runtime_error("iron_loss.period: the period of the field in seconds is needed, above 0");
    if (s.steps < 3) throw std::runtime_error("iron_loss.steps: at least 3 steps per period are needed, not " + std::to_string(s.steps));
    if (s.steps > s.totalSteps)
        throw std::runtime_error("iron_loss.steps: one period has " + std::to_string(s.steps) + " steps, but transient.total_steps is " +
                                 std::to_string(s.totalSteps));
    if (s.maxHarmonic < 0) throw std::runtime_error("iron_loss.max_harmonic: a number of 1 or more is needed");
}

// The coefficients of a material as configured: `unit` W/m3, or W/kg with the density [kg/m^3].
inline IronLossLaw ironLossLaw(const std::string& material, double c1, double c2, double k, const std::string& unit, double density) {
    const std::string at = "materials." + material + ".iron_loss";
    if (!(c1 >= 0) || !(c2 >= 0) || !std::isfinite(c1) || !std::isfinite(c2)) throw std::runtime_error(at + ": c1 and c2 must be 0 or more");
    if (!(k > 0) || !std::isfinite(k)) throw std::runtime_error(at + ".k: the exponent must be above 0");
    double scale = 1;
    if (unit == "W/kg") {
        if (!(density > 0) || !std::isfinite(density)) throw std::runtime_error(at + ".density: the density in kg/m3 is needed with unit: W/kg");
        scale = density;
    } else if (unit != "W/m3") {
        throw std::runtime_error(at + ".unit: W/m3 or W/kg, not " + unit);
    }
    return {material, c1 * scale, c2 * scale, k};
}

// The flux density of the points with a loss over one period. Different steps
// may be written from different threads at the same time.
class IronLossRecord {
public:
    // law: per point its entry of `laws`; measure: its area [m^2] or volume [m^3]
    IronLossRecord(const IronLossSettings& settings, std::vector<IronLossLaw> laws, std::vector<int> law, std::vector<double> measure, int components)
        : settings_(settings), laws_(std::move(laws)), law_(std::move(law)), measure_(std::move(measure)), components_(components) {
        checkIronLoss(settings_);
        try {
            values_.assign(size_t(settings_.steps) * law_.size() * size_t(components_), kMissing);
        } catch (const std::bad_alloc&) {
            throw std::runtime_error("iron_loss: not enough memory for the flux density of " + std::to_string(law_.size()) + " points over " +
                                     std::to_string(settings_.steps) + " steps (" + std::to_string(size_t(bytes(settings_, law_.size(), components_) / 1e6)) +
                                     " MB); use fewer steps per period or a coarser model");
        }
    }
    static double bytes(const IronLossSettings& s, size_t points, int components) {
        return double(s.steps) * double(points) * components * sizeof(float);
    }

    const IronLossSettings& settings() const { return settings_; }
    const std::vector<IronLossLaw>& laws() const { return laws_; }
    size_t points() const { return law_.size(); }
    int law(size_t point) const { return law_[point]; }
    double measure(size_t point) const { return measure_[point]; }
    int components() const { return components_; }
    // whether step (counted from 0) lies in the period
    bool records(int step) const { return step >= settings_.firstStep() && step < settings_.totalSteps; }

    // b: the components of the flux density in the material's own frame
    void set(int step, size_t point, const double* b) {
        float* v = values_.data() + offset(step - settings_.firstStep(), point);
        for (int c = 0; c < components_; ++c) v[c] = std::abs(b[c]) < kMissing / 2 ? float(b[c]) : kMissing;
    }
    // the values of the m-th step of the period; false when the step has none (a point outside the model)
    bool get(int m, size_t point, double* b) const {
        const float* v = values_.data() + offset(m, point);
        for (int c = 0; c < components_; ++c) {
            if (v[c] >= kMissing / 2) return false;
            b[c] = v[c];
        }
        return true;
    }

private:
    // Not a NaN: the 2D solver is built with options that ignore them.
    static constexpr float kMissing = 1e30f;
    size_t offset(int m, size_t point) const { return (size_t(m) * law_.size() + point) * size_t(components_); }

    IronLossSettings settings_;
    std::vector<IronLossLaw> laws_;
    std::vector<int> law_;
    std::vector<double> measure_;
    int components_;
    std::vector<float> values_;
};

// Discrete Fourier transform of any length: X_n = sum_m x_m exp(-2 pi i n m / N).
class IronLossFourier {
public:
    struct Complex {
        double re = 0, im = 0;
    };
    explicit IronLossFourier(int n) : n_(n), root_(static_cast<size_t>(n)) {
        const double turn = -2 * 3.14159265358979323846 / n;
        for (int k = 0; k < n; ++k) root_[size_t(k)] = {std::cos(turn * k), std::sin(turn * k)};
        int rest = n;
        for (int p = 2; rest > 1; ++p)
            for (; rest % p == 0; rest /= p) factors_.push_back(p);
    }
    int length() const { return n_; }
    // scratch: any vector, kept between calls
    void operator()(const Complex* in, Complex* out, std::vector<Complex>& scratch) const {
        scratch.resize(factors_.empty() ? 1 : size_t(factors_.back()));
        run(in, out, n_, 1, 0, scratch.data());
    }

private:
    static Complex times(const Complex& a, const Complex& b) { return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re}; }
    void run(const Complex* in, Complex* out, int n, int stride, size_t factor, Complex* t) const {
        if (n == 1) {
            out[0] = in[0];
            return;
        }
        const int p = factors_[factor], m = n / p;
        for (int q = 0; q < p; ++q) run(in + std::ptrdiff_t(q) * stride, out + std::ptrdiff_t(q) * m, m, stride * p, factor + 1, t);
        for (int k = 0; k < m; ++k) {
            for (int q = 0; q < p; ++q) t[q] = times(out[q * m + k], root_[size_t(q) * size_t(k) * size_t(stride)]);
            for (int r = 0; r < p; ++r) {
                Complex sum = t[0];
                for (int q = 1; q < p; ++q) {
                    const Complex x = times(t[q], root_[(size_t(q) * size_t(r) % size_t(p)) * size_t(m) * size_t(stride)]);
                    sum.re += x.re;
                    sum.im += x.im;
                }
                out[r * m + k] = sum;
            }
        }
    }
    int n_;
    std::vector<Complex> root_;
    std::vector<int> factors_;
};

struct IronLossResult {
    struct Row {
        std::string material;
        double measure = 0;                // area [m^2] or volume [m^3] of the points
        double hysteresis = 0, eddy = 0;   // [W/m] or [W]
        double maxDensity = 0;             // [W/m^3]
        size_t points = 0, leftOut = 0;    // leftOut: points that left the model during the period
        double leftOutMeasure = 0;
        double total() const { return hysteresis + eddy; }
        double meanDensity() const { return measure > leftOutMeasure ? total() / (measure - leftOutMeasure) : 0; }
    };
    struct Harmonic {
        double hysteresis = 0, eddy = 0; // [W/m] or [W]
        double amplitude = 0;            // sqrt of the mean of Ba^2 + Bb^2 over the material [T]
    };
    std::vector<Row> rows;                        // per law
    std::vector<std::vector<Harmonic>> harmonics; // per law, then per harmonic from 1
    std::vector<float> hysteresisDensity, eddyDensity; // per point [W/m^3]; 0 for one that left the model
    // The change of the field from the period's last step to its first against the largest one between two steps
    // that follow each other: about 1 or less when the field repeats after the period.
    double closure = 0;
    std::vector<std::string> warnings;
    // The same for `copies` equal parts of a machine of which one was modelled.
    void multiply(double copies) {
        for (Row& r : rows) {
            r.measure *= copies;
            r.leftOutMeasure *= copies;
            r.hysteresis *= copies;
            r.eddy *= copies;
        }
        for (auto& material : harmonics)
            for (Harmonic& h : material) {
                h.hysteresis *= copies;
                h.eddy *= copies;
            }
    }
    Row sum() const {
        Row s;
        s.material = "_TOTAL";
        for (const Row& r : rows) {
            s.measure += r.measure;
            s.hysteresis += r.hysteresis;
            s.eddy += r.eddy;
            s.maxDensity = std::max(s.maxDensity, r.maxDensity);
            s.points += r.points;
            s.leftOut += r.leftOut;
            s.leftOutMeasure += r.leftOutMeasure;
        }
        return s;
    }
};

inline IronLossResult ironLoss(const IronLossRecord& record) {
    const IronLossSettings& s = record.settings();
    const int N = s.steps, H = s.harmonics(), C = record.components();
    const size_t P = record.points(), L = record.laws().size();
    IronLossResult result;
    result.rows.resize(L);
    result.harmonics.assign(L, std::vector<IronLossResult::Harmonic>(size_t(H)));
    result.hysteresisDensity.assign(P, 0.f);
    result.eddyDensity.assign(P, 0.f);
    for (size_t l = 0; l < L; ++l) result.rows[l].material = record.laws()[l].material;

    // Sums over blocks of a fixed size, added in their order: the same digits with any number of threads.
    const size_t blockSize = 4096;
    const std::int64_t blocks = std::int64_t((P + blockSize - 1) / blockSize);
    struct Block {
        std::vector<IronLossResult::Row> rows;
        std::vector<IronLossResult::Harmonic> harmonics; // per law and harmonic; amplitude: the sum of measure times its square
        std::vector<double> jump;                        // per step: measure times the squared change to the next one
    };
    std::vector<Block> parts(static_cast<size_t>(blocks));
    const IronLossFourier fourier(N);
    using Complex = IronLossFourier::Complex;
#pragma omp parallel
    {
        std::vector<Complex> series(static_cast<size_t>(N)), spectrum(static_cast<size_t>(N)), scratch;
        std::vector<double> values(size_t(N) * size_t(C));
        std::vector<Complex> amplitude(size_t(H + 1) * size_t(C)); // of harmonic n and component c
#pragma omp for schedule(dynamic)
        for (std::int64_t b = 0; b < blocks; ++b) {
            Block& part = parts[size_t(b)];
            part.rows.resize(L);
            part.harmonics.resize(L * size_t(H));
            part.jump.assign(size_t(N), 0.0);
            for (size_t p = size_t(b) * blockSize; p < std::min(P, (size_t(b) + 1) * blockSize); ++p) {
                const size_t l = size_t(record.law(p));
                const double measure = record.measure(p);
                IronLossResult::Row& row = part.rows[l];
                ++row.points;
                row.measure += measure;
                bool whole = true;
                for (int m = 0; m < N && whole; ++m) whole = record.get(m, p, &values[size_t(m) * size_t(C)]);
                if (!whole) {
                    ++row.leftOut;
                    row.leftOutMeasure += measure;
                    continue;
                }
                for (int m = 0; m < N; ++m) {
                    const double* now = &values[size_t(m) * size_t(C)];
                    const double* next = &values[size_t(m + 1 < N ? m + 1 : 0) * size_t(C)];
                    double d = 0;
                    for (int c = 0; c < C; ++c) d += (next[c] - now[c]) * (next[c] - now[c]);
                    part.jump[size_t(m)] += measure * d;
                }
                // two real series in one transform: Z = X + i Y
                for (int c = 0; c < C; c += 2) {
                    const bool two = c + 1 < C;
                    for (int m = 0; m < N; ++m) {
                        const double* v = &values[size_t(m) * size_t(C)];
                        series[size_t(m)] = {v[c], two ? v[c + 1] : 0.0};
                    }
                    fourier(series.data(), spectrum.data(), scratch);
                    for (int n = 1; n <= H; ++n) {
                        const Complex& z = spectrum[size_t(n)];
                        const Complex& w = spectrum[size_t(N - n)];
                        // the amplitude is 2 / N times the coefficient, that of the highest harmonic of an even N 1 / N
                        const double scale = (2 * n == N ? .5 : 1.) / N;
                        amplitude[size_t(n) * size_t(C) + size_t(c)] = {scale * (z.re + w.re), scale * (z.im - w.im)};
                        if (two) amplitude[size_t(n) * size_t(C) + size_t(c) + 1] = {scale * (z.im + w.im), scale * (w.re - z.re)};
                    }
                }
                const IronLossLaw& law = record.laws()[l];
                double hysteresis = 0, eddy = 0;
                for (int n = 1; n <= H; ++n) {
                    // half axes a, b of the ellipse Re(X exp(i w t)): a^2 + b^2 = sum |X_c|^2, a^2 - b^2 = |sum X_c^2|
                    double squares = 0, re = 0, im = 0;
                    for (int c = 0; c < C; ++c) {
                        const Complex& x = amplitude[size_t(n) * size_t(C) + size_t(c)];
                        squares += x.re * x.re + x.im * x.im;
                        re += x.re * x.re - x.im * x.im;
                        im += 2 * x.re * x.im;
                    }
                    const double difference = std::min(squares, std::hypot(re, im));
                    const double major = (squares + difference) / 2, minor = (squares - difference) / 2;
                    const double f = n / s.period;
                    const double h = law.c1 * f * (std::pow(major, law.k / 2) + std::pow(minor, law.k / 2));
                    const double e = law.c2 * f * f * squares;
                    hysteresis += h;
                    eddy += e;
                    IronLossResult::Harmonic& sum = part.harmonics[l * size_t(H) + size_t(n - 1)];
                    sum.hysteresis += measure * h;
                    sum.eddy += measure * e;
                    sum.amplitude += measure * squares;
                }
                row.hysteresis += measure * hysteresis;
                row.eddy += measure * eddy;
                row.maxDensity = std::max(row.maxDensity, hysteresis + eddy);
                result.hysteresisDensity[p] = float(hysteresis);
                result.eddyDensity[p] = float(eddy);
            }
        }
    }
    std::vector<double> jump(size_t(N), 0.0);
    for (const Block& part : parts) {
        for (size_t l = 0; l < L; ++l) {
            IronLossResult::Row& to = result.rows[l];
            const IronLossResult::Row& from = part.rows[l];
            to.points += from.points;
            to.leftOut += from.leftOut;
            to.measure += from.measure;
            to.leftOutMeasure += from.leftOutMeasure;
            to.hysteresis += from.hysteresis;
            to.eddy += from.eddy;
            to.maxDensity = std::max(to.maxDensity, from.maxDensity);
            for (size_t n = 0; n < size_t(H); ++n) {
                result.harmonics[l][n].hysteresis += part.harmonics[l * size_t(H) + n].hysteresis;
                result.harmonics[l][n].eddy += part.harmonics[l * size_t(H) + n].eddy;
                result.harmonics[l][n].amplitude += part.harmonics[l * size_t(H) + n].amplitude;
            }
        }
        for (size_t m = 0; m < size_t(N); ++m) jump[m] += part.jump[m];
    }
    for (size_t l = 0; l < L; ++l) {
        const IronLossResult::Row& row = result.rows[l];
        for (IronLossResult::Harmonic& h : result.harmonics[l])
            h.amplitude = row.measure > row.leftOutMeasure ? std::sqrt(h.amplitude / (row.measure - row.leftOutMeasure)) : 0;
        const auto percent = [](double part, double whole) {
            std::ostringstream text;
            text.precision(2);
            text << 100 * part / whole << " %";
            return text.str();
        };
        if (row.points == 0) result.warnings.push_back("iron loss: the model has no part of the material " + row.material);
        if (row.leftOut > 0)
            result.warnings.push_back("iron loss: " + percent(row.leftOutMeasure, row.measure) + " of " + row.material +
                                      " left the model, was covered by another part or had no element of its own in some step; its loss is left out");
    }
    const double largest = N > 1 ? *std::max_element(jump.begin(), jump.end() - 1) : 0;
    result.closure = largest > 0 ? std::sqrt(jump.back() / largest) : 0;
    if (result.closure > 2) {
        std::ostringstream text;
        text.precision(2);
        text << "iron loss: the field does not repeat after the period: from its last step back to its first one it changes " << result.closure
             << " times as much as between two steps in a row. The last " << N << " steps must be exactly one period (iron_loss.steps, transient.total_steps), "
             << "and the period one after which the field of every part repeats";
        result.warnings.push_back(text.str());
    }
    return result;
}

// Writes `folder`/iron_loss.csv, harmonics.csv and iron_loss.json. perMetre: a 2D model, with areas and losses per
// metre of depth.
inline void writeIronLoss(const std::filesystem::path& folder, const IronLossRecord& record, const IronLossResult& result, bool perMetre) {
    std::filesystem::create_directories(folder);
    const auto open = [&](const char* name) {
        std::ofstream file(folder / name, std::ios::binary);
        if (!file) throw std::runtime_error("cannot write " + (folder / name).u8string());
        file.precision(10);
        return file;
    };
    const auto close = [&](std::ofstream& file, const char* name) {
        file.flush();
        if (!file) throw std::runtime_error("cannot write " + (folder / name).u8string());
    };
    // names of materials in a CSV cell or a JSON string
    const auto cell = [](const std::string& name) {
        if (name.find_first_of(",\"\n\r") == std::string::npos) return name;
        std::string text = "\"";
        for (char c : name) text += c == '"' ? std::string("\"\"") : std::string(1, c);
        return text + "\"";
    };
    const auto quoted = [](const std::string& name) {
        std::string text = "\"";
        for (char c : name) {
            if (c == '"' || c == '\\') text += '\\';
            text += static_cast<unsigned char>(c) < 0x20 ? ' ' : c;
        }
        return text + "\"";
    };
    const std::string measure = perMetre ? "area_m2" : "volume_m3", watt = perMetre ? "W_per_m" : "W";
    std::vector<IronLossResult::Row> rows = result.rows;
    rows.push_back(result.sum());
    {
        std::ofstream file = open("iron_loss.csv");
        file << "material," << measure << ",hysteresis_" << watt << ",eddy_" << watt << ",total_" << watt << ",mean_W_per_m3,max_W_per_m3\n";
        for (const auto& r : rows)
            file << cell(r.material) << ',' << r.measure << ',' << r.hysteresis << ',' << r.eddy << ',' << r.total() << ',' << r.meanDensity() << ',' << r.maxDensity << '\n';
        close(file, "iron_loss.csv");
    }
    const IronLossSettings& s = record.settings();
    {
        std::ofstream file = open("harmonics.csv");
        file << "material,harmonic,frequency_Hz,amplitude_T,hysteresis_" << watt << ",eddy_" << watt << '\n';
        for (size_t l = 0; l < result.harmonics.size(); ++l)
            for (size_t n = 0; n < result.harmonics[l].size(); ++n) {
                const auto& h = result.harmonics[l][n];
                file << cell(result.rows[l].material) << ',' << n + 1 << ',' << double(n + 1) / s.period << ',' << h.amplitude << ',' << h.hysteresis << ',' << h.eddy << '\n';
            }
        close(file, "harmonics.csv");
    }
    std::ofstream file = open("iron_loss.json");
    file << "{\n  \"period_s\": " << s.period << ",\n  \"fundamental_Hz\": " << 1 / s.period << ",\n  \"steps\": " << s.steps << ",\n  \"first_step\": " << s.numbers(perMetre)[0]
         << ",\n  \"last_step\": " << s.numbers(perMetre)[1] << ",\n  \"harmonics\": " << s.harmonics() << ",\n  \"closure\": " << result.closure << ",\n  \"unit\": \"" << (perMetre ? "W/m" : "W")
         << "\",\n  \"materials\": [";
    for (size_t l = 0; l < rows.size(); ++l) {
        const auto& r = rows[l];
        const bool total = l + 1 == rows.size();
        file << (l == 0 || total ? "" : ",");
        file << (total ? "\n  ],\n  \"total\": {" : "\n    {");
        if (!total) {
            const IronLossLaw& law = record.laws()[l];
            file << "\"material\": " << quoted(r.material) << ", \"c1\": " << law.c1 << ", \"c2\": " << law.c2 << ", \"k\": " << law.k << ", ";
        }
        file << "\"" << measure << "\": " << r.measure << ", \"hysteresis\": " << r.hysteresis << ", \"eddy\": " << r.eddy << ", \"total\": " << r.total()
             << ", \"mean_W_per_m3\": " << r.meanDensity() << ", \"max_W_per_m3\": " << r.maxDensity << ", \"points\": " << r.points << ", \"points_left_out\": " << r.leftOut << "}";
    }
    file << ",\n  \"warnings\": [";
    for (size_t w = 0; w < result.warnings.size(); ++w) file << (w ? ", " : "") << quoted(result.warnings[w]);
    file << "]\n}\n";
    close(file, "iron_loss.json");
}

// The lines for the log: the losses and the warnings.
inline std::string ironLossText(const IronLossRecord& record, const IronLossResult& result, bool perMetre) {
    std::ostringstream text;
    text.precision(5);
    const IronLossSettings& s = record.settings();
    text << "Iron loss, period " << s.period << " s (steps " << s.numbers(perMetre)[0] << " to " << s.numbers(perMetre)[1] << ", harmonics up to " << s.harmonics() << "):\n";
    std::vector<IronLossResult::Row> rows = result.rows;
    if (rows.size() != 1) rows.push_back(result.sum());
    const char* unit = perMetre ? " W/m" : " W";
    for (const auto& r : rows)
        text << "  " << (r.material == "_TOTAL" ? "total" : r.material) << ": " << r.total() << unit << " (hysteresis " << r.hysteresis << ", eddy currents " << r.eddy << ")\n";
    return text.str();
}

} // namespace omfdm
