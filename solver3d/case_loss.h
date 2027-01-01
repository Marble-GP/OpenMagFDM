#pragma once
#include <memory>
#include "machine_case.h"
#include "tet_mesh.h"

// The iron loss of a 3D run (iron_loss, ../IronLoss.h): the flux density of the elements of lossy materials over the
// period, each in the frame of its material, and the files of the result.
namespace omfdm::d3 {
class CaseIronLoss {
public:
    // The elements of the run: per element its material (index into MachineCase::materials, -1: none) and volume [m^3].
    // Nothing is recorded without an iron_loss block. In laminated iron the loss is that of the sheets: B / kf along
    // them (and B across) in kf of the volume, kf the stacking factor.
    // sectors: how many equal parts of the machine the model is one of; copies: per element the materials of its copies
    // 0 (itself) .. sectors - 1 in them, null or no function: the same material. Every copy's loss is its material's.
    using Copies = std::function<const std::vector<int>*(size_t element)>;
    void open(const MachineCase& c, const std::vector<int>& material, const std::function<double(size_t)>& volume, std::ostream& log, int sectors = 1,
              const Copies& copies = {});
    // whether the step is one of the period's
    bool records(int step) const { return record_ && record_->records(step); }
    explicit operator bool() const { return record_ != nullptr; }
    // The flux density of a step per element, as the solution has it and turned with the element's part back to where the
    // part was in the first step; false: none. Called from threads. normal (laminated iron): the sheets' normal there.
    using Field = std::function<bool(size_t element, Vec& b, Vec& normal)>;
    void record(int step, const Field& field);
    // IronLoss/iron_loss.csv, harmonics.csv and iron_loss.json, the report's iron_loss and warnings, of the whole
    // machine. writeDensity gets the losses per element of the run [W/m^3].
    using Densities = std::vector<std::pair<std::string, const std::vector<double>*>>;
    void finish(const fs::path& output, Json& report, std::ostream& log, const std::function<void(const fs::path& file, const Densities&)>& writeDensity);
    // the memory of the record [GB] for this many elements of lossy materials
    static double memoryGB(const MachineCase& c, const std::vector<int>& material);

private:
    // The losses per law of the model's part -> the whole machine's per material.
    void wholeMachine(IronLossResult& result) const;

    std::unique_ptr<IronLossRecord> record_;
    int sectors_ = 1;
    size_t materials_ = 0;                // the first laws of the record are the lossy materials' own,
    std::vector<std::vector<int>> parts_; // the others those of parts with copies of other materials: the law of every copy
    std::vector<size_t> element_; // per point of the record
    std::vector<double> stacking_;
    size_t elements_ = 0;
};

// The flux density of a tetrahedral mesh at any point of a material, for parts that are meshed anew at every position: the
// mean at the nodes over the material's tetrahedra (by volume), linear in between. That of the tetrahedra themselves would
// jump from mesh to mesh and add harmonics the field does not have.
class TetFluxSampler {
public:
    // material: per tetrahedron; wanted: per material whether it is asked for
    TetFluxSampler(const TetMesh& mesh, const std::vector<int>& material, const std::vector<uint8_t>& wanted, const std::vector<Vec>& B);
    // the value at x in the material (or nearest to it, for a point just outside its tetrahedra); false: none near
    bool at(const Vec& x, int material, Vec& b) const;

private:
    const TetMesh& mesh_;
    const std::vector<int>& material_;
    std::vector<int> slot_; // per material: its place in the nodes' means, -1
    size_t slots_ = 0;
    std::vector<std::array<double, 4>> mean_; // per node and slot: B, 1 when it has one
    Vec lo_{}, hi_{};
    double cell_ = 1;
    std::array<int, 3> n_{1, 1, 1};
    std::vector<int> start_, list_; // the tetrahedra of every cell of a regular grid
};
} // namespace omfdm::d3
