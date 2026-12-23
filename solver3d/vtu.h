#pragma once
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include "core.h"

// Raw appended VTK XML unstructured grid (.vtu) writer, shared by the section, prism and tetrahedral meshes.
namespace omfdm::d3 {
// One data array: (name, VTK type, components, raw little-endian bytes).
struct VtuArray {
    std::string name, type;
    int components = 1;
    std::vector<char> bytes;
};
template <class T>
VtuArray vtuArray(const std::string& name, const std::string& type, int components, const std::vector<T>& v) {
    VtuArray a{name, type, components, {}};
    a.bytes.resize(v.size() * sizeof(T));
    if (!v.empty()) std::memcpy(a.bytes.data(), v.data(), a.bytes.size());
    return a;
}
// points: 3 per point; connectivity / offsets / types: VTK cell arrays; cellData: one entry per cell.
inline void writeVtu(const fs::path& path, const std::vector<double>& points, size_t cells, const std::vector<int64_t>& connectivity,
                     const std::vector<int64_t>& offsets, const std::vector<uint8_t>& types, const std::vector<VtuArray>& cellData) {
    std::ofstream f(path, std::ios::binary);
    require(bool(f), "Cannot write " + path.u8string());
    std::vector<VtuArray> blocks;
    blocks.push_back(vtuArray("Points", "Float64", 3, points));
    blocks.push_back(vtuArray("connectivity", "Int64", 1, connectivity));
    blocks.push_back(vtuArray("offsets", "Int64", 1, offsets));
    blocks.push_back(vtuArray("types", "UInt8", 1, types));
    for (const auto& a : cellData) blocks.push_back(a);
    uint64_t offset = 0;
    std::vector<uint64_t> at;
    for (const auto& b : blocks) { at.push_back(offset); offset += 8 + b.bytes.size(); }
    auto tag = [&](size_t i) {
        const auto& b = blocks[i];
        return "<DataArray type=\"" + b.type + "\" Name=\"" + b.name + "\" NumberOfComponents=\"" + std::to_string(b.components) +
               "\" format=\"appended\" offset=\"" + std::to_string(at[i]) + "\"/>\n";
    };
    f << "<?xml version=\"1.0\"?>\n<VTKFile type=\"UnstructuredGrid\" version=\"1.0\" byte_order=\"LittleEndian\" header_type=\"UInt64\">\n"
      << "<UnstructuredGrid>\n<Piece NumberOfPoints=\"" << points.size() / 3 << "\" NumberOfCells=\"" << cells << "\">\n"
      << "<Points>\n" << tag(0) << "</Points>\n<Cells>\n" << tag(1) << tag(2) << tag(3) << "</Cells>\n<CellData>\n";
    for (size_t i = 4; i < blocks.size(); ++i) f << tag(i);
    f << "</CellData>\n</Piece>\n</UnstructuredGrid>\n<AppendedData encoding=\"raw\">\n_";
    for (const auto& b : blocks) {
        const uint64_t n = b.bytes.size();
        f.write(reinterpret_cast<const char*>(&n), 8);
        f.write(b.bytes.data(), std::streamsize(n));
    }
    f << "\n</AppendedData>\n</VTKFile>\n";
    require(bool(f), "Cannot write " + path.u8string());
}
} // namespace omfdm::d3
