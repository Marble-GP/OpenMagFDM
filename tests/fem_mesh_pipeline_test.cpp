#include "FemMesh.h"
#include <opencv2/opencv.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>
#include <string>

using namespace omfdm::fem;

static int fail(const std::string& msg) { std::cerr << "FAIL: " << msg << std::endl; return 1; }

static cv::Mat makeRectImage(int w, int h, int rx0, int ry0, int rw, int rh) {
    cv::Mat img(h, w, CV_8UC3, cv::Scalar(255,255,255)); // air white
    for (int y = ry0; y < ry0+rh; ++y)
        for (int x = rx0; x < rx0+rw; ++x)
            img.at<cv::Vec3b>(y,x) = cv::Vec3b(0, 0, 255); // material red (RGB 255,0,0) in BGR
    return img;
}

static cv::Mat makeAnnulusImage(int w, int h, double cx, double cy, double rOuter, double rInner) {
    cv::Mat img(h, w, CV_8UC3, cv::Scalar(255,255,255));
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            double d = std::hypot(x-cx, y-cy);
            if (d <= rOuter && d > rInner) img.at<cv::Vec3b>(y,x) = cv::Vec3b(0, 255, 0); // material green (RGB 0,255,0)
        }
    return img;
}

int main() {
    try {
        std::vector<MaterialDesc> mats = { {"air",{255,255,255},false}, {"mat",{255,0,0},false} };
        // Note: buildMask treats unmatched as -1 (air), material indices 0-based for declared.
        // For annulus use a second material desc.
        std::vector<MaterialDesc> mats2 = { {"air",{255,255,255},false}, {"mat",{0,255,0},false} };

        // --- Test 1: rectangle ---
        {
            cv::Mat img = makeRectImage(32, 32, 10, 10, 12, 12);
            MeshBuildOptions opts;
            opts.minAngleDeg = 10.0;
            FemMesh m = MeshBuilder::build(img, mats, 0.001, 0.001, opts);
            if (!m.quality.passed) return fail("rect: quality failed: " + m.quality.failureReason);
            if (m.triangles.empty()) return fail("rect: no triangles");
            int matContours = 0;
            for (const auto& c : m.contours) if (c.materialInside == 1) matContours++;
            if (matContours != 1) return fail("rect: expected 1 material contour, got " + std::to_string(matContours) + " (total " + std::to_string(m.contours.size()) + ")");
            if (m.quality.invertedCount != 0) return fail("rect: inverted triangles");
            if (m.quality.minAngleDeg < 4.0) { std::cerr << "rect minAngle=" << m.quality.minAngleDeg << std::endl; return fail("rect: min angle too low"); }
            std::string h1 = m.hash();
            FemMesh m2 = MeshBuilder::build(img, mats, 0.001, 0.001, opts);
            if (m2.hash() != h1) return fail("rect: non-deterministic hash");
            std::cout << "rect: OK triangles=" << m.triangles.size() << " nodes=" << m.vertices.size()
                      << " minAngle=" << m.quality.minAngleDeg << " hash=" << h1.substr(0,12) << std::endl;
        }

        // --- Test 2: annulus (hole) ---
        {
            cv::Mat img = makeAnnulusImage(40, 40, 20, 20, 15, 6);
            // Topology fixture: pixel annuli contain near-collinear constraint
            // vertices. The configured angle gate is exercised separately below.
            MeshBuildOptions opts; opts.minAngleDeg = 0.0;
            FemMesh m = MeshBuilder::build(img, mats2, 0.001, 0.001, opts);
            if (!m.quality.passed) return fail("annulus: quality failed: " + m.quality.failureReason);
            if (m.triangles.empty()) return fail("annulus: no triangles");
            int matContours2 = 0;
            for (const auto& c : m.contours) if (c.materialInside == 1) matContours2++;
            if (matContours2 < 1) return fail("annulus: expected >=1 material contour, got " + std::to_string(matContours2));
            std::cout << "annulus: OK triangles=" << m.triangles.size() << " nodes=" << m.vertices.size()
                      << " contours=" << m.contours.size() << " minAngle=" << m.quality.minAngleDeg << std::endl;
            opts.minAngleDeg = 80.0;
            FemMesh rejected = MeshBuilder::build(img, mats2, 0.001, 0.001, opts);
            if (rejected.quality.passed) return fail("annulus: min-angle gate was ignored");
        }

        // --- Test 3: simplifyContour spacing ---
        {
            std::vector<Point2D> pts;
            for (int i = 0; i <= 20; ++i) pts.push_back({i*0.001, 0.0});
            // close
            pts.push_back(pts.front());
            auto s = MeshBuilder::simplifyContour(pts, 1e-4, 0.002, 0.010);
            // spacing should be >= 0.002 approx
            double mn = 1e9;
            for (size_t i = 1; i < s.size(); ++i) mn = std::min(mn, std::hypot(s[i].x-s[i-1].x, s[i].y-s[i-1].y));
            if (mn < 0.0015) return fail("simplify: spacing too small");
            std::cout << "simplify: OK points=" << s.size() << " minSeg=" << mn << std::endl;
        }

        // --- Test 4: buildMask exactness ---
        {
            cv::Mat img(4,4,CV_8UC3,cv::Scalar(255,255,255));
            img.at<cv::Vec3b>(1,1) = cv::Vec3b(255,0,0);
            std::vector<MaterialDesc> mm = {{"air",{255,255,255},false},{"m",{255,0,0},false}};
            // buildMask expects flipped RGB; provide flipped (identity here)
            cv::Mat flipped; cv::flip(img, flipped, 0);
            cv::Mat rgb; cv::cvtColor(flipped, rgb, cv::COLOR_BGR2RGB);
            // our img is already "RGB" values stored in BGR slots? buildMask compares raw bytes.
            // Test buildMask on a raw RGB-flipped image constructed directly:
            cv::Mat raw(4,4,CV_8UC3,cv::Scalar(255,255,255));
            raw.at<cv::Vec3b>(2,1) = cv::Vec3b(255,0,0); // after flip, original (1,1) -> (2,1)
            auto mask = MeshBuilder::buildMask(raw, mm);
            if (mask.size() != 16) return fail("mask: size");
            // count material 0 (red) pixels
            int cnt = 0; for (int v : mask) if (v == 1) cnt++;
            if (cnt != 1) return fail("mask: expected 1 material pixel, got " + std::to_string(cnt));
            std::cout << "mask: OK" << std::endl;
        }

        // --- Test 5: polar lattice (full turn with a block across the seam,
        // periodic sector, nonperiodic sector with r on the rows) ---
        {
            struct Case { const char* name; bool rOnColumns, fullTurn, periodicTheta; double theta; };
            const Case cases[] = {
                {"polar full turn", true, true, true, 2.0 * M_PI},
                {"polar periodic sector", true, false, true, M_PI / 4.0},
                {"polar sector (r on rows)", false, false, false, M_PI / 3.0},
            };
            for (const auto& c : cases) {
                const int nr = 24, nth = c.fullTurn ? 48 : 16;
                const int w = c.rOnColumns ? nr : nth, h = c.rOnColumns ? nth : nr;
                cv::Mat img(h, w, CV_8UC3, cv::Scalar(255, 255, 255));
                // Material at radial index 8..12 and angular index 0..3 and
                // nth-4..nth-1 (both theta ends), plus 7..9.
                auto set = [&](int a, int bb) {
                    const int i = c.rOnColumns ? a : bb, j = c.rOnColumns ? bb : a; // j from the bottom
                    img.at<cv::Vec3b>(h - 1 - j, i) = cv::Vec3b(0, 0, 255);
                };
                for (int a = 8; a <= 12; ++a) {
                    for (int bb = 0; bb < 4; ++bb) { set(a, bb); set(a, nth - 1 - bb); }
                    for (int bb = 7; bb <= 9; ++bb) set(a, bb);
                }
                MeshBuildOptions opts;
                opts.minAngleDeg = 20.0;
                opts.polar.enabled = true;
                opts.polar.rOnColumns = c.rOnColumns;
                opts.polar.rStart = 0.01;
                opts.polar.dr = 0.001;
                opts.polar.dtheta = c.theta / nth;
                opts.polar.thetaOffset = 0.1;
                opts.polar.fullTurn = c.fullTurn;
                (c.rOnColumns ? opts.periodicY : opts.periodicX) = c.periodicTheta;
                FemMesh m = MeshBuilder::build(img, mats, 1.0, 1.0, opts);
                if (!m.quality.passed) return fail(std::string(c.name) + ": quality failed: " + m.quality.failureReason);
                if (m.quality.minAngleDeg < 20.0 - 0.05) return fail(std::string(c.name) + ": min angle");
                // Material area against the pixel cells (chords cut the arcs).
                double matArea = 0.0, pixArea = 0.0;
                for (const auto& t : m.triangles) {
                    if (t.material != 1) continue;
                    const auto& p0 = m.vertices[t.v[0]].p; const auto& p1 = m.vertices[t.v[1]].p; const auto& p2 = m.vertices[t.v[2]].p;
                    matArea += 0.5 * std::fabs((p1.x-p0.x)*(p2.y-p0.y) - (p2.x-p0.x)*(p1.y-p0.y));
                }
                for (int a = 8; a <= 12; ++a) {
                    for (int bb = 0; bb < nth; ++bb) {
                        const bool in = bb < 4 || bb >= nth - 4 || (bb >= 7 && bb <= 9);
                        if (!in) continue;
                        const double bw = (!c.periodicTheta && (bb == 0 || bb == nth - 1)) ? 0.5 : 1.0;
                        const int i = c.rOnColumns ? a : bb, j = c.rOnColumns ? bb : a;
                        pixArea += bw * opts.polar.pixelArea(i, j, w, h);
                    }
                }
                if (std::fabs(matArea - pixArea) > 0.01 * pixArea)
                    return fail(std::string(c.name) + ": material area " + std::to_string(matArea) + " vs " + std::to_string(pixArea));
                // Periodic sector: every theta-side node has its partner.
                if (c.periodicTheta && !c.fullTurn) {
                    std::vector<double> lo, hi;
                    for (const auto& v : m.vertices) {
                        const Point2D l = m.lattice(v.p);
                        const double a = c.rOnColumns ? l.x : l.y, bb = c.rOnColumns ? l.y : l.x;
                        if (std::fabs(bb + 0.5) < 1e-6) lo.push_back(a);
                        if (std::fabs(bb - (nth - 0.5)) < 1e-6) hi.push_back(a);
                    }
                    std::sort(lo.begin(), lo.end()); std::sort(hi.begin(), hi.end());
                    if (lo.size() != hi.size() || lo.size() < 2) return fail(std::string(c.name) + ": theta sides differ");
                    for (size_t k = 0; k < lo.size(); ++k)
                        if (std::fabs(lo[k] - hi[k]) > 1e-6) return fail(std::string(c.name) + ": theta side nodes differ");
                }
                std::cout << c.name << ": OK triangles=" << m.triangles.size() << " minAngle=" << m.quality.minAngleDeg
                          << " area " << matArea << " vs " << pixArea << std::endl;
            }
        }

        // --- Test 6: a 1 px air gap between two bodies gets nodes inside it
        // (gap_layers), without breaking the quality gate ---
        {
            cv::Mat img(32, 32, CV_8UC3, cv::Scalar(255, 255, 255));
            for (int y = 8; y < 24; ++y) {
                for (int x = 6; x < 15; ++x) img.at<cv::Vec3b>(y, x) = cv::Vec3b(0, 0, 255);
                for (int x = 16; x < 25; ++x) img.at<cv::Vec3b>(y, x) = cv::Vec3b(0, 0, 255);
            }
            std::vector<MaterialDesc> bodies = mats;
            bodies[1].body = true;
            MeshBuildOptions opts;
            opts.gapLayers = 0;
            const FemMesh plain = MeshBuilder::build(img, bodies, 0.001, 0.001, opts);
            opts.gapLayers = 2;
            const FemMesh gap = MeshBuilder::build(img, bodies, 0.001, 0.001, opts);
            if (!gap.quality.passed) return fail("gap layers: quality failed: " + gap.quality.failureReason);
            if (plain.gapNodes != 0 || gap.gapNodes <= 0) return fail("gap layers: no nodes in the gap");
            // Nodes strictly inside the gap (lattice x in (14, 15) here: pixel
            // edges at 14.5 and 15.5 bound the gap pixel 15).
            int inside = 0;
            for (const auto& v : gap.vertices) {
                const double x = v.p.x / 0.001, y = v.p.y / 0.001;
                if (x > 14.5 + 1e-6 && x < 15.5 - 1e-6 && y > 8.0 && y < 23.0) ++inside;
            }
            if (inside == 0) return fail("gap layers: no node strictly inside the gap");
            std::cout << "gap layers: OK gapNodes=" << gap.gapNodes << " inside=" << inside
                      << " minAngle=" << gap.quality.minAngleDeg << std::endl;
        }

        // --- Test 7: element sizes (materials' fem_max_spacing and
        // max_growth_ratio): finer or coarser inside a material, graded
        // from the interfaces, deterministic, within max_nodes ---
        {
            const double dx = 0.001;
            const cv::Mat img = makeRectImage(112, 112, 22, 22, 68, 68); // block edges at 21.5 and 89.5 px
            std::vector<MaterialDesc> m = mats;
            MeshBuildOptions opts;
            const FemMesh base = MeshBuilder::build(img, m, dx, dx, opts);
            // Area-weighted mean edge of the triangles whose centroid lies in material k
            // (or, with k < 0, in the air at least `away` px from the block).
            auto meanEdge = [&](const FemMesh& fm, int k, double away) {
                double sum = 0.0, area = 0.0;
                for (const auto& t : fm.triangles) {
                    const auto& a = fm.vertices[t.v[0]].p; const auto& b = fm.vertices[t.v[1]].p; const auto& c = fm.vertices[t.v[2]].p;
                    if (k >= 0 && t.material != k) continue;
                    if (k < 0) {
                        if (t.material == 1) continue;
                        const double cx = (a.x + b.x + c.x) / (3 * dx), cy = (a.y + b.y + c.y) / (3 * dx);
                        const double ox = std::max({21.5 - cx, cx - 89.5, 0.0}), oy = std::max({21.5 - cy, cy - 89.5, 0.0});
                        if (std::hypot(ox, oy) < away || std::hypot(ox, oy) > away + 6.0) continue;
                    }
                    const double A = 0.5 * std::fabs((b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y));
                    sum += A * (std::hypot(b.x - a.x, b.y - a.y) + std::hypot(c.x - b.x, c.y - b.y) + std::hypot(a.x - c.x, a.y - c.y)) / 3.0;
                    area += A;
                }
                return area > 0.0 ? sum / area : 0.0;
            };
            m[1].maxSpacing = 2.0 * dx;
            const FemMesh fine = MeshBuilder::build(img, m, dx, dx, opts);
            if (!fine.quality.passed) return fail("sizes: fine material failed: " + fine.quality.failureReason);
            std::cout << "sizes: mean edge in the block " << meanEdge(base, 1, 0) / dx << " -> " << meanEdge(fine, 1, 0) / dx
                      << " px; air 4-10 px out " << meanEdge(base, -1, 4.0) / dx << std::endl;
            if (!(meanEdge(fine, 1, 0) < 0.6 * meanEdge(base, 1, 0)) || meanEdge(fine, 1, 0) > 2.5 * dx)
                return fail("sizes: fem_max_spacing did not refine the material: " + std::to_string(meanEdge(fine, 1, 0) / dx) +
                            " px against " + std::to_string(meanEdge(base, 1, 0) / dx));
            if (MeshBuilder::build(img, m, dx, dx, opts).hash() != fine.hash()) return fail("sizes: non-deterministic");
            m[1].maxSpacing = 30.0 * dx; // coarser than max_spacing
            const FemMesh coarse = MeshBuilder::build(img, m, dx, dx, opts);
            std::cout << "sizes: coarse block " << meanEdge(coarse, 1, 0) / dx << " px, nodes " << coarse.vertices.size()
                      << " (base " << base.vertices.size() << ")" << std::endl;
            if (!coarse.quality.passed || !(meanEdge(coarse, 1, 0) > meanEdge(base, 1, 0)))
                return fail("sizes: a coarse material did not coarsen the block: " + coarse.quality.failureReason);
            m[1].maxSpacing = 0.0;
            opts.maxGrowthRatio = 1.2;
            const FemMesh g12 = MeshBuilder::build(img, m, dx, dx, opts);
            opts.maxGrowthRatio = 1.5;
            const FemMesh g15 = MeshBuilder::build(img, m, dx, dx, opts);
            if (!g12.quality.passed || !g15.quality.passed) return fail("sizes: graded mesh failed the quality gate");
            if (!(g12.vertices.size() > g15.vertices.size() && g15.vertices.size() > base.vertices.size()))
                return fail("sizes: growth ratio does not order the node counts");
            // 4-10 px from the block the graded size is about 1 + 0.2 * d px.
            if (!(meanEdge(g12, -1, 4.0) < 0.75 * meanEdge(base, -1, 4.0)))
                return fail("sizes: max_growth_ratio did not grade the air: " + std::to_string(meanEdge(g12, -1, 4.0) / dx) +
                            " px against " + std::to_string(meanEdge(base, -1, 4.0) / dx));
            opts.maxGrowthRatio = 0.0;
            opts.maxNodes = 200;
            m[1].maxSpacing = dx;
            const FemMesh big = MeshBuilder::build(img, m, dx, dx, opts);
            if (big.quality.passed || big.quality.failureReason.find("max_nodes") == std::string::npos)
                return fail("sizes: the node budget was not enforced: " + big.quality.failureReason);
            if (!big.quality.tooLarge) return fail("sizes: the node budget failure is not marked too large");
            // The default budget takes a fine mesh (it refused more than 200000 nodes up to v1.8.0).
            {
                const cv::Mat wide = makeRectImage(480, 480, 100, 100, 280, 280);
                MeshBuildOptions fineOpts;
                fineOpts.minSpacing = fineOpts.maxSpacing = dx;
                const FemMesh large = MeshBuilder::build(wide, mats, dx, dx, fineOpts);
                std::cout << "sizes: default node budget, " << large.vertices.size() << " nodes" << std::endl;
                if (!large.quality.passed || large.vertices.size() <= 200000)
                    return fail("sizes: a mesh of " + std::to_string(large.vertices.size()) + " nodes failed: " + large.quality.failureReason);
            }
            // Periodic in x: the iron/air interface on the seam (column 0
            // iron, the last column air) is graded like any other interface.
            {
                cv::Mat seam(48, 64, CV_8UC3, cv::Scalar(255, 255, 255));
                for (int y = 0; y < 48; ++y)
                    for (int x = 0; x < 4; ++x) seam.at<cv::Vec3b>(y, x) = cv::Vec3b(0, 0, 255);
                MeshBuildOptions po;
                po.periodicX = true;
                po.periodicY = true; // no walls: the grading starts at the interfaces only
                po.maxGrowthRatio = 1.2;
                const FemMesh pm = MeshBuilder::build(seam, mats, dx, dx, po);
                if (!pm.quality.passed) return fail("sizes: periodic graded mesh failed: " + pm.quality.failureReason);
                // Air 12-20 px from the seam (x in [44, 52] px): graded from the
                // seam, about 1 + 0.2 * d px (3.2 measured); from the far interface
                // only, 40 px away, it would be 5.5 px (measured without the wrap).
                double sum = 0.0, area = 0.0;
                for (const auto& t : pm.triangles) {
                    const auto& a = pm.vertices[t.v[0]].p; const auto& b = pm.vertices[t.v[1]].p; const auto& c = pm.vertices[t.v[2]].p;
                    const double cx = (a.x + b.x + c.x) / (3 * dx);
                    if (t.material == 1 || cx < 44.0 || cx > 52.0) continue;
                    const double A = 0.5 * std::fabs((b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y));
                    sum += A * (std::hypot(b.x - a.x, b.y - a.y) + std::hypot(c.x - b.x, c.y - b.y) + std::hypot(a.x - c.x, a.y - c.y)) / 3.0;
                    area += A;
                }
                const double seamEdge = area > 0.0 ? sum / area / dx : 0.0;
                std::cout << "sizes: periodic seam, air 12-20 px from it: mean edge " << seamEdge << " px" << std::endl;
                if (!(seamEdge > 0.0 && seamEdge < 4.3))
                    return fail("sizes: the seam interface is not graded: mean edge " + std::to_string(seamEdge) + " px");
            }
            std::cout << "sizes: OK nodes base=" << base.vertices.size() << " fine=" << fine.vertices.size()
                      << " coarse=" << coarse.vertices.size() << " g1.5=" << g15.vertices.size()
                      << " g1.2=" << g12.vertices.size() << std::endl;
        }

        std::cout << "All fem_mesh_pipeline checks passed." << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "EXCEPTION: " << e.what() << std::endl;
        return 1;
    }
}
