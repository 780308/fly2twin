// Trace the linked Recast calls without replacing their implementations.
#include "Recast.h"
#include "DetourNavMeshQuery.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

namespace {
constexpr std::array<int, 2> targets{109081, 110845};
using Cell = std::pair<int, int>;

std::ofstream output(const std::string& file) {
    const char* directory = std::getenv("PHASE13_RECAST_TRACE");
    if (!directory) throw std::runtime_error("PHASE13_RECAST_TRACE is unset");
    std::ofstream stream(std::string(directory) + "/" + file + ".csv");
    if (!stream) throw std::runtime_error("Cannot write trace " + file);
    stream << std::setprecision(9);
    return stream;
}

std::string solid_cell(const rcHeightfield& hf, int x, int z) {
    std::string values;
    for (const rcSpan* p = hf.spans[x + z * hf.width]; p; p = p->next) {
        if (!values.empty()) values += '|';
        values += std::to_string(p->smin) + ':' + std::to_string(p->smax) + ':' + std::to_string(p->area);
    }
    return values;
}

void solid(const std::string& stage, const rcHeightfield& hf) {
    auto out = output(stage);
    out << "x,z,smin,smax,area\n";
    for (int z = 0; z < hf.height; ++z)
        for (int x = 0; x < hf.width; ++x)
            for (const rcSpan* p = hf.spans[x + z * hf.width]; p; p = p->next)
                out << x << ',' << z << ',' << p->smin << ',' << p->smax << ',' << p->area << '\n';
}

void compact(const std::string& stage, const rcCompactHeightfield& hf) {
    auto out = output(stage);
    out << "x,z,y,h,area,region,connection\n";
    for (int z = 0; z < hf.height; ++z)
        for (int x = 0; x < hf.width; ++x) {
            const rcCompactCell cell = hf.cells[x + z * hf.width];
            for (unsigned i = cell.index; i < cell.index + cell.count; ++i) {
                const rcCompactSpan& s = hf.spans[i];
                out << x << ',' << z << ',' << s.y << ',' << s.h << ',' << int(hf.areas[i])
                    << ',' << s.reg << ',' << s.con << '\n';
            }
        }
}

void make_empty(rcContext* ctx, rcHeightfield& selected, const rcHeightfield& full) {
    if (!rcCreateHeightfield(ctx, selected, full.width, full.height, full.bmin, full.bmax, full.cs, full.ch))
        throw std::runtime_error("Cannot allocate diagnostic heightfield");
}

void trace_target_merges(const float* vertices, const int* tris,
                         const unsigned char* areas, int count,
                         const rcHeightfield& full, int merge) {
    rcContext auxiliary;
    std::set<Cell> cells;
    auto target_output = output("target_face_raster");
    target_output << "face,area,x,z,smin,smax\n";
    for (const int face : targets) {
        if (face >= count) throw std::runtime_error("Unexpected face count");
        rcHeightfield selected;
        make_empty(&auxiliary, selected, full);
        const int* t = tris + 3 * face;
        if (!rcRasterizeTriangle(&auxiliary, vertices + 3*t[0], vertices + 3*t[1],
                                 vertices + 3*t[2], areas[face], selected, merge))
            throw std::runtime_error("Cannot rasterize witness face");
        for (int z = 0; z < selected.height; ++z)
            for (int x = 0; x < selected.width; ++x)
                for (const rcSpan* p = selected.spans[x + z * selected.width]; p; p = p->next) {
                    cells.emplace(x, z);
                    target_output << face << ',' << int(areas[face]) << ',' << x << ',' << z
                                  << ',' << p->smin << ',' << p->smax << '\n';
                }
    }

    rcHeightfield replay;
    make_empty(&auxiliary, replay, full);
    auto replay_output = output("target_cell_merges");
    replay_output << "face,face_area,x,z,before,after\n";
    for (int i = 0; i < count; ++i) {
        const int* t = tris + 3*i;
        const float* a = vertices + 3*t[0];
        const float* b = vertices + 3*t[1];
        const float* c = vertices + 3*t[2];
        const float min_x = std::min({a[0], b[0], c[0]});
        const float max_x = std::max({a[0], b[0], c[0]});
        const float min_z = std::min({a[2], b[2], c[2]});
        const float max_z = std::max({a[2], b[2], c[2]});
        std::map<Cell, std::string> before;
        for (const auto& cell : cells) {
            const auto [x, z] = cell;
            const float left = full.bmin[0] + x*full.cs;
            const float near = full.bmin[2] + z*full.cs;
            constexpr float epsilon = 1e-5f;
            if (min_x <= left + full.cs + epsilon && max_x >= left - epsilon &&
                min_z <= near + full.cs + epsilon && max_z >= near - epsilon)
                before[cell] = solid_cell(replay, x, z);
        }
        if (before.empty()) continue;
        if (!rcRasterizeTriangle(&auxiliary, a, b, c, areas[i], replay, merge))
            throw std::runtime_error("Cannot replay target cells");
        for (const auto& [cell, old] : before) {
            const auto [x, z] = cell;
            const auto now = solid_cell(replay, x, z);
            if (now != old)
                replay_output << i << ',' << int(areas[i]) << ',' << x << ',' << z
                              << ',' << old << ',' << now << '\n';
        }
    }
    for (const auto& [x, z] : cells)
        if (solid_cell(replay, x, z) != solid_cell(full, x, z))
            throw std::runtime_error("Replay and complete raster differ at a witness cell");
}

#define WRAP(return_type, method, symbol, signature) \
    extern "C" return_type real_##method signature asm("__real_" symbol); \
    extern "C" return_type wrap_##method signature asm("__wrap_" symbol); \
    return_type wrap_##method signature
}  // namespace

WRAP(bool, raster, RASTER, (rcContext* c, const float* v, int nv, const int* t,
                            const unsigned char* a, int nt, rcHeightfield& h, int climb)) {
    if (!real_raster(c, v, nv, t, a, nt, h, climb)) return false;
    auto out = output("raster_config");
    out << "vertices,triangles,width,height,origin_x,origin_y,origin_z,cs,ch,merge\n";
    out << nv << ',' << nt << ',' << h.width << ',' << h.height << ',' << h.bmin[0] << ','
        << h.bmin[1] << ',' << h.bmin[2] << ',' << h.cs << ',' << h.ch << ',' << climb << '\n';
    solid("01_raster", h);
    trace_target_merges(v, t, a, nt, h, climb);
    return true;
}

WRAP(void, low, LOW, (rcContext* c, int climb, rcHeightfield& h)) {
    real_low(c, climb, h);
    solid("02_low_obstacle_filter", h);
}

WRAP(void, ledge, LEDGE, (rcContext* c, int height, int climb, rcHeightfield& h)) {
    real_ledge(c, height, climb, h);
    auto out = output("filter_config");
    out << "height,climb\n" << height << ',' << climb << '\n';
    solid("03_ledge_filter", h);
}

WRAP(void, clearance, CLEARANCE, (rcContext* c, int height, rcHeightfield& h)) {
    real_clearance(c, height, h);
    solid("04_headroom_filter", h);
}

WRAP(bool, compact_build, COMPACT, (rcContext* c, int h, int climb,
                                  const rcHeightfield& solid, rcCompactHeightfield& field)) {
    if (!real_compact_build(c, h, climb, solid, field)) return false;
    compact("05_compact", field);
    return true;
}

WRAP(bool, erode, ERODE, (rcContext* c, int radius, rcCompactHeightfield& field)) {
    if (!real_erode(c, radius, field)) return false;
    auto out = output("erosion_config");
    out << "radius\n" << radius << '\n';
    compact("06_erosion", field);
    return true;
}

WRAP(bool, regions, REGIONS, (rcContext* c, rcCompactHeightfield& field,
                             int border, int minimum, int merge)) {
    if (!real_regions(c, field, border, minimum, merge)) return false;
    compact("07_regions", field);
    return true;
}

WRAP(bool, contours, CONTOURS, (rcContext* c, const rcCompactHeightfield& field,
                               float error, int edge, rcContourSet& result, int flags)) {
    if (!real_contours(c, field, error, edge, result, flags)) return false;
    auto out = output("08_contours");
    out << "contour,region,simplified,vertex,x,y,z\n";
    auto config = output("contour_config");
    config << "error_cells,max_edge_cells\n" << error << ',' << edge << '\n';
    for (int contour = 0; contour < result.nconts; ++contour) {
        const auto& original = result.conts[contour];
        auto write = [&](const int* vertices, int count, int simplified) {
            for (int i = 0; i < count; ++i) {
                const auto* p = vertices + 4*i;
                out << contour << ',' << original.reg << ',' << simplified << ',' << i << ','
                    << result.bmin[0] + result.cs*p[0] << ',' << result.bmin[1] + result.ch*p[1]
                    << ',' << result.bmin[2] + result.cs*p[2] << '\n';
            }
        };
        write(original.rverts, original.nrverts, 0);
        write(original.verts, original.nverts, 1);
    }
    return true;
}

WRAP(bool, detail, DETAIL, (rcContext* c, const rcPolyMesh& p, const rcCompactHeightfield& h,
                            float spacing, float max_error, rcPolyMeshDetail& d)) {
    if (!real_detail(c, p, h, spacing, max_error, d)) return false;
    auto out = output("detail_config");
    out << "spacing_m,max_error_m,polygon_count,detail_vertices,detail_triangles\n";
    out << spacing << ',' << max_error << ',' << p.npolys << ',' << d.nverts << ',' << d.ntris << '\n';
    auto poly = output("08_polygons");
    poly << "poly,node,x,y,z\n";
    auto vertices = output("09_detail_vertices");
    vertices << "poly,node,x,y,z\n";
    auto triangles = output("09_detail_triangles");
    triangles << "poly,a,b,c\n";
    for (int i = 0; i < p.npolys; ++i) {
        const auto* ids = p.polys + 2*p.nvp*i;
        for (int j = 0; j < p.nvp && ids[j] != RC_MESH_NULL_IDX; ++j) {
            const auto* x = p.verts + 3*ids[j];
            poly << i << ',' << j << ',' << p.bmin[0] + p.cs*x[0] << ','
                 << p.bmin[1] + p.ch*x[1] << ',' << p.bmin[2] + p.cs*x[2] << '\n';
        }
        const auto* m = d.meshes + 4*i;
        for (unsigned j = 0; j < m[1]; ++j) {
            const auto* x = d.verts + 3*(m[0] + j);
            vertices << i << ',' << j << ',' << x[0] << ',' << x[1] << ',' << x[2] << '\n';
        }
        for (unsigned j = 0; j < m[3]; ++j) {
            const auto* x = d.tris + 4*(m[2] + j);
            triangles << i << ',' << int(x[0]) << ',' << int(x[1]) << ',' << int(x[2]) << '\n';
        }
    }
    return true;
}

WRAP(dtStatus, straight, STRAIGHT, (const dtNavMeshQuery* query,
     const float* start, const float* goal, const dtPolyRef* corridor, int length,
     float* vertices, unsigned char* flags, dtPolyRef* references,
     int* count, int capacity, int options)) {
    const dtStatus status = real_straight(query, start, goal, corridor, length,
                                         vertices, flags, references, count, capacity, options);
    const char* directory = std::getenv("PHASE13_RECAST_TRACE");
    if (!directory || dtStatusFailed(status)) return status;
    const std::string path = std::string(directory) + "/10_detour_corridors.csv";
    std::ofstream out(path, std::ios::app);
    if (!out) throw std::runtime_error("Cannot write Detour corridor trace");
    if (out.tellp() == 0)
        out << "start_x,start_y,start_z,goal_x,goal_y,goal_z,corridor,point_count\n";
    out << std::setprecision(9);
    for (const float* p : {start, goal}) out << p[0] << ',' << p[1] << ',' << p[2] << ',';
    for (int i = 0; i < length; ++i) {
        if (i) out << '|';
        out << query->getAttachedNavMesh()->decodePolyIdPoly(corridor[i]);
    }
    out << ',' << *count << '\n';
    return status;
}
