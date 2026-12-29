// Exercise MeshLoc's original scoring path with predetermined correspondences.
#include <algorithm>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "absolute_pose_estimator.h"
#include "spatial_ransac.h"

using mesh_loc::AbsolutePoseEstimator;
using mesh_loc::CameraPose;
using mesh_loc::CameraPoses;

struct ScoreOracle : ransac_lib::LocallyOptimizedEffectiveRANSAC<
                         CameraPose, CameraPoses, AbsolutePoseEstimator> {
    using LocallyOptimizedEffectiveRANSAC::ScoreModel;
};

struct Observation {
    double u;
    double v;
    double dx = 2.0;
    double z = 1.0;
};

constexpr double cx = 319.5;
constexpr double cy = 239.5;
constexpr double threshold_squared = 9.0;

void run(const char* name, const std::vector<Observation>& rows, int expected) {
    mesh_loc::Points2D pixels;
    mesh_loc::Points3D points;
    mesh_loc::ViewingRays rays;
    for (const auto& row : rows) {
        double x = row.u - cx;
        double y = row.v - cy;
        pixels.emplace_back(x, y);
        points.emplace_back((x + row.dx) * row.z, y * row.z, row.z);
        rays.emplace_back(x, y, 1.0);
    }
    // A unit focal length and unit depth make the residual equality exact.
    AbsolutePoseEstimator estimator(1.0, 1.0, threshold_squared,
                                    640, 480, 16.0, pixels, rays, points);
    CameraPose pose = CameraPose::Identity();
    ScoreOracle oracle;
    double score = -1.0;
    oracle.ScoreModel(estimator, pose, threshold_squared, &score);
    if (score != expected) {
        throw std::runtime_error(std::string(name) + " score was " + std::to_string(score));
    }
    std::cout << std::setprecision(17);
    std::cout << "score\t" << name << '\t' << score << '\n';
    for (size_t i = 0; i < rows.size(); ++i) {
        int hash = -1;
        double error = estimator.EvaluateModelOnPoint(pose, static_cast<int>(i), &hash);
        std::cout << "point\t" << name << '\t' << rows[i].u << '\t' << rows[i].v
                  << '\t' << hash << '\t' << error << '\n';
    }
}

// Probe the actual EFFSAC entry's dispatch. Both hypotheses have 8 equal
// inliers, but their synthetic point hashes occupy respectively 1 and 8 bins.
struct DispatchSolver {
    mutable int plain_calls = 0;
    mutable int hashed_calls = 0;
    int min_sample_size() const { return 1; }
    int non_minimal_sample_size() const { return 17; }
    int num_data() const { return 16; }

    int MinimalSolver(const std::vector<int>&, std::vector<int>* models) const {
        *models = {0, 1};
        return static_cast<int>(models->size());
    }
    bool NonMinimalSolver(const std::vector<int>&, int*) const { return false; }
    void LeastSquares(const std::vector<int>&, int*) const {}

    double EvaluateModelOnPoint(int model, int point) const {
        ++plain_calls;
        return residual(model, point);
    }
    double EvaluateModelOnPoint(int model, int point, int* hash) const {
        ++hashed_calls;
        *hash = point < 8 ? 0 : point;
        return residual(model, point);
    }

    static double residual(int model, int point) {
        return model == point / 8 ? 4.0 : 16.0;
    }
};

struct DispatchOracle : ransac_lib::LocallyOptimizedEffectiveRANSAC<
                            int, std::vector<int>, DispatchSolver> {
    using LocallyOptimizedEffectiveRANSAC::ScoreModel;
};

void check_dispatch() {
    DispatchSolver solver;
    DispatchOracle oracle;
    ransac_lib::LORansacOptions options;
    options.min_num_iterations_ = 1;
    options.max_num_iterations_ = 1;
    options.random_seed_ = 17017;
    options.squared_inlier_threshold_ = threshold_squared;
    options.final_least_squares_ = false;
    int winner = -1;
    ransac_lib::RansacStatistics stats;
    int inliers = oracle.EstimateModel(options, solver, &winner, &stats);
    int entry_hashed_calls = solver.hashed_calls;
    double cluster_score = -1.0;
    double spread_score = -1.0;
    oracle.ScoreModel(solver, 0, threshold_squared, &cluster_score);
    oracle.ScoreModel(solver, 1, threshold_squared, &spread_score);
    if (winner != 0 || inliers != 8 || entry_hashed_calls != 0 ||
        solver.plain_calls == 0 || solver.hashed_calls != 32 ||
        cluster_score != 1.0 || spread_score != 8.0) {
        throw std::runtime_error("MeshLoc scoring dispatch changed");
    }
    std::cout << "dispatch\t" << winner << '\t' << inliers << '\t' << stats.best_model_score
              << '\t' << solver.plain_calls << '\t' << entry_hashed_calls
              << '\t' << solver.hashed_calls << '\t' << cluster_score << '\t' << spread_score << '\n';
}

int main() {
    run("cluster", {{338, 258}, {339, 259}, {340, 260}, {341, 261},
                    {342, 262}, {343, 263}, {342, 263}, {342, 263}}, 1);
    std::vector<Observation> spread = {{20, 20}, {400, 20}, {620, 20},
        {20, 400}, {400, 400}, {620, 400}, {20, 470}, {620, 470}};
    run("spread", spread, 8);
    std::reverse(spread.begin(), spread.end());
    run("spread_reversed", spread, 8);
    run("corners", {{0, 0}, {639, 0}, {0, 479}, {639, 479}}, 4);
    run("upper_left", {{20, 20}, {80, 50}, {180, 80}, {260, 100}}, 1);
    run("grid_lines", {{cx - 8.0, cy - 8.0}, {cx - 8.0001, cy - 8.0001},
        {cx + 7.9999, cy + 7.9999}, {cx + 8.0, cy + 8.0},
        {cx + 8.0001, cy + 8.0001}}, 2);
    run("gate", {{400, 400, 2.999}, {420, 400, 3.0}, {440, 400, 3.001},
                  {460, 400, 2.0, -1.0}}, 1);
    run("clamp", {{-2000, -1000}, {-1, -1}, {20000, 20000}, {30000, 30000}}, 2);
    run("no_points", {}, 0);
    check_dispatch();
}
