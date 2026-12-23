#include <cmath>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>

#include <Magnum/Math/Vector2.h>
#include <rapidjson/document.h>
#include <rapidjson/ostreamwrapper.h>
#include <rapidjson/prettywriter.h>

#include "esp/assets/MeshData.h"
#include "esp/nav/PathFinder.h"

namespace {
using Magnum::Vector3;
using rapidjson::Value;
using Writer = rapidjson::PrettyWriter<rapidjson::OStreamWrapper>;
using esp::nav::PathFinder;

Vector3 point(const Value& coordinates) {
  if (!coordinates.IsArray() || coordinates.Size() != 3)
    throw std::runtime_error("Expected a three-coordinate point");
  Vector3 result;
  for (rapidjson::SizeType i = 0; i < 3; ++i) {
    if (!coordinates[i].IsNumber() || !std::isfinite(coordinates[i].GetFloat()))
      throw std::runtime_error("Expected finite point coordinates");
    result[i] = coordinates[i].GetFloat();
  }
  return result;
}

void point(Writer& out, const Vector3& vector) {
  if (!std::isfinite(vector.x()) || !std::isfinite(vector.y()) ||
      !std::isfinite(vector.z())) {
    out.Null();
    return;
  }
  out.StartArray();
  for (float v : {vector.x(), vector.y(), vector.z()}) out.Double(v);
  out.EndArray();
}

void distance(Writer& out, float meters) {
  if (std::isfinite(meters)) out.Double(meters);
  else out.Null();
}

void query(Writer& out, PathFinder& detector, const Value& item, float heightDelta) {
  const auto start = point(item["start"]);
  const auto goal = point(item["goal"]);
  const auto snappedStart = detector.snapPoint(start);
  const auto snappedGoal = detector.snapPoint(goal);
  const bool startNavigable = detector.isNavigable(start, heightDelta);
  const bool goalNavigable = detector.isNavigable(goal, heightDelta);
  esp::nav::ShortestPath path;
  path.requestedStart = start;
  path.requestedEnd = goal;
  const bool found = detector.findPath(path);

  out.StartObject();
  out.Key("id"); out.String(item["id"].GetString());
  out.Key("start_navigable"); out.Bool(startNavigable);
  out.Key("goal_navigable"); out.Bool(goalNavigable);
  out.Key("start_island"); out.Int(detector.getIsland(start));
  out.Key("goal_island"); out.Int(detector.getIsland(goal));
  out.Key("snapped_start"); point(out, snappedStart);
  out.Key("snapped_goal"); point(out, snappedGoal);
  out.Key("snap_start_distance_m"); distance(out, (snappedStart - start).length());
  out.Key("snap_goal_distance_m"); distance(out, (snappedGoal - goal).length());
  out.Key("official_find_path"); out.Bool(found);
  out.Key("official_geodesic_distance_m"); distance(out, path.geodesicDistance);
  out.Key("official_waypoints"); out.StartArray();
  for (const auto& waypoint : path.points) point(out, waypoint);
  out.EndArray();
  out.Key("direct_step_endpoint");
  if (startNavigable && goalNavigable) point(out, detector.tryStepNoSliding(start, goal));
  else out.Null();
  out.EndObject();
}

void build(const char* meshFile, const char* meshOutput) {
  std::ifstream input(meshFile);
  std::size_t vertexCount = 0, triangleCount = 0;
  if (!(input >> vertexCount >> triangleCount) || vertexCount < 3 || triangleCount < 1)
    throw std::runtime_error("Invalid mesh header");
  esp::assets::MeshData mesh;
  mesh.vbo.resize(vertexCount);
  mesh.ibo.resize(3 * triangleCount);
  for (auto& v : mesh.vbo) {
    if (!(input >> v[0] >> v[1] >> v[2]))
      throw std::runtime_error("Could not read vertex");
  }
  for (auto& i : mesh.ibo) {
    if (!(input >> i) || i >= vertexCount)
      throw std::runtime_error("Invalid mesh vertex index");
  }

  esp::nav::NavMeshSettings settings;
  settings.setDefaults();
  settings.cellSize = 0.02f;
  settings.cellHeight = 0.01f;
  settings.agentRadius = 0.134f;
  settings.agentHeight = 0.19125f;
  settings.agentMaxSlope = 15.0f;
  settings.agentMaxClimb = 0.02f;
  PathFinder detector;
  if (!detector.build(settings, mesh) || !detector.saveNavMesh(meshOutput))
    throw std::runtime_error("Official PathFinder could not build/save NavMesh");
}

void evaluate(const char* meshFile, const char* queryFile, const char* output) {
  std::ifstream requests(queryFile);
  if (!requests) throw std::runtime_error("Could not open query input");
  const std::string text{std::istreambuf_iterator<char>(requests), {}};
  rapidjson::Document request;
  if (request.Parse(text.c_str()).HasParseError() || !request.IsObject() ||
      !request.HasMember("vertical_tolerance_m") || !request["vertical_tolerance_m"].IsNumber() ||
      !request.HasMember("paths") || !request["paths"].IsArray())
    throw std::runtime_error("Invalid navigation query document");

  PathFinder detector;
  if (!detector.loadNavMesh(meshFile))
    throw std::runtime_error("Official PathFinder could not load NavMesh");
  std::ofstream stream(output);
  if (!stream) throw std::runtime_error("Could not open output document");
  rapidjson::OStreamWrapper wrapped(stream);
  Writer out(wrapped);
  const auto bounds = detector.bounds();
  out.StartObject();
  out.Key("navigable_area_m2"); out.Double(detector.getNavigableArea());
  out.Key("bounds"); out.StartArray();
  point(out, bounds.first);
  point(out, bounds.second);
  out.EndArray();
  out.Key("island_count"); out.Int(detector.numIslands());
  out.Key("paths"); out.StartArray();
  for (const auto& item : request["paths"].GetArray()) {
    if (!item.IsObject() || !item.HasMember("id") || !item["id"].IsString() ||
        !item.HasMember("start") || !item.HasMember("goal"))
      throw std::runtime_error("Invalid path query");
    query(out, detector, item, request["vertical_tolerance_m"].GetFloat());
  }
  out.EndArray();
  out.EndObject();
  stream << '\n';
  if (!stream) throw std::runtime_error("Could not finish output document");
}
}  // namespace

int main(int argc, char** argv) {
  try {
    esp::logging::LoggingContext logging;
    if (argc == 4 && std::string(argv[1]) == "build") {
      build(argv[2], argv[3]);
    } else if (argc == 5 && std::string(argv[1]) == "query") {
      evaluate(argv[2], argv[3], argv[4]);
    } else {
      throw std::runtime_error(
          "Usage: phase13_habitat_nav build TRIANGLES NAVMESH\n"
          "       phase13_habitat_nav query NAVMESH QUERIES_JSON OUTPUT_JSON");
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
