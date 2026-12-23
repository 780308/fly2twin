cmake_minimum_required(VERSION 3.20)
project(phase13_habitat_nav LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(HABITAT_SOURCE "" CACHE PATH "Pinned Habitat-GS checkout")
set(habitat "${HABITAT_SOURCE}/src")
set(deps "${habitat}/deps")
set(RECAST_SOURCE "${deps}/recastnavigation" CACHE PATH "Pinned Recast source")
set(RAPIDJSON_SOURCE "${deps}/rapidjson" CACHE PATH "Pinned RapidJSON source")
set(CORRADE_WITH_INTERCONNECT OFF CACHE BOOL "")
set(CORRADE_BUILD_STATIC ON CACHE BOOL "")
add_subdirectory("${deps}/corrade" corrade EXCLUDE_FROM_ALL)

# PathFinder's official JSON include reaches Magnum's graphics declarations.
# The executable does not create a GL context or load a renderer.
set(MAGNUM_WITH_GL ON CACHE BOOL "")
set(MAGNUM_WITH_AUDIO OFF CACHE BOOL "")
set(MAGNUM_BUILD_STATIC ON CACHE BOOL "")
add_subdirectory("${deps}/magnum" magnum EXCLUDE_FROM_ALL)

include(GNUInstallDirs)
add_subdirectory("${RECAST_SOURCE}/Recast" recast EXCLUDE_FROM_ALL)
add_subdirectory("${RECAST_SOURCE}/Detour" detour EXCLUDE_FROM_ALL)
target_compile_definitions(Detour PUBLIC DT_VIRTUAL_QUERYFILTER)

foreach(component IN ITEMS core gfx physics sensor)
  configure_file(
      "${habitat}/esp/${component}/configure.h.cmake"
      "${CMAKE_CURRENT_BINARY_DIR}/esp/${component}/configure.h"
  )
endforeach()
add_executable(phase13_habitat_nav
    nav.cpp
    "${habitat}/esp/nav/PathFinder.cpp"
    "${habitat}/esp/core/Logging.cpp"
    "${habitat}/esp/core/Check.cpp"
    "${habitat}/esp/io/Json.cpp"
    "${habitat}/esp/io/JsonEspTypes.cpp"
)
target_include_directories(phase13_habitat_nav PRIVATE
    "${habitat}" "${CMAKE_CURRENT_BINARY_DIR}"
)
target_include_directories(phase13_habitat_nav SYSTEM PRIVATE
    "${RAPIDJSON_SOURCE}/include"
)
target_compile_options(phase13_habitat_nav PRIVATE -ffunction-sections -fdata-sections)
target_link_options(phase13_habitat_nav PRIVATE -Wl,--gc-sections)
target_link_libraries(phase13_habitat_nav PRIVATE
    CorradeUtility Magnum Recast Detour
)
