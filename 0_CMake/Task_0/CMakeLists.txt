cmake_minimum_required(VERSION 3.28.3)
project(point_stats LANGUAGES CXX)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_executable(analyzer
    apps/analyzer/main.cpp
    modules/core/src/point.cpp
    modules/core/src/vec_math.cpp
    modules/stats/src/summary.cpp
    modules/stats/src/bounding_box.cpp
    modules/io/src/loader.cpp
    modules/io/src/printer.cpp
)
target_include_directories(analyzer PRIVATE
    modules/core/include
    modules/stats/include
    modules/io/include
)
