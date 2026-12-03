cmake_minimum_required(VERSION 3.28.3)
project(point_stats LANGUAGES CXX)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_library(core STATIC
    modules/core/src/point.cpp
    modules/core/src/vec_math.cpp
)
target_include_directories(core PUBLIC modules/core/include)

add_library(stats STATIC
    modules/stats/src/summary.cpp
    modules/stats/src/bounding_box.cpp
)
target_include_directories(stats PUBLIC modules/stats/include)
target_link_libraries(stats PUBLIC core)

add_library(io STATIC
    modules/io/src/loader.cpp
    modules/io/src/printer.cpp
)
target_include_directories(io PUBLIC modules/io/include)
target_link_libraries(io PUBLIC core)

add_executable(analyzer apps/analyzer/main.cpp)
target_link_libraries(analyzer core stats io)

add_executable(validator apps/validator/main.cpp)
target_link_libraries(validator core io)
