cmake_minimum_required(VERSION 3.16)
project(OpenCV_Task_1 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc imgcodecs highgui)

add_executable(part1_coin_extraction src/part1_coin_extraction.cpp)
target_include_directories(part1_coin_extraction PRIVATE ${OpenCV_INCLUDE_DIRS})
target_compile_definitions(part1_coin_extraction PRIVATE
    TASK1_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(part1_coin_extraction PRIVATE ${OpenCV_LIBS})

add_executable(part2_contour_area src/part2_contour_area.cpp)
target_include_directories(part2_contour_area PRIVATE ${OpenCV_INCLUDE_DIRS})
target_compile_definitions(part2_contour_area PRIVATE
    TASK1_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(part2_contour_area PRIVATE ${OpenCV_LIBS})
