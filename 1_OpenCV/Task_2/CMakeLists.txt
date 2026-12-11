cmake_minimum_required(VERSION 3.16)
project(OpenCV_Task_2 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc imgcodecs)

add_executable(part1_sign_detection src/part1_sign_detection.cpp)
target_include_directories(part1_sign_detection PRIVATE ${OpenCV_INCLUDE_DIRS})
target_compile_definitions(part1_sign_detection PRIVATE
    TASK2_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(part1_sign_detection PRIVATE ${OpenCV_LIBS})
