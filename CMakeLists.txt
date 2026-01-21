cmake_minimum_required(VERSION 4.1)
project(EdgeDetection)

set(CMAKE_CXX_STANDARD 20)

set(OpenCV_DIR "C:/opencv/build")

find_package(OpenCV REQUIRED)

add_executable(EdgeDetection main.cpp)

target_link_libraries(EdgeDetection ${OpenCV_LIBS})
