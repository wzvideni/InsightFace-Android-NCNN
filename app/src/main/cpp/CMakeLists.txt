cmake_minimum_required(VERSION 3.10.2)
project("facerecognition")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(ncnn_DIR ${CMAKE_CURRENT_SOURCE_DIR}/ncnn/${ANDROID_ABI}/lib/cmake/ncnn)
find_package(ncnn REQUIRED)

add_library(
        facerecognition
        SHARED
        FaceDetector.cpp
        FaceRecognizer.cpp
        facerecognition.cpp
)

target_include_directories(
        facerecognition
        PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(
        facerecognition
        ncnn
        android
        jnigraphics
        log
)
