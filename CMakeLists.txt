cmake_minimum_required(VERSION 3.10)
project(Proyecto_TBSG CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

#usar las mismas opciones en los dos motores
set(OPTIONS -O3 -march=native)
if(MINGW)
    set(STATIC_LINK -static)
endif()

#compilar usearch + hnsw
add_executable(experiment_hnsw experimentos/experiment.cpp)
target_include_directories(experiment_hnsw PRIVATE usearch/include)
target_compile_options(experiment_hnsw PRIVATE ${OPTIONS})
target_link_libraries(experiment_hnsw PRIVATE ${STATIC_LINK})

#compilar usearch + tbsg
add_executable(experiment_tbsg experimentos/experiment.cpp)
target_include_directories(experiment_tbsg PRIVATE usearch/include)
target_compile_definitions(experiment_tbsg PRIVATE USE_TBSG)
target_compile_options(experiment_tbsg PRIVATE ${OPTIONS})
target_link_libraries(experiment_tbsg PRIVATE ${STATIC_LINK})
