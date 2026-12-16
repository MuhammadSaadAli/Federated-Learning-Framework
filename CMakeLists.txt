cmake_minimum_required(VERSION 3.18)
project(fl_framework LANGUAGES CXX)

# Recent libtorch headers (2.x, late 2026) refuse to compile below C++20.
# Older libtorch versions (C++17) also work fine when compiled as C++20.
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Release by default, because debug libtorch code is very slow.
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# libtorch: pass -DCMAKE_PREFIX_PATH=/path/to/libtorch (see README for the pip shortcut).
find_package(Torch REQUIRED)
# TORCH_CXX_FLAGS carries the correct _GLIBCXX_USE_CXX11_ABI setting for your libtorch build.
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")

find_package(Threads REQUIRED)

# nlohmann_json: use the system copy if there is one, otherwise download it.
find_package(nlohmann_json 3.9 QUIET)
if(NOT nlohmann_json_FOUND)
  include(FetchContent)
  FetchContent_Declare(
    nlohmann_json
    URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  FetchContent_MakeAvailable(nlohmann_json)
endif()

# All framework code is header-only, so one INTERFACE target is enough.
add_library(fl_core STATIC
  include/core/Config.cpp
  include/core/SimulationRunner.cpp
  include/models/DummyMLP.cpp
  include/data/DummyDataGenerator.cpp
  include/aggregation/FedAvgAggregator.cpp
  include/aggregation/AggregatorFactory.cpp
  include/communication/InMemoryCommunicator.cpp
  include/nodes/Agent.cpp
  include/nodes/Server.cpp)
target_include_directories(fl_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(fl_core PUBLIC
  ${TORCH_LIBRARIES}
  nlohmann_json::nlohmann_json
  Threads::Threads)

add_executable(fl_sim src/main.cpp)
target_link_libraries(fl_sim PRIVATE fl_core)

# Tests (run with: ctest --output-on-failure)
option(FL_BUILD_TESTS "Build the tests" ON)
if(FL_BUILD_TESTS)
  enable_testing()
  add_executable(test_fedavg tests/test_fedavg.cpp)
  target_link_libraries(test_fedavg PRIVATE fl_core)
  add_test(NAME fedavg_unit COMMAND test_fedavg)

  add_executable(test_simulation tests/test_simulation.cpp)
  target_link_libraries(test_simulation PRIVATE fl_core)
  add_test(NAME simulation_integration COMMAND test_simulation)
endif()
