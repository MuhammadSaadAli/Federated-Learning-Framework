cmake_minimum_required(VERSION 3.18)
project(fl_sim CXX)
set(CMAKE_CXX_STANDARD 20)  # current LibTorch needs C++20
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Debug builds of LibTorch code are very slow
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Torch REQUIRED)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")
find_package(Threads REQUIRED)

# Use a system nlohmann_json if present, otherwise download it
find_package(nlohmann_json QUIET)
if(NOT nlohmann_json_FOUND)
  include(FetchContent)
  FetchContent_Declare(json URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz)
  FetchContent_MakeAvailable(json)
endif()

# Shared code, used by the simulator and the test
add_library(fl_core
  include/models/AlexNet.cpp
  include/data/Dataset.cpp
  include/aggregation/FedAvgAggregator.cpp
  include/communication/TcpCommunicator.cpp
  include/nodes/Nodes.cpp)
target_include_directories(fl_core PUBLIC include)
target_link_libraries(fl_core PUBLIC ${TORCH_LIBRARIES} nlohmann_json::nlohmann_json Threads::Threads)

add_executable(fl_sim src/main.cpp)
target_link_libraries(fl_sim fl_core)

add_executable(test_fedavg tests/test_fedavg.cpp)
target_link_libraries(test_fedavg fl_core)
