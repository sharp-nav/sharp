cmake_minimum_required(VERSION 3.10)
project(mapadapt_py CXX)
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_BUILD_TYPE Release)
find_package(pybind11 REQUIRED)
find_package(Eigen3 REQUIRED)
# The catkin workspace with MAP-ADAPT: -DWS=<path>, or $MAPADAPT_ROOT/catkin_ws
if(NOT WS)
  set(WS $ENV{MAPADAPT_ROOT}/catkin_ws)
endif()
pybind11_add_module(mapadapt_py mapadapt_py.cc)
target_include_directories(mapadapt_py PRIVATE
  ${WS}/src/MAP-ADAPT/voxblox/include ${WS}/devel/include
  ${WS}/src/minkindr/minkindr/include ${EIGEN3_INCLUDE_DIR})
target_link_directories(mapadapt_py PRIVATE ${WS}/devel/lib)
target_link_libraries(mapadapt_py PRIVATE voxblox voxblox_proto glog gflags protobuf)
set_target_properties(mapadapt_py PROPERTIES
  BUILD_RPATH "\$ORIGIN/lib;${WS}/devel/lib" INSTALL_RPATH "\$ORIGIN/lib;${WS}/devel/lib")
