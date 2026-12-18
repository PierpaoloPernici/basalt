# src/models/muse_glimmer/muse_glimmer.cmake - the Muse Glimmer 1.5 model library and its tests.
add_library(model_muse_glimmer STATIC
  src/models/muse_glimmer/adapter.cpp
  src/models/muse_glimmer/pretok_muse_glimmer.cpp
  src/models/muse_glimmer/loaded.cpp
  src/models/muse_glimmer/memory_plan.cpp)
target_include_directories(model_muse_glimmer PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src
  PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(model_muse_glimmer PUBLIC model tokenizer dense core ${_gpu_runtime_target})

if(BUILD_TESTING)
  add_executable(muse_glimmer_adapter_test tests/models/muse_glimmer/adapter_test.cpp)
  target_include_directories(muse_glimmer_adapter_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(muse_glimmer_adapter_test PRIVATE model_muse_glimmer ${_gpu_runtime_target})
  basalt_cpu_test(NAME muse_glimmer_adapter COMMAND muse_glimmer_adapter_test)
endif()
