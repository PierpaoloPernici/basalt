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
  add_executable(muse_glimmer_forward_parity tests/models/muse_glimmer/forward_parity_test.cpp)
  target_include_directories(muse_glimmer_forward_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(muse_glimmer_forward_parity PRIVATE model_muse_glimmer ${_gpu_runtime_target})
  basalt_gpu_test(NAME muse_glimmer_forward_parity COMMAND muse_glimmer_forward_parity)
  set_tests_properties(muse_glimmer_forward_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 1200)
  add_executable(muse_glimmer_draft_parity tests/models/muse_glimmer/draft_parity_test.cpp)
  target_include_directories(muse_glimmer_draft_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(muse_glimmer_draft_parity PRIVATE model_muse_glimmer ${_gpu_runtime_target})
  basalt_gpu_test(NAME muse_glimmer_draft_parity COMMAND muse_glimmer_draft_parity)
  set_tests_properties(muse_glimmer_draft_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 1200)
  add_executable(muse_glimmer_vision_parity tests/models/muse_glimmer/vision_parity_test.cpp)
  target_include_directories(muse_glimmer_vision_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(muse_glimmer_vision_parity PRIVATE model_muse_glimmer ${_gpu_runtime_target})
  basalt_gpu_test(NAME muse_glimmer_vision_parity COMMAND muse_glimmer_vision_parity)
  set_tests_properties(muse_glimmer_vision_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  add_executable(muse_glimmer_kv_state tests/models/muse_glimmer/kv_state_test.cpp)
  target_include_directories(muse_glimmer_kv_state PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(muse_glimmer_kv_state PRIVATE model_muse_glimmer ${_gpu_runtime_target})
  basalt_gpu_test(NAME muse_glimmer_kv_state COMMAND muse_glimmer_kv_state)
  set_tests_properties(muse_glimmer_kv_state PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 1200)
endif()
