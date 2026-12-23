# Regression tests for the Potluck fork's own changes (CHANGELOG_FOR_POTLUCK.md, Part 2, "Tests").
# Run only these: ctest -L potluck. They need python3 with numpy (for gguf-py), llama-server, ggml-rpc-server,
# llama-fit-params, test-llama-archs and test-user-tensor-data.

add_library(potluck-seek-stall MODULE seek-stall.c)
target_link_libraries(potluck-seek-stall PRIVATE ${CMAKE_DL_LIBS})

# change 1: the user set_tensor_data callback of llama_model_init_from_user, called by the parallel loader threads
add_executable(test-user-tensor-data test-user-tensor-data.cpp)
target_compile_features(test-user-tensor-data PRIVATE cxx_std_17)
target_link_libraries(test-user-tensor-data PRIVATE llama ggml)

set(POTLUCK_TEST_CMD
    python3 ${CMAKE_CURRENT_SOURCE_DIR}/potluck_tests.py
    --server     $<TARGET_FILE:llama-server>
    --rpc-server $<TARGET_FILE:ggml-rpc-server>
    --seek-stall $<TARGET_FILE:potluck-seek-stall>
    --fit-params $<TARGET_FILE:llama-fit-params>
    --archs      $<TARGET_FILE:test-llama-archs>
    --user-data  $<TARGET_FILE:test-user-tensor-data>
    --work       ${CMAKE_CURRENT_BINARY_DIR}/work)

function(potluck_test name)
    add_test(NAME potluck-${name} COMMAND ${POTLUCK_TEST_CMD} ${name})
    # the cases start several servers each; one at a time keeps ports and memory predictable
    set_tests_properties(potluck-${name} PROPERTIES LABELS potluck RESOURCE_LOCK potluck TIMEOUT 900)
    if (NOT name STREQUAL "model")
        set_property(TEST potluck-${name} APPEND PROPERTY FIXTURES_REQUIRED potluck-model)
    endif()
    if (NOT name STREQUAL "model" AND NOT name STREQUAL "reference")
        set_property(TEST potluck-${name} APPEND PROPERTY FIXTURES_REQUIRED potluck-reference)
    endif()
endfunction()

potluck_test(model)
set_tests_properties(potluck-model PROPERTIES FIXTURES_SETUP potluck-model)
potluck_test(reference)
set_tests_properties(potluck-reference PROPERTIES FIXTURES_SETUP potluck-reference)

potluck_test(rpc-hello-flags)
potluck_test(rpc-path-confinement)
potluck_test(parallel-upload-output)
potluck_test(parallel-upload-concurrent-mmap)
potluck_test(parallel-upload-concurrent-no-mmap)
potluck_test(parallel-upload-final-progress)
potluck_test(parallel-upload-check-tensors)
potluck_test(parallel-upload-user-data)
potluck_test(loader-race-no-mmap)
potluck_test(loader-race-mmap)
potluck_test(file-load-required)
potluck_test(file-load-no-capability)
potluck_test(file-load-refused)
potluck_test(file-load-identity-mismatch)
potluck_test(file-load-fallback)
potluck_test(file-load-timeout)
potluck_test(file-load-digest)
potluck_test(rpc-supports-op-batched)
potluck_test(set-tensor-delta)
potluck_test(kv-pad-graph-reuse)
potluck_test(fit-print-json)
potluck_test(known-gap-unreachable-worker-loads-locally)
potluck_test(spec-ngram-replay)
potluck_test(draft-rollback-archs)

# change 24: the recurrent rollback window from every drafter, the draft cap, the ngram-mod cut (no model needed)
add_executable(test-spec-rs-window test-spec-rs-window.cpp)
target_compile_features(test-spec-rs-window PRIVATE cxx_std_17)
target_link_libraries(test-spec-rs-window PRIVATE llama-common)
add_test(NAME potluck-spec-rs-window COMMAND $<TARGET_FILE:test-spec-rs-window>)
set_tests_properties(potluck-spec-rs-window PROPERTIES LABELS potluck TIMEOUT 120)
