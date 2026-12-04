function(run_memory model lazy out)
    execute_process(
        COMMAND "${LLAMA_MEMORY}" --offline -m "${MODEL_DIR}/${model}.gguf"
            --device none -ngl 0 -c 512 -b 128 -ub 128 --lazy-mode "${lazy}"
        RESULT_VARIABLE result OUTPUT_VARIABLE stdout ERROR_VARIABLE stderr)
    if (NOT result STREQUAL "0")
        message(FATAL_ERROR "llama-memory failed for ${model} (--lazy-mode ${lazy}):\n${stdout}${stderr}")
    endif()
    if (NOT stdout MATCHES "Total projected memory: GPU=0 MiB  Host=[0-9]+ MiB")
        message(FATAL_ERROR "Missing memory totals:\n${stdout}")
    endif()
    set(${out} "${stdout}" PARENT_SCOPE)
endfunction()

run_memory(qwen4exp-moe off host)
if (NOT host MATCHES "Engram lookup table: [0-9.]+ MiB [(]([1-9][0-9]*) bytes[)], placement=Host, buffer=CPU")
    message(FATAL_ERROR "Expected a host-backed lookup table:\n${host}")
endif()
set(bytes "${CMAKE_MATCH_1}")

run_memory(qwen4exp-moe auto auto)
if (NOT auto MATCHES "[(]${bytes} bytes[)], placement=Host, buffer=CPU")
    message(FATAL_ERROR "Auto should keep this small lookup table on the host:\n${auto}")
endif()

run_memory(qwen4exp-moe on lazy)
if (NOT lazy MATCHES "[(]${bytes} bytes[)], placement=Disk [(]on-demand reads[)], buffer=CPU")
    message(FATAL_ERROR "Expected the same lookup table to be read lazily:\n${lazy}")
endif()

run_memory(llama-dense on no_table)
if (no_table MATCHES "Engram lookup table:")
    message(FATAL_ERROR "Reported a lookup table for a model without one:\n${no_table}")
endif()
