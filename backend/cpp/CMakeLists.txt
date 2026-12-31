cmake_minimum_required(VERSION 3.20)
project(autofuse_cpu LANGUAGES CXX)

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)
find_package(OpenMP REQUIRED)

pybind11_add_module(autofuse_cpu MODULE cpu_kernels.cpp)
target_compile_features(autofuse_cpu PRIVATE cxx_std_20)
target_link_libraries(autofuse_cpu PRIVATE OpenMP::OpenMP_CXX)

if(MSVC)
    target_compile_options(autofuse_cpu PRIVATE /O2)
else()
    target_compile_options(autofuse_cpu PRIVATE -O3)
endif()

# MinGW's pthread-based OpenMP runtime must not be mixed with MSVC Python's CRT.
if(MINGW)
    target_link_options(autofuse_cpu PRIVATE -static -static-libgcc -static-libstdc++ -Wl,-Bstatic -lwinpthread)
    find_file(MINGW_GOMP_RUNTIME libgomp-1.dll
        HINTS "${CMAKE_CXX_COMPILER}/../bin"
        REQUIRED
    )
    foreach(runtime_name IN ITEMS libdl.dll libgcc_s_seh-1.dll libwinpthread-1.dll)
        find_file(MINGW_RUNTIME_${runtime_name} ${runtime_name}
            HINTS "${CMAKE_CXX_COMPILER}/../bin"
            REQUIRED
        )
        add_custom_command(TARGET autofuse_cpu POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${MINGW_RUNTIME_${runtime_name}}" "$<TARGET_FILE_DIR:autofuse_cpu>"
        )
    endforeach()
    add_custom_command(TARGET autofuse_cpu POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${MINGW_GOMP_RUNTIME}" "$<TARGET_FILE_DIR:autofuse_cpu>"
    )
endif()

set_target_properties(autofuse_cpu PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../app/execution"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../app/execution"
)
