# Automatically configure Homebrew libomp for Apple Clang on macOS
if(APPLE AND CMAKE_CXX_COMPILER_ID MATCHES "AppleClang")
    set(_ECHO_LIBOMP_CANDIDATES
        "/opt/homebrew/opt/libomp"
        "/usr/local/opt/libomp"
    )
    foreach(_prefix IN LISTS _ECHO_LIBOMP_CANDIDATES)
        if(EXISTS "${_prefix}/lib/libomp.dylib" AND EXISTS "${_prefix}/include/omp.h")
            set(OpenMP_C_FLAGS "-Xpreprocessor -fopenmp -I${_prefix}/include" CACHE STRING "" FORCE)
            set(OpenMP_C_LIB_NAMES "omp" CACHE STRING "" FORCE)
            set(OpenMP_CXX_FLAGS "-Xpreprocessor -fopenmp -I${_prefix}/include" CACHE STRING "" FORCE)
            set(OpenMP_CXX_LIB_NAMES "omp" CACHE STRING "" FORCE)
            set(OpenMP_omp_LIBRARY "${_prefix}/lib/libomp.dylib" CACHE FILEPATH "" FORCE)
            set(OpenMP_ROOT "${_prefix}" CACHE PATH "" FORCE)
            message(STATUS "ECHO: Configured AppleClang OpenMP via Homebrew libomp at ${_prefix}")
            break()
        endif()
    endforeach()
endif()
