# Copyright Contributors to the Open Shading Language project.
# SPDX-License-Identifier: BSD-3-Clause
# https://github.com/AcademySoftwareFoundation/OpenShadingLanguage

set (test_common_dir "${PROJECT_SOURCE_DIR}/src/test_common")

# The renderer core, shared by the testrender executable and libtestrender.
set (testrender_core_srcs
     shading.cpp
     simpleraytracer.cpp
     scene.cpp
     bvh.cpp)

find_package(Threads REQUIRED)

if (CMAKE_COMPILER_IS_INTELCLANG)
    # To better match existing test results
    add_compile_options("-fp-model=precise")
    # Better performance is likely by not requiring a precise floating point
    # model, although with slightly different numerical results.
endif ()

# The reusable library for embedding applications (such as MaterialX's graph
# editor).  It is CPU only.  OSL_USE_OPTIX is recorded in oslconfig.h and makes
# the renderer headers depend on the OptiX SDK, so an OptiX build does not make
# the library; it compiles the core directly into the executable (see below).
if (NOT OSL_USE_OPTIX)
    add_library (libtestrender STATIC ${testrender_core_srcs} session.cpp)
    set_target_properties (libtestrender
                           PROPERTIES
                           OUTPUT_NAME libtestrender${OSL_LIBNAME_SUFFIX}
                           PREFIX ""
                           POSITION_INDEPENDENT_CODE ON)

    # BSDL is a header-only interface library used to compile shading.cpp.  Copy
    # its include paths instead of exporting it as a link dependency of the
    # installed libtestrender target.
    get_target_property (_bsdl_includes BSDL INTERFACE_INCLUDE_DIRECTORIES)
    target_include_directories (libtestrender
                                BEFORE PRIVATE ${OpenImageIO_INCLUDES})
    target_include_directories (libtestrender PRIVATE ${_bsdl_includes})
    add_dependencies (libtestrender genluts)
    target_link_libraries (libtestrender
                           PUBLIC
                               oslexec oslquery oslcomp
                               Threads::Threads)

    # The library is always built when the testrender executable is (it is the
    # executable's core), but only installed for embedding when requested.
    if (OSL_BUILD_TESTRENDER_LIB)
        install_targets (libtestrender)
    endif ()
endif ()

if (NOT (OSL_BUILD_TESTS AND BUILD_TESTING))
    return ()
endif ()

# The 'testrender' executable
set (testrender_srcs
     testrender.cpp
     scene_xml.cpp)

if (OSL_USE_OPTIX)
    # NVCC_COMPILE and MAKE_CUDA_BITCODE use custom commands rather than the
    # target's include directories.
    list (APPEND OSL_CUDA_INCLUDE_DIRS "${PROJECT_SOURCE_DIR}/src")
    list (APPEND testrender_srcs ${testrender_core_srcs} optixraytracer.cpp)
    set (testrender_cuda_srcs
        cuda/optix_raytracer.cu
        )

    set (testrender_rend_lib_srcs
        "${test_common_dir}/cuda/rend_lib.cu"
        "${test_common_dir}/rs_simplerend.cpp"
        )

    # We need to make sure that the PTX files are regenerated whenever these
    # files change.
    set (testrender_cuda_headers
        "${test_common_dir}/cuda/rend_lib.h"
        "${test_common_dir}/render_state.h"
        "${test_common_dir}/rs_strdecls.h"
        background.h
        optics.h
        render_params.h
        raytracer.h
        sampling.h
        shading.h
        shading.cpp
        simpleraytracer.cpp
        )
    list (APPEND exec_headers
        "${test_common_dir}/cuda/rend_lib.h"
        "${test_common_dir}/render_state.h"
        "${test_common_dir}/rs_strdecls.h")

    # Generate PTX for all of the CUDA files
    foreach (cudasrc ${testrender_cuda_srcs})
        NVCC_COMPILE ( ${cudasrc} "${testrender_cuda_headers}" ptx_generated "" BSDL)
        list (APPEND ptx_list ${ptx_generated})
    endforeach ()

    # Compile the renderer-supplied shadeops (rend_lib) to LLVM bitcode and PTX
    add_compile_definitions (OSL_LLVM_CUDA_BITCODE)
    CUDA_SHADEOPS_COMPILE ( "rend_lib_testrender"
        rend_lib_bc
        rend_lib_ptx
        "${testrender_rend_lib_srcs}"
        "${testrender_cuda_headers}"
    )

    # Serialize the linked bitcode into a CPP file to be embedded in the current target binary
    set (rend_lib_bc_cuda_cpp "${CMAKE_CURRENT_BINARY_DIR}/rend_lib_cuda.bc.cpp")
    MAKE_EMBEDDED_CPP( "rend_lib_llvm_compiled_ops" ${rend_lib_bc_cuda_cpp} ${rend_lib_bc} )
    list (APPEND testrender_srcs ${rend_lib_bc_cuda_cpp})
    list (APPEND ptx_list ${rend_lib_ptx})

    add_custom_target (testrender_ptx ALL
        DEPENDS ${ptx_list} ${testrender_cuda_headers}
        SOURCES ${testrender_cuda_srcs} )

    # Install the PTX files in a fixed location so that they can be
    # loaded at run time
    install (FILES ${ptx_list}
             DESTINATION ${OSL_PTX_INSTALL_RELDIR})
endif()

add_executable (testrender ${testrender_srcs})

target_include_directories (testrender BEFORE PRIVATE
                            ${OpenImageIO_INCLUDES} "${PROJECT_SOURCE_DIR}/src")

target_link_libraries (testrender
    PRIVATE
        $<TARGET_NAME_IF_EXISTS:libtestrender>
        oslexec oslquery oslcomp BSDL
        pugixml::pugixml
        Threads::Threads)

if (OSL_USE_OPTIX)
    add_dependencies(testrender testrender_ptx)
endif ()

osl_optix_target (testrender)

install ( TARGETS testrender RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} )

if (TARGET libtestrender)
    add_executable (testrender_session_test session_test.cpp)
    target_link_libraries (testrender_session_test PRIVATE libtestrender)
    target_compile_definitions (testrender_session_test PRIVATE
        TESTRENDER_STDOSL_PATH="${PROJECT_SOURCE_DIR}/src/shaders/stdosl.h")
    set_target_properties (testrender_session_test PROPERTIES FOLDER "Unit Tests")
    add_test (NAME unit_testrender_session COMMAND testrender_session_test)
    # With statistics on, the shading system reports while it is destroyed,
    # which checks that a session is torn down in a safe order.
    set_tests_properties (unit_testrender_session PROPERTIES
        ENVIRONMENT "OSL_OPTIONS=statistics:level=1")
endif ()
