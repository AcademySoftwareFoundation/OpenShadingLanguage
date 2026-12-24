# Copyright Contributors to the Open Shading Language project.
# SPDX-License-Identifier: BSD-3-Clause
# https://github.com/AcademySoftwareFoundation/OpenShadingLanguage

set_cache (BSDL_BUILD_VERSION 0.2 "BSDL version for local builds")
set (BSDL_GIT_REPOSITORY
     "https://github.com/AcademySoftwareFoundation/OpenShadingLanguage-BSDL")
set_cache (BSDL_GIT_TAG "v${BSDL_BUILD_VERSION}"
           "BSDL git tag to checkout")
set_cache (BSDL_GIT_COMMIT "16c4495510ff4781feab2a7003181c3c58b190e9"
           "BSDL commit hash to verify tag against")

build_dependency_with_cmake (BSDL
    VERSION         ${BSDL_BUILD_VERSION}
    GIT_REPOSITORY  ${BSDL_GIT_REPOSITORY}
    GIT_TAG         ${BSDL_GIT_TAG}
    GIT_COMMIT      ${BSDL_GIT_COMMIT}
    CMAKE_ARGS
        -D BSDL_BUILD_TOOLS=OFF
        -D BUILD_TESTING=OFF
        -D BSDL_WARNINGS_AS_ERRORS=OFF
        -D CMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
        -D Imath_DIR=${Imath_DIR}
    )

set (BSDL_REFIND TRUE)
set (BSDL_REFIND_ARGS CONFIG)
set (BSDL_REFIND_VERSION ${BSDL_BUILD_VERSION})
