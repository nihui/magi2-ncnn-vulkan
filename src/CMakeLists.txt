cmake_minimum_required(VERSION 3.18)
project(magi2-ncnn-vulkan LANGUAGES C CXX)

include(GNUInstallDirs)
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}")

if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the build type" FORCE)
endif()

get_filename_component(MAGI2_PROJECT_DIR "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)

add_executable(magi2-ncnn-vulkan
    file_path.cpp
    main.cpp
    pipeline.cpp
    generation_memory.cpp
    host_memory.cpp
    image_io.cpp
    video_io.cpp
    webm_video.cpp
    unicode.cpp
    tokenizer.cpp
    text_memory.cpp
    text_encoder.cpp
    text_ops.cpp
    image_encoder.cpp
    resample.cpp
    audio_vae.cpp
    snake.cpp
    vae_graph.cpp
    spatial_memory.cpp
    video_memory.cpp
    video_vae.cpp
    video_layers.cpp
    transformer.cpp
    refiner_memory.cpp
    refiner.cpp
    refiner_ops.cpp
    refiner_core.cpp
    refiner_sequence.cpp
    preview_sequence.cpp
    preview_projection.cpp
    memory_pool.cpp
    preview_memory.cpp
    preview_layer.cpp
    preview_core.cpp
    preview_ops.cpp
    attention.cpp
    expert_bank.cpp
    moe_experts.cpp
    moe_router.cpp
    linear.cpp
    mhc.cpp
    scheduler.cpp
    weights.cpp)
set_target_properties(magi2-ncnn-vulkan PROPERTIES CXX_STANDARD 98 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO)
target_compile_definitions(magi2-ncnn-vulkan PRIVATE __STDC_CONSTANT_MACROS __STDC_LIMIT_MACROS __STDC_FORMAT_MACROS)

file(GLOB shader_sources CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shader/*.comp")
foreach(shader IN LISTS shader_sources)
    get_filename_component(name "${shader}" NAME_WE)
    file(READ "${shader}" source)
    string(REPLACE "\\" "\\\\" source "${source}")
    string(REPLACE "\"" "\\\"" source "${source}")
    string(REPLACE "\n" "\\n\"\n\"" source "${source}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${shader}")
    file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/shader/${name}.comp.h"
         CONTENT "static const char @name@[] =\n\"@source@\";\n" @ONLY)
endforeach()
target_include_directories(magi2-ncnn-vulkan PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/shader")
if(WIN32)
    if(MSVC)
        target_sources(magi2-ncnn-vulkan PRIVATE magi2.manifest)
    else()
        enable_language(RC)
        target_sources(magi2-ncnn-vulkan PRIVATE windows.rc)
        set_source_files_properties(windows.rc PROPERTIES OBJECT_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/magi2.manifest")
    endif()
endif()
option(NCNN_DISABLE_RTTI "Build without C++ RTTI" ON)
option(NCNN_DISABLE_EXCEPTION "Build without C++ exceptions" ON)
set(magi2_cxx_options "")
if(MSVC)
    if(NCNN_DISABLE_RTTI)
        list(APPEND magi2_cxx_options /GR-)
    endif()
    if(NCNN_DISABLE_EXCEPTION)
        list(APPEND magi2_cxx_options /EHs-c- /D_HAS_EXCEPTIONS=0)
    endif()
elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    if(NCNN_DISABLE_RTTI)
        list(APPEND magi2_cxx_options -fno-rtti)
    endif()
    if(NCNN_DISABLE_EXCEPTION)
        list(APPEND magi2_cxx_options -fno-exceptions)
    endif()
endif()
target_compile_options(magi2-ncnn-vulkan PRIVATE ${magi2_cxx_options})

include(deps_ncnn.cmake)
include(deps_codec.cmake)
find_package(Threads REQUIRED)
target_link_libraries(magi2-ncnn-vulkan PRIVATE ncnn ${DEPS_CODEC_LIBRARIES} Threads::Threads)


install(TARGETS magi2-ncnn-vulkan RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES "${MAGI2_PROJECT_DIR}/README.md" "${MAGI2_PROJECT_DIR}/LICENSE"
    DESTINATION ${CMAKE_INSTALL_DATADIR}/doc/magi2-ncnn-vulkan)
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/ncnn/LICENSE.txt"
    DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/magi2-ncnn-vulkan RENAME ncnn-LICENSE.txt OPTIONAL)
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/ncnn/glslang/LICENSE.txt"
    DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/magi2-ncnn-vulkan RENAME glslang-LICENSE.txt OPTIONAL)

install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/unicode/LICENSE.txt"
    DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/magi2-ncnn-vulkan RENAME unicode-LICENSE.txt)
