option(USE_SYSTEM_NCNN "build with system libncnn" OFF)

if(ncnn_DIR)
    set(USE_SYSTEM_NCNN ON)
endif()

if(USE_SYSTEM_NCNN)
    find_package(ncnn CONFIG REQUIRED)
    if(NOT NCNN_VULKAN)
        message(FATAL_ERROR "magi2-ncnn-vulkan requires ncnn built with NCNN_VULKAN=ON")
    endif()
endif()

if(NOT USE_SYSTEM_NCNN)
    if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/ncnn/CMakeLists.txt"
        OR NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/ncnn/glslang/CMakeLists.txt")
        message(FATAL_ERROR "Initialize the submodules with git submodule update --init --recursive")
    endif()

    option(NCNN_INSTALL_SDK "" OFF)
    option(GLSLANG_ENABLE_INSTALL "" ${NCNN_INSTALL_SDK})
    option(NCNN_VULKAN "" ON)
    option(NCNN_BUILD_BENCHMARK "" OFF)
    option(NCNN_BUILD_TESTS "" OFF)
    option(NCNN_BUILD_TOOLS "" OFF)
    option(NCNN_BUILD_PNNX "" OFF)
    option(NCNN_BUILD_EXAMPLES "" OFF)
    if(NOT NCNN_VULKAN)
        message(FATAL_ERROR "magi2-ncnn-vulkan requires NCNN_VULKAN")
    endif()

    # ncnn and glslang select their own language standards independently of the client.
    function(magi2_add_ncnn)
        set(CMAKE_CXX_STANDARD 11)
        add_subdirectory(ncnn)
    endfunction()
    magi2_add_ncnn()
endif()

# Some ncnn SDKs define an inline C++11 forwarding constructor in allocator.h.
# MAGI-2 uses the regular constructor. Keep the overload declaration visible
# to C++03 clients without changing the SDK or its compiled library.
if(USE_SYSTEM_NCNN)
    get_target_property(ncnn_headers ncnn INTERFACE_INCLUDE_DIRECTORIES)
    find_file(magi2_ncnn_allocator allocator.h PATHS ${ncnn_headers} NO_DEFAULT_PATH)
else()
    set(magi2_ncnn_allocator "${CMAKE_CURRENT_SOURCE_DIR}/ncnn/src/allocator.h")
endif()
if(magi2_ncnn_allocator AND NOT MSVC)
    file(READ "${magi2_ncnn_allocator}" allocator_header)
    if(allocator_header MATCHES ": VkWeightAllocator\\(vkdev, false, preferred_block_size\\)")
        string(REGEX REPLACE ": VkWeightAllocator\\(vkdev, false, preferred_block_size\\)[ \t\r\n]*\\{[ \t\r\n]*\\}" ";"
               allocator_header "${allocator_header}")
        file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/ncnn_allocator_cxx03.h" CONTENT "@allocator_header@" @ONLY)
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${magi2_ncnn_allocator}")
        target_compile_options(magi2-ncnn-vulkan PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:SHELL:-include \"${CMAKE_CURRENT_BINARY_DIR}/ncnn_allocator_cxx03.h\">")
    endif()
endif()
