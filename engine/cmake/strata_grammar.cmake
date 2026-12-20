# cmake/strata_grammar.cmake - GPU-agnostic C++17 grammar constraint library (optional XGrammar static link).
# Included from engine/CMakeLists.txt (CPU/CUDA/HIP) and engine/metal/CMakeLists.txt (Apple Silicon Metal).

option(STRATA_WITH_XGRAMMAR "Link XGrammar C++17 static library for constrained decoding" OFF)
set(STRATA_XGRAMMAR_DIR "" CACHE PATH "Install prefix of libxgrammar (include/xgrammar, include/dlpack, lib/libxgrammar.a)")

if(NOT TARGET strata_grammar)
  get_filename_component(_strata_grammar_root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
  add_library(strata_grammar STATIC
    "${_strata_grammar_root}/src/grammar/constrained.cpp"
    "${_strata_grammar_root}/src/grammar/vocab_json.cpp")
  target_include_directories(strata_grammar PUBLIC "${_strata_grammar_root}/include")
  target_compile_features(strata_grammar PUBLIC cxx_std_17)

  if(STRATA_WITH_XGRAMMAR)
    if(NOT EXISTS "${STRATA_XGRAMMAR_DIR}/include/xgrammar/xgrammar.h")
      message(FATAL_ERROR "STRATA_WITH_XGRAMMAR=ON requires STRATA_XGRAMMAR_DIR with include/xgrammar/xgrammar.h (got '${STRATA_XGRAMMAR_DIR}')")
    endif()
    find_library(STRATA_XGRAMMAR_LIB NAMES xgrammar
      HINTS "${STRATA_XGRAMMAR_DIR}/lib" "${STRATA_XGRAMMAR_DIR}/lib64" NO_DEFAULT_PATH REQUIRED)
    find_package(Threads REQUIRED)
    target_include_directories(strata_grammar PRIVATE "${STRATA_XGRAMMAR_DIR}/include")
    target_link_libraries(strata_grammar PUBLIC "${STRATA_XGRAMMAR_LIB}" Threads::Threads)
    target_compile_definitions(strata_grammar PUBLIC STRATA_HAVE_XGRAMMAR=1)
  endif()
endif()
