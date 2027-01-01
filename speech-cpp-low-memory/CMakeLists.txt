# Builds check.cpp against a patched speech.cpp. check.sh runs it.
cmake_minimum_required(VERSION 3.20)
project(lowmem-check C CXX)
set(SPEECH_SRC "" CACHE PATH "a patched checkout of speech.cpp")
add_subdirectory(${SPEECH_SRC} speech.cpp EXCLUDE_FROM_ALL)
add_executable(lowmem-check check.cpp)
target_link_libraries(lowmem-check PRIVATE speechcommon)
