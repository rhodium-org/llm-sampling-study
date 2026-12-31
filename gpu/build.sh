#!/bin/sh
# needs glslc, a C++17 compiler and the Vulkan headers and loader; extra flags: CXXFLAGS, LDFLAGS
set -e
cd "$(dirname "$0")"
for f in *.comp; do ${GLSLC:-glslc} -O --target-env=vulkan1.2 "$f" -o "${f%.comp}.spv"; done
${CXX:-c++} -O2 -std=c++17 $CXXFLAGS vkrun.cpp -o vkrun ${LDFLAGS:--lvulkan}
