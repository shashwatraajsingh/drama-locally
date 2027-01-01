#!/bin/sh
# Checks mmap.patch on a fresh speech.cpp with a tiny made-up model. Needs git, CMake 3.20+ and a C++17 compiler.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

mkdir "$work/src"
cd "$work/src"
git init -q
git fetch -q --depth 1 https://github.com/nyosegawa/speech.cpp d3eba60fb4de349c8f182c892065f46aa15defec
git checkout -q FETCH_HEAD
git submodule update -q --init --recursive --depth 1
git apply "$here/mmap.patch"

cmake -S "$here" -B "$work/build" -DSPEECH_SRC="$work/src" -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build "$work/build" --target lowmem-check -j 4 >/dev/null
"$work/build/lowmem-check"
