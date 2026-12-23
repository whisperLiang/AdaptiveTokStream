#!/bin/bash
# Private builds. The only SHM instrumentation surrounds the encoder call.
set -eu
cd "$(dirname "$0")/../../.."
mkdir -p artifacts/sumi_motivation/build
cd artifacts/sumi_motivation/build
if [ ! -f shm.tar.gz ]; then
  curl -fLsS --retry 2 'https://vcgit.hhi.fraunhofer.de/jvet/SHM/-/archive/SHM-12.4/SHM-SHM-12.4.tar.gz' -o shm.tar.gz
fi
echo "2b9c556bc0fca6f4e84b0f04e6651953f7a7414eb0c98936a32f0f7a6d537a87  shm.tar.gz" | sha256sum -c -
if [ ! -x shm/bin/TAppEncoderStatic ]; then
  mkdir -p shm
  tar -xf shm.tar.gz -C shm --strip-components=1
  sed -i 's/ -Werror/ -march=native/g' shm/build/linux/common/makefile.base
  sed -i '1i#include <time.h>
  /cTAppEncTop.encode();/i\  struct timespec t0,t1; clock_gettime(CLOCK_MONOTONIC,\&t0);
  /cTAppEncTop.encode();/a\  clock_gettime(CLOCK_MONOTONIC,\&t1); fprintf(stderr,"ENC_NS %lld %lld\\n",t0.tv_sec*1000000000LL+t0.tv_nsec,t1.tv_sec*1000000000LL+t1.tv_nsec);
  ' shm/source/App/TAppEncoder/encmain.cpp
  make -C shm/build/linux release -j12 >shm-build.log 2>&1
fi
if [ ! -d kvazaar ]; then
  git clone https://github.com/ultravideo/scalable-kvazaar.git kvazaar
  git -C kvazaar checkout --detach b97b6a9ea57c6d126fdf5f489e48e94464e3ea68
fi
test "$(git -C kvazaar rev-parse HEAD)" = b97b6a9ea57c6d126fdf5f489e48e94464e3ea68
if [ ! -x kvazaar/src/kvazaar ]; then
  cd kvazaar
  ./autogen.sh > ../auto.log 2>&1
  ./configure --disable-shared CFLAGS="-O3 -march=native" > ../configure.log 2>&1
  make -j10 > ../make.log 2>&1
fi
