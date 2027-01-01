#!/usr/bin/env bash
# Builds FFmpeg 7.1 with the av2-vulkan libav2 decoder and encoder integrated.
# Works on Linux and Windows (Git Bash + MinGW-w64 GCC + gmake/make).
set -euo pipefail
# configure cannot use the backslashes of Windows.
export TMPDIR="${TMPDIR:-/tmp}"
TMPDIR="${TMPDIR//\\//}"

repo_root="$(cd "$(dirname "$0")/../.." && pwd)"
ffmpeg_dir="${FFMPEG_DIR:-$repo_root/target/ffmpeg}"
prefix_dir="${LIBAV2_PREFIX:-$repo_root/target/libav2-prefix}"
install_dir="${FFMPEG_INSTALL:-$repo_root/target/ffmpeg-install}"
jobs="${JOBS:-$(nproc 2>/dev/null || echo 4)}"
make_cmd="${MAKE:-$(command -v gmake || command -v make)}"

cargo build --release -p av2-ffi --manifest-path "$repo_root/Cargo.toml"

mkdir -p "$prefix_dir/include" "$prefix_dir/lib"
cp -f "$repo_root/crates/av2-ffi/include/av2.h" "$prefix_dir/include/av2.h"

if [ -f "$repo_root/target/release/av2.dll" ]; then
    dlltool -D av2.dll -d "$repo_root/crates/av2-ffi/av2.def" \
        -l "$prefix_dir/lib/libav2.dll.a"
elif [ -f "$repo_root/target/release/libav2.so" ]; then
    cp -f "$repo_root/target/release/libav2.so" "$prefix_dir/lib/libav2.so"
fi

if [ ! -d "$ffmpeg_dir/.git" ]; then
    git clone --depth 1 --branch release/7.1 https://github.com/FFmpeg/FFmpeg.git "$ffmpeg_dir"
fi

# Reset tracked files and remove previously added patch files so patch updates apply cleanly.
git -C "$ffmpeg_dir" checkout -- .
rm -f "$ffmpeg_dir/libavformat/av2obu.c"
git -C "$ffmpeg_dir" apply "$repo_root/contrib/ffmpeg-av2/ffmpeg-7.1-av2.patch"

cp -f "$repo_root/contrib/ffmpeg-av2/libav2dec.c" "$ffmpeg_dir/libavcodec/libav2dec.c"
cp -f "$repo_root/contrib/ffmpeg-av2/libav2enc.c" "$ffmpeg_dir/libavcodec/libav2enc.c"
if [ -f "$repo_root/target/release/av2.dll" ]; then
    cp -f "$repo_root/target/release/av2.dll" "$ffmpeg_dir/av2.dll"
fi

cd "$ffmpeg_dir"
./configure --prefix="$install_dir" \
    --cc="${CC:-gcc}" --disable-x86asm --disable-doc --disable-network \
    --disable-debug --disable-autodetect --disable-everything \
    --enable-ffmpeg --enable-ffprobe \
    --enable-protocol=file,pipe \
    --enable-demuxer=ivf,av2obu,rawvideo,yuv4mpegpipe,matroska,mov \
    --enable-muxer=ivf,av2obu,rawvideo,yuv4mpegpipe,null,framehash,md5,matroska,mp4 \
    --enable-decoder=libav2,rawvideo,h264,hevc,av1,vp9 \
    --enable-encoder=libav2,rawvideo,wrapped_avframe \
    --enable-parser=h264,hevc,av1,vp9 \
    --enable-filter=scale,format,null,fps,psnr,ssim,crop,pad \
    --enable-bsf=extract_extradata \
    --enable-libav2 \
    --extra-cflags="-I$prefix_dir/include" \
    --extra-ldflags="-L$prefix_dir/lib"
"$make_cmd" -j"$jobs"
