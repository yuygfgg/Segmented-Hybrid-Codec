# Build FFmpeg for the singing path

The encoder invokes `libfdk_xhe_aac` in two passes. The decoder uses `libfdk_aac` with dynamic range control disabled. These commands build the required libraries and executable into a local prefix on Linux. Run them in a build directory with Git, a C/C++ toolchain, autoconf, automake, libtool, pkg-config, make and NASM available.

```bash
prefix="$PWD/install"
git clone --depth 1 --branch v3.0.0 https://github.com/mstorsjo/fdk-aac.git
(
  cd fdk-aac
  ./autogen.sh
  ./configure --prefix="$prefix" --disable-shared --enable-static
  make -j4 && make install
)

git clone https://github.com/FFmpeg/FFmpeg.git
(
  cd FFmpeg
  git checkout 1a54c7b714e1953902a78b8269259124c1161e1c
  PKG_CONFIG_PATH="$prefix/lib/pkgconfig" ./configure --prefix="$prefix" \
    --enable-nonfree --enable-libfdk-aac --enable-libfdk-xhe-aac \
    --disable-doc --disable-shared --enable-static --pkg-config-flags=--static
  make -j4 && make install
)
"$prefix/bin/ffmpeg" -hide_banner -encoders | grep -w libfdk_xhe_aac
"$prefix/bin/ffmpeg" -hide_banner -decoders | grep -w libfdk_aac
```

Use the resulting executable's absolute path in the `ffmpeg` field of the codec config. The Python package calls the executable as a subprocess. [FDK AAC](https://github.com/mstorsjo/fdk-aac) · [FFmpeg](https://github.com/FFmpeg/FFmpeg)
