#!/bin/bash
# Install uv for both Helios architectures into ~/.local/uv/<arch> (login node is fine).
set -euo pipefail
for arch in x86_64 aarch64; do
    dest="$HOME/.local/uv/$arch"
    mkdir -p "$dest"
    curl -sSfL "https://github.com/astral-sh/uv/releases/latest/download/uv-$arch-unknown-linux-gnu.tar.gz" \
        | tar xz -C "$dest" --strip-components=1
    echo "uv for $arch -> $dest"
done
"$HOME/.local/uv/$(uname -m)/uv" --version
