#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
PROJECT_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
VERSION=26.10.1
ARCHIVE=mlx-serve-bin-macos-arm64.tar.gz
URL="https://github.com/ddalcu/mlx-serve/releases/download/v$VERSION/$ARCHIVE"
SHA256=e53056e481364ff72188fafea8b3eb0aeb0b5b7cebcd6e6e7d26bf1ce4223873
VENDOR_DIR="$PROJECT_DIR/vendor/mlx-serve"

if [ "$(uname -s)" != "Darwin" ] || [ "$(uname -m)" != "arm64" ]; then
  echo "This runtime requires Apple Silicon macOS." >&2
  exit 1
fi

python3 -m venv "$PROJECT_DIR/.venv"
"$PROJECT_DIR/.venv/bin/python" -m pip install --upgrade pip
"$PROJECT_DIR/.venv/bin/python" -m pip install -e "$PROJECT_DIR[dev]"

mkdir -p "$VENDOR_DIR"
TMP_DIR=$(mktemp -d)
curl --fail --location --retry 3 --output "$TMP_DIR/$ARCHIVE" "$URL"
printf '%s  %s\n' "$SHA256" "$TMP_DIR/$ARCHIVE" | shasum -a 256 -c -
tar -xzf "$TMP_DIR/$ARCHIVE" --strip-components=1 -C "$VENDOR_DIR"
"$VENDOR_DIR/mlx-serve" --version

echo "Bootstrap complete. Run ./scripts/download_model.sh next."

