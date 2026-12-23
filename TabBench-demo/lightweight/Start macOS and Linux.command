#!/bin/sh
# Only this process and its descendants see the temporary search path.
cd "$(dirname "$0")" || exit 1
if [ -f packages/start_tabcompass.py ]; then cd packages || exit 1; fi
PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
export PATH
os=$(uname -s)
case "$os" in
  Darwin) data="$HOME/Library/Application Support/TabBench" ;;
  *) data="${XDG_DATA_HOME:-$HOME/.local/share}/tabbench" ;;
esac
data="${TABBENCH_LAUNCH_HOME:-${TABBENCH_HOME:-$data}}"
case "$data" in /*) ;; *) echo 'Use an absolute TabCompass directory.' >&2; exit 1;; esac
runtime="$data/interpreters/python-3.12"
check="import sys,sysconfig,venv,ensurepip,ssl; sys.exit(sys.implementation.name!='cpython' or not (3,10)<=sys.version_info[:2]<=(3,13) or sys.maxsize<2**32 or bool(sysconfig.get_config_var('Py_GIL_DISABLED')))"
usable() {
  [ -n "$1" ] && command -v "$1" >/dev/null 2>&1 || return 1
  # Invoking Apple's system stub on a clean Mac can request developer tools.
  if [ "$os" = Darwin ] && [ "$(command -v "$1")" = /usr/bin/python3 ]; then
    xcode-select -p >/dev/null 2>&1 || return 1
  fi
  "$1" -I -B -c "$check" >/dev/null 2>&1
}
for python in "$TABBENCH_PYTHON" "$TABBENCH_WORKBENCH_PYTHON" "$runtime/bin/python3" \
    .venv/bin/python ../.venv/bin/python python3.12 python3.11 python3.13 python3.10 python3 python \
    /Library/Frameworks/Python.framework/Versions/3.1[0123]/bin/python3 \
    /opt/homebrew/opt/python@3.1[0123]/bin/python3.1[0123] /usr/local/opt/python@3.1[0123]/bin/python3.1[0123] \
    "$HOME"/.pyenv/versions/3.1[0123].*/bin/python3 "$HOME"/.local/share/uv/python/cpython-3.1[0123].*/bin/python3 \
    "$HOME"/.local/bin/python3 /opt/conda/bin/python "$HOME"/miniconda3/bin/python "$HOME"/anaconda3/bin/python "$HOME"/miniforge3/bin/python; do
  if usable "$python"; then exec "$python" -I -B start_tabcompass.py "$@"; fi
done
fail() {
  echo "No usable Python. Install standard 64-bit CPython 3.10–3.13 with venv and ensurepip, or set TABBENCH_PYTHON. See START-HERE.html." >&2
  exit 1
}
case "$os-$(uname -m)" in
  Darwin-arm64) arch=aarch64-apple-darwin; hash=608715a9847420a9928bdf8d2fb8138b85fdd688880a5f957c25513160597255 ;;
  Darwin-x86_64) arch=x86_64-apple-darwin; hash=c6383b7e07bfda82bde259e716b1a66b57e794601bc883c4a60a14d5685fa995 ;;
  Linux-aarch64|Linux-arm64) arch=aarch64-unknown-linux-gnu; hash=377068f63325422b75679c9c1b3f9a73d5630ea545b289cfe4bc6b969dfd1c20 ;;
  Linux-x86_64) arch=x86_64-unknown-linux-gnu; hash=482ab7e324d42b0701f9ae88a8a86e9591b84a9a89d69e91d760796474609aad ;;
  *) fail ;;
esac
if [ "$os" = Linux ] && ! getconf GNU_LIBC_VERSION >/dev/null 2>&1; then fail; fi
[ ! -e "$runtime" ] && [ ! -L "$runtime" ] || fail
case "$TABBENCH_INSTALL_MISSING" in
  1) ;;
  0) fail ;;
  *)
    [ -t 0 ] && [ "$TABBENCH_SETUP_ONLY" != 1 ] && { [ "$#" = 0 ] || { [ "$#" = 1 ] && [ "$1" = --r ]; }; } || fail
    printf 'Python 3.10–3.13 with venv was not found. Install private Python 3.12 from Astral/GitHub (~30 MB)? [y/N] '
    read -r choice
    case "$choice" in y|Y|yes|YES) ;; *) fail ;; esac ;;
esac
# A failed or concurrent download must never overwrite a working installation.
install_python() (
  set -eu
  umask 077
  parent="$data/interpreters"
  mkdir -p "$parent"
  lock=$(mktemp -d "$parent/.python-setup.XXXXXXXX")
  trap 'case "$lock" in "$parent"/.python-setup.????????) rm -rf "$lock" ;; esac' EXIT
  trap 'exit 1' HUP INT TERM
  archive="$lock/python.tar.gz"
  url="https://github.com/astral-sh/python-build-standalone/releases/download/20261215/cpython-3.12.16%2B20261215-$arch-install_only_stripped.tar.gz"
  if command -v curl >/dev/null 2>&1; then
    curl --proto '=https' --proto-redir '=https' -fL --retry 2 --connect-timeout 20 --max-time 900 -o "$archive" "$url"
  else
    wget --https-only -T 60 -t 2 -O "$archive" "$url"
  fi
  if command -v sha256sum >/dev/null 2>&1; then
    actual=$(sha256sum "$archive")
  else
    actual=$(shasum -a 256 "$archive")
  fi
  [ "${actual%% *}" = "$hash" ] || { echo 'Python download checksum mismatch.' >&2; exit 1; }
  tar -xzf "$archive" -C "$lock"
  usable "$lock/python/bin/python3"
  [ ! -e "$runtime" ] && [ ! -L "$runtime" ] || exit 1
  # Only one simultaneous setup can commit its verified interpreter.
  mkdir "$parent/.python-commit" || exit 1
  if [ ! -e "$runtime" ] && [ ! -L "$runtime" ]; then
    mv "$lock/python" "$runtime" || { rmdir "$parent/.python-commit"; exit 1; }
  fi
  rmdir "$parent/.python-commit"
)
install_python
[ "$?" = 0 ] && usable "$runtime/bin/python3" || fail
exec "$runtime/bin/python3" -I -B start_tabcompass.py "$@"
