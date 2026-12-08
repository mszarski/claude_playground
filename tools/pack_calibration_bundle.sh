#!/usr/bin/env bash
# Pack the suite for an air-gapped calibration box (CAL-1, sonar-4g8b; docs/tasks/REMOTE_BOX_CALIBRATION_SUITE.md).
#
# Usage: tools/pack_calibration_bundle.sh [--ref <git-ref>] [--repo <dir>] [--with-acoustics-toolbox <dir>]
#                                        [--fetch-acoustics-toolbox] --out <bundle.tar.gz>
#   --out FILE   the bundle (.tar.gz) to write; refused inside the repository's working tree (raw data and
#                bundles never go into the checkout).
#   --ref REF    what to pack (default HEAD): a clean `git archive` of that commit, never the working tree's
#                uncommitted changes, ignored files, build trees or data.
#   --repo DIR   the repository to pack (default: the one this script is in).
#   --with-acoustics-toolbox DIR  add the Acoustics Toolbox (GPL-3) source at the commit tools/build_oracles.sh
#                pins (`commit=`), from a local git checkout that holds it (taken with `git archive`), or from a
#                plain directory (copied, with a warning that its revision cannot be checked). The box then builds
#                bellhop.exe / bellhop3d.exe as separate programs with -DSONAR_BELLHOP_SOURCE_DIR (D-333).
#   --fetch-acoustics-toolbox  the same, fetched here at the pinned commit (needs the network on THIS machine).
# The bundle holds gpusonar/ (the repository), acoustics-toolbox/ (optional), BOOTSTRAP.md (what to do on the box),
# install_offline.sh (configure + build with no network: Bellhop from the bundled source, or switched off) and
# SONAR_BUNDLE.txt (the packed commit and the toolbox pin). Python packages (numpy, scipy, h5py, PyYAML) and a C++20
# compiler, CMake and Ninja must already be on the box; the bundle carries no wheels and no data.
for _arg in "$@"; do
  case "$_arg" in -h|--help) sed -n '2,/^[^#]/{/^#/s/^# \{0,1\}//p}' "$0"; exit 0;; esac
done
set -euo pipefail
usage="usage: $0 [--ref <git-ref>] [--repo <dir>] [--with-acoustics-toolbox <dir>] [--fetch-acoustics-toolbox] --out <bundle.tar.gz> (--help prints the header)"
ref=HEAD
repo="$(cd "$(dirname "$0")/.." && pwd)"
at_dir=""
at_fetch=0
out=""
while [ $# -gt 0 ]; do
  case "$1" in
    --out|--ref|--repo|--with-acoustics-toolbox)
      if [ $# -lt 2 ] || [ -z "$2" ] || [ "${2#-}" != "$2" ]; then
        echo "$usage" >&2; echo "$1 needs a value (an option is not a value)" >&2; exit 2
      fi
      case "$1" in
        --out) out="$2" ;; --ref) ref="$2" ;; --repo) repo="$2" ;; --with-acoustics-toolbox) at_dir="$2" ;;
      esac
      shift 2 ;;
    --fetch-acoustics-toolbox) at_fetch=1; shift ;;
    *) echo "$usage" >&2; echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
[ -n "$out" ] || { echo "$usage" >&2; echo "--out is required" >&2; exit 2; }
[ -n "$at_dir" ] && [ "$at_fetch" -eq 1 ] && { echo "$usage" >&2; echo "--with-acoustics-toolbox and --fetch-acoustics-toolbox do not go together" >&2; exit 2; }
git -C "$repo" rev-parse --git-dir > /dev/null 2>&1 || { echo "$repo is not a git checkout" >&2; exit 1; }
repo="$(cd "$repo" && pwd)"
top="$(git -C "$repo" rev-parse --show-toplevel)"
out_dir="$(cd "$(dirname "$out")" 2> /dev/null && pwd)" || { echo "the directory of --out $out does not exist" >&2; exit 1; }
out="$out_dir/$(basename "$out")"
case "$out/" in
  "$top"/*) echo "refusing to write the bundle inside the repository ($top): give a path outside it" >&2; exit 2 ;;
esac
sha="$(git -C "$repo" rev-parse --verify "$ref^{commit}")" || { echo "$ref is not a commit in $repo" >&2; exit 1; }
pin=""
if git -C "$repo" cat-file -e "$sha:tools/build_oracles.sh" 2> /dev/null; then
  pin="$(git -C "$repo" show "$sha:tools/build_oracles.sh" | sed -n 's/^commit=\([0-9a-f]\{40\}\)$/\1/p' | head -n 1)"
fi
stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT
mkdir -p "$stage/gpusonar"
git -C "$repo" archive "$sha" | tar -x -C "$stage/gpusonar"
at_note="not bundled: install_offline.sh builds with -DSONAR_BUILD_BELLHOP=OFF (the eigenray tier and Bellhop tests then skip)"
if [ -n "$at_dir" ] || [ "$at_fetch" -eq 1 ]; then
  [ -n "$pin" ] || { echo "no Acoustics Toolbox pin (commit=) in tools/build_oracles.sh at $sha" >&2; exit 1; }
  mkdir -p "$stage/acoustics-toolbox"
  if [ "$at_fetch" -eq 1 ]; then
    fetch="$stage/.at-fetch"
    git init -q "$fetch"
    git -C "$fetch" fetch -q --depth 1 https://github.com/oalib-acoustics/Acoustics-Toolbox "$pin"
    git -C "$fetch" archive "$pin" | tar -x -C "$stage/acoustics-toolbox"
    rm -rf "$fetch"
    at_note="bundled at the pinned commit $pin (fetched)"
  elif git -C "$at_dir" rev-parse --git-dir > /dev/null 2>&1; then
    git -C "$at_dir" cat-file -e "$pin^{commit}" 2> /dev/null || { echo "$at_dir does not hold the pinned commit $pin" >&2; exit 1; }
    git -C "$at_dir" archive "$pin" | tar -x -C "$stage/acoustics-toolbox"
    at_note="bundled at the pinned commit $pin"
  else
    [ -d "$at_dir" ] || { echo "--with-acoustics-toolbox $at_dir is not a directory" >&2; exit 1; }
    echo "warning: $at_dir is not a git checkout: its revision cannot be checked against $pin" >&2
    (cd "$at_dir" && cp -R . "$stage/acoustics-toolbox/")
    at_note="bundled from a plain directory: revision NOT checked against $pin"
  fi
fi
printf 'gpusonar commit %s\nacoustics-toolbox pin %s\nacoustics-toolbox %s\n' "$sha" "${pin:-none}" "$at_note" > "$stage/SONAR_BUNDLE.txt"
cat > "$stage/install_offline.sh" << 'EOF'
#!/usr/bin/env bash
# Configure and build the bundled suite with no network (written by tools/pack_calibration_bundle.sh).
# Usage: bash install_offline.sh [<build dir>]   (default: ./build-cal next to this script; never inside gpusonar/)
#   SONAR_CERES_DIR=<dir>   a Ceres install without SuiteSparse (motion estimation); unset: built without it
#   SONAR_ENABLE_CUDA=ON|OFF|AUTO (default AUTO), SONAR_JOBS (default 2)
for _arg in "$@"; do
  case "$_arg" in -h|--help) sed -n '2,/^[^#]/{/^#/s/^# \{0,1\}//p}' "$0"; exit 0;; esac
done
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
build="${1:-$here/build-cal}"
args=(-G Ninja -DCMAKE_BUILD_TYPE=Release -DSONAR_BUILD_TESTS=ON -DSONAR_BUILD_PYTHON=ON -DSONAR_BUILD_HOLOSCAN=OFF
      "-DSONAR_ENABLE_CUDA=${SONAR_ENABLE_CUDA:-AUTO}" -DSONAR_ALLOW_SUITESPARSE=OFF)
if [ -d "$here/acoustics-toolbox" ]; then
  args+=("-DSONAR_BELLHOP_SOURCE_DIR=$here/acoustics-toolbox")
else
  args+=(-DSONAR_BUILD_BELLHOP=OFF)
fi
[ -n "${SONAR_CERES_DIR:-}" ] && args+=("-DSONAR_CERES_DIR=$SONAR_CERES_DIR")
cmake -S "$here/gpusonar" -B "$build" "${args[@]}"
cmake --build "$build" -j "${SONAR_JOBS:-2}"
echo "export PYTHONPATH=$here/gpusonar/python"
EOF
chmod +x "$stage/install_offline.sh"
cat > "$stage/BOOTSTRAP.md" << EOF
# Offline calibration bundle

Packed from gpusonar commit \`$sha\`. Acoustics Toolbox: $at_note.

1. Unpack OUTSIDE any data directory: \`tar -xzf bundle.tar.gz -C <dir>\`.
2. Build with no network: \`bash <dir>/install_offline.sh\` (needs a C++20 compiler, CMake, Ninja, Python 3 with
   numpy, scipy, h5py and PyYAML, and gfortran + make for Bellhop). It prints the \`PYTHONPATH\` line.
3. Follow \`gpusonar/docs/tasks/REMOTE_BOX_CALIBRATION_SUITE.md\` section 2: validate the recording
   (\`tools/validate_real_sidecar.py\`), ingest it (\`tools/ingest_trial_log.py\`), calibrate
   (\`tools/run_box_calibration.py ... --export-safe <dir>\`). Keep recordings and work files outside \`gpusonar/\`;
   bring back only the \`--export-safe\` directory.
EOF
tar -czf "$out" -C "$stage" .
echo "pack_calibration_bundle: $out ($(du -h "$out" | cut -f1)), gpusonar $sha, acoustics-toolbox: $at_note"
