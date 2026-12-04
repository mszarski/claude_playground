# Ocean Acoustics Library (OALIB) Acoustics Toolbox — separate-process GPL-3.0+ acoustic programs.
#
# STRICT LICENSE FIREWALL (`AGENTS.md`, `docs/OPEN_SOURCE.md` Sec. 1, 2c & 3.6):
# - License: GPL-3.0-or-later (`lib.licenses.gpl3Plus`).
# - This derivation MUST NEVER appear in `gpusonar`'s `buildInputs`, `nativeBuildInputs`, or
#   `propagatedBuildInputs`, and nothing in `gpusonar` links against or copies from it.
# - It is exposed ONLY as standalone executables (`bellhop.exe`, `bellhop3d.exe`, `kraken.exe`,
#   `krakenc.exe`, `bounce.exe`, `scooter.exe`, `sparc.exe`, `field.exe`, `field3d.exe`) in
#   `packages.<system>.acoustics-toolbox` and `devShells.<system>.with-oracles` (`GPUSONAR_BELLHOP`,
#   `GPUSONAR_BELLHOP3D`, `GPUSONAR_KRAKEN_DIR`), invoked as separate child processes.
#
# Pinned commit: `8b4682bd719d5d17f5a1c798039d6be8235e3859` (2025-10-08), matching
# `tools/build_oracles.sh` and the margins measured in `tests/python/test_wave_oracles.py`.
# NAR SHA-256 (`sha256-MuRERPZJDoB6BrUfJBquwIShv3ZPOBvaM0Xbk7Pvjco=`) was computed directly from
# the clean `git archive` tree of that commit.
{ lib
, stdenv
, fetchFromGitHub
, gfortran
}:

stdenv.mkDerivation {
  pname = "acoustics-toolbox";
  version = "2025-10-08-8b4682b";

  src = fetchFromGitHub {
    owner = "oalib-acoustics";
    repo = "Acoustics-Toolbox";
    rev = "8b4682bd719d5d17f5a1c798039d6be8235e3859";
    hash = "sha256-MuRERPZJDoB6BrUfJBquwIShv3ZPOBvaM0Xbk7Pvjco=";
  };

  nativeBuildInputs = [
    gfortran
  ];

  dontConfigure = true;

  # Upstream `Makefile` at `8b4682b` hardcodes `-mcpu=apple-m2 -Bstatic ... -O1`.
  # Rewrite `FFLAGS` to portable `-O3 -ffree-line-length-none -std=gnu -fallow-argument-mismatch`
  # (zero `-march=native`, zero `-mcpu=...`, zero `-Bstatic` so Linux glibc and macOS Darwin ld64
  # builds are 100% reproducible across `x86_64-linux`, `aarch64-linux`, and `aarch64-darwin`).
  postPatch = ''
    substituteInPlace Makefile \
      --replace-fail \
        "export FFLAGS= -mcpu=apple-m2 -Bstatic -Waliasing -Wampersand              -Wintrinsics-std -Wno-tabs -Wintrinsic-shadow -Wline-truncation         -std=gnu  -O1 -ffast-math -funroll-all-loops -fomit-frame-pointer" \
        "export FFLAGS= -O3 -ffree-line-length-none -std=gnu -fallow-argument-mismatch"
  '';

  # Fortran `.mod` files in `misc/` and `tslib/` must compile sequentially before downstream
  # directories (`Bellhop`, `Kraken`, `KrakenField`, `Scooter`).
  enableParallelBuilding = false;

  buildPhase = ''
    runHook preBuild
    # Through the top-level Makefile, as tools/build_oracles.sh does: it exports FC, FFLAGS (with -I../misc -I../tslib)
    # and the C settings the directories' own Makefiles rely on. Calling `make -C <dir>` directly leaves them unset and
    # tslib then cannot find misc's module files (found on the first Nix build of this derivation, 2026-12-04).
    printf '\nsonar-nix:\n' >> Makefile
    for d in misc tslib Bellhop Kraken KrakenField Scooter; do
      printf '\t(cd %s;\tmake all)\n' "$d" >> Makefile
    done
    make -j1 sonar-nix
    runHook postBuild
  '';

  installPhase = ''
    runHook preInstall
    mkdir -p "$out/bin"
    for exe in \
      Bellhop/bellhop.exe \
      Bellhop/bellhop3d.exe \
      Kraken/kraken.exe \
      Kraken/krakenc.exe \
      Kraken/bounce.exe \
      Scooter/scooter.exe \
      Scooter/sparc.exe \
      KrakenField/field.exe \
      KrakenField/field3d.exe
    do
      install -Dm755 "$exe" "$out/bin/$(basename "$exe")"
    done
    runHook postInstall
  '';

  meta = with lib; {
    description = "OALIB Acoustics Toolbox (BELLHOP, BELLHOP3D, KRAKEN, KRAKENC, BOUNCE, SCOOTER, SPARC, FIELD) — separate-process GPL-3.0+ acoustic programs";
    homepage = "https://github.com/oalib-acoustics/Acoustics-Toolbox";
    license = licenses.gpl3Plus;
    mainProgram = "bellhop.exe";
    platforms = [
      "x86_64-linux"
      "aarch64-linux"
      "aarch64-darwin"
    ];
  };
}
