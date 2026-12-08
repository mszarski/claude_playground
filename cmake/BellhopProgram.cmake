# Fortran Bellhop and Bellhop3D built with the suite, so the `eigenray` and `eigenray3d` tiers find a program without
# any environment variable (sonar-vuey; the owner, 2026-12-04: "why cant we just include all the bellhop stuff in the
# build for this so it cant not be there?").
#
# Licence boundary (docs/OPEN_SOURCE.md, section 3.18): the Acoustics Toolbox (M. Porter, GPL-3) is NOT copied into this
# repository and NOT linked into any target. The custom target `bellhop` fetches it at the one pinned revision that
# tools/build_oracles.sh holds (the script is run here with --bellhop-only; the pin is not repeated in CMake), builds
# bellhop.exe and bellhop3d.exe as separate executables into <build>/bin, and copies them to python/gpusonar/_bin
# (git-ignored), where sim/bellhop.py and sim/bellhop3d.py look after the environment variables and before PATH.
#
#   -DSONAR_BUILD_BELLHOP=OFF             switch it off (silently).
#   -DSONAR_BELLHOP_SOURCE_DIR=<checkout> build from a local Acoustics Toolbox (offline machines); a git checkout must
#                                         hold the pinned commit.
#
# Without gfortran, make, bash (or git, when fetching), or when the fetch or the build fails, neither configure nor
# build fails: all 2-D `eigenray` scenarios still run natively via our C++20/NumPy `own_rays` solver (`paths: own`,
# the default since D-361/D-379), while one loud message notes that `eigenray3d` (Bellhop3D) and `paths: bellhop`
# oracle cross-checks will be unavailable. On macOS (gfortran from Homebrew: brew install gcc) the toolbox is built
# with --portable flags; that path has not been run. Windows is out of scope (the toolbox's Makefiles need a POSIX shell).

option(SONAR_BUILD_BELLHOP "Fetch (pinned) and build Fortran Bellhop/Bellhop3D (GPL-3) as separate programs for eigenray3d and Bellhop oracle checks" ON)
set(SONAR_BELLHOP_SOURCE_DIR "" CACHE PATH "A local Acoustics Toolbox checkout to build Bellhop from instead of fetching it (offline builds)")

function(_sonar_bellhop_unavailable why)
  # A Bellhop named by GPUSONAR_BELLHOP at configure time (the Nix dev shell exports the separate acoustics-toolbox
  # derivation's; sonar-8dq8) makes the build's own unnecessary: say so quietly instead of warning.
  if(DEFINED ENV{GPUSONAR_BELLHOP} AND EXISTS "$ENV{GPUSONAR_BELLHOP}")
    message(STATUS "gpusonar: Bellhop is not built here (${why}); GPUSONAR_BELLHOP names $ENV{GPUSONAR_BELLHOP}")
    return()
  endif()
  message(WARNING
    "\n"
    "************************************************************************************************\n"
    "  Bellhop/Bellhop3D will NOT be built: ${why}.\n"
    "  All 2-D `eigenray` scenarios still run natively via `own_rays` (`paths: own`, default since D-361/D-379).\n"
    "  Opt-in `eigenray3d` (Bellhop3D), `paths: bellhop` oracle checks, and SSP depthplan runs will skip or fail\n"
    "  unless GPUSONAR_BELLHOP / GPUSONAR_BELLHOP3D names an installed executable.\n"
    "  Fix: install gfortran and make (Debian/Ubuntu: apt-get install gfortran make; macOS: brew install gcc)\n"
    "  and configure again; on an offline machine add -DSONAR_BELLHOP_SOURCE_DIR=<local Acoustics Toolbox checkout>.\n"
    "  -DSONAR_BUILD_BELLHOP=OFF silences this message.\n"
    "************************************************************************************************")
endfunction()

if(NOT SONAR_BUILD_BELLHOP)
  return()
endif()
if(WIN32)
  _sonar_bellhop_unavailable("Windows is not supported by this build step")
  return()
endif()
find_program(SONAR_GFORTRAN NAMES gfortran)
find_program(SONAR_MAKE NAMES make gmake)
find_program(SONAR_BASH NAMES bash)
find_program(SONAR_GIT NAMES git)
if(NOT SONAR_GFORTRAN)
  _sonar_bellhop_unavailable("gfortran was not found")
  return()
endif()
if(NOT SONAR_MAKE OR NOT SONAR_BASH)
  _sonar_bellhop_unavailable("make or bash was not found")
  return()
endif()
if(NOT SONAR_BELLHOP_SOURCE_DIR AND NOT SONAR_GIT)
  _sonar_bellhop_unavailable("git was not found to fetch the Acoustics Toolbox (or set SONAR_BELLHOP_SOURCE_DIR)")
  return()
endif()

set(_bh_out "${CMAKE_BINARY_DIR}/bellhop")
set(_bh_stamp "${_bh_out}/bellhop.stamp")
set(_bh_portable OFF)
if(APPLE)
  set(_bh_portable ON)            # the toolbox Makefile's -march=native / -Bstatic do not suit Homebrew gfortran on arm64
endif()
# A change of these settings (or of the script) makes the next build fetch and build again.
file(CONFIGURE OUTPUT "${_bh_out}/settings.txt"
     CONTENT "source=${SONAR_BELLHOP_SOURCE_DIR}\nportable=${_bh_portable}\ngfortran=${SONAR_GFORTRAN}\n")
add_custom_command(
  OUTPUT "${_bh_stamp}"
  COMMAND "${CMAKE_COMMAND}"
          "-DSCRIPT=${CMAKE_CURRENT_SOURCE_DIR}/tools/build_oracles.sh" "-DBASH=${SONAR_BASH}"
          "-DGFORTRAN=${SONAR_GFORTRAN}" "-DOUT=${_bh_out}" "-DSOURCE_DIR=${SONAR_BELLHOP_SOURCE_DIR}"
          "-DPORTABLE=${_bh_portable}" "-DBIN_DIR=${CMAKE_BINARY_DIR}/bin" "-DSTAMP=${_bh_stamp}"
          -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/build_bellhop.cmake"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tools/build_oracles.sh" "${CMAKE_CURRENT_SOURCE_DIR}/cmake/build_bellhop.cmake"
          "${_bh_out}/settings.txt"
  COMMENT "Bellhop (GPL-3, a separate program): Acoustics Toolbox at the pinned revision -> bellhop.exe, bellhop3d.exe"
  USES_TERMINAL VERBATIM)
# Always run (cheap): put the built programs where the Python package finds them, also after python/gpusonar/_bin
# was cleaned (git clean -fdx) while the build directory kept them.
add_custom_target(bellhop ALL
  COMMAND "${CMAKE_COMMAND}" "-DBIN_DIR=${CMAKE_BINARY_DIR}/bin"
          "-DPY_BIN_DIR=${CMAKE_CURRENT_SOURCE_DIR}/python/gpusonar/_bin" "-DREVISION=${_bh_out}/SONAR_REVISION"
          -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/install_bellhop.cmake"
  DEPENDS "${_bh_stamp}"
  VERBATIM)
if(SONAR_BELLHOP_SOURCE_DIR)
  set(_bh_from "the local checkout ${SONAR_BELLHOP_SOURCE_DIR}")
else()
  set(_bh_from "a fetch of the pinned revision")
endif()
message(STATUS "gpusonar: Bellhop (GPL-3, a separate program) will be built from ${_bh_from} with ${SONAR_GFORTRAN} "
               "into ${CMAKE_BINARY_DIR}/bin and python/gpusonar/_bin")
