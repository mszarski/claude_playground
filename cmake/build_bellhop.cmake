# Run by the `bellhop` target (cmake/BellhopProgram.cmake) with cmake -P: fetch and build Fortran Bellhop and Bellhop3D
# (Acoustics Toolbox, GPL-3) with tools/build_oracles.sh --bellhop-only, which holds the pinned revision, and put the two
# executables in BIN_DIR. Never fails the build: on any failure one loud message, and the stamp records it, so the next
# build does not try again until the settings or the script change (or STAMP is deleted).
#
# Inputs: SCRIPT, BASH, GFORTRAN, OUT, SOURCE_DIR (may be empty), PORTABLE, BIN_DIR, STAMP.

set(_tree "${OUT}/acoustics-toolbox")
set(_args "${SCRIPT}" --bellhop-only)
if(PORTABLE)
  list(APPEND _args --portable)
endif()
if(SOURCE_DIR)
  list(APPEND _args "--source=${SOURCE_DIR}")
endif()
list(APPEND _args "${_tree}")
get_filename_component(_fc_dir "${GFORTRAN}" DIRECTORY)
set(ENV{PATH} "${_fc_dir}:$ENV{PATH}")
file(MAKE_DIRECTORY "${OUT}")
execute_process(COMMAND "${BASH}" ${_args}
                RESULT_VARIABLE _rc OUTPUT_VARIABLE _out ERROR_VARIABLE _err)
if(EXISTS "${_tree}/build.log")
  file(COPY_FILE "${_tree}/build.log" "${OUT}/build.log")
endif()
if(_rc EQUAL 0 AND EXISTS "${_tree}/Bellhop/bellhop.exe")
  file(MAKE_DIRECTORY "${BIN_DIR}")
  file(REMOVE "${BIN_DIR}/bellhop.exe" "${BIN_DIR}/bellhop3d.exe")
  file(COPY "${_tree}/Bellhop/bellhop.exe" DESTINATION "${BIN_DIR}")
  if(EXISTS "${_tree}/Bellhop/bellhop3d.exe")
    file(COPY "${_tree}/Bellhop/bellhop3d.exe" DESTINATION "${BIN_DIR}")
  else()
    message(WARNING "Bellhop3D did not build (${OUT}/build.log): the eigenray3d tier will be unavailable")
  endif()
  file(COPY_FILE "${_tree}/SONAR_REVISION" "${OUT}/SONAR_REVISION")
  file(READ "${OUT}/SONAR_REVISION" _rev)
  string(STRIP "${_rev}" _rev)
  # The toolbox tree (sources and objects, about 100 MB) is not kept: the disk is small. The revision, the log and the
  # two programs are.
  file(REMOVE_RECURSE "${_tree}")
  file(WRITE "${STAMP}" "built ${_rev}\n")
  message(STATUS "Bellhop built (${_rev}): ${BIN_DIR}/bellhop.exe")
else()
  string(STRIP "${_err}" _err)
  file(REMOVE_RECURSE "${_tree}")
  file(WRITE "${STAMP}" "failed (exit ${_rc})\n")
  message(WARNING
    "\n"
    "************************************************************************************************\n"
    "  Bellhop was NOT built (tools/build_oracles.sh --bellhop-only, exit ${_rc}):\n"
    "  ${_err}\n"
    "  The `eigenray` and `eigenray3d` propagation tiers will be unavailable (scenes that use them fail,\n"
    "  and the tests that need Bellhop skip) unless GPUSONAR_BELLHOP names a bellhop.exe.\n"
    "  Fix: a network connection to github.com, or on an offline machine configure with\n"
    "  -DSONAR_BELLHOP_SOURCE_DIR=<local Acoustics Toolbox checkout>; with gfortran and make installed.\n"
    "  The next build tries again once a setting changes, or after deleting ${STAMP}.\n"
    "  -DSONAR_BUILD_BELLHOP=OFF silences this message.\n"
    "************************************************************************************************")
endif()
