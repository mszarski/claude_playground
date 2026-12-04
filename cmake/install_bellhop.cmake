# Run on every build by the `bellhop` target (cmake/BellhopProgram.cmake) with cmake -P: copy the built Bellhop programs
# from BIN_DIR to PY_BIN_DIR (python/gpusonar/_bin, git-ignored), where sim/bellhop.py and sim/bellhop3d.py find them.
# GPL-3 programs (Acoustics Toolbox): never commit them; a NOTICE beside them says what they are. Nothing when they were
# not built.
#
# Inputs: BIN_DIR, PY_BIN_DIR, REVISION (the file naming the pinned revision they were built from).

if(NOT EXISTS "${BIN_DIR}/bellhop.exe")
  return()
endif()
file(MAKE_DIRECTORY "${PY_BIN_DIR}")
foreach(_exe bellhop.exe bellhop3d.exe)
  if(EXISTS "${BIN_DIR}/${_exe}")
    file(COPY "${BIN_DIR}/${_exe}" DESTINATION "${PY_BIN_DIR}")
  endif()
endforeach()
set(_rev "unknown")
if(EXISTS "${REVISION}")
  file(READ "${REVISION}" _rev)
  string(STRIP "${_rev}" _rev)
endif()
file(WRITE "${PY_BIN_DIR}/NOTICE.txt"
  "bellhop.exe and bellhop3d.exe here are the Acoustics Toolbox's Bellhop and Bellhop3D (M. Porter; GPL-3),\n"
  "built by this suite's CMake build (option SONAR_BUILD_BELLHOP) from ${_rev}.\n"
  "They are separate programs, run as separate processes; nothing of them is linked into the suite.\n"
  "This directory is git-ignored: never commit or redistribute these files without the GPL-3 source offer\n"
  "for that program (docs/OPEN_SOURCE.md, section 3.18).\n")
