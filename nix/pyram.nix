# PyRAM 1.3.0 — BSD-3-Clause parabolic-equation acoustic oracle (`tests/python` only).
#
# Role (`docs/OPEN_SOURCE.md` Sec. 2c):
# Imported exclusively by `tests/python/test_ram_crosscheck.py` and `tests/python/test_wave_oracles.py`
# as a reference parabolic-equation (RAM v1.5) oracle; never imported by `gpusonar` itself.
#
# PyPI distributes `pyram` 1.3.0 solely as a universal wheel (`pyram-1.3.0-py3-none-any.whl`);
# `hash` below is the verified SHA-256 of that wheel from `pypi.org/pypi/pyram/1.3.0/json`.
{ lib
, buildPythonPackage
, fetchPypi
, numpy
, scipy
, numba
}:

buildPythonPackage rec {
  pname = "pyram";
  version = "1.3.0";
  format = "wheel";

  src = fetchPypi {
    inherit pname version;
    format = "wheel";
    dist = "py3";
    python = "py3";
    hash = "sha256-aJ0BbB0yTEkE7bMnJK+gAQAlOklK1yEH3JQux8flgBk=";
  };

  propagatedBuildInputs = [
    numpy
    scipy
    numba
  ];

  pythonImportsCheck = [
    "pyram"
  ];

  meta = with lib; {
    description = "Python adaptation of the Range-dependent Acoustic Model (RAM) parabolic-equation test oracle";
    homepage = "https://github.com/marcuskd/pyram";
    license = licenses.bsd3;
    platforms = [
      "x86_64-linux"
      "aarch64-linux"
      "aarch64-darwin"
    ];
  };
}
