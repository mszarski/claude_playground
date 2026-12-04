"""Static, license-firewall, CMake-parity, and portable-oracle tests for `flake.nix` and `nix/*.nix`.

Covers:
1. Full lexical scan of `flake.nix` and every `nix/*.nix` file (handling `#` line comments, `/* */`
   block comments, `"..."` strings with escapes and nested `${...}` interpolations, and `''...''`
   multi-line strings with `''$`, `'''`, `''\\` escapes and `${...}` interpolations) verifying
   balanced `{ }`, `( )`, `[ ]` and closed string/comment literals — plus optional `nix-instantiate --parse`
   when Nix is installed on `PATH`.
2. Single-input flake structure (`nixpkgs` only) and multi-architecture coverage (`x86_64-linux`,
   `aarch64-linux`, `aarch64-darwin`), Metal 3 flags on Darwin, and CUDA `80;86;87;89;90` flags on Linux.
3. Strict GPL firewall: `acoustics-toolbox` / `acousticsToolbox` / GPL executables never appear in
   `nix/gpusonar.nix`, and `nix/acoustics-toolbox.nix` carries `licenses.gpl3Plus`, exact pinned
   commit `8b4682bd719d5d17f5a1c798039d6be8235e3859`, and portable `-O3 -ffree-line-length-none` flags
   with zero `-march=native`.
4. Strict SuiteSparse firewall and 1-for-1 `CMakeLists.txt` option parity (`-DSUITESPARSE=OFF` and
   `-DCXSPARSE=OFF` in `nix/ceres-bsd.nix`; `-DSONAR_ALLOW_SUITESPARSE=OFF` and prefix-valued
   `-DSONAR_CERES_DIR=${ceresBsd}` in `nix/gpusonar.nix`).
5. `tools/build_oracles.sh --portable` CLI `--help`, error handling, and end-to-end hermetic toolchain
   verification that `--portable`, `SONAR_PORTABLE_ORACLES=1`, and `NIX_BUILD_TOP` omit `-march=native`.
"""

from __future__ import annotations

import os
import pathlib
import re
import shutil
import stat
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
FLAKE_NIX = ROOT / "flake.nix"
NIX_DIR = ROOT / "nix"
EXPECTED_NIX_FILES = (
    FLAKE_NIX,
    NIX_DIR / "ceres-bsd.nix",
    NIX_DIR / "acoustics-toolbox.nix",
    NIX_DIR / "pyram.nix",
    NIX_DIR / "gpusonar.nix",
)
EXPECTED_SYSTEMS = ("x86_64-linux", "aarch64-linux", "aarch64-darwin")


class NixSyntaxAuditError(ValueError):
    """Raised when the stateful Nix delimiter/string/interpolation scanner finds a syntax error."""


def scan_nix_source(text: str, filename: str = "<nix>") -> str:
    """Validate balanced `{ }`, `( )`, `[ ]`, comments, strings, and `${...}` interpolations.

    Returns `text` with `#` and `/* */` comments stripped (replaced by spaces/newlines preserving line
    structure) so callers can inspect active Nix code without matching documentation comments.
    """
    n = len(text)
    i = 0
    line = 1
    col = 1
    # Stack entries: (opening_token, open_line, open_col, context)
    # where context is "code", "dquote_interp", or "indented_interp".
    stack: list[tuple[str, int, int, str]] = []
    stripped_chars: list[str] = []

    def advance(count: int = 1, emit: bool = True) -> None:
        nonlocal i, line, col
        for _ in range(count):
            ch = text[i]
            stripped_chars.append(ch if emit or ch == "\n" else " ")
            i += 1
            if ch == "\n":
                line += 1
                col = 1
            else:
                col += 1

    def scan_double_quoted(open_line: int, open_col: int) -> None:
        while i < n:
            if text[i] == "\\":
                if i + 1 >= n:
                    raise NixSyntaxAuditError(f"{filename}:{line}:{col}: trailing backslash in string")
                advance(2)
            elif text[i:i + 2] == "${":
                interp_line, interp_col = line, col
                advance(2)
                stack.append(("${", interp_line, interp_col, "dquote_interp"))
                scan_code(stop_on_interp_close=True)
            elif text[i] == '"':
                advance(1)
                return
            else:
                advance(1)
        raise NixSyntaxAuditError(f'{filename}:{open_line}:{open_col}: unclosed double-quoted string `"..."`')

    def scan_indented_string(open_line: int, open_col: int) -> None:
        while i < n:
            # Escaped sequences inside `'' ... ''`: `''$`, `'''`, `''\`
            if text[i:i + 3] in ("''$", "'''", "''\\"):
                if text[i:i + 3] == "''\\" and i + 3 < n:
                    advance(4)
                else:
                    advance(3)
            elif text[i:i + 2] == "''":
                advance(2)
                return
            elif text[i:i + 2] == "${":
                interp_line, interp_col = line, col
                advance(2)
                stack.append(("${", interp_line, interp_col, "indented_interp"))
                scan_code(stop_on_interp_close=True)
            else:
                advance(1)
        raise NixSyntaxAuditError(f"{filename}:{open_line}:{open_col}: unclosed indented string `''...''`")

    matching_open = {"}": "{", ")": "(", "]": "["}

    def scan_code(stop_on_interp_close: bool = False) -> None:
        while i < n:
            ch = text[i]
            # Line comment `# ...`
            if ch == "#":
                while i < n and text[i] != "\n":
                    advance(1, emit=False)
                continue
            # Block comment `/* ... */`
            if text[i:i + 2] == "/*":
                c_line, c_col = line, col
                advance(2, emit=False)
                while i < n and text[i:i + 2] != "*/":
                    advance(1, emit=False)
                if i >= n:
                    raise NixSyntaxAuditError(f"{filename}:{c_line}:{c_col}: unclosed block comment `/*`")
                advance(2, emit=False)
                continue
            # Double-quoted string
            if ch == '"':
                s_line, s_col = line, col
                advance(1)
                scan_double_quoted(s_line, s_col)
                continue
            # Indented multi-line string `''`
            if text[i:i + 2] == "''":
                s_line, s_col = line, col
                advance(2)
                scan_indented_string(s_line, s_col)
                continue
            # Opening delimiters
            if ch in "{([":
                stack.append((ch, line, col, "code"))
                advance(1)
                continue
            # Closing delimiters
            if ch in "})]":
                if not stack:
                    raise NixSyntaxAuditError(f"{filename}:{line}:{col}: unexpected closing `{ch}`")
                top_tok, top_line, top_col, top_ctx = stack[-1]
                if ch == "}" and top_tok == "${":
                    stack.pop()
                    advance(1)
                    if stop_on_interp_close:
                        return
                    continue
                if top_tok != matching_open[ch]:
                    raise NixSyntaxAuditError(
                        f"{filename}:{line}:{col}: mismatched `{ch}` for `{top_tok}` opened at {top_line}:{top_col}"
                    )
                stack.pop()
                advance(1)
                continue
            advance(1)

        if stop_on_interp_close and stack and stack[-1][0] == "${":
            _, top_line, top_col, _ = stack[-1]
            raise NixSyntaxAuditError(f"{filename}:{top_line}:{top_col}: unclosed string interpolation `${{`")

    scan_code(stop_on_interp_close=False)
    if stack:
        top_tok, top_line, top_col, _ = stack[-1]
        raise NixSyntaxAuditError(f"{filename}:{top_line}:{top_col}: unclosed `{top_tok}`")
    return "".join(stripped_chars)


def test_nix_scanner_rejects_malformed_snippets():
    """Guardrail: ensure the Nix lexer catches unbalanced braces, interpolations, and strings."""
    assert "x = 1;" in scan_nix_source('# comment with { [ (\n{ x = 1; s = ''hello ''${WORLD} ${"ok"}''; }\n')
    for bad in (
        "{ a = [ 1 2 ; }",
        '{ s = "unclosed; }',
        "{ s = ''unclosed; }",
        '{ s = "bad ${interp"; }',
        "/* unclosed comment",
        "{ extra = 1; } }",
    ):
        with pytest.raises(NixSyntaxAuditError):
            scan_nix_source(bad)


@pytest.mark.parametrize("nix_path", EXPECTED_NIX_FILES, ids=lambda p: str(p.relative_to(ROOT)))
def test_all_nix_files_exist_and_have_balanced_syntax(nix_path: pathlib.Path):
    assert nix_path.is_file(), f"missing expected Nix file: {nix_path}"
    raw = nix_path.read_text(encoding="utf-8")
    stripped = scan_nix_source(raw, str(nix_path.relative_to(ROOT)))
    assert stripped.strip(), f"{nix_path} has no active Nix expressions"


@pytest.mark.skipif(shutil.which("nix-instantiate") is None, reason="nix-instantiate not installed in container")
@pytest.mark.parametrize("nix_path", EXPECTED_NIX_FILES, ids=lambda p: str(p.relative_to(ROOT)))
def test_nix_instantiate_parse_when_available(nix_path: pathlib.Path):
    res = subprocess.run(
        ["nix-instantiate", "--parse", str(nix_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0, f"nix-instantiate --parse failed on {nix_path}:\n{res.stderr}"


def test_flake_single_nixpkgs_input_and_all_three_architectures():
    code = scan_nix_source(FLAKE_NIX.read_text(encoding="utf-8"), "flake.nix")
    for sys_name in EXPECTED_SYSTEMS:
        assert f'"{sys_name}"' in code, f"flake.nix missing target system {sys_name}"

    assert "forAllSystems = nixpkgs.lib.genAttrs systems;" in code
    assert "flake-utils" not in code, "flake.nix must depend only on nixpkgs (no flake-utils)"

    inputs_match = re.search(r"\binputs\s*=\s*\{([^}]*)\}\s*;", code, re.S)
    assert inputs_match is not None, "could not locate inputs = { ... }; block in flake.nix"
    inputs_body = inputs_match.group(1)
    assert "nixpkgs.url" in inputs_body
    # Ensure no second input URL is declared inside `inputs = { ... };`.
    url_decls = re.findall(r"([a-zA-Z0-9_-]+)\.url\b", inputs_body)
    assert url_decls == ["nixpkgs"], f"expected only nixpkgs input in flake.nix, got {url_decls}"

    # Verify required package and devShell outputs.
    for attr in ("default", "gpusonar", "gpusonar-core", "ceres-bsd", "acoustics-toolbox", "pyram", "gpusonar-cuda",
                 "gpusonar-cuda-core"):
        assert re.search(rf"\b{re.escape(attr)}\b", code), f"flake.nix missing package attribute {attr}"
    for shell_attr in ("default", "core", "with-oracles", "cuda"):
        assert re.search(rf"\b{re.escape(shell_attr)}\b", code), f"flake.nix missing devShell {shell_attr}"
    for oracle_var in ("GPUSONAR_BELLHOP", "GPUSONAR_BELLHOP3D", "GPUSONAR_KRAKEN_DIR"):
        assert oracle_var in code, f"devShells.with-oracles must export {oracle_var}"


def test_strict_gpl_firewall_between_gpusonar_and_acoustics_toolbox():
    """`AGENTS.md` GPL rule: GPL-3 `acoustics-toolbox` is NEVER referenced in `nix/gpusonar.nix`."""
    gpusonar_raw = (NIX_DIR / "gpusonar.nix").read_text(encoding="utf-8")
    gpusonar_code = scan_nix_source(gpusonar_raw, "nix/gpusonar.nix")

    forbidden = (
        "acoustics-toolbox",
        "acousticstoolbox",
        "bellhop",
        "kraken",
        "bounce",
        "scooter",
        "pyram",
        "gpl3",
    )
    lower_raw = gpusonar_raw.lower()
    lower_code = gpusonar_code.lower()
    for term in forbidden:
        assert term not in lower_code, f"GPL/oracle identifier {term!r} leaked into nix/gpusonar.nix code"
        assert term not in lower_raw, f"GPL/oracle identifier {term!r} appeared in nix/gpusonar.nix"

    # Verify `devShells.core` in `flake.nix` stays free of `acousticsToolbox` / `oraclePythonEnv`. Until sonar-8dq8 this
    # held `devShells.default`; the owner then asked for Bellhop in the default outputs ("we need nix to build all the
    # things"), so the Bellhop-free shell is now `core` and the same check holds it (the default shell is checked to
    # carry Bellhop in test_default_outputs_join_the_separate_toolbox_and_the_core_stays_clean).
    flake_code = scan_nix_source(FLAKE_NIX.read_text(encoding="utf-8"), "flake.nix")
    core_shell = re.search(r"\bcore\s*=\s*pkgs\.mkShell\s*\{(.*?)\};\s*(?:#[^\n]*\n\s*)*with-oracles\b", flake_code, re.S)
    assert core_shell is not None, "could not isolate devShells.core block in flake.nix"
    assert "acousticsToolbox" not in core_shell.group(1)
    assert "oraclePythonEnv" not in core_shell.group(1)
    assert "gpusonarCore" in core_shell.group(1)

    # Verify `nix/acoustics-toolbox.nix` metadata, pinned commit, portable flags, and installed binaries.
    at_code = scan_nix_source((NIX_DIR / "acoustics-toolbox.nix").read_text(encoding="utf-8"), "nix/acoustics-toolbox.nix")
    assert "licenses.gpl3Plus" in at_code
    assert 'rev = "8b4682bd719d5d17f5a1c798039d6be8235e3859";' in at_code
    # The Nix pin and the one tools/build_oracles.sh holds (which the CMake build uses) are the same revision.
    script_pin = re.findall(r"^commit=([0-9a-f]{40})$", (ROOT / "tools" / "build_oracles.sh").read_text(), re.M)
    assert script_pin == ["8b4682bd719d5d17f5a1c798039d6be8235e3859"]
    assert re.findall(r'rev = "([0-9a-f]{40})";', at_code) == script_pin
    assert "-O3 -ffree-line-length-none" in at_code
    assert "-march=native" not in at_code
    for exe in (
        "bellhop.exe",
        "bellhop3d.exe",
        "kraken.exe",
        "krakenc.exe",
        "bounce.exe",
        "scooter.exe",
        "sparc.exe",
        "field.exe",
        "field3d.exe",
    ):
        assert exe in at_code, f"nix/acoustics-toolbox.nix missing {exe} install"

    # Verify PyRAM 1.3.0 BSD-3 oracle derivation.
    pyram_code = scan_nix_source((NIX_DIR / "pyram.nix").read_text(encoding="utf-8"), "nix/pyram.nix")
    assert 'version = "1.3.0";' in pyram_code
    assert 'format = "wheel";' in pyram_code
    assert "licenses.bsd3" in pyram_code
    for dep in ("numpy", "scipy"):
        assert re.search(rf"\b{dep}\b", pyram_code), f"nix/pyram.nix missing {dep}"


def test_suitesparse_firewall_and_cmake_flag_parity_against_cmakelists():
    """Verify `ceres-bsd.nix` and `gpusonar.nix` match `CMakeLists.txt` options and SuiteSparse gates 1-for-1."""
    cmake_text = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    ceres_code = scan_nix_source((NIX_DIR / "ceres-bsd.nix").read_text(encoding="utf-8"), "nix/ceres-bsd.nix")
    gpusonar_code = scan_nix_source((NIX_DIR / "gpusonar.nix").read_text(encoding="utf-8"), "nix/gpusonar.nix")

    # 1. Ceres BSD firewall
    for required_flag in (
        "-DSUITESPARSE=OFF",
        "-DCXSPARSE=OFF",
        "-DEIGENSPARSE=ON",
        "-DLAPACK=ON",
        "-DBUILD_TESTING=OFF",
        "-DBUILD_EXAMPLES=OFF",
    ):
        assert required_flag in ceres_code, f"nix/ceres-bsd.nix missing {required_flag}"
    assert "licenses.bsd3" in ceres_code
    ceres_without_disable_flags = (
        ceres_code.replace("-DSUITESPARSE=OFF", "")
        .replace("-DCXSPARSE=OFF", "")
        .replace("without SuiteSparse/CXSparse", "")
    )
    assert "suitesparse" not in ceres_without_disable_flags.lower()
    assert "cxsparse" not in ceres_without_disable_flags.lower()

    # 2. Every `-DSONAR_*` flag passed in `nix/gpusonar.nix` must exist in `CMakeLists.txt`.
    sonar_flags = set(re.findall(r"-D(SONAR_[A-Z0-9_]+)=", gpusonar_code))
    assert sonar_flags == {
        "SONAR_BUILD_PYTHON",
        "SONAR_BUILD_HOLOSCAN",
        "SONAR_ALLOW_SUITESPARSE",
        "SONAR_CERES_DIR",
        "SONAR_BUILD_TESTS",
        "SONAR_ENABLE_METAL",
        "SONAR_ENABLE_CUDA",
    }
    for var in sonar_flags:
        assert re.search(rf"\b(set|option)\(\s*{re.escape(var)}\b", cmake_text), (
            f"{var} in nix/gpusonar.nix is not defined via set()/option() in CMakeLists.txt"
        )

    # 3. Verify exact `SONAR_CERES_DIR` prefix semantics vs `CMakeLists.txt` (`PATHS "${SONAR_CERES_DIR}"`)
    assert 'find_package(Ceres QUIET CONFIG PATHS "${SONAR_CERES_DIR}" NO_DEFAULT_PATH)' in cmake_text
    assert '"-DSONAR_ALLOW_SUITESPARSE=OFF"' in gpusonar_code
    assert '"-DSONAR_CERES_DIR=${ceresBsd}"' in gpusonar_code
    assert '"-DSONAR_BUILD_HOLOSCAN=OFF"' in gpusonar_code
    assert '"-DSONAR_BUILD_PYTHON=ON"' in gpusonar_code

    # 4. Verify Darwin Metal 3, Linux OpenMP, and Linux CUDA (`80;86;87;89;90`) platform flags & install paths.
    assert '"-DSONAR_ENABLE_METAL=ON"' in gpusonar_code
    assert '"-DSONAR_ENABLE_CUDA=ON"' in gpusonar_code
    assert '"-DCMAKE_CUDA_ARCHITECTURES=80;86;87;89;90"' in gpusonar_code
    for arch in EXPECTED_SYSTEMS:
        assert f'"{arch}"' in gpusonar_code
    assert "bin/sonar_live" in gpusonar_code
    assert "${python3Packages.python.sitePackages}" in gpusonar_code
    assert 'ln -s "$out/share/gpusonar/configs" "$siteDir/../configs"' in gpusonar_code
    assert (ROOT / "docs" / "NIX.md").is_file()


_BASH = shutil.which("bash") or "/bin/bash"


def _make_fake_oracle_toolchain(bin_dir: pathlib.Path) -> None:
    """Create tiny offline `git`, `gfortran`, and `make` shims in `bin_dir` to exercise `build_oracles.sh`."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    # The shims name the shell by its real path: a Nix build sandbox has no /usr/bin/env (found on the first Nix build).

    git_sh = bin_dir / "git"
    git_sh.write_text(
        f"#!{_BASH}\n"
        "set -euo pipefail\n"
        'if [ "${1:-}" = "init" ]; then\n'
        '  mkdir -p "${3:-.}"\n'
        "  exit 0\n"
        "fi\n"
        'if [ "${1:-}" = "-C" ]; then\n'
        '  repo="$2"; shift 2\n'
        '  if [ "${1:-}" = "checkout" ]; then\n'
        '    cat > "$repo/Makefile" <<\'EOF\'\n'
        "export FC=gfortran\n"
        "export FFLAGS= -mcpu=apple-m2 -Bstatic -Waliasing -std=gnu  -O1 -ffast-math\n"
        "export FFLAGS+= -I../misc -I../tslib\n"
        "EOF\n"
        "  fi\n"
        "  exit 0\n"
        "fi\n"
        "exit 0\n",
        encoding="utf-8",
    )
    git_sh.chmod(git_sh.stat().st_mode | stat.S_IXUSR)

    gfortran_sh = bin_dir / "gfortran"
    gfortran_sh.write_text(f"#!{_BASH}\nexit 0\n", encoding="utf-8")
    gfortran_sh.chmod(gfortran_sh.stat().st_mode | stat.S_IXUSR)

    make_sh = bin_dir / "make"
    make_sh.write_text(
        f"#!{_BASH}\n"
        "set -euo pipefail\n"
        "mkdir -p Bellhop Kraken KrakenField Scooter\n"
        "for exe in Bellhop/bellhop.exe Bellhop/bellhop3d.exe Kraken/kraken.exe Kraken/krakenc.exe "
        "Kraken/bounce.exe KrakenField/field.exe Scooter/scooter.exe Scooter/sparc.exe; do\n"
        '  printf "#!/bin/sh\\nexit 0\\n" > "$exe"\n'
        '  chmod +x "$exe"\n'
        "done\n",
        encoding="utf-8",
    )
    make_sh.chmod(make_sh.stat().st_mode | stat.S_IXUSR)


def test_build_oracles_help_and_portable_flag_modes(tmp_path: pathlib.Path):
    script = ROOT / "tools" / "build_oracles.sh"

    # 1. `--help` and `--portable --help` exit 0, mention `--portable`, and touch nothing.
    for help_args in (["--help"], ["-h"], ["--portable", "--help"]):
        res = subprocess.run(["bash", str(script), *help_args], cwd=tmp_path, capture_output=True, text=True, timeout=15)
        assert res.returncode == 0
        assert "usage:" in res.stdout.lower()
        assert "--portable" in res.stdout
        assert not any(tmp_path.iterdir())

    # 2. Missing `<out-dir>` or unknown option exits 2 with usage on stderr.
    for bad_args in ([], ["--portable"], ["--portable", "--unknown"], ["-x"]):
        res = subprocess.run(["bash", str(script), *bad_args], cwd=tmp_path, capture_output=True, text=True, timeout=15)
        assert res.returncode == 2
        assert "usage:" in res.stderr.lower()
        assert not any(tmp_path.iterdir())

    # 3. Hermetic toolchain runs: default vs `--portable` vs `SONAR_PORTABLE_ORACLES=1` vs `NIX_BUILD_TOP`.
    fake_bin = tmp_path / "fake_bin"
    _make_fake_oracle_toolchain(fake_bin)
    base_env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("SONAR_PORTABLE_ORACLES", "NIX_BUILD_TOP")
    }
    base_env["PATH"] = f"{fake_bin}{os.pathsep}{base_env.get('PATH', '')}"

    # 3a. Default invocation preserves `-march=native` for local host builds.
    out_default = tmp_path / "at_default"
    res_def = subprocess.run(["bash", str(script), str(out_default)], env=base_env, capture_output=True, text=True, timeout=15)
    assert res_def.returncode == 0, res_def.stderr
    mk_def = (out_default / "Makefile").read_text(encoding="utf-8")
    assert "-march=native" in mk_def
    assert "-mcpu=apple-m2" not in mk_def
    assert f"export GPUSONAR_BELLHOP={out_default}/Bellhop/bellhop.exe" in res_def.stdout.splitlines()[-1]
    assert f"GPUSONAR_BELLHOP3D={out_default}/Bellhop/bellhop3d.exe" in res_def.stdout.splitlines()[-1]

    # 3b. `--portable`, `SONAR_PORTABLE_ORACLES=1`, and `NIX_BUILD_TOP` all omit `-march=native` and `-mcpu=apple-m2`.
    cases = [
        ("cli_before", ["--portable", str(tmp_path / "at_cli1")], {}),
        ("cli_after", [str(tmp_path / "at_cli2"), "--portable"], {}),
        ("env_portable", [str(tmp_path / "at_env")], {"SONAR_PORTABLE_ORACLES": "1"}),
        ("env_nix", [str(tmp_path / "at_nix")], {"NIX_BUILD_TOP": str(tmp_path)}),
    ]
    for label, cli_args, extra_env in cases:
        env = {**base_env, **extra_env}
        out_dir = pathlib.Path([a for a in cli_args if a != "--portable"][0])
        res = subprocess.run(["bash", str(script), *cli_args], env=env, capture_output=True, text=True, timeout=15)
        assert res.returncode == 0, f"{label} failed: {res.stderr}"
        mk = (out_dir / "Makefile").read_text(encoding="utf-8")
        assert "-march=native" not in mk, f"{label}: -march=native remained in Makefile:\n{mk}"
        assert "-mcpu=apple-m2" not in mk, f"{label}: -mcpu=apple-m2 remained in Makefile:\n{mk}"
        assert "-Bstatic" not in mk, f"{label}: -Bstatic remained in Makefile:\n{mk}"
        assert "-O3 -ffree-line-length-none" in mk, f"{label}: portable -O3 flags missing:\n{mk}"


def test_gpusonar_nix_claims_no_project_licence_while_none_is_chosen():
    """The owner has not chosen a licence for the project (no LICENSE / COPYING file at the root): the package's
    `meta.license` must not claim one (sonar-6wai). Before 2026-12-03 it listed `[ bsd3 mit asl20 mpl20 ]`, which are
    the licences of some dependencies, not of this project. Once the owner adds a LICENSE file this test asks for the
    matching `meta.license` instead."""
    code = scan_nix_source((NIX_DIR / "gpusonar.nix").read_text(encoding="utf-8"), "nix/gpusonar.nix")
    has_licence_file = any((ROOT / name).exists() for name in ("LICENSE", "LICENSE.md", "LICENSE.txt", "COPYING"))
    claims = re.search(r"\blicense\s*=", code) is not None
    if has_licence_file:
        assert claims, "a LICENSE file exists: give nix/gpusonar.nix the matching meta.license"
    else:
        assert not claims, "nix/gpusonar.nix claims a licence for the project, which has none yet (owner's decision)"


def test_default_outputs_join_the_separate_toolbox_and_the_core_stays_clean():
    """sonar-8dq8 (the owner: "we need nix to build all the things"): `packages.default` / `gpusonar` and the default
    dev shell come with Bellhop, from the separate `acoustics-toolbox` derivation, joined to the unchanged core package
    by symlinks (aggregation, not linking); `gpusonar-core` stays Bellhop-free; the core derivation is built with the
    build's own Bellhop fetch switched off (passed from flake.nix, since nix/gpusonar.nix must not name it)."""
    flake = scan_nix_source(FLAKE_NIX.read_text(encoding="utf-8"), "flake.nix")
    # The core: the switch comes from flake.nix through `extraCmakeFlags`, to both core builds.
    assert re.search(r'coreCmakeFlags\s*=\s*\[\s*"-DSONAR_BUILD_BELLHOP=OFF"\s*\]\s*;', flake)
    assert flake.count("extraCmakeFlags = coreCmakeFlags;") == 2
    gpusonar_code = scan_nix_source((NIX_DIR / "gpusonar.nix").read_text(encoding="utf-8"), "nix/gpusonar.nix")
    assert "extraCmakeFlags ? [ ]" in gpusonar_code and "++ extraCmakeFlags;" in gpusonar_code
    module = (ROOT / "cmake" / "BellhopProgram.cmake").read_text(encoding="utf-8")
    assert re.search(r"option\(SONAR_BUILD_BELLHOP\b", module), "the flag flake.nix passes must be a CMake option"
    for call in re.findall(r"callPackage \./nix/gpusonar\.nix \{(.*?)\};", flake, re.S):
        assert "acousticsToolbox" not in call and "bellhop" not in call.lower()
    # The joined default: the core in `paths`, the two programs symlinked into gpusonar/_bin and bin/.
    join = re.search(r"withBellhop = core: pkgs\.symlinkJoin \{(.*?)\n          \};", flake, re.S)
    assert join is not None, "could not isolate withBellhop in flake.nix"
    body = join.group(1)
    assert "paths = [ core ];" in body
    assert '"$site/_bin"' in body and 'ln -s "${acousticsToolbox}/bin/$exe" "$site/_bin/$exe"' in body
    assert "for exe in bellhop.exe bellhop3d.exe; do" in body
    assert "gpusonar = withBellhop gpusonarCore;" in flake
    assert "gpusonarCuda = withBellhop gpusonarCudaCore;" in flake
    assert re.search(r"default = gpusonar;", flake) and re.search(r"gpusonar-core = gpusonarCore;", flake)
    # The default dev shell names the toolbox's programs.
    default_shell = re.search(r"devShells\s*=\s*\{\s*default\s*=\s*pkgs\.mkShell\s*\{(.*?)\};\s*core\s*=", flake, re.S)
    assert default_shell is not None
    assert 'export GPUSONAR_BELLHOP="${acousticsToolbox}/bin/bellhop.exe"' in default_shell.group(1)
    assert 'export GPUSONAR_BELLHOP3D="${acousticsToolbox}/bin/bellhop3d.exe"' in default_shell.group(1)
    # The default check runs Bellhop tests with oracle skips turned into failures and no variable.
    check = re.search(r"eigenrayCheck = pkgs\.runCommand(.*?)\n          '';", flake, re.S)
    assert check is not None
    assert "GPUSONAR_REQUIRE_ORACLES=1" in check.group(1) and "unset GPUSONAR_BELLHOP GPUSONAR_BELLHOP3D" in check.group(1)
    assert "${gpusonar}/" in check.group(1) and "test_long_range.py" in check.group(1)
    assert re.search(r"checks = \{\s*(?:#[^\n]*\n\s*)*default = eigenrayCheck;", flake)
    # A local CMake build's _bin never enters the Nix source.
    assert 'base == "_bin"' in flake
