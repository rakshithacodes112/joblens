"""Build script for the C++17 JobLens vector search extension (`joblens._core`).

Supports:
- Standard MSVC on Windows, GCC/Clang on Linux/macOS via setuptools + pybind11
- Automatic fallback to MSYS2 UCRT64 g++ on Windows when MSVC Build Tools are absent
- Optional AVX2/FMA or ARM NEON SIMD optimization flags
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


def _get_pybind11_include() -> str:
    import pybind11

    return pybind11.get_include()


def _detect_ucrt64_gxx() -> str | None:
    if sys.platform != "win32":
        return None
    candidates = [
        os.environ.get("JOBLENS_CXX"),
        r"C:\msys64\ucrt64\bin\g++.exe",
        r"C:\msys64\mingw64\bin\g++.exe",
    ]
    for path in candidates:
        if path and Path(path).is_file():
            return path
    return None


def _has_msvc() -> bool:
    if sys.platform != "win32":
        return False
    if shutil.which("cl"):
        return True
    vswhere = Path(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe")
    if vswhere.is_file():
        try:
            out = subprocess.check_output(
                [
                    str(vswhere),
                    "-latest",
                    "-products",
                    "*",
                    "-requires",
                    "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                    "-property",
                    "installationPath",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            return bool(out)
        except Exception:
            return False
    return False


class JobLensBuildExt(build_ext):
    """Custom build_ext supporting MSVC, GCC/Clang, and Windows MSYS2 UCRT64 g++."""

    def build_extensions(self) -> None:
        if sys.platform == "win32" and not _has_msvc():
            gxx = _detect_ucrt64_gxx()
            if gxx:
                for ext in self.extensions:
                    self._build_with_mingw_gxx(ext, gxx)
                return

        compiler_type = self.compiler.compiler_type
        machine = platform.machine().lower()
        enable_simd = os.environ.get("JOBLENS_DISABLE_SIMD", "0") != "1"

        for ext in self.extensions:
            ext.include_dirs.append(_get_pybind11_include())
            if compiler_type == "msvc":
                ext.extra_compile_args = ["/O2", "/std:c++17", "/EHsc", "/bigobj"]
                if enable_simd and machine in {"amd64", "x86_64"}:
                    ext.extra_compile_args.append("/arch:AVX2")
            else:
                ext.extra_compile_args = ["-O3", "-std=c++17", "-fvisibility=hidden"]
                if sys.platform == "darwin":
                    ext.extra_compile_args.append("-mmacosx-version-min=10.15")
                if enable_simd:
                    if machine in {"x86_64", "amd64"}:
                        if os.environ.get("JOBLENS_PORTABLE_BUILD") == "1":
                            ext.extra_compile_args.extend(["-mavx2", "-mfma"])
                        else:
                            ext.extra_compile_args.append("-march=native")
                    elif machine in {"arm64", "aarch64"}:
                        ext.extra_compile_args.append("-O3")

        super().build_extensions()

    def _build_with_mingw_gxx(self, ext: Extension, gxx: str) -> None:
        ext_path = Path(self.get_ext_fullpath(ext.name))
        ext_path.parent.mkdir(parents=True, exist_ok=True)

        py_inc = sysconfig.get_path("include")
        pb_inc = _get_pybind11_include()
        py_base = Path(sys.base_prefix)
        py_libs_dir = py_base / "libs"
        ver = f"{sys.version_info.major}{sys.version_info.minor}"

        # Prefer python3XX.dll directly for MinGW/UCRT64 linking on Windows
        py_dll = py_base / f"python{ver}.dll"
        link_target = str(py_dll) if py_dll.is_file() else f"-lpython{ver}"

        cmd = [
            gxx,
            "-O3",
            "-std=c++17",
            "-shared",
            "-fvisibility=hidden",
            "-DMS_WIN64",
            "-D_hypot=hypot",
        ]

        if os.environ.get("JOBLENS_DISABLE_SIMD", "0") != "1":
            machine = platform.machine().lower()
            if machine in {"amd64", "x86_64"}:
                cmd.extend(["-mavx2", "-mfma"])

        cmd.extend([f"-I{py_inc}", f"-I{pb_inc}"])
        for inc in ext.include_dirs:
            cmd.append(f"-I{inc}")

        cmd.extend(ext.sources)
        cmd.extend(
            [
                f"-L{py_libs_dir}",
                link_target,
                "-static-libgcc",
                "-static-libstdc++",
                "-Wl,-Bstatic",
                "-lstdc++",
                "-lpthread",
                "-lwinpthread",
                "-o",
                str(ext_path),
            ]
        )

        env = os.environ.copy()
        gxx_dir = str(Path(gxx).parent)
        env["PATH"] = gxx_dir + os.pathsep + env.get("PATH", "")

        print(f"[joblens] Compiling {ext.name} with {gxx} -> {ext_path}")
        subprocess.check_call(cmd, env=env)


ext_modules = [
    Extension(
        name="joblens._core",
        sources=["cpp/bindings.cpp"],
        include_dirs=["cpp"],
        language="c++",
    )
]

setup(
    ext_modules=ext_modules,
    cmdclass={"build_ext": JobLensBuildExt},
)
