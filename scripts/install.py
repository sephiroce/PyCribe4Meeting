"""Install the same runtime for a source checkout or a Windows installer."""
import argparse
from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def check_private_runtime() -> None:
    prefix = Path(sys.prefix).resolve()
    project_venv = ROOT / ".venv"
    if sys.flags.isolated and prefix == (ROOT / "python").resolve():
        return
    if sys.flags.isolated and prefix == project_venv.resolve() and sys.prefix != sys.base_prefix:
        options = (project_venv / "pyvenv.cfg").read_text(encoding="utf-8")
        if any(line.strip().lower() == "include-system-site-packages = false"
               for line in options.splitlines()):
            return
    raise RuntimeError("설치 EXE 또는 setup.ps1에서 앱 전용 Python 환경으로 실행하세요.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()
    check_private_runtime()
    use_cuda = sys.platform == "win32" and not args.cpu_only
    if use_cuda:
        sys.path.insert(0, str(ROOT))
        from app.inference import windows_cuda_driver

        use_cuda = windows_cuda_driver()
        if not use_cuda:
            print("CUDA 12를 지원하는 NVIDIA 드라이버를 확인할 수 없어 CPU 실행 환경을 설치합니다.", flush=True)
    runtime = "onnxruntime-gpu[cuda,cudnn]==1.23.2" if use_cuda else "onnxruntime==1.23.2"
    other_runtime = "onnxruntime" if use_cuda else "onnxruntime-gpu"

    def pip(*arguments: str) -> None:
        subprocess.run(
            [sys.executable, "-I", "-m", "pip", "--isolated", "--disable-pip-version-check", *arguments],
            cwd=ROOT, env={**os.environ, "PIP_CONFIG_FILE": os.devnull}, check=True,
        )

    # The CPU and GPU wheels share the onnxruntime import and must not coexist.
    try:
        version(other_runtime)
    except PackageNotFoundError:
        pass
    else:
        pip("uninstall", "-y", "onnxruntime", "onnxruntime-gpu")
    pip("install", "--no-cache-dir", "-r", str(ROOT / "requirements.txt"), runtime)
    subprocess.run(
        [sys.executable, "-I", "-X", "utf8", str(ROOT / "scripts" / "launch.py"), "--check-install"],
        cwd=ROOT, check=True,
    )


if __name__ == "__main__":
    main()
