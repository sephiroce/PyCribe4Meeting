"""Install the same runtime for a source checkout or a Windows installer."""
import argparse
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()
    use_cuda = sys.platform == "win32" and not args.cpu_only
    runtime = "onnxruntime-gpu[cuda,cudnn]==1.23.2" if use_cuda else "onnxruntime==1.23.2"
    other_runtime = "onnxruntime" if use_cuda else "onnxruntime-gpu"

    def pip(*arguments: str) -> None:
        subprocess.run(
            [sys.executable, "-m", "pip", "--disable-pip-version-check", *arguments],
            cwd=ROOT, check=True,
        )

    # The CPU and GPU wheels share the onnxruntime import and must not coexist.
    try:
        version(other_runtime)
    except PackageNotFoundError:
        pass
    else:
        pip("uninstall", "-y", "onnxruntime", "onnxruntime-gpu")
    pip("install", "--no-cache-dir", "-r", str(ROOT / "requirements.txt"), runtime)
    subprocess.run([sys.executable, "-X", "utf8", "-m", "app", "--check-install"],
                   cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
