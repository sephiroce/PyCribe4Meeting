"""Install the same runtime for a source checkout or a Windows installer."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()
    flavor = "cpu" if args.cpu_only else "cu128"

    def pip(*arguments: str) -> None:
        subprocess.run(
            [sys.executable, "-m", "pip", "--disable-pip-version-check", "install", *arguments],
            cwd=ROOT, check=True,
        )

    pip("-r", str(ROOT / "requirements.txt"))
    pip(
        f"torch==2.8.0+{flavor}", f"torchaudio==2.8.0+{flavor}",
        "--index-url", f"https://download.pytorch.org/whl/{flavor}",
        "--extra-index-url", "https://pypi.org/simple",
    )
    subprocess.run([sys.executable, "-X", "utf8", "-m", "app", "--check-install"],
                   cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
