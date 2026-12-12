from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from scripts import install


def test_launcher_ignores_external_python_environment(monkeypatch, tmp_path):
    (tmp_path / "app.py").write_text('raise RuntimeError("external Python path")', encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setenv("PYTHONHOME", str(tmp_path / "missing"))
    launcher = Path(__file__).resolve().parents[1] / "scripts" / "launch.py"
    result = subprocess.run([sys.executable, "-I", "-X", "utf8", str(launcher), "--help"],
                            cwd=tmp_path, capture_output=True, text=True, encoding="utf-8", check=True)
    assert "--check-install" in result.stdout


@pytest.mark.parametrize("include_system", [False, True])
def test_setup_uses_a_private_venv_without_system_packages(monkeypatch, tmp_path, include_system):
    venv = tmp_path / ".venv"
    venv.mkdir()
    (venv / "pyvenv.cfg").write_text(
        f"include-system-site-packages = {str(include_system).lower()}\n", encoding="utf-8",
    )
    monkeypatch.setattr(install, "ROOT", tmp_path)
    monkeypatch.setattr(install, "sys", SimpleNamespace(
        prefix=str(venv), base_prefix=str(tmp_path / "global-python"),
        flags=SimpleNamespace(isolated=True),
    ))
    if include_system:
        with pytest.raises(RuntimeError, match="앱 전용 Python"):
            install.check_private_runtime()
    else:
        install.check_private_runtime()
