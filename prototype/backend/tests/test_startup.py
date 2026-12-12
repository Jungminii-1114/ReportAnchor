"""실행기와 같은 조건(backend 폴더, PYTHONPATH 없음)에서 앱 모듈을 불러온다."""

import os
import subprocess
import sys
from pathlib import Path


def test_app_imports_without_pythonpath():
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    result = subprocess.run([sys.executable, "-c", "import reportanchor.app"], cwd=Path(__file__).resolve().parents[1],
                            env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
