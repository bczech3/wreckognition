import os
import subprocess
import sys
from pathlib import Path

import train


def test_local_env_loads(tmp_path):
    (tmp_path / "local.env").write_text("DATA_DIR=/test/path\n")
    os.environ.pop("DATA_DIR", None)
    original = train.__file__
    try:
        train.__file__ = str(tmp_path / "train.py")
        train._load_local_env()
        assert os.environ["DATA_DIR"] == "/test/path"
    finally:
        train.__file__ = original
        os.environ.pop("DATA_DIR", None)


def test_local_env_does_not_override_existing(tmp_path):
    (tmp_path / "local.env").write_text("DATA_DIR=/from/file\n")
    os.environ["DATA_DIR"] = "/already/set"
    original = train.__file__
    try:
        train.__file__ = str(tmp_path / "train.py")
        train._load_local_env()
        assert os.environ["DATA_DIR"] == "/already/set"
    finally:
        train.__file__ = original
        os.environ.pop("DATA_DIR", None)


def test_pull_data_help():
    result = subprocess.run(
        [sys.executable, "scripts/pull_data.py", "--help"],
        capture_output=True, text=True
    )
    assert result.returncode == 0
    assert "--tier" in result.stdout
    assert "--dest" in result.stdout
