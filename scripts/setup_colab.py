#!/usr/bin/env python3
"""Bootstrap a Google Colab runtime for Wreckognition.

Run this inside a Colab notebook with `%run` so environment variables and the
working directory persist in the notebook session.
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path


SKIP_IN_COLAB = {"torch", "torchvision"}


def run(cmd: list[str]) -> None:
    print("+", " ".join(shlex.quote(part) for part in cmd))
    subprocess.run(cmd, check=True)


def in_colab() -> bool:
    try:
        import google.colab  # noqa: F401
        return True
    except ImportError:
        return False


def ensure_gh_cli() -> None:
    if subprocess.run(["bash", "-lc", "command -v gh"], capture_output=True).returncode == 0:
        return
    run(["apt-get", "update"])
    run(["apt-get", "install", "-y", "gh"])


def maybe_auth_gh() -> None:
    token = os.environ.get("GH_TOKEN")
    if not token:
        return
    auth_check = subprocess.run(["gh", "auth", "status"], capture_output=True, text=True)
    if auth_check.returncode == 0:
        return
    subprocess.run(
        ["gh", "auth", "login", "--with-token"],
        input=token,
        text=True,
        check=True,
    )


def clone_repo(repo: str, clone_dir: Path) -> None:
    if clone_dir.exists():
        print(f"Repository already present at {clone_dir}; reusing it.")
        return
    clone_dir.parent.mkdir(parents=True, exist_ok=True)
    run(["gh", "repo", "clone", repo, str(clone_dir)])


def filter_requirements(requirements_path: Path) -> Path:
    filtered: list[str] = []
    for raw_line in requirements_path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        normalized = line.split("[", 1)[0]
        normalized = normalized.split("=", 1)[0].split("<", 1)[0].split(">", 1)[0].strip().lower()
        if normalized in SKIP_IN_COLAB:
            continue
        filtered.append(line)

    tmp = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False)
    with tmp:
        tmp.write("\n".join(filtered) + "\n")
    return Path(tmp.name)


def install_dependencies(project_dir: Path) -> None:
    requirements = project_dir / "requirements.txt"
    if not requirements.exists():
        raise FileNotFoundError(f"Could not find requirements.txt at {requirements}")

    run([sys.executable, "-m", "pip", "install", "--upgrade", "pip"])
    filtered_requirements = filter_requirements(requirements)
    try:
        run([sys.executable, "-m", "pip", "install", "-r", str(filtered_requirements)])
    finally:
        filtered_requirements.unlink(missing_ok=True)


def mount_drive(force_remount: bool) -> Path:
    from google.colab import drive

    mount_point = Path("/content/drive")
    drive.mount(str(mount_point), force_remount=force_remount)
    return mount_point


def resolve_drive_path(mount_point: Path, drive_path: str) -> Path:
    path = Path(drive_path)
    if path.is_absolute():
        return path
    if path.parts and path.parts[0] == "drive":
        return Path("/content") / path
    return mount_point / drive_path


def write_local_env(project_dir: Path, tier3_dir: Path) -> Path:
    train_dir = tier3_dir / "train"
    hold_dir = tier3_dir / "hold"
    env_path = project_dir / "local.env"
    env_path.write_text(
        "\n".join(
            [
                f"TIER3_DIR={tier3_dir}",
                f"TRAIN_DIR={train_dir}",
                f"HOLD_DIR={hold_dir}",
                "",
            ]
        )
    )
    return env_path


def bootstrap(repo: str, clone_dir: Path, project_subdir: str, tier3_drive_path: str, force_remount: bool) -> None:
    if not in_colab():
        raise RuntimeError("This script is intended to run inside Google Colab.")

    ensure_gh_cli()
    maybe_auth_gh()
    clone_repo(repo, clone_dir)

    project_dir = clone_dir / project_subdir if project_subdir else clone_dir
    if not project_dir.exists():
        raise FileNotFoundError(f"Project directory not found: {project_dir}")

    install_dependencies(project_dir)
    mount_point = mount_drive(force_remount=force_remount)
    tier3_dir = resolve_drive_path(mount_point, tier3_drive_path)
    env_path = write_local_env(project_dir, tier3_dir)

    os.environ["TIER3_DIR"] = str(tier3_dir)
    os.environ["TRAIN_DIR"] = str(tier3_dir / "train")
    os.environ["HOLD_DIR"] = str(tier3_dir / "hold")
    os.chdir(project_dir)

    if str(project_dir) not in sys.path:
        sys.path.insert(0, str(project_dir))

    print("\nColab runtime is ready.")
    print(f"Repo root:   {clone_dir}")
    print(f"Project dir: {project_dir}")
    print(f"TIER3_DIR:   {os.environ['TIER3_DIR']}")
    print(f"local.env:   {env_path}")
    print("\nYou can now run training from the notebook, for example:")
    print("!python train.py --config configs/smoke.yaml")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Set up a Google Colab runtime for Wreckognition.")
    parser.add_argument("--repo", required=True, help="GitHub repo in owner/name form for `gh repo clone`.")
    parser.add_argument(
        "--clone-dir",
        default=None,
        help="Directory to clone into. Defaults to /content/<repo-name>.",
    )
    parser.add_argument(
        "--project-subdir",
        default="wreckognition",
        help="Path inside the cloned repo that contains requirements.txt and local.env.",
    )
    parser.add_argument(
        "--tier3-drive-path",
        required=True,
        help="Google Drive path to tier3, relative to /content/drive unless already absolute.",
    )
    parser.add_argument(
        "--force-remount-drive",
        action="store_true",
        help="Force Google Drive to remount.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_name = args.repo.rstrip("/").split("/")[-1]
    clone_dir = Path(args.clone_dir) if args.clone_dir else Path("/content") / repo_name
    bootstrap(
        repo=args.repo,
        clone_dir=clone_dir,
        project_subdir=args.project_subdir,
        tier3_drive_path=args.tier3_drive_path,
        force_remount=args.force_remount_drive,
    )


if __name__ == "__main__":
    main()
