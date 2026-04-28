"""
Download xBD training data from GCS.

Usage:
    python scripts/pull_data.py                    # tier3 -> ./data/tier3
    python scripts/pull_data.py --tier all         # tier1 + tier3
    python scripts/pull_data.py --dest /some/path  # custom destination

Auth -- set one of these before running:
    export GOOGLE_APPLICATION_CREDENTIALS=/path/to/colab_xbd_key.json
    gcloud auth application-default login

On Colab, run this cell first:
    import tempfile, os
    from google.colab import userdata
    f = tempfile.NamedTemporaryFile(delete=False, suffix='.json', mode='w')
    f.write(userdata.get('GCS_KEY_JSON')); f.close()
    os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = f.name
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

BUCKET = "gs://xbd-dyoum117" # yes, this is the bucket name. And no, I won't change it.
TARS = {
    "tier3": ["processed/tier3.tar", "processed/tier3_masks.tar.gz"],
    "tier1": ["processed/tier1.tar", "processed/tier1_masks.tar.gz"],
}


def _run(cmd):
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True)


def _already_extracted(dest, tier):
    images = dest / tier / "images"
    if not images.exists():
        return False
    return len(list(images.glob("*_pre_disaster.png"))) > 100


def pull_tier(dest, tier):
    if _already_extracted(dest, tier):
        n = len(list((dest / tier / "images").glob("*_pre_disaster.png")))
        print(f"[{tier}] already extracted ({n} pairs), skipping")
        return

    dest.mkdir(parents=True, exist_ok=True)
    for obj in TARS[tier]:
        fname = obj.split("/")[-1]
        local = dest / fname
        print(f"[{tier}] downloading {obj} ...")
        _run(["gsutil", "-m", "cp", f"{BUCKET}/{obj}", str(local)])
        print(f"[{tier}] extracting {fname} ...")
        flag = "-xzf" if fname.endswith(".gz") else "-xf"
        _run(["tar", flag, str(local), "-C", str(dest)])
        local.unlink()

    n = len(list((dest / tier / "images").glob("*_pre_disaster.png")))
    print(f"[{tier}] done -- {n} image pairs at {dest / tier}")


def main():
    p = argparse.ArgumentParser(description="Download xBD data from GCS")
    p.add_argument("--dest", default="./data", help="Local destination (default: ./data)")
    p.add_argument("--tier", choices=["tier3", "tier1", "all"], default="tier3")
    args = p.parse_args()

    if not os.environ.get("GOOGLE_APPLICATION_CREDENTIALS") and \
       subprocess.run(["gcloud", "auth", "print-access-token"],
                      capture_output=True).returncode != 0:
        sys.exit(
            "No GCS credentials found.\n"
            "Set GOOGLE_APPLICATION_CREDENTIALS=/path/to/colab_xbd_key.json\n"
            "or run: gcloud auth application-default login"
        )

    dest = Path(args.dest).expanduser().resolve()
    tiers = ["tier1", "tier3"] if args.tier == "all" else [args.tier]

    for tier in tiers:
        pull_tier(dest, tier)

    print(f"\nData ready. Set DATA_DIR for training:")
    print(f"  export DATA_DIR={':'.join(str(dest / t) for t in tiers)}")


if __name__ == "__main__":
    main()
