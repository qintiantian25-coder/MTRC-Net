"""Extend a calibrated configuration without reserializing or replacing its contents."""

import argparse
import hashlib
import re
import sys
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ipt_experiments.settings import PACKAGE_ROOT, load_experiment_config  # noqa: E402


def extend(base, output):
    original = base.read_bytes().decode()
    before = tomllib.loads(original)
    section = (PACKAGE_ROOT / "config/phase2.toml").read_text()
    added = tomllib.loads(section)["experiments"]
    if len(before["experiments"]) != 6 or "full" in before["gpu_min_free_mib"]:
        raise ValueError("Expected an unextended Exp01–06 configuration")
    text, count = re.subn(r"(?m)^\[gpu_min_free_mib\][^\n]*\n", r"\g<0>full = 73728\n", original)
    text += "\n" + section
    check = tomllib.loads(text)
    for key, values in added.items():
        if check["experiments"].pop(key) != values:
            raise ValueError(key)
    if count != 1 or check["gpu_min_free_mib"].pop("full") != 73728 or check != before:
        raise ValueError("Unsafe configuration extension")
    with output.open("x", encoding="utf-8") as stream:
        stream.write(text)
    try:
        load_experiment_config({"MTRC_IPT_CONFIG": str(output)})
    except Exception:
        output.unlink()
        raise
    for path in (base, output):
        print(hashlib.sha256(path.read_bytes()).hexdigest(), path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    extend(args.base, args.output)
