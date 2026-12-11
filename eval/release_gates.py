"""Run the selected product regressions and retain individual test evidence."""
import argparse
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    directory = Path(__file__).resolve().parent
    plan = json.loads((directory / "release-gates.json").read_text())
    rows = []
    for case in plan["cases"]:
        result = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                                 *shlex.split(case["test"])], cwd=directory.parent, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        passed = len(re.findall(r"\b1 passed\b", result.stdout)) == 1
        status = "pass" if passed and result.returncode == 0 else "fail" if result.returncode == 1 else "not_verified"
        rows.append({**case, "status": status, "exit": result.returncode, "log": result.stdout})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"cases": rows, "coverage_limit": plan["coverage_limit"]}, indent=2) + "\n")
    return int(any(row["status"] != "pass" for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
