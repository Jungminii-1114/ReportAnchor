"""Create a checkout-local runtime for ReportAnchor's RAG and optional NW extraction."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", default="3.11", help="CPython selector or absolute interpreter path")
    parser.add_argument("--rag-only", action="store_true", help="Install only the PyMuPDF and RAG dependencies")
    parser.add_argument("--offline", action="store_true", help="Use the existing uv cache")
    parser.add_argument("--replace-links", action="store_true", help="Replace existing environment links in this checkout")
    args = parser.parse_args(argv)
    uv = shutil.which("uv")
    if uv is None:
        parser.error("Install uv and run this command again.")
    root = Path(__file__).resolve().parents[1]
    runtime = root / ".venv"
    legacy = root / ".venv-vlm"
    links = {path: os.readlink(path) for path in (runtime, legacy) if path.is_symlink()}
    if links and not args.replace_links and runtime in links:
        parser.error("Run again with --replace-links to replace this checkout's .venv link.")
    if not (root / "vlm/reportanchor_pipeline/requirements.txt").is_file():
        args.rag_only = True
    binary = runtime / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    uv_command = [uv, "--offline"] if args.offline else [uv]
    migrate = links if args.replace_links else {}
    if runtime in migrate:
        runtime.unlink()
    new_runtime = not runtime.exists()
    try:
        if new_runtime:
            subprocess.run([*uv_command, "venv", "--python", args.python, str(runtime)],
                           cwd=root, check=True)
        subprocess.run([str(binary), "-c",
                        'import sys; assert sys.version_info[:2] == (3, 11), "Use a Python 3.11 environment"'],
                       check=True)
        requirements = ["pymupdf==1.28.2", "-r", "requirements-rag.txt"]
        if not args.rag_only:
            requirements.extend(("-r", "vlm/reportanchor_pipeline/requirements.txt"))
        subprocess.run([*uv_command, "pip", "install", "--python", str(binary), *requirements],
                       cwd=root, check=True)
        verify = "import pymupdf, kiwipiepy, rank_bm25, langgraph"
        if not args.rag_only:
            verify += "; import docling, easyocr, torch"
        subprocess.run([str(binary), "-c", verify], check=True)
    except (OSError, subprocess.SubprocessError) as error:
        if new_runtime and runtime.is_dir():
            shutil.rmtree(runtime)
        if runtime in migrate and not runtime.exists():
            runtime.symlink_to(migrate[runtime], target_is_directory=True)
        print(f"Runtime setup failed: {error}", file=sys.stderr)
        return 1
    if legacy in migrate:
        legacy.unlink()
        legacy.symlink_to(runtime.name, target_is_directory=True)
    print(f"Run the application with {binary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
