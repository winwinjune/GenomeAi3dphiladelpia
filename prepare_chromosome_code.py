import argparse
import base64
import hashlib
import json
import os
import re
from pathlib import Path


root = Path(r"C:\chromosome_ai")
destination = Path(__file__).resolve().parent / "github_code_snapshot"
code_extensions = {".py", ".ipynb", ".html", ".css", ".js", ".mjs", ".ts", ".tsx", ".jsx"}
config_names = {"pyproject.toml", "package.json", "environment.yml", "environment.yaml", "requirements.txt"}
excluded_dirs = {
    "anaconda_projects", "features", "models", "pretrained", "resources", "splits", "images",
    "annotations", "derived", "crops", "reference_images", "reviews", "experiments", "manifests",
    "node_modules", "__pycache__", "dist", "build", "venv", "site-packages", "data", "datasets",
}

credential_patterns = {
    "known token prefix": re.compile(r"(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{20,}|AIza[A-Za-z0-9_-]{30,}|AKIA[A-Z0-9]{16})"),
    "private key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "literal credential assignment": re.compile(r"(?im)^\s*[\w]*(?:api_key|secret_key|password|access_token|github_token)[\w]*\s*=\s*['\"][^'\"\n]{8,}['\"]"),
    "credentials in URL": re.compile(r"https?://[^/\s:@]+:[^/\s@]+@"),
    "embedded binary payload": re.compile(r"data:[^;,\s]+;base64,|[A-Za-z0-9+/]{500,}={0,2}"),
}

def discover_code():
    paths = []
    for directory, subdirectories, filenames in os.walk(root):
        parent = Path(directory)
        subdirectories[:] = [
            name for name in subdirectories
            if not name.startswith(".") and name.lower() not in excluded_dirs
            and not (parent / name).is_symlink() and not (parent / name).is_junction()
        ]
        for name in filenames:
            path = parent / name
            if name.startswith(".") or path.is_symlink():
                continue
            if path.suffix.lower() in code_extensions or name.lower() in config_names:
                paths.append(path.relative_to(root).as_posix())
    return sorted(paths)


def prepare(relative, verbose=False):
    path = root / relative
    raw = path.read_text(encoding="utf-8-sig")
    if path.suffix == ".ipynb":
        notebook = json.loads(raw)
        cells = []
        removed_outputs = 0
        removed_attachments = 0
        for cell in notebook["cells"]:
            clean = {key: cell[key] for key in ("cell_type", "source", "id") if key in cell}
            clean["metadata"] = {}
            if clean["cell_type"] == "code":
                removed_outputs += len(cell.get("outputs", []))
                clean["execution_count"] = None
                clean["outputs"] = []
            removed_attachments += len(cell.get("attachments", {}))
            cells.append(clean)
        notebook = {
            "cells": cells,
            "metadata": {
                "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python"},
            },
            "nbformat": notebook["nbformat"],
            "nbformat_minor": notebook["nbformat_minor"],
        }
        payload = json.dumps(notebook, ensure_ascii=False, indent=1) + "\n"
        review_source = "\n".join("".join(cell["source"]) for cell in cells)
        if verbose:
            print(f"{relative}: cells={len(cells)} outputs_removed={removed_outputs} attachments_removed={removed_attachments}")
    else:
        payload = raw
        review_source = raw
        if path.suffix.lower() == ".py":
            compile(payload, relative, "exec")

    findings = [name for name, pattern in credential_patterns.items() if pattern.search(review_source)]
    if findings:
        raise RuntimeError(f"Review required for {relative}: {', '.join(findings)}")
    return payload.encode("utf-8")


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--inventory", action="store_true")
    modes.add_argument("--read-chunk", nargs=3, metavar=("PATH", "OFFSET", "COUNT"))
    args = parser.parse_args()
    paths = discover_code()

    if args.read_chunk:
        path, offset, count = args.read_chunk
        if path not in paths:
            raise ValueError(f"Path is outside the eligible project code: {path}")
        offset, count = int(offset), int(count)
        payload = prepare(path)
        if offset < 0 or count < 1 or offset + count > len(payload):
            raise ValueError(f"Requested chunk is outside the snapshot: {path}")
        print(base64.b64encode(payload[offset:offset + count]).decode("ascii"))
        return

    if args.inventory:
        inventory = []
        for path in paths:
            payload = prepare(path)
            blob_header = f"blob {len(payload)}\0".encode("ascii")
            git_sha = hashlib.sha1(blob_header + payload, usedforsecurity=False).hexdigest()
            inventory.append({"path": path, "size": len(payload), "git_sha": git_sha})
        print(json.dumps(inventory, ensure_ascii=True))
        return

    staged = [(path, prepare(path, verbose=True)) for path in paths]
    for relative, payload in staged:
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        print(f"READY {relative} {len(payload)}")


if __name__ == "__main__":
    main()
