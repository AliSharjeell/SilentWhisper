"""Build a private CPU-only Kaggle script with the current, allowlisted visual runtime."""

import argparse
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEST = ROOT / ".local" / "sw4_cpu_eval"
MODULES = [
    "__init__",
    "adaptation",
    "assets",
    "attention",
    "av_fusion",
    "beam",
    "devices",
    "dictation",
    "english",
    "faint_whisper",
    "language",
    "lattice",
    "model",
    "profile",
    "ranking",
    "replay",
    "stream",
    "terms",
    "vision",
    "vocabulary",
    "worker",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", choices=["rank", "smoke", "adapt", "select", "sealed"])
    args = parser.parse_args()
    paths = [f"lipreader/{name}.py" for name in MODULES]
    paths.extend(["training/__init__.py", "training/v4_contracts.py", "training/v4_eval.py"])
    if args.study:
        paths.extend(["training/sw4_study.py", "training/sw4_adapter.py", "lipreader/v4_prompts.py"])
    sources = {path: (ROOT / path).read_text(encoding="utf-8") for path in paths}
    for path, source in sources.items():
        for node in ast.walk(ast.parse(source)):
            if (
                isinstance(node, ast.ImportFrom)
                and node.level
                and f"lipreader/{node.module}.py" not in sources
            ):
                raise ValueError(f"{path} requires missing module {node.module}")
    digest = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
    template = Path(__file__).with_name("evaluate.py").read_text(encoding="utf-8")
    code = template.replace("SOURCES = {}", f"SOURCES = {sources!r}").replace(
        "BUILD_ID = None", f"BUILD_ID = {digest!r}"
    )
    code = code.replace("STUDY = None", f"STUDY = {args.study!r}")
    compile(code, "evaluate.py", "exec")
    dest = DEST.with_name("sw4_" + args.study) if args.study else DEST
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "evaluate.py").write_text(code, encoding="utf-8")
    metadata = {
        "id": "alisharjeell/sw4-camera-only-cpu-eval",
        "title": "SW4 Camera Only CPU Eval",
        "code_file": "evaluate.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": "true",
        "enable_gpu": "false",
        "enable_tpu": "false",
        "enable_internet": "true",
        "dataset_sources": ["alisharjeell/sw2-hf-auth"],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    if args.study:
        metadata.update(id="alisharjeell/sw4-exp2-" + args.study, title="SW4 Exp2 " + args.study)
    (dest / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Prepared CPU replay {digest[:12]} at {dest}")


if __name__ == "__main__":
    main()
