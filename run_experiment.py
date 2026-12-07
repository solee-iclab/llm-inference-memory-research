"""Public wrapper around the unchanged experimental scripts. No implicit installs/downloads."""
import argparse
import datetime
import hashlib
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
MODEL = "Qwen/Qwen2.5-3B-Instruct"
REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
MANIFEST_SHA = "5dae2a1f70fc72186488e6eecf118d222647a539dda068748f3029616cae93e3"
SCRIPTS = {"phase1": "benchmark_phase1.py", "phase1b": "benchmark_phase1b.py", "phase2": "benchmark_phase2.py", "phase3": "benchmark_phase3.py", "phase4_data": "inspect_datasets.py", "phase4a": "benchmark_phase4a.py", "phase4b": "benchmark_phase4b.py"}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["prepare_model", *SCRIPTS])
    parser.add_argument("--workspace", type=Path, default=ROOT / "local_workspace", help="Location for hf_cache, datasets and results. Reuse an existing workspace if desired.")
    parser.add_argument("--manifest", type=Path, help="Exact selected_documents.json for Phase 4A/B")
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["HF_HOME"] = str(workspace / "hf_cache")
    env["HF_HUB_CACHE"] = str(workspace / "hf_cache" / "hub")
    env["TRANSFORMERS_CACHE"] = env["HF_HUB_CACHE"]
    env["PYTHONUTF8"] = "1"
    if args.phase == "prepare_model":
        # Explicit opt-in network download; no credentials required for this public model.
        env.pop("HF_HUB_OFFLINE", None)
        env.pop("TRANSFORMERS_OFFLINE", None)
        cmd = [sys.executable, "-c", "from huggingface_hub import snapshot_download; print(snapshot_download(repo_id=" + repr(MODEL) + ", revision=" + repr(REVISION) + ", allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.jinja']))"]
        return subprocess.call(cmd, env=env, cwd=ROOT)
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    # Dataset preparation can download the explicit public archives via urllib;
    # the model/tokenizer remains offline in all benchmark phases.
    cmd = [sys.executable, "-u", str(ROOT / "experiments" / args.phase / SCRIPTS[args.phase])]
    if args.phase in ("phase4a", "phase4b"):
        if args.manifest is None:
            parser.error("--manifest must point to selected_documents.json from Phase 4 data selection")
        manifest = args.manifest.resolve()
        if not manifest.is_file():
            parser.error(f"Manifest not found: {manifest}")
        if hashlib.sha256(manifest.read_bytes()).hexdigest() != MANIFEST_SHA:
            parser.error("Manifest hash differs from the recorded selection; do not bypass this check silently.")
        cmd += ["--manifest", str(manifest)]
    if args.phase == "phase4_data":
        cmd += ["--project", str(workspace)]
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = workspace / "results" / args.phase / stamp
    output.mkdir(parents=True, exist_ok=False)
    cmd += ["--run-dir", str(output)]
    print("Output:", output, flush=True)
    log = output / "console.log"
    with log.open("w", encoding="utf-8") as f:
        p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        for line in p.stdout:
            f.write(line); f.flush(); print(line, end="", flush=True)
        rc = p.wait()
        f.write(f"\nReturn code: {rc}\n")
    print("Return code:", rc, "Output:", output, flush=True)
    return rc

if __name__ == "__main__":
    raise SystemExit(main())
