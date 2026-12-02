"""Verify a released checkpoint against its inventory and recorded selection.

Run from the repository root with PYTHONPATH=src. Add --load for an offline CPU
forward pass. Original training artifacts are also verified when available.
"""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORE = ("__init__.py", "data.py", "evaluate.py", "model.py", "prepare_data.py", "prepare_extension.py", "train.py")
INVENTORIES = {"v2_best": "SELECTION_2026-10-01.json", "v2_1": "ADOPTION_2026-10-01.json"}


def read_json(relative_path):
    return json.loads((ROOT / relative_path).read_text())


def matches(path, expected):
    if not path.is_file():
        return False
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest() == expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", choices=INVENTORIES, default="v2_best")
    parser.add_argument("--load", action="store_true", help="Run an offline CPU forward pass after verification")
    args = parser.parse_args()

    name = args.checkpoint
    checkpoint = ROOT / "checkpoints" / name
    inventory = read_json(Path("checkpoints") / INVENTORIES[name])["checkpoints"][0]
    run = read_json("v2/phases/main/run.json")
    recorded = run["runtime_fingerprint"]["source_sha256"]
    checks = {}
    checks["core modules match the training run"] = all(matches(ROOT / "src/scglm" / n, recorded[n]) for n in CORE)
    protocol = read_json("configs/evaluation.json")["wikitext103"]
    checks["evaluator matches the pinned protocol"] = matches(ROOT / protocol["source_file"], protocol["source_sha256"])

    for filename, digest in inventory["files"].items():
        checks[f"{name}/{filename} matches inventory"] = matches(checkpoint / filename, digest)

    base = read_json("v2/phases/final_selection/selection.json")
    weight_hash = inventory["files"]["model.safetensors"]
    checks["weights match declared SHA-256"] = weight_hash == inventory["weights_sha256"]
    if name == "v2_best":
        checks["weights match frozen base selection"] = weight_hash == base["selected_model_sha256"] and base["official_scores_used"] is False
    else:
        adoption = read_json("v2/phases/task_tune/ADOPTION.json")
        checks["weights match submitted checkpoint"] = weight_hash == adoption["model"]["weights_sha256"]
        checks["parent matches frozen base selection"] = inventory["parent"]["weights_sha256"] == base["selected_model_sha256"]

    manifest_path = Path("v2/phases/preparation/manifest.json")
    checks["corpus manifest matches training run"] = matches(ROOT / manifest_path, run["manifest_sha256"])
    tokenizer = read_json(manifest_path)["tokenizer"]
    checks["training tokenizer digest agrees across records"] = tokenizer["sha256"] == run["tokenizer_sha256"]
    training_manifest = ROOT / "v2/data/rich_v1/manifest.json"
    if training_manifest.exists():
        checks["original corpus manifest matches run"] = matches(training_manifest, run["manifest_sha256"])
    training_tokenizer = training_manifest.parent / "tokenizer/tokenizer.json"
    if training_tokenizer.exists():
        checks["original training tokenizer matches run"] = matches(training_tokenizer, run["tokenizer_sha256"])
    original = ROOT / inventory["preserved_source"] / "model.safetensors"
    if original.exists():
        checks["original export matches released weights"] = matches(original, weight_hash)

    outcome = read_json("v2/phases/final_selection/v1_vs_v2.json")
    checks["pre-registered base selection outcome is V2"] = outcome["outcome"] == "V2"
    status = read_json("v2/phases/main/training_status.json")
    checks["base run completed with 44,999,966,720 targets"] = (
        status["status"] == "completed" and status["cumulative_tokens"] == 44_999_966_720
    )
    if args.load and all(checks.values()):
        import torch
        from scglm.model import audit_parameters, load_model
        model = load_model(checkpoint).eval()
        audit = audit_parameters(model)
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([[2, 464, 3290]])).logits
        checks["CPU load, tied parameters and finite output"] = (
            audit["trainable_parameters"] == 46_346_752 and audit["tied_embeddings"] and bool(torch.isfinite(logits).all())
        )
    for label, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'}  {label}")
    if not (checkpoint / "model.safetensors").exists():
        print(f"Download the {name} weights using the commands in checkpoints/README.md.")
    raise SystemExit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main()
