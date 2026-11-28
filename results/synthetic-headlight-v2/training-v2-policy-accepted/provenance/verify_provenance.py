"""Verify recovered evidence and checkpoint identity without training or writing weights."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import torch


ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
BASE = ROOT / "results/synthetic-headlight-v2"
BUNDLE = ROOT / "results/headlight-v2-live/bundle-full-seed-601"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def verify(archive):
    recovery = load(HERE / "recovery-manifest.json")
    assert file_digest(archive) == recovery["archive"]["sha256"]
    for line in (HERE / "SHA256SUMS").read_text().splitlines():
        expected, relative = line.split("  ", 1)
        assert file_digest(ROOT / relative) == expected, relative
    metadata = load(BUNDLE / "metadata.json")
    components = {}
    for name, expected in metadata["component_hashes"].items():
        filename = "checkpoint.pt" if name == "checkpoint" else name + ".json"
        components[name] = file_digest(BUNDLE / filename)
        assert components[name] == expected, name
    core = {k: v for k, v in metadata.items() if k not in {"bundle_id", "component_hashes"}}
    encoded = json.dumps({"components": components, "metadata": core}, sort_keys=True,
                         separators=(",", ":"), ensure_ascii=True).encode()
    assert digest(encoded) == metadata["bundle_id"]
    manifest = load(BASE / "large-v2-policy/manifest.json")
    assert manifest["dataset_hash"] == metadata["training"]["dataset_hash"]
    for split in ("fitting", "calibration", "holdout"):
        runs = [r for r in manifest["runs"] if r["split"] == split]
        assert sorted(r["seed"] for r in runs) == metadata["training"][split + "_seeds"]
        assert sum(r["samples"] for r in runs) == manifest["split_sample_counts"][split]
    stages = ("training-v2-policy-boundary", "training-v2-policy-final", "training-v2-policy-accepted")
    reports = [load(BASE / stage / "training-report.json") for stage in stages]
    for index, report in enumerate(reports):
        assert report["dataset_hash"] == manifest["dataset_hash"]
        selected = report["selected"]["full"]
        assert selected["initialization_seed"] == metadata["training"]["initialization_seed"] == 601
        assert selected["checkpoint"] == f"results/synthetic-headlight-v2/{stages[index]}/full-seed-601.pt"
        if index:
            assert selected["initialized_from_report"].endswith(stages[index - 1] + "/training-report.json")
        else:
            assert "initialized_from_report" not in selected
        assert selected["best_epoch"] == (14, 5, 2)[index]
        assert selected["epochs_completed"] == (14, 6, 4)[index]
    selected = reports[-1]["selected"]["full"]
    assert metadata["training"]["source_checkpoint"] == selected["checkpoint"]
    assert metadata["training"]["source_training_report"] == "results/synthetic-headlight-v2/training-v2-policy-accepted/training-report.json"
    assert selected["best_calibration_loss"] == min(h["calibration"]["loss"] for h in selected["history"])
    assert reports[-1]["acceptance"]["passed"] is True
    assert reports[0]["acceptance"]["passed"] is False
    assert reports[1]["acceptance"]["passed"] is False
    with zipfile.ZipFile(archive) as source:
        for entry in recovery["recovered_artifacts"]:
            original = source.read(entry["archive_member"])
            if "source_line_numbers_1_based" in entry:
                lines = original.splitlines(keepends=True)
                original = b"".join(lines[n - 1] for n in entry["source_line_numbers_1_based"])
            elif "character_slice" in entry:
                record = json.loads(original.splitlines()[entry["source_line_number_1_based"] - 1])
                start, end = entry["character_slice"]
                original = record["payload"]["item"]["stdout"][start:end].encode()
            recovered = (ROOT / entry["path"]).read_bytes()
            assert recovered == original, entry["path"]
            assert digest(recovered) == entry["sha256"]
            if entry["path"].endswith(".json"):
                json.loads(recovered)
            elif entry["path"].endswith(".jsonl"):
                for line in recovered.splitlines():
                    json.loads(line)
        for checkpoint in recovery["archived_checkpoints"]:
            assert digest(source.read(checkpoint["archive_member"])) == checkpoint["sha256"]
        original_state = torch.load(io.BytesIO(source.read(recovery["archived_checkpoints"][-1]["archive_member"])),
                                    weights_only=True, map_location="cpu")
    bundle_state = torch.load(BUNDLE / "checkpoint.pt", weights_only=True, map_location="cpu")
    omitted = {"adjacency.static_adjacency", "adjacency.allowed_mask", "service_type_ids"}
    assert set(original_state) - set(bundle_state) == omitted
    assert not set(bundle_state) - set(original_state)
    for name, tensor in bundle_state.items():
        original = original_state[name]
        assert tensor.dtype == original.dtype and tensor.shape == original.shape
        assert tensor.contiguous().numpy().tobytes() == original.contiguous().numpy().tobytes(), name
    sys.path.insert(0, str(ROOT / "ai-module/ai-module"))
    from headlight.bundle_v2 import _authoritative_buffers
    buffers = _authoritative_buffers(load(BUNDLE / "model_config.json"), load(BUNDLE / "adjacency.json"))
    for name in omitted:
        assert torch.equal(original_state[name], buffers[name]), name
    return {
        "record_type": "new verification result, not an original training artifact",
        "verified_on": "2026-11-28",
        "archive_sha256": recovery["archive"]["sha256"],
        "original_artifacts_byte_identical": len(recovery["recovered_artifacts"]),
        "json_and_jsonl_valid": True,
        "artifact_hashes_verified": True,
        "bundle_id": metadata["bundle_id"],
        "bundle_component_hashes_verified": components,
        "archived_accepted_checkpoint_sha256": recovery["archived_checkpoints"][-1]["sha256"],
        "bundle_checkpoint_tensor_count": len(bundle_state),
        "all_bundle_tensors_byte_identical_to_accepted_checkpoint": True,
        "omitted_buffers_verified_against_bundle_components": sorted(omitted),
        "report_chain_and_partitions_verified": True,
        "dataset_contents_revalidated": False,
        "training_executed": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT.parent / "headlight-jsa-and-chat.zip")
    args = parser.parse_args()
    print(json.dumps(verify(args.archive), indent=2))
