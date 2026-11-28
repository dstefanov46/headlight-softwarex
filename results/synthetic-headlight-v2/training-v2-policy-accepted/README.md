# Evaluated Headlight training provenance

This README and `provenance/recovery-manifest.json`, `verification.json`,
`verify_provenance.py` and `SHA256SUMS` are explanations and checks written on
28 November 2026. They are not original training records. No training was run
during recovery. Original artifacts and session excerpts described below retain
their original bytes. Paths below are relative to this directory unless prefixed
with `results/` or `ai-module/` (repository root).

## Original evidence

The missing report was recovered from the existing local archive
`../headlight-jsa-and-chat.zip` (relative to the repository root). Its SHA-256 is
`d49918435a02c530b9089b80344bc51369aca2fcc64f676eb01c1973264cb193`.
`provenance/recovery-manifest.json` identifies every archive member, byte count,
hash and exact session extraction location. The archive, datasets and checkpoint
copies are not added to Git.

- `training-report.json`: original accepted report.
- `../training-v2-policy-final/training-report.json` and
  `../training-v2-policy-boundary/training-report.json`: original predecessor reports.
- `../large-v2-policy/manifest.json`: original dataset manifest with all run paths,
  seed partitions, sample counts and per-run hashes.
- `provenance/original-trainer.py`: unchanged archived trainer, representing the
  final accepted version, not every earlier stage.
- `provenance/original-trainer-settings.txt`: exact contiguous source text printed
  by the original session before these runs, from source JSONL line 3130,
  `/payload/item/stdout`. It establishes optimizer, clipping, selection logic and
  argument defaults at that time.
- `provenance/original-session-excerpts.jsonl`: seven complete, unchanged original
  session records. Excerpt lines 2, 5 and 7 contain the actual commands for the
  boundary, final and accepted stages. Lines 1, 3, 4 and 6 contain the original
  intervening trainer patches. Original source line numbers are 3611, 3616, 3849,
  3856, 3868, 3981 and 3984, respectively. These command records are corroborated
  by the saved reports. They are not newly proposed reproduction commands.

## Verified settings and continuation chain

Let B, F and A denote the boundary, final and accepted stage reports listed above.
For each report, `selected.full` describes the full model used in this lineage.
Settings inherited through argument parsing are established jointly by the
original commands, the contemporaneous printed source, and the intervening
patches. Current code defaults alone were not used as evidence.

| Setting | Verified value | Exact supporting location |
| --- | --- | --- |
| Optimizer | AdamW at each stage, freshly constructed, without restored optimizer state | `provenance/original-trainer-settings.txt`, `_train_one`, `torch.optim.AdamW`; session excerpt line 3 loads only model state; archived trainer lines 313–318 and 612–623 |
| Learning rate | B: `1e-3`, F: `3e-4`, A: `2e-4` | Session excerpt lines 2, 5, 7, `/payload/input`; B omits the option and uses the printed parser default in `original-trainer-settings.txt` |
| Weight decay | `1e-5`, all stages | `original-trainer-settings.txt`, AdamW construction; archived trainer line 318 |
| Batch size | 64, all stages | Session commands omit `--batch-size`; printed parser in `original-trainer-settings.txt`; archived trainer line 491 |
| Maximum training batches | Two shuffled batches per fitting run per epoch, all stages | Session commands omit `--max-training-batches-per-run`; printed parser and `_train_one` batch loop in `original-trainer-settings.txt`; archived trainer lines 358–365 and 505–509 |
| Epoch limits | B: 14, F: 5, A: 3 training epochs | Session excerpt lines 2, 5, 7, `--epochs` |
| Early stopping | Patience 4 epochs without sufficient calibration improvement | Commands omit `--patience`; printed parser and `_train_one` stopping condition in `original-trainer-settings.txt`; archived trainer lines 415–423, 493 |
| Selected epoch | B: 14, F: 5, A: 2, within each stage | B/F/A reports, `/selected/full/best_epoch` |
| Completed training epochs | B: 14, F: 5, A: 3 | B/F/A `/selected/full/history`; F/A also include an initial epoch-0 calibration entry. Their `epochs_completed` fields are 6 and 4 because the implementation counts history entries, not just optimization epochs |
| Gradient clipping | Global gradient norm limited to 5.0 before each optimizer step | `original-trainer-settings.txt`, `clip_grad_norm_`; archived trainer line 372 |
| Initialization seed | 601, explicitly supplied at every stage | Session excerpt lines 2, 5, 7; reports `/initialization_seeds`, `/selected/full/initialization_seed`; bundle metadata `/training/initialization_seed` |
| Initial/resumed checkpoint | B starts from seeded model initialization. F loads B's selected `full-seed-601.pt`. A loads F's selected `full-seed-601.pt`. These are weight continuations with fresh AdamW optimizers | Session commands and excerpt line 3; F/A `/selected/full/initialized_from_report`; B has no initial report; archived trainer lines 313–318, 581–587, 612–628 |
| Device | CPU at all stages | B/F/A `/device` |
| Model selection | Lowest calibration multitask loss, requiring improvement greater than `1e-5` within a stage. Across initialization candidates: minimum loss, then seed as tie-break. Only seed 601 was run in these reports | `original-trainer-settings.txt`, `calibration_loss < best_loss - 1e-5`; archived trainer lines 633–635; reports `/initialization_seeds`; bundle `/training/selection_procedure` |
| Accepted selected loss | `1.2318757642289766` at A epoch 2 | A `/selected/full/best_calibration_loss` and `/selected/full/history/2/calibration/loss` |
| Boundary-loss weighting | Latency weights `1 + 16 * boundary_mask` for B, `1 + 32 * boundary_mask` for F, `1 + 64 * boundary_mask` for A | Session excerpt lines 1, 3, 6, `/payload/item/changes/.../unified_diff`; archived trainer `_loss` represents A |

B was a new initialization, not a continuation of the separate earlier
`training-v2-policy` experiment. Its original command has no initialization or
reuse option. The necessary checkpoint chain is B → F → A. B and F failed the
boundary-MAE acceptance gate. A passed all eight recorded gates. Thus the
procedure involved successive attempts informed by holdout acceptance checks,
even though checkpoint selection within each attempt used calibration loss.
The holdout should not be described as an untouched final test set.

The original checkpoint SHA-256 values in the archive are:

| Stage | Archive member under `headlight-jsa/results/synthetic-headlight-v2/` | SHA-256 |
| --- | --- | --- |
| B | `training-v2-policy-boundary/full-seed-601.pt` | `260b46f9f8d7f076a78ca88805a3842503f3c3fd6efc9bb67a77d113d753756c` |
| F | `training-v2-policy-final/full-seed-601.pt` | `08c96a5b2985ab5c07042b7c39b669f0c8a5d3394486bfc77acf8860cbba023f` |
| A | `training-v2-policy-accepted/full-seed-601.pt` | `57c73dd0ae355d361c606f5ea185585e1281c5ed6acfcf5d12c6e940c4163571` |

## Dataset and evaluated bundle identity

The dataset is `large-v2-policy`, originally at
`/home/dimi/headlight-jsa/results/synthetic-headlight-v2/large-v2-policy/manifest.json`.
Its recorded dataset identity is
`576cde51cb4f1466d748761eb0f2159b2de77b029de22f64d3e0b76fb504c7ec`,
matching all three reports and the evaluated bundle's metadata. This identity
is distinct from the manifest file SHA-256, recorded in the hash inventory.

The recovered manifest `/runs`, `/config` and `/split_sample_counts` establish:

| Partition | Seeds, inclusive | Runs | Windows |
| --- | --- | --- | --- |
| Fitting | 10000–10127 | 128 | 41,600 |
| Calibration | 10128–10159 | 32 | 10,400 |
| Holdout | 10160–10191 | 32 | 10,400 |

All 192 runs have 325 windows each. The manifest records a 24-step lookback,
15-second sampling and 30/60/180-second horizons. Partition seed lists were
compared exactly with `results/headlight-v2-live/bundle-full-seed-601/metadata.json`
`/training/{fitting,calibration,holdout}_seeds`. No dataset arrays were committed
or regenerated. The recovery check verifies the manifest identity and partitions,
not the contents of all 192 dataset files.

The evaluated bundle is
`c37050a44dd2fc876bf6523aaeabdd364af7608ffeee5e1586a6cb8bbaaaeb4a`.
Its metadata identifies this accepted report and its selected checkpoint.
All five bundle component hashes and the canonical bundle ID were recomputed.
Its existing `checkpoint.pt` has SHA-256
`f00e9f7ec37c0fe4d2850a9140b454dcb33aa611c9926648b225467f0028649a`.

The original accepted checkpoint contains 75 tensors. Every one of the 72 bundle
tensors matches its original counterpart in name, shape, dtype and raw bytes.
The three omitted tensors are `adjacency.static_adjacency`,
`adjacency.allowed_mask` and `service_type_ids`. Each was independently compared
with the authoritative buffers reconstructed from the bundle's hashed adjacency
and model configuration. This explains the different checkpoint file hashes
without treating different serialized files as byte-identical. See the existing
`ai-module/ai-module/headlight/bundle_v2.py`, `_authoritative_buffers` and bundle
checkpoint serialization, for the buffer-removal contract.

## Verification and remaining gaps

`provenance/SHA256SUMS` gives repository-relative SHA-256 values for every original
artifact and newly written explanation/check script in this addition, plus the
existing bundle components. The checksum inventory excludes itself and the
generated `provenance/verification.json` to avoid circular hashing. The latter is
a newly generated result. Recheck with Python, PyTorch and the repository's
installed dependencies:

```text
python results/synthetic-headlight-v2/training-v2-policy-accepted/provenance/verify_provenance.py --archive ../headlight-jsa-and-chat.zip
```

The script reads artifacts and checkpoints without constructing a training run
or saving weights. It compares recovered bytes with the archive, parses JSON and
JSONL, checks hashes, report lineage, partitions, bundle identity and tensors.

The evidence is sufficient to describe the evaluated model's staged training
procedure and all requested settings in the manuscript, with the holdout-use
qualification above. It does not establish a fresh, independent reproduction.
Remaining unknowns are the exact package/runtime versions and complete immutable
source revision at each historical invocation. The reports do not store hashes
of the initial checkpoint bytes at load time, so the continuation chain is
supported by original commands, report paths and archived checkpoint hashes,
rather than a contemporaneously signed or hashed loading record. Optimizer
moments were not saved in these model-only checkpoints and cannot be recovered.
No dataset-content validation or new training was performed in this recovery.
