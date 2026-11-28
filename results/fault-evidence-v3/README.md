# v3.0.0 CRP fault evidence

This package contains 120 selected records from the fixed development commit's `results/revision-evidence-20261126/evidence.tar.gz`. Six large `observations.jsonl` records are stored as lossless `.jsonl.gz` files. The other 114 records retain their original bytes. The [source map](source-map.json) records every original archive member, original path, byte count and SHA-256. For compressed records it also gives the stored path, byte count and SHA-256. [SHA256SUMS](SHA256SUMS) verifies the files as stored in this release.

To restore a compressed record, run `gzip -dc path/to/observations.jsonl.gz > path/to/observations.jsonl` in a separate output directory. Compare the restored file with `sha256` and `bytes` in `source-map.json`. The original uncompressed paths are provenance identifiers and are not committed alongside the compressed copies.

| Cited condition | Original record in this package | Qualification |
| --- | --- | --- |
| Normal | `crp-retry-20261125-04/normal/summary.json` | Converged, minimum sampled availability 10, 0/324 failed probes. |
| Stale status | `remaining-crp-20261125-02/stale-status/stale-status/summary.json` | Converged, minimum sampled availability 7, about 163 s below 10, 0/332 failed probes. |
| Insufficient destination capacity | `remaining-crp-20261125-02/insufficient-capacity/insufficient-capacity/summary.json` | Converged, minimum sampled availability 10, 0/428 failed probes. Original restoration timed out; `capacity-final-recovery-20261125/restoration-summary.json` is a separate recovery. |
| Controller restart | `crp-restart-20261126-02/restart/summary.json` | Converged, minimum sampled availability 10, 0/258 failed probes. The initial `crp-restart-20261126-01/restart/` attempt had failed baseline probes and is preserved, along with `gateway-refresh-20261126/`. |
| Member API partition | `crp-partition-20261126-01/partition/summary.json` | Converged, minimum sampled availability 10, 0/286 failed probes. |

Trial directories contain observations, requests, events, original objects, injection checks and restoration receipts where recorded. `completion-index-20261126.json` identifies the five cited summaries and collection coverage. Availability is sampled through sequential member API reads over bounded observation windows. These records describe the reported local trials.
