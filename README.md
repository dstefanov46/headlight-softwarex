# Headlight v3.0.0

Headlight provides dependency-aware predictive autoscaling and availability-aware
replica placement across Kubernetes clusters managed by Karmada. It combines
telemetry, service dependency graphs and a frozen forecasting model with a
replica policy and ControlledReplicaPropagation (CRP).

## Components

- `ai-module/`: telemetry, forecasting, replica policy and the Threshold baseline.
- `actions-handler/`: REST service for placement actions.
- `controlled-replica-propagation/`: CRD and controller for guarded replica placement.
- `experiments/`: workloads, testbed scripts and evaluation validation.

See the [architecture](docs/architecture.md) and [component documentation](docs/components).

## Prerequisites and reproduction

Deployment requires Kubernetes clusters managed by Karmada, Istio, Prometheus,
Metrics Server, kubectl, Helm and Docker. The AI module uses Python and PyTorch,
and the controllers use Go. The reproduction setup uses Ubuntu 24.04 with
16 CPU cores and 48 GiB RAM.

Start with the [reproduction guide](docs/reproduction.md) for testbed preparation,
component deployment, the frozen model inputs and experiment commands.
Configuration checks and the orchestration dry-run are available through:

```bash
make validate-config
make python-tests
make yaml-validate
make reproduction-dry-run
make docs-check
```

The dry-run checks configuration and orchestration without producing measurements.

## Evaluation data

The [evaluation archive](results/controller-archive/README.md) indexes 60 selected
measured runs: Headlight, HPA, KEDA and Threshold across gradual-ramp, flash-crowd
and diurnal workloads, with seeds 101–105. Validate indexed artifact hashes and
reproduce the twelve controller/workload aggregates with:

```bash
python experiments/validate_softwarex_evaluation.py
```

The command reports validation status without rewriting the archived report.
See the [evaluation documentation](docs/experiments.md) for metrics and the
[evaluation scope](docs/evaluation.md) for interpretation.

Supporting records include the [training provenance](results/synthetic-headlight-v2/training-v2-policy-accepted/README.md)
and [five CRP fault conditions](results/fault-evidence-v3/README.md).
Source paths and storage details are recorded in the evidence manifests.

## Citation and licence

Citation metadata is provided in [CITATION.cff](CITATION.cff).
Headlight is licensed under [Apache-2.0](LICENSE).
