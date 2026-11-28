#!/usr/bin/env python3
"""Collect bounded, attributable normal-operation evidence from a prepared VM.

Only the standard library is needed. This module does not provision components,
alter replicas, inject faults, or claim that declared runtime IDs verify bytes in
an image. See docs/reproduction.md for configuration and report interpretation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen
import uuid

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.scripts.frozen_headlight_v2_source import ASSET_DIR, BUNDLE_DIR, verify_assets

ROOT = Path(__file__).resolve().parents[2]
CONTEXTS = ("karmada-host", "karmada-apiserver", "cluster1", "cluster2", "cluster3")
MEMBERS = ("cluster2", "cluster3")
PHYSICAL = tuple(c for c in CONTEXTS if c != "karmada-apiserver")
SIGNALS = {"cpu": "container_cpu_usage_seconds_total", "memory": "container_memory_working_set_bytes"}
IDENTITIES = {"HEADLIGHT_V2_BUNDLE_ID": "bundle_id", "HEADLIGHT_V2_POLICY_SHA256": "policy_sha256"}
COMPONENTS = {
    "ai-module": ("ai-module-v2", "ai-module"),
    "actions-handler": ("actions-handler",),
    "crp": ("crp-controller-manager",),
    "karmada-apiserver": ("karmada-apiserver",),
    "karmada-controller-manager": ("karmada-controller-manager",),
    "karmada-scheduler": ("karmada-scheduler",),
    "kube-controller-manager:cluster2": ("kube-controller-manager",),
    "kube-controller-manager:cluster3": ("kube-controller-manager",),
}
RESOURCES = ("pods", "deployments", "statefulsets", "daemonsets", "services")


class EvidenceError(Exception):
    """A safely reportable failure, without subprocess output or credentials."""


def classify_error(message):
    text = message.lower()
    if "forbidden" in text or "unauthorized" in text or "permission-denied" in text:
        return "permission-denied"
    if "notfound" in text or "not found" in text:
        return "absent"
    return "unreachable"


def validate_endpoint(endpoint):
    if not isinstance(endpoint, dict) or set(endpoint) - {"context", "url", "namespace", "service", "port"}:
        raise ValueError("endpoint must contain context and url, or context/namespace/service/port")
    if endpoint.get("context") not in PHYSICAL:
        raise ValueError("endpoint context must name a known physical cluster")
    if "url" in endpoint:
        if not isinstance(endpoint["url"], str):
            raise ValueError("endpoint URL must be a string")
        url = urlsplit(endpoint["url"])
        if (url.scheme not in ("http", "https") or not url.hostname or url.username or url.password
                or url.query or url.fragment or set(endpoint) != {"context", "url"}):
            raise ValueError("endpoint URL must be HTTP(S), without credentials, query or fragment")
        # Validate malformed ports before starting any evidence collection.
        url.port
    elif (set(endpoint) != {"context", "namespace", "service", "port"}
          or not all(isinstance(endpoint[k], str) and re.fullmatch(r"[a-z0-9][a-z0-9.-]*", endpoint[k])
                     for k in ("namespace", "service"))
          or type(endpoint["port"]) is not int or not 1 <= endpoint["port"] <= 65535):
        raise ValueError("Service override requires namespace, service and numeric port")


def load_config(path):
    config = {"duration_seconds": 90, "interval_seconds": 15,
              "namespace": os.environ.get("HEADLIGHT_NAMESPACE", "trainticket"),
              "components": {}, "gateway": None, "prometheus": None}
    if path is not None:
        try:
            supplied = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError("cannot read JSON configuration") from exc
        if not isinstance(supplied, dict) or set(supplied) - set(config):
            raise ValueError("unknown configuration fields")
        config.update(supplied)
    for field in ("duration_seconds", "interval_seconds"):
        if type(config[field]) not in (int, float) or not math.isfinite(config[field]) or not 0 < config[field] <= 300:
            raise ValueError(f"{field} must be finite and in (0, 300]")
    if not isinstance(config["namespace"], str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]*", config["namespace"]):
        raise ValueError("invalid namespace")
    if config["gateway"] is not None:
        validate_endpoint(config["gateway"])
    if config["prometheus"] is not None:
        if not isinstance(config["prometheus"], list) or not config["prometheus"]:
            raise ValueError("prometheus must be a nonempty endpoint list")
        for endpoint in config["prometheus"]:
            validate_endpoint(endpoint)
    if not isinstance(config["components"], dict) or set(config["components"]) - (set(COMPONENTS) | {"gateway"}):
        raise ValueError("unknown component selector")
    for selector in config["components"].values():
        if (not isinstance(selector, dict) or set(selector) - {"context", "namespace", "labels", "container"}
                or selector.get("context") not in PHYSICAL or not isinstance(selector.get("namespace"), str)
                or not isinstance(selector.get("labels"), dict) or not selector["labels"]
                or not all(isinstance(k, str) and isinstance(v, str) for k, v in selector["labels"].items())
                or ("container" in selector and not isinstance(selector["container"], str))):
            raise ValueError("component override requires context, namespace and nonempty labels")
    return config


class LiveIO:
    """Own only the port-forward processes created by this invocation."""
    def __init__(self):
        self.forwards = []

    sleep = staticmethod(time.sleep)
    time = staticmethod(time.time)

    def command(self, context):
        command = ["kubectl", f"--context={context}", "--request-timeout=10s"]
        if os.environ.get("HEADLIGHT_KUBECONFIG"):
            command += ["--kubeconfig", os.environ["HEADLIGHT_KUBECONFIG"]]
        return command

    def kubectl(self, context, *args):
        try:
            result = subprocess.run(self.command(context) + list(args), capture_output=True,
                                    text=True, timeout=15, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise EvidenceError("unreachable") from exc
        if result.returncode:
            raise EvidenceError(classify_error(result.stderr))
        if "--raw=/readyz" in args or any(arg.startswith("jsonpath=") for arg in args):
            return result.stdout.strip()
        try:
            return json.loads(result.stdout)
        except ValueError as exc:
            raise EvidenceError("invalid-kubernetes-json") from exc

    def forward(self, context, namespace, service, port):
        log = tempfile.TemporaryFile(mode="w+", encoding="utf-8")
        try:
            process = subprocess.Popen(self.command(context) + ["-n", namespace, "port-forward",
                f"service/{service}", f":{port}", "--address=127.0.0.1"], stdout=log, stderr=log)
        except OSError as exc:
            log.close()
            raise EvidenceError("port-forward-start-failed") from exc
        self.forwards.append((process, log))
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            log.seek(0)
            output = log.read()
            match = re.search(r"Forwarding from 127\.0\.0\.1:(\d+)", output)
            if process.poll() is not None:
                raise EvidenceError("port-forward-" + classify_error(output))
            if match:
                return f"http://127.0.0.1:{match[1]}"
            time.sleep(0.1)
        raise EvidenceError("port-forward-timeout")

    def http(self, url, method="GET", payload=None, headers=None):
        request = Request(url, method=method, headers=headers or {},
                          data=json.dumps(payload).encode() if payload is not None else None)
        try:
            try:
                response = urlopen(request, timeout=10)
            except HTTPError as exc:
                response = exc
            with response:
                body = response.read(32 * 1024 * 1024 + 1)
                if len(body) > 32 * 1024 * 1024:
                    raise EvidenceError("response-too-large")
                try:
                    return response.code, json.loads(body)
                except ValueError as exc:
                    raise EvidenceError(f"http-{response.code}-invalid-json") from exc
        except (URLError, TimeoutError, OSError) as exc:
            raise EvidenceError("http-unreachable-or-timeout") from exc

    def close(self):
        for process, log in reversed(self.forwards):
            try:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=3)
            finally:
                log.close()
        self.forwards.clear()


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_state():
    result = {}
    for name, args in (("commit", ["rev-parse", "HEAD"]), ("dirty", ["status", "--porcelain", "--untracked-files=normal"])):
        try:
            process = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=10)
            result[name] = (bool(process.stdout.strip()) if name == "dirty" else process.stdout.strip()) if process.returncode == 0 else None
        except (OSError, subprocess.TimeoutExpired):
            result[name] = None
    return result


def verify_checkout():
    """Keep actual checkout hashes even if verification fails part way through."""
    paths = list((ROOT / ASSET_DIR).glob("*")) + list((ROOT / BUNDLE_DIR).glob("*"))
    paths += [ROOT / "experiments/configs/live-v2/runtime-lock.json"]
    lock = json.loads(paths[-1].read_text())
    paths.append(ROOT / lock["policy"]["path"])
    result = {"file_sha256": {p.relative_to(ROOT).as_posix(): file_hash(p) for p in paths if p.is_file()},
              "bundle_id": lock["bundle"]["bundle_id"], "policy_sha256": lock["policy"]["sha256"]}
    try:
        _, source, _ = verify_assets(ROOT)
        result.update(verified=True, source_sha256=source["source_sha256"])
    except (OSError, ValueError, KeyError) as exc:
        result.update(verified=False, error=str(exc))
    return result


def metadata(item):
    raw = item.get("metadata", {})
    return {k: raw[k] for k in ("name", "namespace", "uid", "generation", "labels", "deletionTimestamp") if k in raw}


def safe_item(item):
    """Inventory projection deliberately excludes arbitrary env, annotations and Secrets."""
    result = {"kind": item.get("kind"), "metadata": metadata(item)}
    spec = item.get("spec", {})
    result["spec"] = {k: spec[k] for k in ("replicas", "selector", "ports") if k in spec}
    if "containers" in spec:
        result["spec"]["containers"] = [{"name": c["name"], "image": c.get("image"),
            "resources": {kind: {k: v for k, v in values.items() if k in ("cpu", "memory", "ephemeral-storage")}
                          for kind, values in c.get("resources", {}).items() if kind in ("requests", "limits")},
            "env": [e for e in c.get("env", []) if e.get("name") in IDENTITIES]} for c in spec["containers"]]
    status = item.get("status", {})
    result["status"] = {k: status[k] for k in ("phase", "observedGeneration", "replicas", "readyReplicas",
        "availableReplicas", "desiredNumberScheduled", "numberReady") if k in status}
    result["status"]["conditions"] = [{k: c[k] for k in ("type", "status", "reason") if k in c}
        for c in status.get("conditions", [])]
    result["status"]["containerStatuses"] = [{k: c[k] for k in ("name", "ready", "image", "imageID", "containerID", "state") if k in c}
        for c in status.get("containerStatuses", [])]
    # Container termination messages may contain arbitrary application output.
    for container in result["status"]["containerStatuses"]:
        container["state"] = {k: {field: value for field, value in v.items() if field != "message"}
                              for k, v in container.get("state", {}).items()}
    return result


def matches(labels, selector):
    return bool(selector) and all(labels.get(k) == v for k, v in selector.items())


def running(pod):
    return (pod.get("status", {}).get("phase") == "Running"
            and not pod["metadata"].get("deletionTimestamp"))


def instance_key(context, pod, container):
    return (context, pod["metadata"].get("namespace", "default"), pod["metadata"]["name"], container)


class Capture:
    def __init__(self, output, config, io):
        self.output, self.config, self.io = output, config, io
        self.checks = {}
        self.inventory = {}
        self.required = {}
        self.workload_requirements = set()
        self.ai_pods = []
        self.monitors = []
        self.gateway = None
        self.window = {}
        self.interrupted = False
        self.checkout = {}
        self.probe_results = []
        self.snapshot_results = []
        self.git = git_state()  # Record inputs before generated capture files can dirty the checkout.
        for name in ("inventory", "components", "running-identities", "deployments", "requests", "prometheus"):
            (output / f"{name}.jsonl").touch()

    def record(self, name, payload):
        with (self.output / f"{name}.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"timestamp": self.io.time(), **payload}, allow_nan=False) + "\n")

    def check(self, name, passed, status=None, details=None, action=None):
        if name in self.checks and not self.checks[name]["passed"] and passed:
            return  # A later recovery does not erase an earlier failed observation.
        self.checks[name] = {"passed": bool(passed), "status": status or ("passed" if passed else "incomplete"),
                             "details": details, "next_action": action if not passed else None}

    def discover(self):
        for context in CONTEXTS:
            try:
                ready = self.io.kubectl(context, "get", "--raw=/readyz")
                self.check(f"context:{context}", ready == "ok", details={"readyz": ready == "ok"},
                           action="Restore API access and recheck.")
            except EvidenceError as exc:
                self.check(f"context:{context}", False, str(exc), action="Restore context access and recheck.")
            self.inventory[context] = {}
            # Keep querying resources independently, including after a failed readyz.
            for resource in RESOURCES:
                try:
                    payload = self.io.kubectl(context, "get", resource, "-A", "-o", "json")
                    items = [safe_item(item) for item in payload["items"]]
                    self.inventory[context][resource] = items
                    self.record("inventory", {"context": context, "resource": resource, "items": items})
                    self.check(f"inventory:{context}:{resource}", True)
                except (EvidenceError, KeyError, TypeError) as exc:
                    status = str(exc) if isinstance(exc, EvidenceError) else "invalid-inventory"
                    self.check(f"inventory:{context}:{resource}", False, status,
                               action="Grant inventory read access or restore the cluster and recheck.")
                    self.record("inventory", {"context": context, "resource": resource, "error": status})
        try:
            clusters = self.io.kubectl("karmada-apiserver", "get", "clusters", "-o", "json")["items"]
            self.record("inventory", {"context": "karmada-apiserver", "resource": "clusters",
                "items": [safe_item(c) for c in clusters]})
            ready = {c["metadata"]["name"] for c in clusters if any(
                s.get("type") == "Ready" and s.get("status") == "True" for s in c.get("status", {}).get("conditions", []))}
            self.check("federation-membership", set(("cluster1", *MEMBERS)) <= ready,
                       details={"ready_members": sorted(ready)}, action="Register or restore the missing members.")
        except (EvidenceError, KeyError, TypeError) as exc:
            self.check("federation-membership", False, str(exc), action="Restore federation membership access.")

    def checkout_check(self):
        try:
            self.checkout = verify_checkout()
            self.check("checkout", self.checkout["verified"], details=self.checkout,
                       action="Restore the frozen capsule, bundle and policy, then verify again.")
        except (OSError, ValueError, KeyError) as exc:
            self.check("checkout", False, details={"error": str(exc)},
                       action="Restore the frozen capsule, bundle and policy, then verify again.")

    def workloads(self, context):
        return [w for resource in ("deployments", "statefulsets", "daemonsets")
                for w in self.inventory[context].get(resource, [])]

    def register(self, component, context, pods, container=None):
        for pod in pods:
            if not running(pod):
                continue
            statuses = {c["name"]: c for c in pod.get("status", {}).get("containerStatuses", [])}
            for c in pod["spec"].get("containers", []):
                if container and c["name"] != container:
                    continue
                status = statuses.get(c["name"], {})
                if "running" not in status.get("state", {}):
                    continue
                key = instance_key(context, pod, c["name"])
                self.required.setdefault(key, {"components": [], "uid": pod["metadata"].get("uid"),
                    "image": c.get("image"), "image_id": status.get("imageID")})["components"].append(component)

    def component_check(self, name, candidates, workloads, container=None, measure=True):
        live = [(context, pod) for context, pod in candidates if running(pod)]
        ready = live and all(any(c.get("type") == "Ready" and c.get("status") == "True"
                                for c in pod["status"].get("conditions", [])) for _, pod in live)
        for entry in workloads:
            context, workload = entry if isinstance(entry, tuple) else (candidates[0][0] if candidates else None, entry)
            if context:
                self.workload_requirements.add((context, workload["kind"], workload["metadata"].get("namespace"), workload["metadata"]["name"]))
            desired = workload["spec"].get("replicas", workload["status"].get("desiredNumberScheduled", 1))
            ready = ready and desired > 0 and workload["status"].get("readyReplicas", workload["status"].get("numberReady", 0)) >= desired
        # A stopped Deployment is evidence of a stopped component even without pods.
        status = "passed" if ready else ("stopped" if candidates or workloads else "absent")
        self.check(f"component:{name}", ready, status,
                   details={"pods": [{"context": c, **metadata(p)} for c, p in candidates]},
                   action="Deploy or start this component and recheck. Its metrics require its own running instances.")
        if measure:
            for context, pod in live:
                self.register(name, context, [pod], container)

    def components(self):
        expected_applications = {w["metadata"]["name"] for c in MEMBERS
            for w in self.inventory[c].get("deployments", [])
            if w["metadata"].get("namespace") == self.config["namespace"] and w["metadata"]["name"].startswith("ts-")}
        for context in MEMBERS:
            deployments = [w for w in self.inventory[context].get("deployments", [])
                if w["metadata"].get("namespace") == self.config["namespace"] and w["metadata"]["name"].startswith("ts-")]
            self.check(f"application-deployments:{context}", bool(deployments),
                       action="Deploy Train Ticket application Deployments on this member.")
            for missing in expected_applications - {w["metadata"]["name"] for w in deployments}:
                self.component_check(f"trainticket:{context}:{missing}", [], [])
            for workload in deployments:
                selector = workload["spec"].get("selector", {}).get("matchLabels", {})
                pods = [(context, p) for p in self.inventory[context].get("pods", [])
                    if p["metadata"].get("namespace") == self.config["namespace"]
                    and matches(p["metadata"].get("labels", {}), selector)]
                self.component_check(f"trainticket:{context}:{workload['metadata']['name']}", pods, [(context, workload)])
                self.deployment_ready(context, workload)
        for component, names in COMPONENTS.items():
            override = self.config["components"].get(component)
            contexts = [override["context"]] if override else ([component.split(":")[1]] if ":" in component else PHYSICAL)
            candidates, workloads = [], []
            for context in contexts:
                for resource, dest in (("pods", candidates), (None, workloads)):
                    items = self.inventory[context].get(resource, []) if resource else self.workloads(context)
                    for item in items:
                        meta = item["metadata"]
                        if override:
                            labels = (meta.get("labels", {}) if resource else item["spec"].get("selector", {}).get("matchLabels", {}))
                            selected = meta.get("namespace") == override["namespace"] and matches(labels, override["labels"])
                        else:
                            selected = any(meta["name"] == n or (resource and meta["name"].startswith(n + "-")) for n in names)
                        if selected:
                            dest.append((context, item))
            # Multiple replicas are valid. Multiple controller workloads need an explicit selector.
            if len(workloads) > 1 and not override:
                self.check(f"component:{component}", False, "ambiguous",
                           action=f"Set components.{component} to the intended workload selector.")
                continue
            self.component_check(component, candidates, workloads, override.get("container") if override else None)
            if component == "ai-module":
                self.ai_pods = [(c, p) for c, p in candidates if running(p)]
        self.record("components", {"instances": [{"context": k[0], "namespace": k[1], "pod": k[2],
            "container": k[3], **v} for k, v in self.required.items()]})

    def deployment_ready(self, context, deployment):
        spec, status = deployment["spec"], deployment["status"]
        desired = spec.get("replicas", 1)
        ready = (desired > 0 and status.get("observedGeneration", 0) >= deployment["metadata"].get("generation", 1)
                 and status.get("readyReplicas", 0) >= desired and status.get("availableReplicas", 0) >= desired)
        self.check(f"deployment:{context}:{deployment['metadata']['name']}", ready,
                   action="Restore the Deployment's desired, ready and available replicas and recheck.")
        return ready

    def running_identities(self):
        records = []
        for context, pod in self.ai_pods:
            containers = pod["spec"].get("containers", [])
            explicit = self.config["components"].get("ai-module", {}).get("container")
            primary = [c for c in containers if c["name"] == explicit] if explicit else [
                c for c in containers if c["name"] in COMPONENTS["ai-module"]]
            if not primary and not explicit and len(containers) == 1:
                primary = containers
            if not primary:
                records.append({"context": context, "pod": pod["metadata"]["name"], "container": explicit,
                    "exposed": {}, "reason": "Set the AI component container selector to identify its primary container."})
            for container in primary:
                exposed = {}
                for entry in container.get("env", []):
                    field = IDENTITIES[entry["name"]]
                    value = entry.get("value")
                    ref = entry.get("valueFrom", {}).get("configMapKeyRef")
                    origin = "pod-env"
                    if value is None and ref:
                        origin = "configMapKeyRef-declaration"
                        # Do not export an entire ConfigMap or read a Secret.
                        try:
                            key = ref.get("key", "")
                            if not isinstance(key, str) or not re.fullmatch(r"[a-zA-Z0-9_.-]+", key):
                                raise EvidenceError("invalid-identity-key")
                            key = key.replace(".", "\\.")
                            value = self.io.kubectl(context, "get", "configmap", ref["name"], "-n",
                                pod["metadata"]["namespace"], "-o", f"jsonpath={{.data.{key}}}")
                        except EvidenceError:
                            value = None
                    exposed[field] = {"value": value, "source": origin}
                records.append({"context": context, "pod": pod["metadata"]["name"],
                                "container": container["name"], "exposed": exposed})
        unknown = not records or any(not r["exposed"].get(k, {}).get("value")
                                    for r in records for k in IDENTITIES.values())
        mismatch = any(r["exposed"].get(k, {}).get("value") not in (None, "", self.checkout.get(k))
                       for r in records for k in IDENTITIES.values())
        status = "unknown" if unknown else ("mismatched" if mismatch else "passed")
        self.check("running-identities", not unknown and not mismatch and bool(self.checkout.get("verified")), status,
            details={"instances": records, "interpretation": "Exposed declarations, not verification of mounted bytes or image equivalence."},
            action="Deploy Headlight with matching exposed bundle and policy IDs, then recheck.")
        self.record("running-identities", {"instances": records})

    def service_candidates(self, role):
        candidates = []
        for context in PHYSICAL:
            for service in self.inventory[context].get("services", []):
                meta, spec = service["metadata"], service["spec"]
                labels = meta.get("labels", {})
                if role == "gateway":
                    selected = meta.get("namespace") == self.config["namespace"] and meta["name"] == "trainticket-gateway"
                else:
                    selected = ("prometheus" in meta["name"].lower() or
                                labels.get("app.kubernetes.io/name") == "prometheus") and "alertmanager" not in meta["name"]
                if not selected:
                    continue
                ports = [p for p in spec.get("ports", []) if p.get("protocol", "TCP") == "TCP"]
                preferred = [p for p in ports if p.get("name") in ("http", "web", "http-web")
                             or p.get("port") == (8080 if role == "gateway" else 9090)]
                if len(preferred) == 1:
                    ports = preferred
                if len(ports) != 1:
                    raise EvidenceError(f"ambiguous-{role}-port")
                candidates.append({"context": context, "namespace": meta.get("namespace", "default"),
                                   "service": meta["name"], "port": ports[0]["port"]})
        return candidates

    def open_endpoint(self, endpoint):
        return {**endpoint, "url": endpoint["url"].rstrip("/") if "url" in endpoint else self.io.forward(
            endpoint["context"], endpoint["namespace"], endpoint["service"], endpoint["port"])}

    def endpoints(self):
        try:
            gateways = [self.config["gateway"]] if self.config["gateway"] else self.service_candidates("gateway")
            if len(gateways) != 1:
                raise EvidenceError("ambiguous" if gateways else "absent")
            self.gateway = self.open_endpoint(gateways[0])
            self.check("gateway", True, details=gateways[0])
        except EvidenceError as exc:
            self.check("gateway", False, str(exc), action="Set gateway endpoint override or deploy the gateway Service.")
        selector = self.config["components"].get("gateway")
        gateway_pods, gateway_workloads = [], []
        for context in PHYSICAL:
            for resource, destination in (("pods", gateway_pods), (None, gateway_workloads)):
                items = self.inventory[context].get(resource, []) if resource else self.workloads(context)
                for item in items:
                    meta = item["metadata"]
                    labels = meta.get("labels", {}) if resource else item["spec"].get("selector", {}).get("matchLabels", {})
                    selected = (context == selector["context"] and meta.get("namespace") == selector["namespace"]
                        and matches(labels, selector["labels"])) if selector else (
                        meta.get("namespace") == self.config["namespace"] and
                        (meta["name"] == "trainticket-gateway" or meta["name"].startswith("trainticket-gateway-")))
                    if selected:
                        destination.append((context, item))
        self.component_check("gateway", gateway_pods, gateway_workloads, measure=False)
        try:
            monitors = self.config["prometheus"] if self.config["prometheus"] is not None else self.service_candidates("prometheus")
            if not self.config["prometheus"] and any(sum(m["context"] == c for m in monitors) > 1 for c in PHYSICAL):
                raise EvidenceError("ambiguous")
            self.check("prometheus-discovery", bool(monitors), details=monitors,
                       action="Set prometheus endpoint overrides or provision monitoring.")
        except EvidenceError as exc:
            monitors = []
            self.check("prometheus-discovery", False, str(exc), action="Set explicit prometheus endpoint overrides.")
        for index, endpoint in enumerate(monitors):
            try:
                self.monitors.append(self.open_endpoint(endpoint))
                self.check(f"prometheus-endpoint:{index}", True)
            except EvidenceError as exc:
                self.check(f"prometheus-endpoint:{index}", False, str(exc), action="Restore this monitoring endpoint.")

    def prometheus_api(self, monitor, path, params=None):
        status, payload = self.io.http(monitor["url"] + "/api/v1/" + path + ("?" + urlencode(params) if params else ""))
        if status != 200 or not isinstance(payload, dict) or payload.get("status") != "success":
            raise EvidenceError("prometheus-query-failed")
        return payload["data"]

    def scrape_intervals(self):
        intervals = []
        for monitor in self.monitors:
            try:
                data = self.prometheus_api(monitor, "targets")
                self.record("prometheus", {"source_context": monitor["context"], "endpoint": monitor["url"],
                    "kind": "targets", "data": {"activeTargets": [{
                        "scrapeInterval": target.get("scrapeInterval"), "health": target.get("health"),
                        "labels": {k: v for k, v in target.get("labels", {}).items()
                                   if k in ("job", "instance", "cluster", "cluster_name", "kubernetes_cluster")}}
                        for target in data.get("activeTargets", [])]}})
                found = []
                for target in data.get("activeTargets", []):
                    value = parse_duration(target.get("scrapeInterval", ""))
                    if value:
                        found.append(value)
                monitor["targets"] = data.get("activeTargets", [])
                intervals += found
            except (EvidenceError, ValueError, KeyError):
                monitor["targets"] = []
                self.record("prometheus", {"source_context": monitor["context"], "kind": "targets",
                    "error": "target-interval-unavailable"})
        # Three scrapes need two intervals, plus one interval for arbitrary phase.
        return min(300, max([self.config["duration_seconds"]] + [3 * i for i in intervals]))

    def snapshots(self):
        for context in MEMBERS:
            try:
                data = self.io.kubectl(context, "get", "deployments", "-n", self.config["namespace"], "-o", "json")
                deployments = []
                okay = True
                expected = {w["metadata"]["name"] for w in self.inventory[context].get("deployments", [])
                    if w["metadata"].get("namespace") == self.config["namespace"] and w["metadata"]["name"].startswith("ts-")}
                present = {w["metadata"]["name"] for w in data["items"]}
                okay = expected <= present
                for item in data["items"]:
                    meta, spec, status = item["metadata"], item.get("spec", {}), item.get("status", {})
                    deployments.append({"name": meta["name"], "uid": meta.get("uid"), "generation": meta.get("generation"),
                        "observed_generation": status.get("observedGeneration"), "desired_replicas": spec.get("replicas", 1),
                        "ready_replicas": status.get("readyReplicas", 0), "available_replicas": status.get("availableReplicas", 0)})
                    if meta["name"].startswith("ts-"):
                        okay = self.deployment_ready(context, safe_item(item)) and okay
                self.record("deployments", {"context": context, "deployments": deployments})
                self.snapshot_results.append(okay and bool(deployments))
            except (EvidenceError, KeyError, TypeError) as exc:
                self.snapshot_results.append(False)
                self.record("deployments", {"context": context, "error": str(exc)})

    def probes(self):
        if not self.gateway:
            self.probe_results.append(False)
            return
        token = None
        for name, method, path in (("auth.login", "POST", "/api/v1/users/login"),
                                    ("route.list", "GET", "/api/v1/routeservice/routes")):
            started = self.io.time()
            headers = {"Content-Type": "application/json", "X-Verify-Code": "025080CF8BA94594B09E283F17815444"}
            if token:
                headers["Authorization"] = "Bearer " + token
            status, error, valid = None, None, False
            try:
                status, body = self.io.http(self.gateway["url"] + path, method,
                    {"username": "fdse_microservice", "password": "111111"} if method == "POST" else None, headers)
                valid = status == 200 and isinstance(body, dict) and body.get("status") == 1
                if name == "auth.login":
                    data = body.get("data") if isinstance(body, dict) else None
                    token = data.get("token") if isinstance(data, dict) else None
                    valid = valid and isinstance(token, str) and bool(token)
                else:
                    valid = valid and isinstance(body.get("data"), list)
                if not valid:
                    error = "invalid-application-response"
            except (EvidenceError, ValueError, TypeError) as exc:
                error = str(exc)
            self.probe_results.append(bool(valid))
            self.record("requests", {"started_at": started, "finished_at": self.io.time(), "endpoint": name,
                "method": method, "status": status, "latency_ms": (self.io.time() - started) * 1000,
                "application_valid": bool(valid), "error": error})

    def capture_window(self, duration):
        self.window = {"start": self.io.time()}
        deadline = self.window["start"] + duration
        next_sample = self.window["start"]
        while True:
            self.snapshots()
            self.probes()
            now = self.io.time()
            if now >= deadline:
                break
            next_sample = min(deadline, next_sample + self.config["interval_seconds"])
            # Slow API calls do not create a burst of catch-up client traffic.
            while next_sample < now:
                next_sample = min(deadline, next_sample + self.config["interval_seconds"])
            self.io.sleep(max(0, next_sample - now))
        self.window["end"] = self.io.time()

    def refresh_inventory(self):
        # Refresh controllers as well as pods: new applications and changed
        # desired counts must participate in readiness and resource attribution.
        present_workloads = set()
        for context in PHYSICAL:
            for resource in ("pods", "deployments", "statefulsets", "daemonsets"):
                try:
                    data = self.io.kubectl(context, "get", resource, "-A", "-o", "json")
                    items = [safe_item(item) for item in data["items"]]
                    self.inventory[context][resource] = items
                    self.record("inventory", {"context": context, "resource": resource, "phase": "capture-end", "items": items})
                    self.check(f"final-inventory:{context}:{resource}", True)
                    if resource != "pods":
                        present_workloads.update((context, w["kind"], w["metadata"].get("namespace"), w["metadata"]["name"]) for w in items)
                except (EvidenceError, KeyError, TypeError) as exc:
                    self.check(f"final-inventory:{context}:{resource}", False, str(exc), action="Restore inventory access and repeat capture.")
        disappeared = self.workload_requirements - present_workloads
        self.check("workload-continuity", not disappeared, details={"disappeared": sorted(disappeared)},
                   action="Restore the required controller workloads and repeat capture.")
        self.components()
        self.running_identities()

    def attribute(self, labels, source):
        namespace = labels.get("namespace") or labels.get("exported_namespace")
        pod = labels.get("pod") or labels.get("pod_name")
        container = labels.get("container") or labels.get("container_name")
        cluster_values = {labels[k] for k in ("cluster", "cluster_name", "kubernetes_cluster") if labels.get(k)}
        if len(cluster_values) > 1:
            return None, "conflicting-cluster-labels"
        cluster = next(iter(cluster_values), None)
        keys = [k for k in self.required if k[1:] == (namespace, pod, container)
                and (k[0] == cluster if cluster else True)]
        if not cluster and source in MEMBERS:
            keys = [k for k in keys if k[0] == source]
        if len(keys) != 1:
            return None, "ambiguous" if len(keys) > 1 else "unattributed"
        uid = labels.get("pod_uid") or labels.get("uid")
        if uid and uid != self.required[keys[0]]["uid"]:
            return None, "pod-uid-mismatch"
        return keys[0], None

    def resource_samples(self):
        coverage = {(key, signal): [] for key in self.required for signal in SIGNALS}
        unattributed = []
        end = self.window.get("end", self.io.time())
        start = self.window.get("start", end)
        for monitor in self.monitors:
            for signal_name, metric in SIGNALS.items():
                try:
                    # Instant range-vector query returns raw timestamps. query_range
                    # would repeat old values at new evaluation timestamps.
                    data = self.prometheus_api(monitor, "query", {
                        "query": f"{metric}[{max(1, math.ceil(end - start) + 1)}s]", "time": end})
                    if data.get("resultType") != "matrix":
                        raise EvidenceError("expected-raw-range-vector")
                    self.record("prometheus", {"source_context": monitor["context"], "endpoint": monitor["url"],
                        "kind": "raw-resource-samples", "signal": signal_name, "window": self.window, "data": data})
                    for series in data["result"]:
                        labels = series.get("metric", {})
                        key, error = self.attribute(labels, monitor["context"])
                        if error:
                            unattributed.append({"source_context": monitor["context"], "signal": signal_name,
                                                 "labels": labels, "reason": error})
                            continue
                        interval = scrape_interval(labels, monitor.get("targets", []))
                        result = assess_samples(series.get("values", []), start, end, interval)
                        coverage[key, signal_name].append({"source_context": monitor["context"],
                            "endpoint": monitor["url"], "labels": labels, **result})
                except (EvidenceError, KeyError, TypeError, ValueError) as exc:
                    self.record("prometheus", {"source_context": monitor["context"], "signal": signal_name,
                                              "kind": "query-error", "error": str(exc)})
                    self.check(f"prometheus-query:{monitor['context']}:{signal_name}", False, str(exc),
                               action="Restore raw container resource queries.")
        results = []
        for (key, signal_name), streams in coverage.items():
            passed = any(s["passed"] for s in streams)
            results.append({"context": key[0], "namespace": key[1], "pod": key[2], "container": key[3],
                "components": self.required[key]["components"], "signal": signal_name, "passed": passed,
                "reason": "covered" if passed else ("missing-series" if not streams else "unusable-samples"), "streams": streams})
        component_names = {component for instance in self.required.values() for component in instance["components"]}
        all_components_running = all(self.checks.get(f"component:{c}", {}).get("passed") and c in component_names
                                     for c in COMPONENTS)
        for component in component_names:
            component_rows = [r for r in results if component in r["components"]]
            self.check(f"metrics:{component}", all(r["passed"] for r in component_rows), details=component_rows,
                       action="Provision or repair container CPU counters and memory working-set gauges for these instances.")
        self.check("metrics", bool(results) and all(r["passed"] for r in results) and all_components_running,
            details={"instances": results, "unattributed_series": unattributed},
            action="Repair the listed component/signal coverage. Host or node totals cannot substitute for container samples.")

    def finish(self, code=None):
        self.check("client-probes", bool(self.probe_results) and all(self.probe_results),
                   details={"requests": len(self.probe_results), "successful": sum(self.probe_results)},
                   action="Repair gateway login and route-list application responses, then recheck.")
        self.check("deployment-observations", bool(self.snapshot_results) and all(self.snapshot_results),
                   action="Restore Deployment readiness and repeat the normal-operation capture.")
        self.check("capture-completed", "end" in self.window and not self.interrupted,
                   action="Repeat the interrupted or incomplete capture in a fresh output directory.")
        passed = bool(self.checks) and all(c["passed"] for c in self.checks.values())
        summary = {"schema_version": "headlight.preflight-capture/v1", "passed": passed,
                   "exit_code": code if code is not None else (0 if passed else 1), "window": self.window,
                   "interrupted": self.interrupted, "checks": self.checks}
        provenance = {"git": self.git, "checkout": self.checkout, "capture_window": self.window,
            "kubeconfig_source": "HEADLIGHT_KUBECONFIG" if os.environ.get("HEADLIGHT_KUBECONFIG") else "kubectl-default",
            "config_sha256": hashlib.sha256(json.dumps(self.config, sort_keys=True).encode()).hexdigest(),
            "helper_sha256": file_hash(Path(__file__)),
            "configuration": self.config,
            "metrics": SIGNALS, "units": {"cpu": "cumulative CPU seconds", "memory": "working-set bytes"}}
        for name, payload in (("summary.json", summary), ("provenance.json", provenance)):
            (self.output / name).write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        lines = ["# VM preflight capture", "", f"Overall readiness: **{'PASS' if passed else 'FAIL'}**", "",
            "This report checks normal operation. VM readiness is established only by a capture on the intended VM.", "",
            "## Readiness checks", "", "| Check | Result |", "| --- | --- |"]
        lines += [f"| {name} | {result['status']} |" for name, result in self.checks.items()]
        lines += ["", "## Missing evidence and next actions", ""]
        lines += [f"- **{name}**: {result.get('next_action') or 'Inspect summary.json and the raw evidence.'}"
                  for name, result in self.checks.items() if not result["passed"]]
        if passed:
            lines.append("All required checks passed for this capture window.")
        lines += ["", "## Missing resource measurements", "",
                  "| Component | Cluster | Pod / container | Signal | Evidence gap |",
                  "| --- | --- | --- | --- | --- |"]
        for row in self.checks.get("metrics", {}).get("details", {}).get("instances", []):
            if not row["passed"]:
                gaps = sorted({("nonfinite or invalid" if stream["nonfinite_or_invalid"] else
                    "stale" if not stream["fresh"] else "insufficient distinct scrapes or span") for stream in row["streams"]})
                lines.append(f"| {', '.join(row['components'])} | {row['context']} | {row['pod']} / {row['container']} | "
                             f"{row['signal']} | {', '.join(gaps) or row['reason']} |")
        lines += ["", "## Evidence and interpretation", "",
            "See summary.json for each instance and signal, inventory.jsonl for the safe Kubernetes inventory,",
            "deployments.jsonl for member snapshots, requests.jsonl for token-free probes, and prometheus.jsonl",
            "for original labels, monitoring context and raw scrape timestamps. components.jsonl records images and image IDs.", "",
            "Checkout hashes are separate from exposed runtime declarations. A matching declared identity does not verify mounted bytes.",
            "Unknown and mismatched identities fail readiness. Zero CPU counters are valid. Missing series remain missing.", "",
            "provenance.json records Git state and checked files. SHA256SUMS covers every captured file except itself.", ""]
        (self.output / "report.md").write_text("\n".join(lines), encoding="utf-8")
        manifest = [f"{file_hash(p)}  {p.name}" for p in sorted(self.output.iterdir()) if p.is_file() and p.name != "SHA256SUMS"]
        (self.output / "SHA256SUMS").write_text("\n".join(manifest) + "\n", encoding="utf-8")
        return summary["exit_code"]


def parse_duration(value):
    parts = re.findall(r"(\d+(?:\.\d+)?)(ms|s|m|h)", value)
    if not parts or "".join(a + b for a, b in parts) != value:
        return None
    return sum(float(number) * {"ms": .001, "s": 1, "m": 60, "h": 3600}[unit] for number, unit in parts)


def scrape_interval(labels, targets):
    """Match scrape identity without workload labels overwritten by honor_labels."""
    intervals = set()
    for target in targets:
        identity = target.get("labels", {})
        if not all(labels.get(key) and labels.get(key) == identity.get(key)
                   for key in ("job", "instance")):
            continue
        # These distinguish endpoints on the same instance when present.
        keys = ("metrics_path", "endpoint", "service", "cluster", "cluster_name", "kubernetes_cluster")
        if any(key in identity and labels.get(key) != identity[key] for key in keys):
            continue
        interval = parse_duration(target.get("scrapeInterval", ""))
        if interval is not None:
            intervals.add(interval)
    return next(iter(intervals)) if len(intervals) == 1 else None


def assess_samples(values, start, end, interval):
    samples = {}
    invalid = False
    for pair in values:
        try:
            stamp, value = float(pair[0]), float(pair[1])
        except (ValueError, TypeError, IndexError):
            invalid = True
            continue
        if not math.isfinite(stamp):
            invalid = True
        elif start <= stamp <= end:
            if not math.isfinite(value) or value < 0:
                invalid = True
            samples[stamp] = value
    stamps = sorted(samples)
    span = stamps[-1] - stamps[0] if stamps else 0
    # Without target info, observed distinct scrapes establish interval coverage.
    gaps = [b - a for a, b in zip(stamps, stamps[1:])]
    observed_interval = statistics.median(gaps) if gaps else None
    fresh_limit = 2 * (interval or observed_interval or 0)
    fresh = bool(stamps) and end - stamps[-1] <= fresh_limit
    passed = not invalid and len(stamps) >= 3 and fresh and (interval is None or span + .001 >= 2 * interval)
    return {"passed": passed, "distinct_timestamps": len(stamps), "span_seconds": span,
            "scrape_interval_seconds": interval, "fresh": fresh, "nonfinite_or_invalid": invalid}


def run_capture(output, config, io=None):
    output = Path(output)
    try:
        output.mkdir(parents=True, exist_ok=False)
    except OSError:
        print("Capture output must be a new writable directory.", file=sys.stderr)
        return 2
    io = io or LiveIO()
    session = Capture(output, config, io)
    previous = {}
    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous[sig] = signal.signal(sig, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
        for stage in (session.checkout_check, session.discover, session.components, session.running_identities, session.endpoints):
            try:
                stage()
            except Exception as exc:
                session.check(f"stage:{stage.__name__}", False, type(exc).__name__,
                              action="Inspect partial evidence for this stage and correct the failed discovery.")
        duration = session.scrape_intervals()
        session.capture_window(duration)
        session.refresh_inventory()
        session.resource_samples()
    except KeyboardInterrupt:
        session.interrupted = True
        session.check("interruption", False, "interrupted", action="Repeat capture in a new output directory.")
        if session.window:
            session.window["partial_end"] = io.time()
    except Exception as exc:
        # Preserve prior evidence even for an unexpected malformed server reply.
        session.check("capture-error", False, type(exc).__name__,
                      action="Inspect the partial evidence and fix the failed capture before rechecking.")
    finally:
        try:
            io.close()
        except Exception:
            session.check("cleanup", False, "cleanup-failed", action="Inspect this invocation's port-forward processes.")
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    return session.finish()


class ArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--capture", action="store_true", help="capture normal-operation readiness")
    parser.add_argument("--config", type=Path, help="optional JSON overrides")
    parser.add_argument("--output", type=Path, help="new output directory")
    args = None
    try:
        args = parser.parse_args(argv)
        if not args.capture:
            raise ValueError("the Python helper requires --capture")
        config = load_config(args.config)
    except ValueError as exc:
        output = args.output if args and args.output else default_output()
        try:
            output.mkdir(parents=True, exist_ok=False)
        except OSError:
            print("Invalid arguments/configuration. Output directory already exists or is unwritable.", file=sys.stderr)
            return 2
        session = Capture(output, {}, LiveIO())
        session.check("configuration", False, "invalid", details={"error": str(exc)}, action="Correct arguments or JSON configuration.")
        session.finish(code=2)
        print(f"Invalid arguments/configuration. Report: {output / 'report.md'}", file=sys.stderr)
        return 2
    output = args.output or default_output()
    code = run_capture(output, config)
    print(f"PREFLIGHT_CAPTURE exit={code} output={output}")
    return code


def default_output():
    return Path("results/preflight-capture") / (time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex[:10])


if __name__ == "__main__":
    raise SystemExit(main())
