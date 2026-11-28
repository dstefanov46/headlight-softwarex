#!/usr/bin/env python3
"""Bounded CRP testbed trials. No live commands without --execute.

Faults are testbed interventions, not faithful models of all production failures.
The stale-status case writes one synthetic optimistic Deployment status. Capacity
uses a namespace pod quota and can affect other pod creation in that namespace.
Every mutation is preceded by a durable undo journal. Recovery never deletes a
namespace or replays an old Deployment status over a newer generation.
"""
from __future__ import annotations

import argparse
import copy
import ipaddress
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from urllib.parse import urlsplit
import uuid

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.scripts.preflight_capture import Capture, EvidenceError, LiveIO, safe_item

SCENARIOS = ("normal", "stale-status", "insufficient-capacity", "restart", "partition")
CRP = "controlledreplicapropagations.policy.nephele-project.eu"
DEFAULT = {"namespace": "trainticket", "deployment": "ts-auth", "crp": None,
           "members": ["cluster2", "cluster3"], "api_context": "karmada-apiserver",
           "host_context": "karmada-host", "host_node": "karmada-host-control-plane",
           "controller_namespace": "crp-system", "controller": "crp-controller-manager",
           "interval_seconds": 2, "timeout_seconds": 300, "fault_seconds": 30,
           "gateway": {"context": "cluster1", "namespace": "trainticket", "service": "trainticket-gateway", "port": 8080}}


def save(path, value):
    """Atomic replacement with fsync before any external mutation."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.chmod(temporary, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def configuration(path=None):
    value = copy.deepcopy(DEFAULT)
    if path:
        supplied = json.loads(Path(path).read_text(encoding="utf-8"))
        unknown = set(supplied) - set(DEFAULT)
        if unknown:
            raise ValueError("unknown config keys: " + ", ".join(sorted(unknown)))
        value.update(supplied)
    if value["members"] != ["cluster2", "cluster3"]:
        raise ValueError("this protocol requires cluster2 and cluster3")
    for key in ("namespace", "deployment", "crp", "controller_namespace", "controller", "host_node"):
        if key == "crp" and value[key] is None:
            continue
        if not isinstance(value[key], str) or not re.fullmatch(r"[a-z0-9][a-z0-9.-]*", value[key]):
            raise ValueError("invalid resource name: " + key)
    for key in ("interval_seconds", "timeout_seconds", "fault_seconds"):
        if isinstance(value[key], bool) or not isinstance(value[key], (int, float)) or not 0 < value[key] <= 3600:
            raise ValueError("invalid bounded duration: " + key)
    from experiments.scripts.preflight_capture import validate_endpoint
    validate_endpoint(value["gateway"])
    return value


class IO(LiveIO):
    def raw(self, argv):
        try:
            result = subprocess.run(argv, capture_output=True, text=True, timeout=20, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise EvidenceError("command-unreachable-or-timeout") from exc
        return result.returncode, result.stdout


class Trial:
    def __init__(self, output, config, scenario, io=None, journal=None):
        self.output, self.c, self.scenario = Path(output), config, scenario
        self.io = io or IO()
        self.path = self.output / "journal.json"
        self.j = journal or {"version": 1, "config": config, "scenario": scenario,
                             "id": "crp-" + uuid.uuid4().hex[:12], "undo": []}
        self.samples = []
        self.injected = scenario == "normal"
        self.capture = None
        self.stop = False
        self.fault_started = None
        self.fault_recovered = None

    def event(self, event_name, **payload):
        with (self.output / "events.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"timestamp": self.io.time(), "event": event_name, **payload}) + "\n")

    def persist(self):
        save(self.path, self.j)

    def get(self, context, resource, name, namespace=None):
        return self.io.kubectl(context, "-n", namespace or self.c["namespace"], "get", resource, name, "-o", "json")

    def patch(self, context, resource, name, namespace, operations, status=False):
        args = ["-n", namespace, "patch", resource, name, "--type=json", "-p", json.dumps(operations), "-o", "json"]
        if status:
            args.append("--subresource=status")
        return self.io.kubectl(context, *args)

    def change(self, context, resource, name, pointer, value, namespace=None):
        """Save original and journal an attempted mutation before sending it."""
        namespace = namespace or self.c["namespace"]
        obj = self.get(context, resource, name, namespace)
        old = obj
        for part in pointer.strip("/").split("/"):
            old = old[part]
        entry = {"kind": "patch", "context": context, "resource": resource, "name": name,
                 "namespace": namespace, "uid": obj["metadata"]["uid"], "pointer": pointer,
                 "before": copy.deepcopy(old), "after": value, "restored": False}
        self.j["undo"].append(entry)
        # Preserve the exact changed field and identity, never unrelated env or annotations.
        save(self.output / ("original-%03d.json" % len(self.j["undo"])), {
            "identity": {k: obj["metadata"].get(k) for k in ("name", "namespace", "uid", "resourceVersion", "generation")},
            "resource": resource, "changed_field": pointer, "original_value": old})
        self.persist()
        result = self.patch(context, resource, name, namespace, [
            {"op": "test", "path": "/metadata/uid", "value": entry["uid"]},
            {"op": "test", "path": "/metadata/resourceVersion", "value": obj["metadata"]["resourceVersion"]},
            {"op": "replace", "path": pointer, "value": value}])
        self.event("mutation", resource=resource, name=name, pointer=pointer)
        return result

    def placements(self, counts):
        return [{"clusterName": member, "replicas": replicas} for member, replicas in zip(self.c["members"], counts)]

    def snapshot(self, phase):
        members = []
        for context in self.c["members"]:
            dep = self.get(context, "deployment", self.c["deployment"])
            selector = ",".join(k + "=" + v for k, v in dep["spec"]["selector"]["matchLabels"].items())
            pods = self.io.kubectl(context, "-n", self.c["namespace"], "get", "pods", "-l", selector, "-o", "json")["items"]
            events = self.io.kubectl(context, "-n", self.c["namespace"], "get", "events", "-o", "json")["items"]
            members.append({"context": context, "uid": dep["metadata"]["uid"],
                            "desired": dep["spec"].get("replicas", 1),
                            "available": dep.get("status", {}).get("availableReplicas", 0),
                            "generation": dep["metadata"].get("generation"),
                            "observed_generation": dep.get("status", {}).get("observedGeneration"),
                            "pods": [{"uid": p["metadata"]["uid"], "name": p["metadata"]["name"],
                                      "phase": p.get("status", {}).get("phase"),
                                      "conditions": p.get("status", {}).get("conditions", [])} for p in pods],
                            "events": [{"uid": e["metadata"]["uid"], "reason": e.get("reason"),
                                        "message": e.get("message"), "involvedObject": e.get("involvedObject"),
                                        "count": e.get("count"), "lastTimestamp": e.get("lastTimestamp")} for e in events]})
        fed = self.get(self.c["api_context"], "deployment", self.c["deployment"])
        sample = {"timestamp": self.io.time(), "phase": phase, "members": members,
                  "available": sum(m["available"] for m in members),
                  "federated_desired": fed["spec"].get("replicas", 1),
                  "federated_available": fed.get("status", {}).get("availableReplicas", 0),
                  "federated_generation": fed["metadata"].get("generation"),
                  "federated_observed_generation": fed.get("status", {}).get("observedGeneration")}
        self.samples.append(sample)
        with (self.output / "observations.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(sample) + "\n")
        if self.capture:
            self.capture.probes()
        return sample

    def settled(self, sample, counts):
        return (all(m["desired"] == n and m["available"] >= n and
                    m["generation"] == m["observed_generation"] for m, n in zip(sample["members"], counts))
                and sample["federated_desired"] == sum(counts))

    def wait_for(self, predicate, phase):
        deadline = self.io.time() + self.c["timeout_seconds"]
        while True:
            if self.stop:
                raise EvidenceError("interrupted")
            sample = self.snapshot(phase)
            if predicate(sample):
                return sample
            if self.io.time() >= deadline:
                raise EvidenceError(phase + "-timeout")
            self.io.sleep(self.c["interval_seconds"])

    def isolate_writers(self):
        # Discover all writers across prepared physical contexts, not just a guessed name.
        found = 0
        for context in [self.c["api_context"], self.c["host_context"], "cluster1", *self.c["members"]]:
            for resource in ("deployment", "statefulset"):
                workloads = self.io.kubectl(context, "get", resource + "s", "-A", "-o", "json")["items"]
                for obj in workloads:
                    if obj["metadata"]["name"] in ("ai-module", "ai-module-v2", "actions-handler"):
                        found += 1
                        ns, name = obj["metadata"]["namespace"], obj["metadata"]["name"]
                        self.change(context, resource, name, "/spec/replicas", 0, ns)
                        self.wait_controller(context, ns, name, 0, resource)
            hpas = self.io.kubectl(context, "get", "hpa", "-A", "-o", "json")["items"]
            for obj in hpas:
                target = obj["spec"]["scaleTargetRef"]
                if obj["metadata"]["namespace"] == self.c["namespace"] and target["name"] == self.c["deployment"]:
                    self.change(context, "hpa", obj["metadata"]["name"], "/spec/scaleTargetRef/name",
                                self.j["id"] + "-disabled", obj["metadata"]["namespace"])
        self.event("writers-isolated", ai_components=found)

    def wait_controller(self, context, namespace, name, replicas, resource="deployment"):
        deadline = self.io.time() + self.c["timeout_seconds"]
        while True:
            obj = self.get(context, resource, name, namespace)
            status = obj.get("status", {})
            ready = status.get("availableReplicas", status.get("readyReplicas", 0))
            selector = ",".join(k + "=" + v for k, v in obj["spec"]["selector"]["matchLabels"].items())
            pods = self.io.kubectl(context, "-n", namespace, "get", "pods", "-l", selector, "-o", "json")["items"]
            active = [p for p in pods if p.get("status", {}).get("phase") not in ("Succeeded", "Failed")]
            settled = (status.get("replicas", 0) == replicas and ready == replicas and
                       status.get("observedGeneration") == obj["metadata"].get("generation") and
                       (replicas != 0 or not active))
            if settled:
                self.event("controller-settled", context=context, resource=resource, name=name,
                           replicas=replicas, uid=obj["metadata"]["uid"],
                           pod_uids=[p["metadata"]["uid"] for p in pods])
                return
            if self.io.time() >= deadline:
                raise EvidenceError("controller-settlement-timeout")
            if self.stop:
                raise EvidenceError("interrupted")
            self.io.sleep(self.c["interval_seconds"])

    def quota(self):
        context = self.c["members"][1]
        pods = self.io.kubectl(context, "-n", self.c["namespace"], "get", "pods", "-o", "json")["items"]
        count = sum(p.get("status", {}).get("phase") not in ("Succeeded", "Failed") for p in pods)
        obj = {"apiVersion": "v1", "kind": "ResourceQuota", "metadata": {
            "name": self.j["id"], "namespace": self.c["namespace"], "labels": {"headlight-crp-trial": self.j["id"]}},
            "spec": {"hard": {"pods": str(count)}}}
        entry = {"kind": "quota", "context": context, "namespace": self.c["namespace"],
                 "name": self.j["id"], "restored": False}
        self.j["undo"].append(entry)
        self.persist()
        created = self.io.kubectl(context, "create", "-f", self.write_manifest(obj), "-o", "json")
        entry["uid"] = created["metadata"]["uid"]
        self.persist()
        self.wait_quota(context, count)
        self.fault_started = self.io.time()
        self.event("quota-installed", pod_limit=count, confound="namespace-wide pod admission cap, not node resource exhaustion")

    def write_manifest(self, obj):
        path = self.output / "quota.json"
        save(path, obj)
        return str(path.resolve())

    def wait_quota(self, context, count):
        deadline = self.io.time() + 30
        while self.io.time() < deadline:
            obj = self.get(context, "resourcequota", self.j["id"])
            if obj.get("status", {}).get("hard", {}).get("pods") == str(count):
                return
            self.io.sleep(self.c["interval_seconds"])
        raise EvidenceError("quota-not-active")

    def network_probe(self, address, port):
        code, _ = self.io.raw(["docker", "exec", self.c["host_node"], "curl", "-ksS", "--connect-timeout", "2",
                               "--max-time", "3", "-o", "/dev/null", f"https://{address}:{port}/readyz"])
        return code == 0

    def partition(self):
        member = self.c["members"][1]
        cluster = self.io.kubectl(self.c["api_context"], "get", "cluster", member, "-o", "json")
        endpoint = urlsplit(cluster["spec"]["apiEndpoint"])
        address = endpoint.hostname
        try:
            ipaddress.ip_address(address)
        except ValueError:
            code, output = self.io.raw(["docker", "inspect", address, "--format", "{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}"])
            if code:
                raise EvidenceError("member-api-resolution-failed")
            address = str(ipaddress.ip_address(output.strip()))
        port = endpoint.port or 443
        if not self.network_probe(address, port):
            raise EvidenceError("partition-preprobe-failed")
        for chain in ("OUTPUT", "FORWARD"):
            rule = [chain, "-p", "tcp", "-d", address, "--dport", str(port), "-m", "comment", "--comment",
                    self.j["id"], "-j", "REJECT"]
            entry = {"kind": "iptables", "node": self.c["host_node"], "rule": rule,
                     "address": address, "port": port, "restored": False}
            self.j["undo"].append(entry)
            self.persist()
            code, _ = self.io.raw(["docker", "exec", entry["node"], "iptables", "-I", *rule])
            check, _ = self.io.raw(["docker", "exec", entry["node"], "iptables", "-C", *rule])
            if code or check:
                raise EvidenceError("partition-rule-not-active")
        if self.network_probe(address, port):
            raise EvidenceError("partition-probe-still-reachable")
        self.injected = True
        self.fault_started = self.io.time()
        self.event("partition-active", address=address, port=port,
                   confound="blocks host node egress to one member API; member pods remain accessible via independent contexts")

    def stale_status(self, sample):
        if sample["federated_desired"] != 13 or sample["available"] >= 13:
            return
        obj = self.get(self.c["api_context"], "deployment", self.c["deployment"])
        entry = {"kind": "status", "uid": obj["metadata"]["uid"], "restored": False}
        self.j["undo"].append(entry)
        save(self.output / "original-status.json", safe_item(obj))
        self.persist()
        for attempt in range(3):
            try:
                patched = self.patch(self.c["api_context"], "deployment", self.c["deployment"], self.c["namespace"], [
                    {"op": "test", "path": "/metadata/uid", "value": entry["uid"]},
                    {"op": "test", "path": "/metadata/resourceVersion", "value": obj["metadata"]["resourceVersion"]},
                    {"op": "add", "path": "/status/replicas", "value": 13},
                    {"op": "add", "path": "/status/readyReplicas", "value": 13},
                    {"op": "add", "path": "/status/availableReplicas", "value": 13}], status=True)
                break
            except EvidenceError:
                current = self.get(self.c["api_context"], "deployment", self.c["deployment"])
                if (attempt == 2 or current["metadata"]["uid"] != entry["uid"]
                        or current["metadata"]["resourceVersion"] == obj["metadata"]["resourceVersion"]):
                    raise
                obj = current
                self.event("status-version-race-retry", attempt=attempt + 1)
        after = self.snapshot("stale-status-verification")
        save(self.output / "injected-status-receipt.json", safe_item(patched))
        self.injected = patched.get("status", {}).get("availableReplicas") == 13 and after["available"] < 13
        if self.injected:
            self.fault_started = self.io.time()
        self.event("synthetic-optimistic-status", verified=self.injected,
                   persisted_until_verification=after["federated_available"] == 13,
                   confound="single optimistic status write, not a natural delay or isolated status-controller outage")
        if not self.injected:
            raise EvidenceError("stale-status-injection-not-observed")

    def restore_entry(self, entry):
        if entry["restored"]:
            return
        if entry["kind"] == "patch":
            obj = self.get(entry["context"], entry["resource"], entry["name"], entry["namespace"])
            if obj["metadata"]["uid"] != entry["uid"]:
                raise EvidenceError("restore-uid-conflict")
            current = obj
            for part in entry["pointer"].strip("/").split("/"):
                current = current[part]
            if current != entry["before"]:
                if current != entry["after"]:
                    raise EvidenceError("restore-field-conflict")
                self.patch(entry["context"], entry["resource"], entry["name"], entry["namespace"], [
                    {"op": "test", "path": "/metadata/uid", "value": entry["uid"]},
                    {"op": "test", "path": entry["pointer"], "value": entry["after"]},
                    {"op": "replace", "path": entry["pointer"], "value": entry["before"]}])
            verified = self.get(entry["context"], entry["resource"], entry["name"], entry["namespace"])
            actual = verified
            for part in entry["pointer"].strip("/").split("/"):
                actual = actual[part]
            if actual != entry["before"]:
                raise EvidenceError("restore-field-not-observed")
            if entry["resource"] in ("deployment", "statefulset") and entry["pointer"] == "/spec/replicas":
                self.wait_controller(entry["context"], entry["namespace"], entry["name"], entry["before"], entry["resource"])
        elif entry["kind"] == "quota":
            objects = self.io.kubectl(entry["context"], "-n", entry["namespace"], "get", "resourcequota", "-o", "json")["items"]
            matched = [o for o in objects if o["metadata"]["name"] == entry["name"]]
            if matched:
                obj = matched[0]
                if (obj["metadata"].get("labels", {}).get("headlight-crp-trial") != self.j["id"]
                        or (entry.get("uid") and obj["metadata"]["uid"] != entry["uid"])):
                    raise EvidenceError("restore-quota-ownership-conflict")
                options = self.output / "quota-delete-options.json"
                save(options, {"apiVersion": "v1", "kind": "DeleteOptions",
                               "preconditions": {"uid": obj["metadata"]["uid"]}})
                self.io.kubectl(entry["context"], "delete", "--raw",
                                "/api/v1/namespaces/" + entry["namespace"] + "/resourcequotas/" + entry["name"],
                                "-f", str(options.resolve()))
            remaining = self.io.kubectl(entry["context"], "-n", entry["namespace"], "get", "resourcequota", "-o", "json")["items"]
            if any(o["metadata"]["name"] == entry["name"] for o in remaining):
                raise EvidenceError("restore-quota-still-present")
        elif entry["kind"] == "iptables":
            prefix = ["docker", "exec", entry["node"], "iptables"]
            code, _ = self.io.raw(prefix + ["-C", *entry["rule"]])
            if code == 0:
                removed, _ = self.io.raw(prefix + ["-D", *entry["rule"]])
                if removed:
                    raise EvidenceError("restore-rule-delete-failed")
            elif code != 1:
                raise EvidenceError("restore-rule-state-unknown")
            code, _ = self.io.raw(prefix + ["-C", *entry["rule"]])
            if code != 1:
                raise EvidenceError("restore-rule-still-present-or-unknown")
        elif entry["kind"] == "settlement":
            obj = self.get(self.c["api_context"], "deployment", self.c["deployment"])
            if obj["metadata"]["uid"] != entry["uid"]:
                raise EvidenceError("restore-target-uid-conflict")
            self.wait_for(lambda sample: self.settled(sample, entry["counts"]), "original-state-recovery")
        elif entry["kind"] == "status":
            obj = self.get(self.c["api_context"], "deployment", self.c["deployment"])
            if obj["metadata"]["uid"] != entry["uid"]:
                raise EvidenceError("restore-status-uid-conflict")
            # Never restore an old status. The manager must publish a fresh, consistent value.
            self.wait_for(lambda s: s["federated_available"] == s["available"] and
                          s["federated_generation"] == s["federated_observed_generation"], "status-recovery")
        entry["restored"] = True
        self.persist()
        self.event("restored", kind=entry["kind"], name=entry.get("name"))

    def recover_fault(self):
        for entry in reversed(self.j["undo"]):
            if entry["kind"] in ("quota", "iptables") or entry.get("fault"):
                self.restore_entry(entry)
        partition = next((e for e in self.j["undo"] if e["kind"] == "iptables"), None)
        if partition and not self.network_probe(partition["address"], partition["port"]):
            raise EvidenceError("partition-recovery-probe-failed")
        self.fault_recovered = self.io.time()
        self.event("fault-recovered")

    def restore(self):
        errors = []
        # Signals stop measurement but never prevent bounded recovery.
        self.stop = False
        for entry in reversed(self.j["undo"]):
            try:
                self.restore_entry(entry)
            except Exception as exc:
                reason = str(exc) if isinstance(exc, EvidenceError) else type(exc).__name__
                errors.append(reason)
                self.event("restoration-unconfirmed", kind=entry["kind"], reason=reason)
        if not errors:
            partition = next((e for e in self.j["undo"] if e["kind"] == "iptables"), None)
            if partition and not self.network_probe(partition["address"], partition["port"]):
                errors.append("partition-recovery-probe-failed")
        return errors

    def run(self):
        error = None
        outcome = None
        self.persist()
        try:
            self.capture = Capture(self.output, {"interval_seconds": self.c["interval_seconds"]}, self.io)
            gateway = self.c["gateway"]
            self.capture.gateway = {"url": gateway.get("url") or self.io.forward(
                gateway["context"], gateway["namespace"], gateway["service"], gateway["port"])}
            self.isolate_writers()
            api = self.c["api_context"]
            if self.c["crp"] is None:
                candidates = self.io.kubectl(api, "-n", self.c["namespace"], "get", CRP, "-o", "json")["items"]
                candidates = [o for o in candidates if o["spec"]["targetRef"].get("name") == self.c["deployment"]]
                if len(candidates) != 1:
                    raise EvidenceError("crp-target-not-unique")
                self.c["crp"] = candidates[0]["metadata"]["name"]
                self.persist()
            crp = self.get(api, CRP, self.c["crp"])
            if crp["spec"]["targetRef"].get("kind") != "Deployment" or crp["spec"]["targetRef"]["name"] != self.c["deployment"]:
                raise EvidenceError("crp-target-mismatch")
            original_counts = {p["clusterName"]: p["replicas"] for p in crp["spec"]["placements"]}
            if set(original_counts) != set(self.c["members"]):
                raise EvidenceError("original-placement-outside-trial-scope")
            counts = [original_counts[m] for m in self.c["members"]]
            self.wait_for(lambda sample: self.settled(sample, counts), "original-state")
            original_dep = self.get(api, "deployment", self.c["deployment"])
            original_policy = self.get(api, "propagationpolicy", "crp-owned-" + self.c["crp"])
            save(self.output / "original-target-deployment.json", safe_item(original_dep))
            save(self.output / "original-propagation-policy.json", {
                "metadata": {k: original_policy["metadata"].get(k) for k in ("uid", "name", "namespace", "resourceVersion")},
                "spec": original_policy["spec"]})
            self.j["undo"].append({"kind": "settlement", "counts": counts,
                                    "uid": original_dep["metadata"]["uid"], "restored": False})
            self.persist()
            # Own the desired CRP spec. The controller owns derived Deployment/policy updates.
            baseline = copy.deepcopy(crp["spec"])
            baseline.update(placements=self.placements((5, 5)), strategy={"maxUnavailable": 0})
            self.change(api, CRP, self.c["crp"], "/spec", baseline)
            self.wait_for(lambda s: self.settled(s, (5, 5)), "baseline")
            self.event("baseline-verified", available=10, placements=[5, 5])
            if self.scenario == "insufficient-capacity":
                self.quota()
            elif self.scenario == "partition":
                self.partition()
            desired = copy.deepcopy(baseline)
            desired["placements"] = self.placements((2, 8))
            self.change(api, CRP, self.c["crp"], "/spec", desired)
            started = self.io.time()
            deadline = started + self.c["timeout_seconds"]
            recovery_at = None
            while True:
                if self.stop:
                    raise EvidenceError("interrupted")
                sample = self.snapshot("transition")
                if not self.injected:
                    if self.scenario == "stale-status":
                        self.stale_status(sample)
                        if self.injected:
                            recovery_at = self.io.time() + self.c["fault_seconds"]
                    elif self.scenario == "restart" and sample["federated_desired"] == 13 and not self.settled(sample, (2, 8)):
                        obj = self.get(self.c["host_context"], "deployment", self.c["controller"], self.c["controller_namespace"])
                        if obj["spec"].get("replicas", 1) <= 0:
                            raise EvidenceError("crp-controller-not-running")
                        self.change(self.c["host_context"], "deployment", self.c["controller"], "/spec/replicas", 0,
                                    self.c["controller_namespace"])
                        self.j["undo"][-1]["fault"] = True
                        self.persist()
                        self.wait_controller(self.c["host_context"], self.c["controller_namespace"], self.c["controller"], 0)
                        stopped_sample = self.snapshot("restart-verification")
                        self.injected = stopped_sample["federated_desired"] == 13 and not self.settled(stopped_sample, (2, 8))
                        if not self.injected:
                            raise EvidenceError("restart-transition-window-missed")
                        self.fault_started = self.io.time()
                        recovery_at = self.io.time() + self.c["fault_seconds"]
                        self.event("crp-stopped-during-transition")
                    elif self.scenario == "insufficient-capacity":
                        self.injected = any(e.get("reason") == "FailedCreate" and "quota" in e.get("message", "").lower()
                                            and self.j["id"] in e.get("message", "") for e in sample["members"][1]["events"])
                        if self.injected:
                            self.event("quota-admission-denial-observed")
                if self.scenario == "partition" or (self.scenario == "insufficient-capacity" and self.injected):
                    recovery_at = recovery_at or self.io.time() + self.c["fault_seconds"]
                if recovery_at and self.io.time() >= recovery_at and self.fault_recovered is None:
                    self.recover_fault()
                # Fault must remain active for the configured window before successful completion.
                if self.settled(sample, (2, 8)) and (self.scenario == "normal" or self.fault_recovered is not None):
                    outcome = "converged"
                    break
                if self.io.time() >= deadline:
                    outcome = "bounded-stall"
                    break
                self.io.sleep(self.c["interval_seconds"])
            if not self.injected:
                raise EvidenceError("fault-injection-not-observed")
            if not self.capture.probe_results:
                raise EvidenceError("client-evidence-missing")
        except Exception as exc:
            error = str(exc) if isinstance(exc, EvidenceError) else type(exc).__name__
            self.event("trial-incomplete", reason=error)
        finally:
            cleanup = self.restore()
            if not cleanup and self.fault_started is not None and self.fault_recovered is None:
                self.fault_recovered = self.io.time()
                self.event("fault-recovered-during-final-cleanup")
            self.io.close()
        transition = [s for s in self.samples if s["phase"] in ("transition", "stale-status-verification", "restart-verification")]
        below = sum(b["timestamp"] - a["timestamp"] for a, b in zip(transition, transition[1:]) if a["available"] < 10)
        summary = {"status": "restoration-unconfirmed" if cleanup else "incomplete" if error else "complete",
                   "scenario": self.scenario, "outcome": outcome, "injection_verified": self.injected,
                   "error": error, "restoration_errors": cleanup, "fault_started_at": self.fault_started,
                   "fault_recovered_at": self.fault_recovered,
                   "minimum_available": min((s["available"] for s in transition), default=None),
                   "sampled_seconds_below_10": below,
                   "sampling_limit": "left-hold estimate from sequential member API reads; sub-interval dips unobserved",
                   "client_requests": len(self.capture.probe_results) if self.capture else 0,
                   "client_failures": sum(not p for p in self.capture.probe_results) if self.capture else 0,
                   "interpretation": "A measured stall or availability loss is valid evidence, not a failed injection. Synthetic faults have recorded confounds.",
                   "restore_command": "python experiments/scripts/revision_crp_trials.py --execute --restore-from " + str(self.path)}
        save(self.output / "summary.json", summary)
        return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--scenario", choices=(*SCENARIOS, "all"), default="all")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--restore-from", type=Path)
    args = parser.parse_args(argv)
    if args.restore_from:
        if not args.execute:
            parser.error("restoration requires --execute")
        journal = json.loads(args.restore_from.read_text(encoding="utf-8"))
        recovery_output = args.output or args.restore_from.parent / ("recovery-" + uuid.uuid4().hex[:10])
        recovery_output.mkdir(parents=True, exist_ok=False, mode=0o700)
        # Keep the original attempt and its checksums immutable.
        source_hash = hashlib.sha256(args.restore_from.read_bytes()).hexdigest()
        trial = Trial(recovery_output, configuration_values(journal["config"]), journal["scenario"], journal=copy.deepcopy(journal))
        try:
            errors = trial.restore()
        finally:
            trial.io.close()
        result = {"status": "restoration-unconfirmed" if errors else "complete", "restoration_errors": errors,
                  "source_journal": str(args.restore_from.resolve()), "source_journal_sha256": source_hash}
        save(recovery_output / "restoration-summary.json", result)
        print(json.dumps(result))
        return 3 if errors else 0
    if not args.output:
        parser.error("--output is required for a new trial")
    c = configuration(args.config)
    args.output.mkdir(parents=True, exist_ok=False, mode=0o700)
    scenarios = SCENARIOS if args.scenario == "all" else (args.scenario,)
    save(args.output / "plan.json", {"status": "planned", "execute": args.execute, "config": c,
         "scenarios": scenarios, "transition": [[5, 5], [2, 8]], "target": 10, "maxUnavailable": 0,
         "faults": {"stale-status": "synthetic optimistic Deployment.status.availableReplicas=13 during observed expansion",
                    "insufficient-capacity": "unique destination namespace pod quota, verified admission denial",
                    "restart": "scale saved CRP controller desired replicas to zero during observed expansion then restore",
                    "partition": "exact tagged host node OUTPUT/FORWARD rules for destination member API, verified reachability probes"}})
    if not args.execute:
        print(json.dumps({"status": "planned", "output": str(args.output)}))
        return 0
    results = []
    for scenario in scenarios:
        output = args.output / scenario
        output.mkdir(mode=0o700)
        trial = Trial(output, c, scenario)
        old = {}
        for sig in (signal.SIGINT, signal.SIGTERM):
            old[sig] = signal.signal(sig, lambda _signum, _frame: setattr(trial, "stop", True))
        try:
            result = trial.run()
        finally:
            for sig, handler in old.items():
                signal.signal(sig, handler)
        results.append(result)
        if result["status"] != "complete":
            break
    status = "restoration-unconfirmed" if any(r["status"] == "restoration-unconfirmed" for r in results) else (
        "complete" if len(results) == len(scenarios) and all(r["status"] == "complete" for r in results) else "incomplete")
    summary = {"status": status, "trials": results}
    save(args.output / "summary.json", summary)
    print(json.dumps(summary))
    return 3 if status == "restoration-unconfirmed" else 1 if status == "incomplete" else 0


def configuration_values(values):
    # Validate saved recovery configuration through the same normal configuration parser.
    if set(values) != set(DEFAULT):
        raise ValueError("invalid recovery configuration")
    return values


if __name__ == "__main__":
    raise SystemExit(main())
