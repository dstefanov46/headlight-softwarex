"""Offline VM fixtures. No Kubernetes cluster or Prometheus is needed."""
from __future__ import annotations

import copy
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from experiments.scripts import preflight_capture as capture


def pod(name, namespace="trainticket", container=None, env=None):
    container = container or name
    return {
        "kind": "Pod", "metadata": {"name": name, "namespace": namespace,
            "uid": name + "-uid", "labels": {"app": name}},
        "spec": {"containers": [{"name": container, "image": "fixture:v1", "env": env or []}]},
        "status": {"phase": "Running", "conditions": [{"type": "Ready", "status": "True"}],
            "containerStatuses": [{"name": container, "ready": True, "imageID": "sha256:fixture",
                "state": {"running": {"startedAt": "2026-11-24T00:00:00Z"}}}]},
    }


def deployment(name, namespace="trainticket", replicas=1):
    return {"kind": "Deployment", "metadata": {"name": name, "namespace": namespace,
        "uid": name + "-uid", "generation": 2},
        "spec": {"replicas": replicas, "selector": {"matchLabels": {"app": name}}},
        "status": {"observedGeneration": 2, "readyReplicas": replicas, "availableReplicas": replicas}}


class FixtureIO:
    def __init__(self):
        self.now = 1000.0
        self.started = []
        self.closed = False
        self.failures = {}
        self.metric_mode = "good"
        self.interval = 15
        self.invalid_app = False
        self.interrupt = False
        self.calls = []
        identity_env = [
            {"name": "HEADLIGHT_V2_BUNDLE_ID", "value": "bundle-fixture"},
            {"name": "HEADLIGHT_V2_POLICY_SHA256", "value": "policy-fixture"},
            {"name": "UNRELATED_SECRET", "value": "must-not-export"},
        ]
        self.inventory = {
            "karmada-host": {"pods": [pod(n, "karmada-system") for n in
                ("karmada-apiserver", "karmada-controller-manager", "karmada-scheduler")]
                + [pod("actions-handler", "actions-handler-system"), pod("crp-controller-manager", "crp-system")],
                "deployments": [deployment("crp-controller-manager", "crp-system")],
                "statefulsets": [deployment("actions-handler", "actions-handler-system")]},
            "karmada-apiserver": {},
            "cluster1": {"pods": [pod("trainticket-gateway", container="haproxy")],
                "deployments": [deployment("trainticket-gateway")]},
            "cluster2": {"pods": [pod("ts-auth"), pod("kube-controller-manager", "kube-system")],
                "deployments": [deployment("ts-auth")]},
            "cluster3": {"pods": [pod("ts-auth"), pod("kube-controller-manager", "kube-system"),
                pod("ai-module-v2", env=identity_env)],
                "deployments": [deployment("ts-auth"), deployment("ai-module-v2")]},
        }
        for context, data in self.inventory.items():
            data["services"] = [] if context == "karmada-apiserver" else [{
                "kind": "Service", "metadata": {"name": "prometheus", "namespace": "monitoring"},
                "spec": {"ports": [{"name": "web", "port": 9090}], "selector": {"app": "prometheus"}}}]
        self.inventory["cluster1"]["services"].append({"kind": "Service",
            "metadata": {"name": "trainticket-gateway", "namespace": "trainticket"},
            "spec": {"ports": [{"name": "http", "port": 8080}], "selector": {"app": "trainticket-gateway"}}})

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds
        if self.interrupt:
            raise KeyboardInterrupt

    def kubectl(self, context, *args):
        self.calls.append((context, args))
        if (context, args[0]) in self.failures:
            raise capture.EvidenceError(self.failures[(context, args[0])])
        if args == ("get", "--raw=/readyz"):
            return "ok"
        if args[0:2] == ("get", "clusters"):
            return {"items": [{"metadata": {"name": c}, "status": {"conditions": [
                {"type": "Ready", "status": "True"}]}} for c in ("cluster1", "cluster2", "cluster3")]}
        if args[0] == "get" and args[1] in ("pods", "deployments", "statefulsets", "daemonsets", "services"):
            return {"items": copy.deepcopy(self.inventory[context].get(args[1], []))}
        raise AssertionError((context, args))

    def forward(self, context, namespace, service, port):
        self.started.append((context, namespace, service, port))
        return f"http://{context}-{service}.fixture"

    def close(self):
        self.closed = True

    def http(self, url, method="GET", payload=None, headers=None):
        parsed = urlsplit(url)
        if parsed.path == "/api/v1/users/login":
            assert payload == {"username": "fdse_microservice", "password": "111111"}
            assert headers["X-Verify-Code"] == "025080CF8BA94594B09E283F17815444"
            return 200, {"status": 0 if self.invalid_app else 1, "data": {"token": "never-export-token"}}
        if parsed.path == "/api/v1/routeservice/routes":
            return 200, {"status": 1, "data": []}
        if parsed.path == "/api/v1/targets":
            targets = [] if self.interval is None else [{"scrapeInterval": f"{self.interval}s",
                "health": "up", "labels": {"job": "kubelet"}}]
            return 200, {"status": "success", "data": {"activeTargets": targets}}
        if parsed.path == "/api/v1/query":
            query = parse_qs(parsed.query)["query"][0]
            # A range selector via instant query returns ORIGINAL scrape timestamps.
            assert query.startswith(("container_cpu_usage_seconds_total[", "container_memory_working_set_bytes["))
            assert "time" in parse_qs(parsed.query)
            context = parsed.hostname.removesuffix("-prometheus.fixture")
            result = []
            for item in self.inventory[context].get("pods", []):
                for container in item["spec"]["containers"]:
                    if self.metric_mode == "missing" and item["metadata"]["name"] == "ai-module-v2":
                        continue
                    labels = {"__name__": query.split("[")[0], "namespace": item["metadata"]["namespace"],
                        "pod": item["metadata"]["name"], "container": container["name"], "cluster": context}
                    timestamps = [t for t in range(1000, int(self.now) + 1, self.interval or 15)]
                    if self.metric_mode == "insufficient":
                        timestamps = timestamps[-2:]
                    if self.metric_mode == "stale":
                        timestamps = [100, 115, 130]
                    if self.metric_mode == "duplicate":
                        timestamps = [self.now] * 7
                    if self.metric_mode == "ambiguous":
                        labels.pop("cluster")
                    value = "0" if "cpu" in query else "1024"
                    if self.metric_mode == "nonfinite":
                        value = "NaN"
                    result.append({"metric": labels, "values": [[t, value] for t in timestamps]})
            if self.metric_mode == "node-only":
                result = [{"metric": {"instance": "node1"}, "values": [[1000, "1"], [1015, "1"], [1030, "1"]]}]
            return 200, {"status": "success", "data": {"resultType": "matrix", "result": result}}
        raise AssertionError(url)


class CaptureTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name) / "capture"
        self.io = FixtureIO()
        self.config = capture.load_config(None)
        self.assets = patch.object(capture, "verify_checkout", return_value={
            "bundle_id": "bundle-fixture", "policy_sha256": "policy-fixture", "verified": True})
        self.assets.start()
        self.addCleanup(self.assets.stop)

    def run_capture(self):
        code = capture.run_capture(self.output, self.config, self.io)
        summary = json.loads((self.output / "summary.json").read_text())
        return code, summary

    def test_complete_readiness_zero_cpu_and_checksummed_evidence(self):
        code, summary = self.run_capture()
        self.assertEqual(code, 0, summary)
        self.assertTrue(summary["passed"])
        self.assertEqual(summary["window"]["end"] - summary["window"]["start"], 90)
        snapshots = [json.loads(line) for line in (self.output / "deployments.jsonl").read_text().splitlines()]
        self.assertEqual(len(snapshots), 14)  # seven observations on each member
        self.assertEqual(snapshots[0]["deployments"][0]["uid"], "ts-auth-uid")
        self.assertTrue(self.io.closed)
        all_text = "".join(p.read_text() for p in self.output.iterdir() if p.is_file())
        self.assertNotIn("never-export-token", all_text)
        self.assertNotIn("must-not-export", all_text)
        for line in (self.output / "SHA256SUMS").read_text().splitlines():
            digest, name = line.split("  ", 1)
            self.assertEqual(digest, hashlib.sha256((self.output / name).read_bytes()).hexdigest())
        self.assertIn("report.md", (self.output / "SHA256SUMS").read_text())

    def test_absent_headlight_cannot_borrow_other_metrics(self):
        data = self.io.inventory["cluster3"]
        data["pods"] = [p for p in data["pods"] if p["metadata"]["name"] != "ai-module-v2"]
        data["deployments"] = [d for d in data["deployments"] if d["metadata"]["name"] != "ai-module-v2"]
        code, summary = self.run_capture()
        self.assertEqual(code, 1)
        self.assertEqual(summary["checks"]["component:ai-module"]["status"], "absent")
        self.assertIn("deploy", (self.output / "report.md").read_text().lower())
        self.assertTrue((self.output / "requests.jsonl").stat().st_size)

    def test_stopped_component_is_distinct_from_absent(self):
        self.io.inventory["cluster3"]["deployments"][1]["spec"]["replicas"] = 0
        self.io.inventory["cluster3"]["pods"].pop()
        code, summary = self.run_capture()
        self.assertEqual(code, 1)
        self.assertEqual(summary["checks"]["component:ai-module"]["status"], "stopped")

    def test_controller_without_all_desired_replicas_is_not_ready(self):
        self.io.inventory["cluster3"]["deployments"][1]["spec"]["replicas"] = 2
        code, summary = self.run_capture()
        self.assertEqual(code, 1)
        self.assertFalse(summary["checks"]["component:ai-module"]["passed"])

    def test_gateway_service_alone_does_not_establish_running_gateway(self):
        self.io.inventory["cluster1"]["pods"] = []
        code, summary = self.run_capture()
        self.assertEqual(code, 1)
        self.assertEqual(summary["checks"]["component:gateway"]["status"], "stopped")

    def test_unreachable_and_denied_contexts_keep_independent_evidence(self):
        self.io.failures[("cluster2", "get")] = "unreachable"
        self.io.failures[("cluster1", "get")] = "permission-denied"
        code, summary = self.run_capture()
        self.assertEqual(code, 1)
        self.assertEqual(summary["checks"]["context:cluster2"]["status"], "unreachable")
        self.assertEqual(summary["checks"]["context:cluster1"]["status"], "permission-denied")
        self.assertTrue((self.output / "prometheus.jsonl").stat().st_size)

    def test_bad_metrics_cannot_establish_coverage(self):
        for mode in ("missing", "stale", "nonfinite", "duplicate", "insufficient", "node-only"):
            with self.subTest(mode=mode):
                self.output = Path(self.temp.name) / mode
                self.io = FixtureIO()
                self.io.metric_mode = mode
                code, summary = self.run_capture()
                self.assertEqual(code, 1)
                self.assertFalse(summary["checks"]["metrics"]["passed"])

    def test_ambiguous_cross_cluster_series_require_cluster_identity(self):
        # One central monitor has no cluster label for identical member pod names.
        self.config["prometheus"] = [{"context": "karmada-host", "url": "http://cluster2-prometheus.fixture"}]
        self.io.metric_mode = "ambiguous"
        code, summary = self.run_capture()
        self.assertEqual(code, 1)
        self.assertIn("ambiguous", json.dumps(summary["checks"]["metrics"]))

    def test_slow_scrapes_extend_capture_but_never_past_five_minutes(self):
        for interval, expected, passed in ((60, 180, True), (120, 300, True), (180, 300, False)):
            with self.subTest(interval=interval):
                self.output = Path(self.temp.name) / str(interval)
                self.io = FixtureIO()
                self.io.interval = interval
                code, summary = self.run_capture()
                self.assertEqual(summary["window"]["end"] - summary["window"]["start"], expected)
                self.assertEqual(code == 0, passed, summary)

    def test_unknown_scrape_interval_uses_observed_default_window(self):
        self.io.interval = None
        code, summary = self.run_capture()
        self.assertEqual(code, 0, summary)
        self.assertEqual(summary["window"]["end"] - summary["window"]["start"], 90)

    def test_running_identity_unknown_or_mismatched_is_explicit(self):
        for value, expected in (("wrong", "mismatched"), (None, "unknown")):
            with self.subTest(value=value):
                self.output = Path(self.temp.name) / expected
                self.io = FixtureIO()
                env = self.io.inventory["cluster3"]["pods"][-1]["spec"]["containers"][0]["env"]
                env[0] = {"name": "HEADLIGHT_V2_BUNDLE_ID", **({"value": value} if value else {})}
                code, summary = self.run_capture()
                self.assertEqual(code, 1)
                self.assertEqual(summary["checks"]["running-identities"]["status"], expected)

    def test_checkout_failure_still_captures_normal_operation(self):
        self.assets.stop()
        with patch.object(capture, "verify_checkout", side_effect=ValueError("frozen policy checksum mismatch")):
            code, summary = self.run_capture()
        self.assertEqual(code, 1)
        self.assertFalse(summary["checks"]["checkout"]["passed"])
        self.assertTrue((self.output / "requests.jsonl").stat().st_size)

    def test_http_200_with_invalid_application_response_fails(self):
        self.io.invalid_app = True
        code, summary = self.run_capture()
        self.assertEqual(code, 1)
        self.assertFalse(summary["checks"]["client-probes"]["passed"])

    def test_interruption_keeps_partial_report_and_cleans_forwards(self):
        self.io.interrupt = True
        code, summary = self.run_capture()
        self.assertEqual(code, 1)
        self.assertTrue(summary["interrupted"])
        self.assertTrue(self.io.closed)
        self.assertTrue((self.output / "report.md").exists())
        self.assertTrue((self.output / "SHA256SUMS").exists())
        self.assertTrue((self.output / "deployments.jsonl").stat().st_size)

    def test_output_collision_leaves_existing_files_untouched(self):
        self.output.mkdir()
        sentinel = self.output / "summary.json"
        sentinel.write_text("keep me")
        self.assertEqual(capture.run_capture(self.output, self.config, self.io), 2)
        self.assertEqual(sentinel.read_text(), "keep me")

    def test_ambiguous_gateway_discovery_requires_override(self):
        self.io.inventory["cluster2"]["services"].append(copy.deepcopy(self.io.inventory["cluster1"]["services"][-1]))
        code, summary = self.run_capture()
        self.assertEqual(code, 1)
        self.assertEqual(summary["checks"]["gateway"]["status"], "ambiguous")

    def test_invalid_config_is_rejected(self):
        for config in ({"duration_seconds": 301}, {"interval_seconds": 0}, {"unknown": True},
                       {"prometheus": [{"url": "file:///etc/passwd"}]}, {"components": {"bad": {}}}):
            with self.subTest(config=config):
                path = Path(self.temp.name) / "config.json"
                path.write_text(json.dumps(config))
                with self.assertRaises(ValueError):
                    capture.load_config(path)

    def test_selector_for_nonexistent_container_cannot_pass_via_other_components(self):
        self.config["components"]["ai-module"] = {"context": "cluster3", "namespace": "trainticket",
            "labels": {"app": "ai-module-v2"}, "container": "does-not-exist"}
        code, summary = self.run_capture()
        self.assertEqual(code, 1)
        self.assertFalse(summary["checks"]["metrics"]["passed"])

    def test_missing_memory_does_not_reuse_cpu(self):
        original = self.io.http
        def http(url, *args, **kwargs):
            if "container_memory_working_set_bytes" in url:
                return 200, {"status": "success", "data": {"resultType": "matrix", "result": []}}
            return original(url, *args, **kwargs)
        self.io.http = http
        code, summary = self.run_capture()
        self.assertEqual(code, 1)
        rows = summary["checks"]["metrics"]["details"]["instances"]
        self.assertTrue(all(r["passed"] for r in rows if r["signal"] == "cpu"))
        self.assertTrue(all(not r["passed"] for r in rows if r["signal"] == "memory"))

    def test_component_override_resolves_multiple_controller_workloads(self):
        self.io.inventory["cluster3"]["deployments"].append(deployment("ai-module"))
        self.io.inventory["cluster3"]["pods"].append(pod("ai-module"))
        code, summary = self.run_capture()
        self.assertEqual(code, 1)
        self.assertEqual(summary["checks"]["component:ai-module"]["status"], "ambiguous")
        self.output = Path(self.temp.name) / "resolved"
        self.config["components"]["ai-module"] = {"context": "cluster3", "namespace": "trainticket",
            "labels": {"app": "ai-module-v2"}}
        code, summary = self.run_capture()
        self.assertEqual(code, 0, summary)

    def test_missing_deployment_on_one_member_is_reported(self):
        self.io.inventory["cluster3"]["deployments"].append(deployment("ts-route"))
        self.io.inventory["cluster3"]["pods"].append(pod("ts-route"))
        code, summary = self.run_capture()
        self.assertEqual(code, 1)
        self.assertFalse(summary["checks"]["component:trainticket:cluster2:ts-route"]["passed"])

    def test_metrics_are_checked_for_each_running_replica(self):
        extra = pod("ai-module-v2-replica", container="ai-module-v2")
        extra["metadata"]["labels"] = {"app": "ai-module-v2"}
        self.io.inventory["cluster3"]["pods"].append(extra)
        original = self.io.http
        def http(url, *args, **kwargs):
            status, payload = original(url, *args, **kwargs)
            if "/api/v1/query?" in url:
                payload["data"]["result"] = [s for s in payload["data"]["result"]
                    if s["metric"].get("pod") != "ai-module-v2-replica"]
            return status, payload
        self.io.http = http
        code, summary = self.run_capture()
        self.assertEqual(code, 1)
        self.assertFalse(summary["checks"]["metrics:ai-module"]["passed"])

    def test_unrelated_slow_target_cannot_make_stale_container_series_fresh(self):
        original = self.io.http
        def http(url, *args, **kwargs):
            status, payload = original(url, *args, **kwargs)
            if url.endswith("/api/v1/targets"):
                payload["data"]["activeTargets"] = [
                    {"scrapeInterval": "15s", "labels": {"job": "kubelet"}},
                    {"scrapeInterval": "120s", "labels": {"job": "unrelated"}}]
            elif "/api/v1/query?" in url:
                for series in payload["data"]["result"]:
                    series["metric"]["job"] = "kubelet"
                    series["values"] = [[t, "0"] for t in range(1000, 1241, 15)]
            return status, payload
        self.io.http = http
        code, summary = self.run_capture()
        self.assertEqual(code, 1)
        self.assertFalse(summary["checks"]["metrics"]["passed"])

    def test_each_ai_replica_requires_identity_even_with_sidecars(self):
        extra = pod("ai-module-v2-extra", container="ai-module-v2")
        extra["metadata"]["labels"] = {"app": "ai-module-v2"}
        extra["spec"]["containers"].append({"name": "istio-proxy", "image": "proxy:fixture"})
        extra["status"]["containerStatuses"].append({"name": "istio-proxy", "ready": True,
            "state": {"running": {}}, "imageID": "sha256:proxy"})
        self.io.inventory["cluster3"]["pods"].append(extra)
        code, summary = self.run_capture()
        self.assertEqual(code, 1)
        self.assertEqual(summary["checks"]["running-identities"]["status"], "unknown")
        instances = summary["checks"]["running-identities"]["details"]["instances"]
        self.assertIn("ai-module-v2-extra", [i["pod"] for i in instances])

    def test_new_application_during_capture_requires_its_own_metrics(self):
        original_sleep, original_http = self.io.sleep, self.io.http
        def sleep(seconds):
            original_sleep(seconds)
            for context in ("cluster2", "cluster3"):
                if len(self.io.inventory[context]["deployments"]) < (2 if context == "cluster2" else 3):
                    self.io.inventory[context]["deployments"].append(deployment("ts-new"))
                    self.io.inventory[context]["pods"].append(pod("ts-new"))
        def http(url, *args, **kwargs):
            status, payload = original_http(url, *args, **kwargs)
            if "/api/v1/query?" in url:
                payload["data"]["result"] = [s for s in payload["data"]["result"] if s["metric"]["pod"] != "ts-new"]
            return status, payload
        self.io.sleep, self.io.http = sleep, http
        code, summary = self.run_capture()
        self.assertEqual(code, 1)
        self.assertFalse(summary["checks"]["metrics:trainticket:cluster2:ts-new"]["passed"])

    def test_controller_scale_change_during_capture_checks_current_desired_replicas(self):
        original = self.io.sleep
        def sleep(seconds):
            original(seconds)
            self.io.inventory["cluster3"]["deployments"][1]["spec"]["replicas"] = 2
        self.io.sleep = sleep
        code, summary = self.run_capture()
        self.assertEqual(code, 1)
        self.assertFalse(summary["checks"]["component:ai-module"]["passed"])

    def test_target_metadata_cannot_export_tokens_or_discovered_annotations(self):
        original = self.io.http
        def http(url, *args, **kwargs):
            status, payload = original(url, *args, **kwargs)
            if url.endswith("/api/v1/targets"):
                payload["data"]["activeTargets"][0].update({
                    "scrapeUrl": "http://user:private-password@monitor/metrics?access_token=private-token",
                    "discoveredLabels": {"__meta_kubernetes_pod_annotation_token": "private-annotation"}})
            return status, payload
        self.io.http = http
        code, summary = self.run_capture()
        self.assertEqual(code, 0, summary)
        all_text = "".join(p.read_text() for p in self.output.iterdir() if p.is_file())
        for secret in ("private-password", "private-token", "private-annotation"):
            self.assertNotIn(secret, all_text)

    def test_configmap_identity_resolves_literal_dotted_key_without_exporting_map(self):
        env = self.io.inventory["cluster3"]["pods"][-1]["spec"]["containers"][0]["env"]
        env[0] = {"name": "HEADLIGHT_V2_BUNDLE_ID", "valueFrom": {
            "configMapKeyRef": {"name": "runtime-lock", "key": "bundle.id"}}}
        original = self.io.kubectl
        def kubectl(context, *args):
            if args[:2] == ("get", "configmap"):
                # A dotted ConfigMap key is one literal key, not nested objects.
                if args == ("get", "configmap", "runtime-lock", "-n", "trainticket", "-o", r"jsonpath={.data.bundle\.id}"):
                    return "bundle-fixture"
                return ""
            return original(context, *args)
        self.io.kubectl = kubectl
        code, summary = self.run_capture()
        self.assertEqual(code, 0, summary["checks"]["running-identities"])


class BoundaryTests(unittest.TestCase):
    def test_configmap_identity_uses_raw_jsonpath_text(self):
        io = capture.LiveIO()
        response = subprocess.CompletedProcess([], 0, "abc123", "")
        with patch.object(capture.subprocess, "run", return_value=response):
            self.assertEqual(io.kubectl("cluster3", "get", "configmap", "runtime", "-n", "trainticket",
                "-o", "jsonpath={.data.bundle_id}"), "abc123")

    def test_stale_samples_with_unknown_interval_do_not_pass(self):
        result = capture.assess_samples([[1015, "0"], [1030, "0"], [1045, "0"]], 1000, 1090, None)
        self.assertFalse(result["passed"])

    def test_live_http_status_application_body_and_invalid_json(self):
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(503 if self.path == "/down" else 200)
                self.end_headers()
                self.wfile.write(b"not-json" if self.path == "/bad" else b'{"status":1,"data":[]}')
            def log_message(self, *_):
                pass
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}"
            self.assertEqual(capture.LiveIO().http(url)[1], {"status": 1, "data": []})
            self.assertEqual(capture.LiveIO().http(url + "/down")[0], 503)
            with self.assertRaises(capture.EvidenceError):
                capture.LiveIO().http(url + "/bad")
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_live_forward_cleanup_terminates_only_owned_process(self):
        with tempfile.TemporaryDirectory() as temporary:
            script = Path(temporary) / "forward.py"
            script.write_text('import time\nprint("Forwarding from 127.0.0.1:12345 -> 9090", flush=True)\ntime.sleep(60)\n')
            unrelated = subprocess.Popen([sys.executable, str(script)], stdout=subprocess.DEVNULL)
            io = capture.LiveIO()
            try:
                with patch.object(io, "command", return_value=[sys.executable, str(script)]):
                    self.assertEqual(io.forward("cluster2", "monitoring", "prometheus", 9090), "http://127.0.0.1:12345")
                owned = io.forwards[0][0]
                io.close()
                self.assertIsNotNone(owned.poll())
                self.assertIsNone(unrelated.poll())
            finally:
                io.close()
                unrelated.terminate()
                unrelated.wait(timeout=5)

    def test_kubeconfig_override_is_used_without_exporting_contents(self):
        with patch.dict(os.environ, {"HEADLIGHT_KUBECONFIG": "/private/config"}):
            command = capture.LiveIO().command("cluster3")
        self.assertIn("/private/config", command)
        self.assertIn("--request-timeout=10s", command)

    def test_checkout_verifier_retains_hashes_for_bundle_and_policy_failure(self):
        for message in ("frozen model checksum mismatch", "frozen policy checksum mismatch"):
            with self.subTest(message=message), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                lock = root / "experiments/configs/live-v2/runtime-lock.json"
                lock.parent.mkdir(parents=True)
                lock.write_text(json.dumps({"bundle": {"bundle_id": "bundle"},
                    "policy": {"path": "policy.json", "sha256": "expected"}}))
                (root / "policy.json").write_text("changed")
                with patch.object(capture, "ROOT", root), patch.object(capture, "verify_assets", side_effect=ValueError(message)):
                    result = capture.verify_checkout()
                self.assertFalse(result["verified"])
                self.assertEqual(result["error"], message)
                self.assertEqual(result["file_sha256"]["policy.json"], hashlib.sha256(b"changed").hexdigest())

    def test_invalid_configuration_writes_report_with_exit_two(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = root / "config.json"
            config.write_text('{"duration_seconds": 301}')
            output = root / "output"
            self.assertEqual(capture.main(["--capture", "--config", str(config), "--output", str(output)]), 2)
            self.assertEqual(json.loads((output / "summary.json").read_text())["exit_code"], 2)
            self.assertTrue((output / "SHA256SUMS").exists())

    def test_shell_legacy_path_and_capture_argument_exit_forwarding(self):
        bash = shutil.which("bash")
        if not bash and os.name == "nt":
            candidate = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Git/bin/bash.exe"
            bash = str(candidate) if candidate.exists() else None
        if not bash:
            self.skipTest("Bash is needed for the shell regression")
        result = subprocess.run([bash, "experiments/tests/test_preflight_capture_shell.sh"],
            cwd=capture.ROOT, capture_output=True, text=True, timeout=45)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
