"""Offline lifecycle tests. No Kubernetes, Docker or VM is required."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.scripts import revision_crp_trials as mod


def deployment(name, replicas=5):
    return {"metadata": {"uid": "uid-" + name, "name": name, "namespace": "trainticket", "resourceVersion": "1", "generation": 1},
            "spec": {"replicas": replicas, "selector": {"matchLabels": {"app": name}}},
            "status": {"replicas": replicas, "availableReplicas": replicas, "readyReplicas": replicas, "observedGeneration": 1}}


class FakeIO:
    def __init__(self, output):
        self.output, self.now = output, 0
        self.objects = {}
        self.calls = []
        self.closed = False
        self.on_sleep = None
        self.c = mod.configuration()
        self.c["crp"] = "auth-placement"
        self.c.update(timeout_seconds=8, fault_seconds=2, interval_seconds=1)
        for context in self.c["members"]:
            self.objects[(context, "deployment", "ts-auth")] = deployment("ts-auth")
        self.objects[("karmada-apiserver", "deployment", "ts-auth")] = deployment("ts-auth", 10)
        self.objects[("karmada-apiserver", mod.CRP, "auth-placement")] = {
            "metadata": {"uid": "crp-uid", "name": "auth-placement", "resourceVersion": "1"},
            "spec": {"targetRef": {"kind": "Deployment", "name": "ts-auth", "apiVersion": "apps/v1"},
                     "strategy": {"maxUnavailable": 0}, "placements": [{"clusterName": m, "replicas": 5} for m in self.c["members"]]}}
        self.objects[("karmada-apiserver", "propagationpolicy", "crp-owned-auth-placement")] = {"metadata": {"uid": "policy"}, "spec": {}}
        self.objects[("karmada-host", "deployment", "ai-module-v2")] = deployment("ai-module-v2", 1)

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds
        if self.on_sleep:
            self.on_sleep()

    def close(self):
        self.closed = True

    def forward(self, *args):
        return "http://127.0.0.1:9999"

    def kubectl(self, context, *args):
        self.calls.append((context, args))
        if "patch" in args:
            # The undo record must already be durable, even if kubectl fails now.
            journal = json.loads((self.output / "journal.json").read_text())
            assert journal["undo"]
            idx = args.index("patch")
            resource, name = args[idx + 1:idx + 3]
            obj = self.objects[(context, resource, name)]
            for operation in json.loads(args[args.index("-p") + 1]):
                if operation['path'] == '/status/availableReplicas' and operation['op'] != 'test':
                    if operation['value'] > obj['status'].get('readyReplicas', 0):
                        raise mod.EvidenceError('invalid-available-greater-than-ready')
                parts = operation["path"].strip("/").split("/")
                target = obj
                for part in parts[:-1]:
                    target = target[part]
                if operation["op"] == "test":
                    if target.get(parts[-1]) != operation["value"]:
                        raise mod.EvidenceError("conflict")
                else:
                    target[parts[-1]] = copy.deepcopy(operation["value"])
            if resource == mod.CRP:
                for placement in obj["spec"]["placements"]:
                    dep = self.objects[(placement["clusterName"], "deployment", "ts-auth")]
                    n = placement["replicas"]
                    dep["spec"]["replicas"] = n
                    dep["status"].update(replicas=n, readyReplicas=n, availableReplicas=n)
                fed = self.objects[(context, "deployment", "ts-auth")]
                n = sum(p["replicas"] for p in obj["spec"]["placements"])
                fed["spec"]["replicas"] = n
                fed["status"].update(replicas=n, readyReplicas=n, availableReplicas=n)
            elif resource in ("deployment", "statefulset") and "--subresource=status" not in args:
                obj["status"].update(replicas=obj["spec"]["replicas"], readyReplicas=obj["spec"]["replicas"], availableReplicas=obj["spec"]["replicas"])
            return copy.deepcopy(obj)
        idx = args.index("get")
        resource = args[idx + 1]
        if resource in ("pods", "events", "hpa", "resourcequota"):
            return {"items": []}
        if resource in ("deployments", "statefulsets"):
            kind = resource[:-1]
            return {"items": [copy.deepcopy(o) for (c, r, _), o in self.objects.items() if c == context and r == kind]}
        if resource == mod.CRP and args[idx + 2] == "-o":
            return {"items": [copy.deepcopy(o) for (c, r, _), o in self.objects.items() if c == context and r == mod.CRP]}
        return copy.deepcopy(self.objects[(context, resource, args[idx + 2])])


class FaultIO(FakeIO):
    """Small asynchronous CRP/testbed model; mutations still use real Trial methods."""
    def __init__(self, output):
        super().__init__(output)
        self.transition = False
        self.quota = None
        self.rules = set()
        self.stale_written = False
        self.objects[("karmada-host", "deployment", "crp-controller-manager")] = deployment("crp-controller-manager", 1)

    def sleep(self, seconds):
        super().sleep(seconds)
        if not self.transition:
            return
        fed = self.objects[("karmada-apiserver", "deployment", "ts-auth")]
        source = self.objects[("cluster2", "deployment", "ts-auth")]
        destination = self.objects[("cluster3", "deployment", "ts-auth")]
        running = self.objects[("karmada-host", "deployment", "crp-controller-manager")]["spec"]["replicas"] > 0
        if running and not self.quota and not self.rules and self.now >= 3:
            destination["status"].update(replicas=8, availableReplicas=8)
        total = source["status"]["availableReplicas"] + destination["status"]["availableReplicas"]
        # A forged optimistic status can let the real guard remove source replicas early.
        if running and (total >= 13 or self.stale_written):
            source["spec"]["replicas"] = 2
            source["status"].update(replicas=2, availableReplicas=2)
            fed["spec"]["replicas"] = 10
        fed["status"]["availableReplicas"] = source["status"]["availableReplicas"] + destination["status"]["availableReplicas"]
        fed["status"]["readyReplicas"] = fed["status"]["availableReplicas"]
        if source["spec"]["replicas"] == 2 and destination["status"]["availableReplicas"] == 8:
            self.transition = False

    def raw(self, argv):
        self.calls.append(("raw", tuple(argv)))
        if "iptables" in argv:
            index = argv.index("iptables")
            op, rule = argv[index + 1], tuple(argv[index + 2:])
            if op == "-I":
                self.rules.add(rule)
                return 0, ""
            if op == "-C":
                return (0 if rule in self.rules else 1), ""
            if op == "-D":
                self.rules.remove(rule)
                return 0, ""
        if "curl" in argv:
            return (7 if self.rules else 0), ""
        return 0, "172.18.0.5"

    def kubectl(self, context, *args):
        if "create" in args:
            obj = json.loads(Path(args[args.index("-f") + 1]).read_text())
            obj["metadata"]["uid"] = "unique-quota-uid"
            obj["status"] = {"hard": obj["spec"]["hard"]}
            self.quota = obj
            self.calls.append((context, args))
            self.assert_journal()
            return copy.deepcopy(obj)
        if "delete" in args:
            options = json.loads(Path(args[args.index("-f") + 1]).read_text())
            assert options["preconditions"]["uid"] == self.quota["metadata"]["uid"]
            self.quota = None
            self.calls.append((context, args))
            return {"status": "Success"}
        if "get" in args:
            index = args.index("get")
            resource = args[index + 1]
            if resource == "cluster":
                return {"spec": {"apiEndpoint": "https://172.18.0.5:6443"}}
            if resource == "resourcequota":
                if args[index + 2] == "-o":
                    return {"items": [copy.deepcopy(self.quota)] if self.quota else []}
                return copy.deepcopy(self.quota)
            if resource == "events" and context == "cluster3" and self.transition and self.quota:
                return {"items": [{"metadata": {"uid": "denial"}, "reason": "FailedCreate",
                                   "message": "exceeded quota: " + self.quota["metadata"]["name"]}]}
        result = super().kubectl(context, *args)
        if "patch" in args:
            index = args.index("patch")
            resource = args[index + 1]
            if resource == mod.CRP:
                counts = [p["replicas"] for p in result["spec"]["placements"]]
                self.transition = counts == [2, 8]
                if self.transition:
                    source = self.objects[("cluster2", "deployment", "ts-auth")]
                    source["spec"]["replicas"] = 5
                    source["status"].update(replicas=5, availableReplicas=5)
                    destination = self.objects[("cluster3", "deployment", "ts-auth")]
                    destination["status"].update(replicas=5, availableReplicas=5)
                    fed = self.objects[("karmada-apiserver", "deployment", "ts-auth")]
                    fed["spec"]["replicas"] = 13
                    fed["status"]["availableReplicas"] = 10
            if "--subresource=status" in args:
                self.stale_written = True
        return result

    def assert_journal(self):
        assert json.loads((self.output / "journal.json").read_text())["undo"][-1]["kind"] == "quota"


class Probe:
    def __init__(self, *args):
        self.probe_results = []

    def probes(self):
        self.probe_results.extend([True, False])


class LifecycleTests(unittest.TestCase):
    def test_normal_trial_restores_original_and_records_client_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            io = FakeIO(output)
            before = copy.deepcopy(io.objects)
            with patch.object(mod, "Capture", Probe):
                result = mod.Trial(output, io.c, "normal", io).run()
            self.assertEqual(result["status"], "complete")
            self.assertEqual(result["outcome"], "converged")
            self.assertGreater(result["client_failures"], 0)  # Failure is evidence, not collection failure.
            self.assertEqual(io.objects, before)
            journal = json.loads((output / "journal.json").read_text())
            self.assertTrue(all(e["restored"] for e in journal["undo"]))
            self.assertTrue(io.closed)

    def test_interruption_restores_attempted_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            io = FakeIO(output)
            before = copy.deepcopy(io.objects)
            trial = mod.Trial(output, io.c, "normal", io)
            original_wait = trial.wait_for
            def interrupt(predicate, phase):
                if phase == "baseline":
                    trial.stop = True
                return original_wait(predicate, phase)
            trial.wait_for = interrupt
            with patch.object(mod, "Capture", Probe):
                result = trial.run()
            self.assertEqual(result["status"], "incomplete")
            self.assertEqual(result["error"], "interrupted")
            self.assertEqual(io.objects, before)

    def test_restore_refuses_external_field_conflict(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            io = FakeIO(output)
            trial = mod.Trial(output, io.c, "normal", io)
            trial.change("karmada-host", "deployment", "ai-module-v2", "/spec/replicas", 0)
            io.objects[("karmada-host", "deployment", "ai-module-v2")]["spec"]["replicas"] = 7
            self.assertEqual(trial.restore(), ["restore-field-conflict"])
            self.assertFalse(trial.j["undo"][0]["restored"])

    def test_restore_refuses_replaced_uid(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            io = FakeIO(output)
            trial = mod.Trial(output, io.c, "normal", io)
            trial.change("karmada-host", "deployment", "ai-module-v2", "/spec/replicas", 0)
            io.objects[("karmada-host", "deployment", "ai-module-v2")]["metadata"]["uid"] = "replacement"
            self.assertEqual(trial.restore(), ["restore-uid-conflict"])

    def test_explicit_recovery_uses_durable_journal(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            io = FakeIO(output)
            trial = mod.Trial(output, io.c, "normal", io)
            trial.change("karmada-host", "deployment", "ai-module-v2", "/spec/replicas", 0)
            journal = json.loads((output / "journal.json").read_text())
            resumed = mod.Trial(output, journal["config"], journal["scenario"], io, journal)
            self.assertEqual(resumed.restore(), [])
            self.assertEqual(io.objects[("karmada-host", "deployment", "ai-module-v2")]["spec"]["replicas"], 1)

    def test_cli_recovery_preserves_original_attempt_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/"original"
            output.mkdir()
            io=FakeIO(output)
            trial=mod.Trial(output,io.c,"normal",io)
            trial.change("karmada-host","deployment","ai-module-v2","/spec/replicas",0)
            original=(output/"journal.json").read_bytes()
            recovered=Path(directory)/"recovered"
            with patch.object(mod,"IO",return_value=io):
                code=mod.main(["--execute","--restore-from",str(output/"journal.json"),"--output",str(recovered)])
            self.assertEqual(code,0)
            self.assertEqual((output/"journal.json").read_bytes(),original)
            receipt=json.loads((recovered/"restoration-summary.json").read_text())
            self.assertEqual(receipt["status"],"complete")
            self.assertEqual(receipt["source_journal"],str((output/"journal.json").resolve()))

    def test_missing_injection_window_is_incomplete(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            io = FakeIO(output)
            with patch.object(mod, "Capture", Probe):
                result = mod.Trial(output, io.c, "stale-status", io).run()
            self.assertEqual(result["status"], "incomplete")
            self.assertEqual(result["error"], "fault-injection-not-observed")
            self.assertFalse(result["injection_verified"])

    def test_status_recovery_never_writes_historical_status(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            io = FakeIO(output)
            trial = mod.Trial(output, io.c, "stale-status", io)
            trial.j["undo"].append({"kind": "status", "uid": "uid-ts-auth", "restored": False})
            trial.persist()
            self.assertEqual(trial.restore(), [])
            self.assertFalse(any("patch" in args for _, args in io.calls))

    def test_stateful_actions_handler_is_quiesced_and_restored(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            io = FakeIO(output)
            handler = deployment("actions-handler", 1)
            handler["metadata"]["namespace"] = "actions-handler-system"
            handler["spec"]["template"] = {"spec": {"containers": [{"env": [{"name": "PRIVATE", "value": "never-record-this"}]}]}}
            io.objects[("karmada-host", "statefulset", "actions-handler")] = handler
            before = copy.deepcopy(handler)
            trial = mod.Trial(output, io.c, "normal", io)
            trial.isolate_writers()
            self.assertEqual(handler["spec"]["replicas"], 0)
            self.assertEqual(trial.restore(), [])
            self.assertEqual(handler, before)
            for path in output.glob("*.json"):
                self.assertNotIn("never-record-this", path.read_text())

    def test_real_fault_mutations_verify_and_restore_with_fake_testbed(self):
        for scenario in ("stale-status", "insufficient-capacity", "restart", "partition"):
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as directory:
                output = Path(directory)
                io = FaultIO(output)
                before = copy.deepcopy(io.objects)
                with patch.object(mod, "Capture", Probe):
                    result = mod.Trial(output, io.c, scenario, io).run()
                self.assertEqual(result["status"], "complete", result)
                self.assertTrue(result["injection_verified"])
                self.assertEqual(io.objects, before)
                self.assertFalse(io.rules)
                self.assertIsNone(io.quota)
                if scenario == "stale-status":
                    self.assertLess(result["minimum_available"], 10)

    def test_active_capacity_fault_can_produce_valid_bounded_stall(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            io = FaultIO(output)
            io.c["fault_seconds"] = 30
            with patch.object(mod, "Capture", Probe):
                result = mod.Trial(output, io.c, "insufficient-capacity", io).run()
            self.assertEqual(result["status"], "complete", result)
            self.assertEqual(result["outcome"], "bounded-stall")
            self.assertTrue(result["injection_verified"])
            self.assertIsNone(io.quota)

    def test_offline_plan_never_initializes_io(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "new"
            with patch.object(mod, "IO", side_effect=AssertionError("no live IO")):
                self.assertEqual(mod.main(["--output", str(output)]), 0)
            plan = json.loads((output / "plan.json").read_text())
            self.assertEqual(plan["transition"], [[5, 5], [2, 8]])
            self.assertEqual(len(plan["scenarios"]), 5)

    def test_existing_output_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileExistsError):
                mod.main(["--output", directory])


if __name__ == "__main__":
    unittest.main()
