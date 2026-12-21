import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from hard3 import runner as r


class Hard3(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run_dir = Path(temp.name)
        self.config = {"model": "flash", "engine": "gufo", "endpoint": "http://localhost:8080/v1"}
        self.state = {
            "identity": r.identity(),
            "config": self.config,
            "done": {},
            "active": None,
            "interruptions": [],
        }
        r.save(self.run_dir / "models.json", r.models(self.config))
        (self.run_dir / "settings.json").write_bytes((r.HERE / "settings.json").read_bytes())

    def trial(self, slot, name, num, reward):
        self.state["active"] = [slot, name, num, slot]
        folder = self.run_dir / "jobs" / slot / "trial"
        agent = folder / "agent"
        (agent / "pi/sessions").mkdir(parents=True)
        (agent / "pi/sessions/run.jsonl").touch()
        r.save(
            agent / "profile-isolation.json",
            {
                "model": "flash",
                "provider": "hard3-gufo",
                "model_config_source_sha256": r.sha(self.run_dir / "models.json"),
            },
        )
        (agent / "request-trace.jsonl").write_text(
            json.dumps(
                {
                    "model": "flash",
                    "valid": True,
                    "temperature": 1,
                    "top_p": 1,
                    "min_p": 0,
                    "reasoning_effort": "high",
                }
            )
            + "\n"
        )
        events = [
            {
                "type": "message_end",
                "message": {
                    "role": "assistant",
                    "usage": {"output": 10, "reasoning": 5},
                    "content": [{"type": "toolCall"}],
                },
            },
            {"type": "compaction_end", "result": {"usage": {"output": 4}}},
        ]
        (agent / "pi.txt").write_text("".join(json.dumps(e) + "\n" for e in events))
        digest = r.read(r.HERE / "suite.json")["tasks"][name]["upstream_digest"]
        r.save(
            folder / "result.json",
            {
                "task_checksum": digest[7:],
                "exception_info": None,
                "verifier_result": {"rewards": {"reward": reward}},
                "agent_execution": {
                    "started_at": "2026-12-01T00:00:00Z",
                    "finished_at": "2026-12-01T00:01:00Z",
                },
            },
        )
        return folder

    def test_schedule_and_complete_export(self):
        self.assertEqual(
            [s for s, _, _ in r.schedule()],
            [f"{k}-{i + 1}" for k, n in [("heap", 5), ("gpt2", 5), ("coq", 3)] for i in range(n)],
        )
        for slot, name, num in r.schedule():
            self.trial(slot, name, num, 1 if num == 1 else 0)
            r.recover(self.run_dir, self.state, None)
        r.export(self.run_dir, self.state)
        self.assertEqual(len((self.run_dir / "trials.csv").read_text().splitlines()), 14)
        self.assertEqual(sum(x["row"]["outcome"] == "pass" for x in self.state["done"].values()), 3)
        self.assertEqual(self.state["done"]["heap-1"]["row"]["generated_tokens"], 14)

    def test_recovery_never_rerolls_a_scored_failure(self):
        folder = self.trial(*next(r.schedule()), 0)
        r.recover(self.run_dir, self.state, "heap-1")
        self.assertEqual(self.state["done"]["heap-1"]["row"]["outcome"], "verifier_failure")
        self.assertEqual(self.state["interruptions"], [])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            r.export(self.run_dir, self.state)
        (folder / "result.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "changed"):
            r.verify(self.run_dir, self.state)

    def test_interruption_requires_named_replacement(self):
        self.state["active"] = [*next(r.schedule()), "job"]
        for replace in (None, "heap-2"):
            with self.assertRaisesRegex(ValueError, "Inspect"):
                r.recover(self.run_dir, self.state, replace)
        r.recover(self.run_dir, self.state, "heap-1")
        self.assertEqual(len(self.state["interruptions"]), 1)
        self.assertFalse(self.state["done"])

    def test_pins(self):
        for engine in ("gufo", "dwarfstar", "maya", "vllm-amd"):
            config = dict(self.config, engine=engine)
            m = r.models(config)["providers"][r.provider(config)]["models"][0]
            self.assertEqual(m["contextWindow"], 524288)
            self.assertEqual(
                m["samplingParams"],
                {
                    "temperature": 1,
                    "top_p": 1,
                    "min_p": 0.05 if engine == "dwarfstar" else 0,
                    "reasoning_effort": "high",
                },
            )
        with patch("urllib.request.urlopen") as response:
            for size in (262144, 524288):
                response.return_value.__enter__.return_value.read.return_value = json.dumps(
                    {"data": [{"id": "flash", "context_length": size}]}
                )
                if size == 524288:
                    r.check_endpoint(self.config)
                else:
                    with self.assertRaisesRegex(ValueError, "context"):
                        r.check_endpoint(self.config)

    def test_protocol_cannot_run_as_terminus(self):
        import terminal_bench

        with self.assertRaisesRegex(terminal_bench.RunnerError, "requires Pi"):
            terminal_bench.load_suite(r.HERE / "suite.json")

    def test_explorer_matches_published_trials(self):
        from hard3.study import STUDY, group, load, metrics

        data = json.loads((STUDY / "explorer.json").read_text())
        groups = group(load("trials.csv"))
        receipts = group(load("receipts.csv"))
        for setup in data["setups"]:
            for task, result in setup["results"].items():
                key = (setup["version"], setup["setup"], task)
                trials = groups.pop(key)
                for field, value in metrics(trials).items():
                    self.assertEqual(result[field], value, (key, field))
                evidence = {item["trial"]: item for item in receipts.pop(key)}
                ordered = sorted(trials, key=lambda t: int(t["trial"]))
                self.assertEqual(result["runs"], [{**t, **evidence[t["trial"]]} for t in ordered])
        self.assertFalse(groups)
        self.assertFalse(receipts)

    def test_curated_release(self):
        from hard3.study import build, group, load, metrics

        for path, content in build().items():
            self.assertEqual(path.read_text(), content)
            if path.suffix == ".html":
                self.assertNotRegex(content, r"\b(?:September|October|December)\b")
        rows = load("trials.csv")
        groups = group(rows)
        for v, total in zip(("Original", "1017", "1214"), (19, 25, 51)):
            self.assertEqual(sum(row["version"] == v for row in rows), total)
        for label, n, wins, solution in [
            ("Full precision", 13, 13, 90005),
            ("Q2 with DwarfStar", 13, 13, 141307),
            ("UD-IQ1_M with Maya", 13, 13, 159078),
            ("UD-IQ2_XXS with Gufo", 12, 10, 116201),
        ]:
            group_rows = [row for row in rows if row["version"] == "1214" and row["setup"] == label]
            self.assertEqual((len(group_rows), metrics(group_rows)["passes"]), (n, wins))
            self.assertEqual(
                round(metrics(groups["1214", label, "gpt2"])["tokens_per_solution"]), solution
            )
        self.assertEqual(
            metrics(groups["1017", "Full precision", "coq"])["tokens_per_solution"], ""
        )
