import unittest
from pathlib import Path

import terminal_bench


class ReasoningEffortTests(unittest.TestCase):
    def test_effort_is_forwarded_without_generation_caps(self):
        kwargs = dict(job_name="test", tasks_dir=Path("/unused"), tasks=["fixture"],
                      model="model", endpoint="http://localhost:8080/v1", api_key="local",
                      concurrency=1, context_length=1048576, agent_timeout_seconds=10800,
                      keep_containers=False)
        default = terminal_bench.build_config(**kwargs)["agents"][0]["kwargs"]
        explicit = terminal_bench.build_config(**kwargs, reasoning_effort="high")["agents"][0]["kwargs"]
        self.assertNotIn("reasoning_effort", default)
        self.assertEqual(explicit["reasoning_effort"], "high")
        self.assertNotIn("reasoning_effort", explicit["llm_kwargs"])
        self.assertNotIn("max_tokens", explicit["llm_kwargs"])

    def test_effort_changes_frozen_profile_identity(self):
        kwargs = dict(tasks_dir=Path("/unused"), model="model", model_metadata={},
                      endpoint="http://localhost:8080/v1", engine="Loom", engine_version="0.3.0",
                      backend="libamdf", backend_version=None, quant="G4/G3", inference_profile="MTP3-high",
                      tag=None, context_length=1048576, agent_timeout_seconds=10800,
                      suite={"id": "fixture", "version": "1"})
        default = terminal_bench.evaluation_profile(**kwargs)
        explicit = terminal_bench.evaluation_profile(**kwargs, reasoning_effort="high")
        self.assertNotIn("reasoning_effort", default["agent"])
        self.assertEqual(explicit["agent"]["reasoning_effort"], "high")
        self.assertNotEqual(terminal_bench.result_store.evaluation_profile_hash(default),
                            terminal_bench.result_store.evaluation_profile_hash(explicit))


if __name__ == "__main__":
    unittest.main()
