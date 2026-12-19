"""Fixed, independent Pi trials. State belongs to one immutable run directory."""

import csv
import hashlib
import json
import subprocess
import urllib.request
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from urllib.parse import urlsplit

from suite_manifest import SuiteManifest

HERE = Path(__file__).resolve().parent
SHIM = HERE.parent / "compat/podman"
PROFILE = json.loads((HERE / "profile.json").read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path, record):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2) + "\n")
    tmp.replace(path)


def identity():
    suite = SuiteManifest.load(HERE / "suite.json")
    require(suite.tasks_for("full") == list(PROFILE["tasks"]), "Suite/profile mismatch")
    for task in PROFILE["tasks"].values():
        if task["template"]:
            require(
                sha(HERE / "templates" / task["template"]) == task["template_sha256"],
                "Template mismatch",
            )
    inputs = {
        name: sha(HERE / name)
        for name in (
            "profile.json",
            "provider.json",
            "settings.json",
            "profile-trace.ts",
            "agent.py",
            "runner.py",
        )
    }
    return {"suite": suite.manifest_hash, "profile": PROFILE["id"], "inputs": inputs}


def schedule():
    for name, t in PROFILE["tasks"].items():
        for number in range(1, t["repeats"] + 1):
            yield f"{t['key']}-{number}", name, number


def provider(config):
    return "hard3-" + config["engine"]


def models(config):
    data = read(HERE / "provider.json")
    data["baseUrl"] = config["endpoint"]
    model = data["models"][0]
    model.update(id=config["model"], name=config["model"])
    if config["engine"] == "dwarfstar":
        model["samplingParams"]["min_p"] = 0.05
    return {"providers": {provider(config): data}}


def check_endpoint(config):
    url = urlsplit(config["endpoint"])
    require(
        url.scheme in ("http", "https")
        and url.hostname
        and not (url.username or url.password or url.query or url.fragment),
        "Use a local OpenAI base URL without credentials",
    )
    with urllib.request.urlopen(config["endpoint"] + "/models", timeout=30) as response:
        records = json.load(response)["data"]
    matches = [m for m in records if m["id"] == config["model"]]
    require(len(matches) == 1, "Expected one matching served model ID")
    m = matches[0]
    size = m.get("context_length") or m.get("max_model_len") or m.get("max_context_length")
    require(size == PROFILE["context"], f"Unexpected advertised context {size}")


def job_config(run, config, name, job):
    from harbor.models.job.config import JobConfig

    template = PROFILE["tasks"][name]["template"]
    kwargs = {
        "version": PROFILE["pi"],
        "thinking": PROFILE["thinking"],
        "study_models": str(run / "models.json"),
        "trace_extension": str(HERE / "profile-trace.ts"),
        "prompt_template_path": str(HERE / "templates" / template) if template else None,
    }
    return JobConfig.model_validate(
        {
            "job_name": job,
            "jobs_dir": str(run / "jobs"),
            "n_attempts": 1,
            "n_concurrent_trials": 1,
            "retry": {"max_retries": 0},
            "verifier": {"override_timeout_sec": PROFILE["verifier_seconds"]},
            "environment": {
                "type": "docker",
                "delete": True,
                "extra_docker_compose": [str(SHIM / "agent-network-host.json")],
            },
            "agents": [
                {
                    "import_path": "hard3.agent:StudyPiQualified",
                    "model_name": provider(config) + "/" + config["model"],
                    "override_timeout_sec": None,
                    "override_setup_timeout_sec": PROFILE["setup_seconds"],
                    "kwargs": kwargs,
                }
            ],
            "datasets": [{"path": str(HERE / "tasks"), "task_names": [name]}],
        }
    )


def doctor(run, config):
    require(version("harbor") == PROFILE["harbor"], "Install Harbor 0.20.0")
    from harbor.models.task.task import Task

    from hard3.agent import StudyPiQualified

    require(not StudyPiQualified.SUPPORTS_RESUME, "Sessions must be independent")
    require(
        subprocess.check_output(["podman", "info", "--format", "{{.Host.OS}}"], text=True).strip()
        == "linux",
        "Linux Podman required",
    )
    subprocess.run(["podman", "compose", "version"], check=True)
    suite = SuiteManifest.load(HERE / "suite.json")
    for task in suite.tasks.values():
        require(
            "sha256:" + Task(task.path).checksum == task.upstream_digest, "Harbor checksum mismatch"
        )
    for slot, name, _ in schedule():
        job_config(run, config, name, "hard3-" + slot)
    check_endpoint(config)
    print("Verified suite, templates, 13 jobs, runtime and endpoint.", flush=True)


def usage(path):
    turns = calls = output = missing = peak = compactions = 0
    with path.open() as stream:
        for line in stream:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                missing += 1
                continue
            msg = event.get("message") or {}
            if event.get("type") == "compaction_end":
                compactions += 1
                counts = (event.get("result") or {}).get("usage") or {}
            elif event.get("type") == "message_end" and msg.get("role") == "assistant":
                turns += 1
                calls += sum(
                    isinstance(c, dict) and c.get("type") == "toolCall"
                    for c in msg.get("content", [])
                )
                counts = msg.get("usage") or {}
                peak = max(
                    peak,
                    sum(counts.get(k, 0) for k in ("input", "output", "cacheRead", "cacheWrite")),
                )
            else:
                continue
            output += counts.get("output", 0)
            missing += int("output" not in counts)
    require(turns, "No assistant messages")
    return {
        "generated_tokens": output,
        "turns": turns,
        "tool_calls": calls,
        "lower_bound": int(bool(missing)),
        "peak_context": peak,
        "compactions": compactions,
    }


def settle(path, config, name, number):
    result = read(path)
    expected = read(HERE / "suite.json")["tasks"][name]["upstream_digest"]
    require("sha256:" + result["task_checksum"] == expected, "Unexpected task identity")
    require(not result.get("exception_info"), "Unresolved Harbor exception")
    reward = result["verifier_result"]["rewards"]["reward"]
    require(type(reward) in (float, int) and 0 <= reward <= 1, "Invalid reward")
    agent = path.parent / "agent"
    isolation = read(agent / "profile-isolation.json")
    require(
        isolation["provider"] == provider(config)
        and isolation["model"] == config["model"]
        and isolation["model_config_source_sha256"] == sha(path.parents[3] / "models.json"),
        "Model identity mismatch",
    )
    require(len(list((agent / "pi/sessions").rglob("*.jsonl"))) == 1, "Expected one Pi session")
    sampling = models(config)["providers"][provider(config)]["models"][0]["samplingParams"]
    requests = 0
    with (agent / "request-trace.jsonl").open() as stream:
        for line in stream:
            trace = json.loads(line)
            require(
                trace["valid"] is True
                and trace["model"] == config["model"]
                and all(trace[k] == v for k, v in sampling.items()),
                "Sampling mismatch",
            )
            requests += 1
    require(requests, "Missing Pi requests")
    timing = result["agent_execution"]
    seconds = (
        datetime.fromisoformat(timing["finished_at"]) - datetime.fromisoformat(timing["started_at"])
    ).total_seconds()
    return dict(
        task=PROFILE["tasks"][name]["key"],
        trial=number,
        outcome="pass" if reward == 1 else "verifier_failure",
        agent_minutes=round(seconds / 60, 3),
        requests=requests,
        **usage(agent / "pi.txt"),
    )


def recover(run, state, replace):
    active = state.get("active")
    if not active:
        require(not replace, "No interrupted trial")
        return
    slot, name, number, job = active
    files = list((run / "jobs" / job).glob("*/result.json"))
    require(len(files) <= 1, "Ambiguous trial")
    if files:
        result = read(files[0])
        if not result.get("exception_info"):
            row = settle(files[0], state["config"], name, number)
            state["done"][slot] = {"row": row, "job": job, "digest": sha(files[0])}
        else:
            require(
                not (result.get("verifier_result") or {}).get("rewards"),
                "Review scored exception manually",
            )
    if slot not in state["done"]:
        require(
            replace == slot, f"Inspect {job} before replacing an interruption with --replace {slot}"
        )
        state["interruptions"].append(active)
    state["active"] = None
    save(run / "state.json", state)


def verify(run, state):
    require(state["identity"] == identity(), "Suite or profile changed")
    require(read(run / "models.json") == models(state["config"]), "Pi config changed")
    require(sha(run / "settings.json") == sha(HERE / "settings.json"), "Pi settings changed")
    for done in state["done"].values():
        paths = list((run / "jobs" / done["job"]).glob("*/result.json"))
        require(len(paths) == 1 and sha(paths[0]) == done["digest"], "Settled result changed")


def export(run, state):
    verify(run, state)
    require(
        set(state["done"]) == {s for s, _, _ in schedule()} and not state["active"],
        "Incomplete campaign",
    )
    rows = []
    for slot, name, num in schedule():
        done = state["done"][slot]
        row = settle(
            next((run / "jobs" / done["job"]).glob("*/result.json")), state["config"], name, num
        )
        require(row == done["row"], "Trial accounting changed")
        rows.append(row)
    with (run / "trials.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save(
        run / "metadata.json",
        {
            "identity": state["identity"],
            "config": {k: v for k, v in state["config"].items() if k != "endpoint"},
        },
    )
    print(run / "trials.csv")


async def execute(run, state, replace):
    from harbor.job import Job
    from harbor.trial.trial import Trial

    verify(run, state)
    recover(run, state, replace)
    original = Trial._compute_agent_timeout_sec

    # Harbor otherwise inherits each task's agent timeout.
    def timeout(trial):
        if trial.config.agent.import_path == "hard3.agent:StudyPiQualified":
            return PROFILE["agent_seconds"]
        return original(trial)

    Trial._compute_agent_timeout_sec = timeout
    try:
        for slot, name, num in schedule():
            if slot in state["done"]:
                continue
            check_endpoint(state["config"])
            job = f"hard3-{slot}-{len(state['interruptions'])}"
            require(not (run / "jobs" / job).exists(), "Job already exists")
            state["active"] = [slot, name, num, job]
            save(run / "state.json", state)
            print("Starting", job, flush=True)
            instance = await Job.create(job_config(run, state["config"], name, job))
            await instance.run()
            recover(run, state, None)
    finally:
        Trial._compute_agent_timeout_sec = original
    export(run, state)
