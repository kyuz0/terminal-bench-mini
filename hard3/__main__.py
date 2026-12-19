"""Run from the repository root with python -m hard3."""

import argparse
import asyncio
import fcntl
import os
import shutil
from pathlib import Path

from . import runner as r


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ["doctor", "run", "resume", "status", "export"]:
        command = commands.add_parser(action)
        command.add_argument("directory", type=Path)
        if action in ("doctor", "run"):
            for field in (
                "endpoint",
                "model",
                "revision",
                "quant",
                "platform",
                "engine-version",
                "inference-profile",
            ):
                command.add_argument("--" + field, required=True)
            command.add_argument(
                "--engine", choices=["vllm-amd", "dwarfstar", "gufo", "maya"], required=True
            )
        elif action == "resume":
            command.add_argument("--replace", metavar="INTERRUPTED_SLOT")
    args = vars(parser.parse_args())
    run = args.pop("directory").resolve()
    action = args.pop("action")
    os.umask(0o077)
    if action == "status":
        state = r.read(run / "state.json")
        print(
            f"{len(state['done'])}/13 settled, {sum(x['row']['outcome'] == 'pass' for x in state['done'].values())} passed. Active or interrupted slot",
            state["active"],
        )
        return
    for key in list(os.environ):
        if key.endswith("_API_KEY") or key in (
            "CODEX_HOME",
            "TBENCH_AGENT_NETWORK_MODE",
            "TBENCH_CONTAINER_NETWORK_MODE",
        ):
            del os.environ[key]
    os.environ.update(
        PATH=str(r.SHIM) + ":" + os.environ["PATH"],
        TBENCH_JOBS_DIR=str(run / "jobs"),
        TBENCH_CONTAINER_RUNTIME="podman",
        HARBOR_TELEMETRY_ENABLED="false",
    )
    if action in ("doctor", "run"):
        args["endpoint"] = args["endpoint"].rstrip("/")
        state = {
            "identity": r.identity(),
            "config": args,
            "done": {},
            "active": None,
            "interruptions": [],
        }
        r.doctor(run, args)
        if action == "doctor":
            return
        run.mkdir(parents=True)
        (run / "jobs").mkdir()
        r.save(run / "models.json", r.models(args))
        shutil.copyfile(r.HERE / "settings.json", run / "settings.json")
    with (run / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if action == "run":
            r.save(run / "state.json", state)
        else:
            state = r.read(run / "state.json")
        if action == "export":
            return r.export(run, state)
        if action == "resume":
            r.verify(run, state)
            r.doctor(run, state["config"])
        asyncio.run(r.execute(run, state, args.get("replace")))


if __name__ == "__main__":
    main()
