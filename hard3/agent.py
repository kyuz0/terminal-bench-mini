"""Isolated Pi 0.99.2 adapter for HARD-3.

Not wired into Core-19 or its normalized results. Task fixtures remain unchanged.
"""

import asyncio
import json
import os
import re
import shlex
import subprocess
import tempfile
from pathlib import Path

from harbor.agents.installed.base import UnknownApiError, with_prompt_template
from harbor.agents.installed.node_install import nvm_node_install_snippet
from harbor.agents.installed.pi import Pi


class StudyPiQualified(Pi):
    SUPPORTS_RESUME = False  # Repetitions always start a fresh task and session.

    def __init__(self, *args, study_models: str, trace_extension: str, **kwargs):
        version = kwargs.pop("version", "0.99.2")
        if version != "0.99.2":
            raise ValueError("This study pins Pi 0.99.2")
        self.study_models = Path(study_models).resolve(strict=True)
        self.trace_extension = Path(trace_extension).resolve(strict=True)
        super().__init__(*args, version=version, **kwargs)

    @staticmethod
    def name():
        return "study-pi"

    async def install(self, environment):
        await self.exec_as_root(
            environment,
            command="apt-get update && apt-get install -y curl",
            env={"DEBIAN_FRONTEND": "noninteractive"},
        )
        await self.exec_as_agent(
            environment,
            command=(
                "set -euo pipefail; "
                + nvm_node_install_snippet()
                + " && npm install -g @earendil-works/pi-coding-agent@0.99.2 && pi --version"
            ),
        )

    @with_prompt_template
    async def run(self, instruction, environment, context):
        if not self.model_name or "/" not in self.model_name:
            raise ValueError("Use the configured provider/model ID")
        provider, model = self.model_name.split("/", 1)
        configured = json.loads(self.study_models.read_text())
        if provider not in configured["providers"]:
            raise ValueError("Study provider is absent from the pinned models config")
        await self.exec_as_agent(
            environment, command="mkdir -p /logs/agent/study-config /logs/agent/pi/sessions"
        )
        await environment.upload_file(self.study_models, "/logs/agent/study-config/models.json")
        await environment.upload_file(
            self.trace_extension, "/logs/agent/study-config/profile-trace.ts"
        )
        await environment.upload_file(
            self.study_models.parent / "settings.json", "/logs/agent/study-config/settings.json"
        )
        isolation = {
            "pi_home": "/logs/agent/study-config",
            "session_dir": "/logs/agent/pi/sessions",
            "model_config_source_sha256": __import__("hashlib")
            .sha256(self.study_models.read_bytes())
            .hexdigest(),
            "host_pi_home_policy": "not mounted; confirm with host container mount receipt",
            "discovery_disabled": ["extensions", "skills", "prompt templates", "context files"],
            "provider": provider,
            "model": model,
        }
        # Inspect the running task's actual mounts; expected configuration alone is not evidence.
        project = re.sub(r"[^a-z0-9_-]", "-", environment.session_id.lower())
        if not project[0].isalnum():
            project = "0" + project
        container = json.loads(
            await asyncio.to_thread(
                subprocess.check_output, ["podman", "inspect", project + "_main_1"], text=True
            )
        )[0]
        mounts = container.get("Mounts", [])
        jobs_root = Path(os.environ["TBENCH_JOBS_DIR"]).resolve()
        for mount in mounts:
            if mount.get("Type") == "bind":
                source = Path(mount["Source"]).resolve()
                if not source.is_relative_to(jobs_root):
                    raise RuntimeError("Unexpected task bind mount outside study job directory")
        isolation["actual_container_mounts"] = mounts
        isolation["actual_container_id"] = container["Id"]
        isolation["host_pi_home_policy"] = (
            "verified: all bind mounts are inside this study job directory"
        )
        with tempfile.NamedTemporaryFile(mode="w", prefix="tbench-isolation-", dir="/tmp") as audit:
            json.dump(isolation, audit, indent=2)
            audit.flush()
            await environment.upload_file(audit.name, "/logs/agent/profile-isolation.json")
        env = {
            "PI_CODING_AGENT_DIR": "/logs/agent/study-config",
            "PI_OFFLINE": "1",
            "PI_TELEMETRY": "0",
            "TBENCH_PROFILE_TRACE": "/logs/agent/request-trace.jsonl",
        }
        args = [
            "pi",
            "--offline",
            "--no-extensions",
            "--no-skills",
            "--no-prompt-templates",
            "--no-context-files",
            "--extension",
            "/logs/agent/study-config/profile-trace.ts",
            "--provider",
            provider,
            "--model",
            model,
            "--thinking",
            "high",
            "--tools",
            "read,bash,edit,write",
            "--print",
            "--mode",
            "json",
            "--session-dir",
            "/logs/agent/pi/sessions",
            instruction,
        ]
        result = await self.exec_as_agent(
            environment,
            command=(
                "set -eo pipefail; . ~/.nvm/nvm.sh; nvm use --silent 22; "
                + shlex.join(args)
                + ' </dev/null | grep --line-buffered -v \'"type":"message_update"\' | stdbuf -oL tee /logs/agent/pi.txt'
            ),
            env=env,
        )
        # Pi can exit 0 after a provider error. Keep unrecovered API errors separate.
        assistant = []
        for line in (getattr(result, "stdout", "") or "").splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            message = event.get("message", {})
            if event.get("type") == "message_end" and message.get("role") == "assistant":
                assistant.append(message)
        if not assistant:
            raise UnknownApiError("Pi ended without a final assistant message")
        if assistant[-1].get("stopReason") == "error":
            raise UnknownApiError(assistant[-1].get("errorMessage", "Unclassified provider error"))
        self.populate_context_post_run(context)
