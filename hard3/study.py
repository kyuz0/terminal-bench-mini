"""Render the public study from the curated measurements. No model access."""

import csv
import json
from collections import defaultdict
from html import escape
from io import StringIO
from statistics import mean, median

from .runner import HERE, PROFILE, identity, read, require

ROOT = HERE.parent / "docs/hard-3"
STUDY = ROOT / "deepseek-v4-1-flash"
SOURCE = "https://github.com/kyuz0/terminal-bench-mini/tree/main/hard3"
TASKS = {"heap": "Heap", "gpt2": "GPT-2", "coq": "Coq"}
LABELS = {"Original": "0910", "1017": "1017", "1214": "1214"}


def load(name):
    with (STUDY / name).open() as stream:
        return list(csv.DictReader(stream))


def group(rows):
    result = defaultdict(list)
    for r in rows:
        result[r["version"], r["setup"], r["task"]].append(r)
    return result


def metrics(rows):
    values = [int(r["generated_tokens"]) for r in rows]
    passed = [x for x, r in zip(values, rows) if r["outcome"] == "pass"]
    n = len(rows)
    wins = len(passed)
    z = 1.96
    center = (wins + z * z / 2) / (n + z * z)
    radius = z * (wins * (1 - wins / n) + z * z / 4) ** 0.5 / (n + z * z)
    return {
        "passes": wins,
        "trials": n,
        "wilson95_low": round(max(0, center - radius), 4),
        "wilson95_high": round(min(1, center + radius), 4),
        "mean_tokens": round(mean(values), 2),
        "median_tokens": median(values),
        "mean_pass_tokens": round(mean(passed), 2) if wins else "",
        "tokens_per_solution": round(sum(values) / wins, 2) if wins else "",
        "lower_bound": int(any(int(r["lower_bound"]) for r in rows)),
        "agent_minutes": round(sum(float(r["agent_minutes"]) for r in rows), 3),
        "mean_turns": round(mean(int(r["turns"]) for r in rows), 2),
        "mean_tool_calls": round(mean(int(r["tool_calls"]) for r in rows), 2),
    }


def table(headers, data):
    return (
        '<div class="scroll" tabindex="0"><table><thead><tr>'
        + "".join(f'<th scope="col">{h}</th>' for h in headers)
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in row) + "</tr>\n" for row in data
        )
        + "</tbody></table></div>"
    )


def page(title, body, up):
    # Share the explorer shell while retaining the static study without JS.
    shell = (ROOT.parent / "index.html").read_text()
    prefix = up + "../"
    for asset in ("app.js", "styles.css", "favicon.svg"):
        shell = shell.replace(f'"{asset}"', f'"{prefix}{asset}"')
    shell = shell.replace("<body>", '<body data-suite="hard">')
    shell = shell.replace("<title>Terminal Bench Mini", f"<title>{title}")
    start = shell.index("<noscript>")
    end = shell.index("</noscript>") + len("</noscript>")
    return (
        shell[:start]
        + f'<noscript><link rel="stylesheet" href="{up}study.css"><h2>{title}</h2>{body}</noscript>'
        + shell[end:].replace('<p role="status">Loading results…</p>', "")
    )


def build():
    profiles = read(STUDY / "profiles.json")
    require(profiles["suite"] == identity()["suite"], "Suite mismatch")
    rows = load("trials.csv")
    receipts = load("receipts.csv")

    def key(r):
        return tuple(r[k] for k in ("version", "setup", "task", "trial"))

    require(
        len(rows) == len(receipts) == len(set(map(key, rows))) == 95
        and set(map(key, rows)) == set(map(key, receipts)),
        "Unexpected study rows",
    )
    digests = {
        t["key"]: read(HERE / "suite.json")["tasks"][name]["upstream_digest"]
        for name, t in PROFILE["tasks"].items()
    }
    require(
        all(digests[r["task"]] == "sha256:" + r["task_checksum"] for r in receipts), "Task mismatch"
    )
    require(
        [dict(version="1214", **r, lower_bound="0") for r in load("1214-curated.csv")]
        == [r for r in rows if r["version"] == "1214"],
        "1214 download mismatch",
    )
    by_trial = {key(r): r for r in receipts}
    groups = group(rows)
    summary = []
    data = []
    for setup in profiles["setups"]:
        v, n = setup["version"], setup["setup"]
        setup["results"] = {}
        for t, label in TASKS.items():
            trials = sorted(groups.pop((v, n, t)), key=lambda r: int(r["trial"]))
            m = metrics(trials)
            row = dict(version=v, setup=n, task=t, **m)
            summary.append(row)
            setup["results"][t] = {
                **row,
                "runs": [{**r, **by_trial[key(r)]} for r in trials],
            }

            def amount(field, m=m):
                return (
                    ("≥" if m["lower_bound"] else "") + f"{m[field]:,.0f}"
                    if m[field] != ""
                    else "n/a"
                )

            data.append(
                [
                    LABELS[v],
                    n,
                    label,
                    f"{m['passes']}/{m['trials']}",
                    amount("mean_tokens"),
                    amount("median_tokens"),
                    amount("tokens_per_solution"),
                ]
            )
    require(not groups, "Missing setup")
    buf = StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(summary[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(summary)
    trials = [
        [
            LABELS[r["version"]],
            r["setup"],
            TASKS[r["task"]],
            r["trial"],
            r["outcome"].replace("_", " "),
            ("≥" if int(r["lower_bound"]) else "") + f"{int(r['generated_tokens']):,}",
            r["agent_minutes"],
            r["turns"],
            r["tool_calls"],
        ]
        for r in rows
    ]
    body = f"""<p>At full precision, 1214 solved Coq in 3/3 runs. Both 0910 and 1017 scored 0/3. All three checkpoints passed every GPT-2 run, but 1214 used 20.5% fewer tokens per run than 1017.</p>
<p><a href="trials.csv">All 95 trials</a> · <a href="1214-curated.csv">1214 only</a> · <a href="summary.csv">Summary CSV</a> · <a href="profiles.json">Model settings</a></p>
<h2>Passes and generated tokens</h2>
<p>Mean and median include every eligible attempt. Tokens per solution divide the total output, including failures, by the number of passes. A ≥ marks incomplete usage. With zero passes the ratio is undefined.</p>
{table(["Checkpoint", "Setup", "Task", "Passes", "Mean", "Median", "Per solution"], data)}
<details><summary>Explore all 95 trials</summary>{table(["Checkpoint", "Setup", "Task", "Trial", "Outcome", "Tokens", "Minutes", "Turns", "Tools"], trials)}</details>
<h2>How to read the data</h2>
<p>The CSV label <code>Original</code> identifies checkpoint 0910. The study includes 19 trials for 0910 and 25 for 1017. For both checkpoints, full precision ran via Cloud / OpenRouter and DwarfStar ran Q2 on a 192 GB Gorgon Halo. The <a href="profiles.json">settings</a> record the different context windows and the weight links for each setup.</p>
<p>The 51 trials for checkpoint 1214 used the <a href="../">HARD-3 Pi protocol</a> on two 192 GB Gorgon Halos for vLLM-AMD, one for each of DwarfStar and Gufo, and four 32 GB Radeon AI PRO R9700 GPUs for Maya. These include four GPT-2 trials for Gufo. Trial IDs retain their original numbering.</p>
<p>Only verified passes count. A confirmed agent loop counts as a miss. One Q2 GPT-2 pass was verified separately on the identical saved submission. The <a href="receipts.csv">result hashes and usage details</a> identify it. The download supports recalculating the results. It omits private sessions and submitted code.</p>
<p>Generated tokens include reasoning once and recorded compaction output. Minutes measure agent execution. Turns count assistant messages, and tools count tool calls. Peak context is the largest reported sum of input, cached reads and writes, and output for one reply.</p>
<p>The summary includes the mean for passes alone and 95% Wilson intervals for each observed pass rate. Small samples on a single problem have limited predictive value. <a href="{SOURCE}/study.py">Calculation code</a></p>"""
    intro = f"""<p>HARD-3 measures how consistently a model solves three Terminal-Bench tasks and how much output it generates in the process.</p>
<h2><a href="deepseek-v4-1-flash/">DeepSeek V4.1 Flash</a></h2>
<p>Compare checkpoints 0910, 1017 and 1214 across 95 trials at full precision and with DwarfStar Q2, Gufo UD-IQ2_XXS and Maya UD-IQ1_M.</p>
<h2>Repeat the benchmark</h2>
{table(["Task", "Work", "Trials"], [["Heap", "Debug C++ memory allocation", 5], ["GPT-2", "Write compact inference code in C", 5], ["Coq", "Complete a formal proof", 3]])}
<p>Run all 13 trials in order, even after a pass. Each starts in a fresh workspace with Pi 0.99.2 and Harbor 0.20.0. Only a verifier reward of 1 passes. The primary results are passes per task, mean generated tokens per attempt and total generated tokens per verified solution.</p>
<p>The reference profile uses high thinking and a 524,288-token window. Setup and verification each get one hour. Agent execution has no time limit. Budget hours to days for one configuration.</p>
<p><a href="{SOURCE}">Installation and commands</a> · <a href="{SOURCE}/suite.json">Task revisions</a> · <a href="{SOURCE}/profile.json">Pi profile</a></p>"""
    return {
        STUDY / "explorer.json": json.dumps(profiles, ensure_ascii=False, indent=2) + "\n",
        ROOT / "index.html": page("Terminal Bench Mini HARD-3", intro, ""),
        STUDY / "index.html": page("DeepSeek V4.1 Flash", body, "../"),
        STUDY / "summary.csv": buf.getvalue(),
    }


if __name__ == "__main__":
    for path, text in build().items():
        path.write_text(text)
