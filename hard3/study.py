"""Render the public study from the curated measurements. No model access."""

import csv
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
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} | Terminal Bench Mini</title><link rel="stylesheet" href="{up}study.css"></head>
<body><main><header><a href="{up}../">Terminal Bench Mini</a> / <a href="{up}./">HARD-3</a></header>
<h1>{title}</h1>{body}</main></body></html>
"""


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
        "December download mismatch",
    )
    groups = group(rows)
    summary = []
    data = []
    for setup in profiles["setups"]:
        v, n = setup["version"], setup["setup"]
        for t, label in TASKS.items():
            m = metrics(groups.pop((v, n, t)))
            summary.append(dict(version=v, setup=n, task=t, **m))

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
    body = f"""<p>Across 95 trials, full precision went from 0/3 on Coq in both September and October to 3/3 in December. On GPT-2, all three releases passed every full precision attempt. December used 20.5% fewer tokens per run than October.</p>
<p><a href="trials.csv">All 95 trials</a> · <a href="1214-curated.csv">December only</a> · <a href="summary.csv">Summary CSV</a> · <a href="profiles.json">Model settings</a></p>
<h2>Passes and generated tokens</h2>
<p>Mean and median include every eligible attempt. Tokens per solution divide the total output, including failures, by the number of passes. A ≥ marks incomplete usage. With zero passes the ratio is undefined.</p>
{table(["Release", "Setup", "Task", "Passes", "Mean", "Median", "Per solution"], data)}
<details><summary>Explore all 95 trials</summary>{table(["Release", "Setup", "Task", "Trial", "Outcome", "Tokens", "Minutes", "Turns", "Tools"], trials)}</details>
<h2>How to read the data</h2>
<p>Original means September 0910. The 19 September and 25 October records are historical samples. Full precision ran via Cloud / OpenRouter, and DwarfStar ran Q2 on a 192 GB Gorgon Halo. The <a href="profiles.json">settings</a> record the different context windows and the weight links for each setup.</p>
<p>December 1214 used the <a href="../">HARD-3 Pi protocol</a> on two 192 GB Gorgon Halos for vLLM-AMD, one for each of DwarfStar and Gufo, and four 32 GB Radeon AI PRO R9700 GPUs for Maya. The 51 eligible trials include four GPT-2 results for Gufo. Trial IDs retain their original numbering.</p>
<p>Only verified passes count. A confirmed agent loop counts as a miss. One Q2 GPT-2 pass was verified separately on the identical saved submission. The <a href="receipts.csv">result hashes and usage details</a> identify it. The download supports recalculating the results. It omits private sessions and submitted code.</p>
<p>Generated tokens include reasoning once and recorded compaction output. Minutes measure agent execution. Turns count assistant messages, and tools count tool calls. Peak context is the largest reported sum of input, cached reads and writes, and output for one reply.</p>
<p>The summary includes the mean for passes alone and 95% Wilson intervals for each observed pass rate. Small samples on a single problem have limited predictive value. <a href="{SOURCE}/study.py">Calculation code</a></p>"""
    intro = f"""<p>HARD-3 measures how consistently a model solves three Terminal-Bench tasks and how much output it generates in the process.</p>
<h2><a href="deepseek-v4-1-flash/">DeepSeek V4.1 Flash</a></h2>
<p>Compare September, October and December across 95 trials at full precision and with DwarfStar Q2, Gufo UD-IQ2_XXS and Maya UD-IQ1_M.</p>
<h2>Repeat the benchmark</h2>
{table(["Task", "Work", "Trials"], [["Heap", "Debug C++ memory allocation", 5], ["GPT-2", "Write compact inference code in C", 5], ["Coq", "Complete a formal proof", 3]])}
<p>Run all 13 trials in order, even after a pass. Each starts in a fresh workspace with Pi 0.99.2 and Harbor 0.20.0. Only a verifier reward of 1 passes. The primary results are passes per task, mean generated tokens per attempt and total generated tokens per verified solution.</p>
<p>The reference profile uses high thinking and a 524,288-token window. Setup and verification each get one hour. Agent execution has no time limit. Budget hours to days for one configuration.</p>
<p><a href="{SOURCE}">Installation and commands</a> · <a href="{SOURCE}/suite.json">Task revisions</a> · <a href="{SOURCE}/profile.json">Pi profile</a></p>"""
    return {
        ROOT / "index.html": page("Terminal Bench Mini HARD-3", intro, ""),
        STUDY / "index.html": page("DeepSeek V4.1 Flash", body, "../"),
        STUDY / "summary.csv": buf.getvalue(),
    }


if __name__ == "__main__":
    for path, text in build().items():
        path.write_text(text)
