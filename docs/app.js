"use strict";
const $ = (s) => document.querySelector(s),
  fmt = (n) => Math.round(n).toLocaleString("en-US");
const esc = (v) =>
  String(v ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
const opts = (o, k) =>
  Object.entries(o)
    .map(([v, s]) => `<option value="${esc(v)}" ${v === k ? "selected" : ""}>${esc(s)}</option>`)
    .join("");
const link = (url, s) =>
  /^https?:\/\//.test(url) ? `<a href="${esc(url)}" target="_blank" rel="noopener">${s} ↗</a>` : "";
const repo = "https://github.com/kyuz0/terminal-bench-mini";
const hTasks = { heap: "Heap", gpt2: "GPT-2", coq: "Coq" },
  targets = { heap: 5, gpt2: 5, coq: 3 };
const metrics = {
  pass: "Pass counts",
  time: "Mean time per pass",
  mean_tokens: "Mean tokens per trial",
  tokens_per_solution: "Tokens per solution",
};
const mCore = { duration: "Run time", tokens: "Output tokens", first: "First pass" };
const labels = {
  pass: "Passed",
  verifier_failure: "Failed",
  agent_hang: "Agent loop",
  passed: "Passed",
  "agent-timeout": "Timeout",
  "harness-error": "Harness error",
  "endpoint-stall": "Endpoint stall",
  "verifier-failure": "Failed",
};
const base = new URL(".", document.currentScript.src);
const pub = new URL("hard-3/deepseek-v4-1-flash/", base).href;
let CORE = [],
  HARD = [],
  PROFILE,
  TASKS = [],
  taskInfo = {},
  hardName,
  generation = 0;
async function loadSuite(isHard) {
  if (isHard ? HARD.length : CORE.length) return;
  const response = await fetch(isHard ? pub + "explorer.json" : new URL("data.json", base));
  if (!response.ok) throw Error(String(response.status));
  const data = await response.json();
  if (isHard) {
    hardName = data.model;
    PROFILE = data["1214"];
    HARD = data.setups;
    prepareHard(data.historical);
  } else {
    TASKS = data.tasks.map((t) => t.id);
    taskInfo = Object.fromEntries(data.tasks.map((t) => [t.id, t]));
    CORE = data.models;
    prepareCore();
  }
}
function minText(n) {
  if (n == null) return "n/a";
  if (n < 59.5) {
    const seconds = Math.round(n * 60);
    return `${Math.floor(seconds / 60)}m ${String(seconds % 60).padStart(2, "0")}s`;
  }
  let mins = Math.round(n);
  return mins >= 60 ? `${Math.floor(mins / 60)}h ${String(mins % 60).padStart(2, "0")}m` : `${mins}m`;
}
function hardware(s) {
  if (/gorgon/i.test(s) && !s.includes("×")) return "Gorgon Halo";
  return s
    .replace("4 x AMD Radeon AI PRO", "4 ×")
    .replace("dual-r9700", "2 × R9700")
    .replace("AMD Strix Halo", "Strix Halo")
    .replace("1 × ", "")
    .replace("Radeon AI PRO ", "");
}
function prepareCore() {
  for (const m of CORE) {
    m.results = Object.fromEntries(m.results.map((r) => [r.taskId, r]));
    m.quant ||= "Unspecified";
    m.inferenceProfile ||= "Not recorded";
    m.tag ||= "No tag";
    m.key = m.id;
    m.hw = hardware(m.platform.name);
    m.eng = m.engine === "gufo" ? "Gufo" : m.engine;
    m.title = m.name;
    m.label = m.quant + " · " + m.eng;
    m.api = m.backend?.toLowerCase() === "rocm" ? "ROCm" : m.backend;
    m.duration = m.totalDurationMs / 60000;
  }
}
function prepareHard(historical) {
  for (const m of HARD) {
    m.version = historical[m.version] || m.version;
    m.key = m.version + "-" + m.setup.replaceAll(" ", "-");
    m.eng = m.engine || m.setup.split(" with ")[1] || "OpenRouter";
    m.hw = hardware(m.hardware);
    m.title = m.version;
    m.precision = m.setup.split(" with ")[0];
    m.label = m.precision + (m.eng === "OpenRouter" ? "" : " · " + m.eng);
    for (const s of Object.values(m.results)) {
      const passed = s.runs.filter((a) => a.outcome === "pass");
      s.time = passed.length
        ? passed.reduce((acc, a) => acc + Number(a.agent_minutes), 0) / passed.length
        : null;
    }
  }
}
const matrix = Object.keys(hTasks);
for (const [id, n] of [
  ["hard", 13],
  ["core", 19],
])
  $("#" + id + " .symbol").innerHTML = "<span></span>".repeat(n);
let state, hard, models, met, focus, sort, dir, focusBefore;
const params = () => new URLSearchParams(location.hash.slice(1));
const get = (k) => state.get(k) || "";
function set(changes, replace = false) {
  for (const [k, v] of Object.entries(changes))
    if (v == null || v === "") state.delete(k);
    else state.set(k, v);
  history[replace ? "replaceState" : "pushState"](null, "", "#" + state);
}
const filterNames = [
  "q",
  "model",
  "engine",
  "hw",
  "task",
  "rate",
  "limit",
  "complete",
  "quant",
  "backend",
  "profile",
  "tag",
  "outcome",
  "difficulty",
];
const emptyFilters = Object.fromEntries(filterNames.map((k) => [k, ""]));
function field(k, name, o) {
  return `<label>${name}<select data-field="${k}">${opts(o, get(k))}</select></label>`;
}
function list(k) {
  return {
    "": "All",
    ...Object.fromEntries([...new Set(models.map((m) => m[k]))].sort().map((s) => [s, s])),
  };
}
function additionalFilters() {
  const show = ["complete", "backend", "profile", "tag", "difficulty", "outcome"].some(get);
  const difficulties = [...new Set(Object.values(taskInfo).map((t) => t.difficulty))];
  return `<details class="more" ${show ? "open" : ""}><summary>More filters</summary>
    <div class="extra">
      ${field("complete", "Status", { "": "Any", yes: "Complete", no: "Incomplete" })}
      ${field("outcome", "Task outcome", { "": "Any", ...states })}
      ${field("difficulty", "Task difficulty", { "": "All", ...Object.fromEntries(difficulties.map((v) => [v, v])) })}
      ${field("backend", "Backend", list("api"))}
      ${field("profile", "Profile", list("inferenceProfile"))}
      ${field("tag", "Tag", list("tag"))}
    </div>
  </details>`;
}
function showFilters() {
  const taskOptions = hard
    ? { "": "Every task", ...hTasks }
    : { "": "All", ...Object.fromEntries(TASKS.map((t) => [t, t])) };
  return `<div class="filters" ${get("filters") ? "" : "hidden"}>
    <div class="primary">
      ${field("model", hard ? "Checkpoint" : "Model", list("title"))}
      ${field("engine", "Engine", list("eng"))}
      ${field("quant", "Quant", list(hard ? "precision" : "quant"))}
      ${field("hw", "Hardware", list("hw"))}
      ${field("task", hard ? "Filter scope" : "Task", taskOptions)}
      ${field("rate", "Success rate", { "": "Any", 100: "100%", 80: "≥ 80%", 60: "≥ 60%", low: "Below 80%" })}
      <label>${hard ? "Max time / pass (min)" : "Max run time (hours)"}
        <input type="number" min="0" step="any" value="${esc(get("limit"))}" data-field="limit" placeholder="${hard ? "Minutes" : "Hours"}">
      </label>
    </div>
    ${hard ? "" : additionalFilters()}
    <p>${hard ? "Mean time and success limits apply to " + (focus ? hTasks[focus] + " only." : "each task separately.") : "Success rate uses the final score out of 19. Time and rate limits apply to complete runs only."}</p>
  </div>`;
}
const filterIcon =
  '<svg width="16" height="16" viewBox="0 0 16 16" stroke="currentColor" fill="none" stroke-width="1.5"><path d="M1 4h4m3 0h7M1 12h7m3 0h4"/><circle cx="6" cy="4" r="1.7"/><circle cx="10" cy="12" r="1.7"/></svg>';
function controls() {
  $("#controls").innerHTML =
    `<div class="bar"><div class="group"><h2>${hard ? esc(hardName) : "Core-19 results"}</h2><span class="count" aria-live="polite"></span></div>
  <div class="toolbar">${hard ? "" : `<input type="search" aria-label="Search runs" placeholder="Search runs" data-field="q" value="${esc(get("q"))}">`}
  <label class="metric">Show <select aria-label="Display metric" data-field="metric">${opts(hard ? metrics : mCore, met)}</select></label>
  <button class="btn ${get("filters") ? "on" : ""}" data-action="filters" aria-expanded="${!!get("filters")}">${filterIcon}Filters</button></div></div>
  <div id="chips" class="toolbar"></div>
  ${showFilters()}`;
}
function taskMatch(t) {
  return (
    (!get("task") || get("task") === t) &&
    (!get("difficulty") || get("difficulty") === taskInfo[t].difficulty)
  );
}
function matches(m) {
  if (
    get("q") &&
    ![m.title, m.label, m.hw, m.tag, m.inferenceProfile]
      .join(" ")
      .toLowerCase()
      .includes(get("q").toLowerCase())
  )
    return false;
  if (
    (get("model") && get("model") !== m.title) ||
    (get("engine") && get("engine") !== m.eng) ||
    (get("hw") && get("hw") !== m.hw)
  )
    return false;
  if (hard && get("quant") && get("quant") !== m.precision) return false;
  if (!hard) {
    for (const [f, attr] of [
      ["quant", "quant"],
      ["profile", "inferenceProfile"],
      ["tag", "tag"],
      ["backend", "api"],
    ])
      if (get(f) && m[attr] !== get(f)) return false;
    if (!TASKS.some((t) => taskMatch(t) && (!get("outcome") || status(m, t) === get("outcome"))))
      return false;
  }
  if (get("complete") && m.incomplete !== (get("complete") === "no")) return false;
  function test(pct, t) {
    const rate = get("rate");
    if (rate && (rate === "low" ? pct >= 80 : pct < +rate)) return false;
    return !get("limit") || (t != null && t <= +get("limit"));
  }
  if (!hard)
    return (
      !(m.incomplete && (get("rate") || get("limit"))) &&
      test((100 * m.passedWithinAttempts) / 19, m.duration / 60)
    );
  return (focus ? [focus] : matrix).every((k) => {
    const s = m.results[k];
    return test((100 * s.passes) / s.trials, s.time);
  });
}
function val(s) {
  return met === "pass" ? s.passes / s.trials : s[met] == null || s[met] === "" ? null : +s[met];
}
function value(m) {
  if (hard && matrix.includes(sort)) return val(m.results[sort]);
  return {
    name: m.title,
    engine: m.label,
    score: m.passedWithinAttempts,
    metric: met === "tokens" ? m.totalTokens?.output : met === "first" ? m.passAt1 : m.duration,
  }[sort];
}
function order(a, b) {
  if (!hard && a.incomplete !== b.incomplete) return a.incomplete ? 1 : -1;
  if (sort) {
    const x = value(a),
      y = value(b);
    if (x == null || y == null) return (x == null) - (y == null);
    if (x !== y) return dir * (typeof x === "string" ? x.localeCompare(y) : x - y);
  }
  return hard
    ? b.version - a.version
    : b.passedWithinAttempts - a.passedWithinAttempts || b.passAt1 - a.passAt1;
}
function th(k, text, cls = "") {
  return `<button class="${cls} ${sort === k ? "sorted" : ""}" data-sort="${k}" title="Sort by ${hard && hTasks[k] ? hTasks[k] + " " + metrics[met] : k}">${text} ${sort === k ? (dir === 1 ? "↑" : "↓") : "↕"}</button>`;
}
const dot = (pass) => `<i class="dot ${pass ? "" : "miss"}"></i>`;
const fraction = (a, b) => `<span>${a}<em>/${b}</em></span>`;
function display(s, k) {
  if (s[k] == null || s[k] === "") return "n/a";
  if (k === "time") return minText(s.time);
  return (+s.lower_bound ? "≥" : "") + fmt(+s[k]);
}
// Some historical trials have IDs outside the current schedule (e.g. 6, 7).
// Preserve their order and only reserve an ID-specific gap when IDs fit.
function slots(s, k) {
  const size = Math.max(targets[k], s.runs.length);
  const byId = s.runs.every((a) => Number(a.trial) <= size);
  return Array.from({ length: size }, (_, i) => {
    const trial = byId ? s.runs.find((a) => Number(a.trial) === i + 1) : s.runs[i];
    return trial ? dot(trial.outcome === "pass") : '<i class="gap"></i>';
  }).join("");
}
function cell(m, k) {
  const s = m.results[k],
    v = val(s);
  const max = Math.max(...HARD.map((x) => val(x.results[k]) || 0));
  const title = `${m.version} ${m.label}, ${hTasks[k]} · ${s.passes}/${s.trials} passes · ${display(s, "time")} mean time per pass`;
  return `<button class="cell" data-open="${esc(m.key)}" data-task="${esc(k)}" aria-label="${esc(title)}${met !== "pass" && met !== "time" ? " · " + metrics[met] + " " + display(s, met) : ""}" title="${esc(title)}">
  <span class="score">${fraction(s.passes, s.trials)}<span class="dots" aria-hidden="true">${slots(s, k)}</span></span>
  ${met === "pass" ? "" : `<span class="readout">${display(s, met)}${v == null ? "" : `<span class="track"><i style="width:${(100 * v) / max}%"></i></span>`}</span>`}</button>`;
}
function hardTable(rows) {
  return (
    `<div class="grid hard head">${th("name", "Checkpoint")}${th("engine", "Quant and engine")}${matrix.map((k) => th(k, `${hTasks[k]}<small>×${targets[k]}</small>`, "task")).join("")}</div>` +
    rows
      .map(
        (
          m,
          i,
        ) => `<div class="grid row hard ${i && rows[i - 1].version !== m.version && (!sort || sort === "name") ? "start" : ""}">
  <button tabindex="-1" class="version" data-open="${esc(m.key)}">${esc(m.version)}</button><button class="name" data-open="${esc(m.key)}">${esc(m.label)}<small>${esc(m.hw)}</small></button>${matrix.map((k) => cell(m, k)).join("")}</div>`,
      )
      .join("")
  );
}
const states = {
  first: "First pass",
  retry: "Retry pass",
  fail: "Failed",
  error: "Error / timeout",
  pending: "Retry pending",
  absent: "Unattempted",
};
function status(m, k) {
  const r = m.results[k];
  if (!r) return "absent";
  if (r.passed) return r.passAt1 ? "first" : "retry";
  if (m.pendingRetries && r.attempts.length === 1) return "pending";
  return r.completed ? "fail" : "error";
}
function strip(m) {
  const task = get("task");
  if (TASKS.includes(task)) {
    const r = m.results[task];
    return `<button class="strip single" ${r ? `data-open="${esc(m.key)}" data-task="${esc(task)}"` : "disabled"}><span class="mob">${esc(task)} · </span>${states[status(m, task)]}${r ? " · " + minText(r.durationMs / 60000) : ""}</button>`;
  }
  return `<span class="strip">${TASKS.map((k, i) => {
    const st = status(m, k),
      s = esc(k + " · " + states[st]);
    return `<button tabindex="${i ? -1 : 0}" class="mark ${taskMatch(k) ? "" : "muted"}" ${st === "absent" ? 'aria-disabled="true"' : `data-open="${esc(m.key)}" data-task="${esc(k)}"`} data-tip="${s}" aria-label="${esc(m.name)} ${s}"><i class="sq ${st}"></i></button>`;
  }).join("")}</span>`;
}
function coreTable(rows) {
  return (
    `<div class="grid head core">${th("name", "Model")}${th("engine", "Quant and engine")}${th("score", "Final")}<span>${get("task") ? esc(get("task")) : "Task outcomes"}</span>${th("metric", mCore[met])}<span></span></div>` +
    rows
      .map(
        (m) => `<div class="grid row core">
  <button class="name" data-open="${esc(m.key)}">${esc(m.name)}<small>${esc(m.hw)}${m.incomplete ? ` · <span class="warn">Incomplete · ${m.attemptedTasks}/19 tried${m.pendingRetries ? " · " + m.pendingRetries + " retries due" : ""}</span>` : ""}</small></button>
  <button class="engine" data-open="${esc(m.key)}"><span class="quant" title="${esc(m.quant)}">${esc(m.quant)}</span><small>${esc(m.eng)}${m.tag !== "No tag" ? " · " + esc(m.tag) : ""}</small></button>
  <button tabindex="-1" class="score result" data-open="${esc(m.key)}">${m.incomplete ? `<span class="warn">${m.passedWithinAttempts} so far</span>` : fraction(m.passedWithinAttempts, 19)}</button>${strip(m)}
  <button tabindex="-1" class="runtime mono" data-open="${esc(m.key)}">${met === "tokens" ? fmt(m.totalTokens.output) : met === "first" ? m.passAt1 + "/" + m.attemptedTasks : minText(m.duration)}</button>
  <button class="go" tabindex="-1" aria-label="Open ${esc(m.name)}" data-open="${esc(m.key)}">→</button></div>`,
      )
      .join("")
  );
}

function draw() {
  const rows = models.filter(matches).sort(order);
  const chips = filterNames.filter((k) => get(k));
  $(".count").textContent =
    `${rows.length === models.length ? "" : rows.length + " of "}${models.length} ${hard ? "setups" : "runs"} · ` +
    (hard
      ? rows.reduce((n, m) => n + matrix.reduce((j, k) => j + Number(m.results[k].trials), 0), 0) +
        " trials"
      : rows.filter((m) => !m.incomplete).length + " complete");
  $("#chips").innerHTML = chips.length
    ? chips
        .map((k) => {
          const v = get(k),
            s = $(`[data-field="${k}"]`);
          const txt =
            k === "limit"
              ? `≤ ${v} ${hard ? "min per pass" : "hours"}`
              : k === "rate"
                ? `Success ${s.selectedOptions[0].text}`
                : k === "task"
                  ? `Task · ${hTasks[v] || v}`
                  : s?.selectedOptions?.[0]?.text || v;
          return `<button data-clear="${k}" class="btn" style="margin-bottom:10px">${esc(txt)} ×</button>`;
        })
        .join("") +
      '<button class="reset" data-action="clear" style="margin-bottom:10px">Reset filters</button>'
    : "";
  const key = hard
    ? `<span>${dot(true)} Pass</span><span>${dot(false)} Miss</span><span><i class="gap"></i> Fewer published trials</span>`
    : Object.entries(states)
        .map(([k, v]) => `<span><i class="sq ${k}"></i>${v}</span>`)
        .join("");
  const note =
    met === "time"
      ? "Mean agent time for successful trials."
      : met === "tokens_per_solution"
        ? "Total generated tokens across all trials divided by passes."
        : met === "mean_tokens"
          ? "Mean generated tokens across all trials."
          : "";
  const task = !hard && taskInfo[get("task")];
  const taskSummary =
    task && TASKS.includes(get("task"))
      ? `<p class="note">${link(task.sourceUrl, esc(task.id))} · ${rows.filter((m) => m.results[task.id]?.passed).length} passes across ${rows.filter((m) => m.results[task.id]).length} runs with attempts · ${link(task.instructionUrl, "Instructions")}</p>`
      : "";
  $("#results").innerHTML =
    `${taskSummary}<div class="legend">${key}<span class="hint">${hard ? "Select a cell for individual trials" : "Select a run or a task mark for details"} →</span></div>
  ${hard && note ? `<p class="note">${note} Bars share a scale within each task. ${met === "time" ? "" : "≥ marks incomplete token counts. "}n/a means no passes.</p>` : ""}
  ${hard ? hardTable(rows) : coreTable(rows)}${rows.length ? "" : '<div class="empty">No matches. <button class="reset" data-action="clear">Reset filters</button></div>'}`;
  $("footer").innerHTML = hard
    ? `<span>Headers show the target number of trials. Only published trials count.</span><div class="links">${link("https://local-llm-benchmarks.dev/blog/deepseek-v4-1-flash-hard-3/", "Study")}${link(repo + "/tree/main/hard3", "Methodology")}${link(pub + "trials.csv", "Trials CSV")}${link(pub + "summary.csv", "Summary CSV")}${link(pub + "profiles.json", "Setups")}</div>`
    : `<span>${get("task") ? "Task times include all attempts. Final scores cover all 19 tasks." : "Each column of marks represents the same task across runs."}</span><div class="links">${link(repo + "#readme", "Methodology")}${link(repo + "/tree/main/results", "Results on GitHub")}</div>`;
}
const stat = (k, v) => `<div><small>${k}</small><b>${v}</b></div>`;
const lines = (p) =>
  Object.entries(p)
    .filter(([, v]) => v != null && v !== "")
    .map(([s, v]) => `<div class="line"><span>${s}</span><span>${esc(v)}</span></div>`)
    .join("");
const trial = (n, out, tokens, minutes) =>
  `<span>${n}</span><span class="${out === "pass" || out === "passed" ? "good" : "bad"}">${labels[out] || esc(out)}</span><span>${tokens}</span><span>${minText(minutes)}</span>`;
const trialHead = `<div class="trial trialHeader"><span>#</span><span>Outcome</span><span>Output tokens</span><span>Time</span></div>`;
function hardDetail(m, k) {
  const s = m.results[k],
    sam = m.sampling || m;
  return `<h3 class="sub">${esc(m.label)} · ${esc(m.hw)}</h3>
  <nav aria-label="Tasks">${matrix.map((t) => `<button class="${t === k ? "active" : ""}" data-open="${esc(m.key)}" data-task="${esc(t)}">${hTasks[t]} ${m.results[t].passes}/${m.results[t].trials}</button>`).join("")}</nav>
  <div class="stats">${stat("Pass rate", fmt((100 * s.passes) / s.trials) + "%")}${stat("Mean time / pass", display(s, "time"))}${stat("Tokens / solution", display(s, "tokens_per_solution"))}</div>
  <p class="note">Tokens per solution = total output across all trials ÷ passes.</p>
  ${+s.lower_bound ? '<p class="note">≥ marks a lower bound. Some generated tokens were not recorded.</p>' : ""}
  <h3>${hTasks[k]} trials</h3>
  ${s.runs.some((a, i) => Number(a.trial) !== i + 1) || +s.trials !== targets[k] ? `<p class="note">${s.trials} published trials (target ${targets[k]}). IDs follow the source records.</p>` : ""}${trialHead}${s.runs
    .map(
      (
        a,
      ) => `<details class="attempt"><summary class="trial">${trial(a.trial, a.outcome, (+a.lower_bound ? "≥" : "") + fmt(a.generated_tokens), +a.agent_minutes)}</summary><div class="data">${lines({ "Agent minutes": a.agent_minutes, Turns: a.turns, "Tool calls": a.tool_calls, "Peak context": a.peak_context && fmt(a.peak_context), Compactions: a.compactions })}
  ${a.evidence === "identical_submission" ? "<p>Verified separately on the identical saved submission.</p>" : ""}<p>Harbor result SHA-256</p><code>${esc(a.harbor_result_sha256)}</code></div></details>`,
    )
    .join("")}
  <details><summary>Token and time averages</summary><div class="data">${lines({ "Mean tokens / trial": display(s, "mean_tokens"), "Median tokens / trial": display(s, "median_tokens"), "Mean minutes / trial": (+s.agent_minutes / s.trials).toFixed(2), "Mean minutes / pass": s.time?.toFixed(2) ?? "n/a" })}<p>Time per pass includes only successful trials and depends on the hardware.</p></div></details>
  <details><summary>Engine, hardware and sampling</summary><div class="data">${lines({ Hardware: m.hardware, Engine: m.eng, Version: m.engine_version, Format: m.quant, Profile: m.profile, Context: m.context || (m.version === "1214" ? PROFILE.context : null), Temperature: sam.temperature, "Top P": sam.top_p, "Min P": sam.min_p, Reasoning: sam.reasoning_effort, "Bounded replay": m.bounded_replay })}<div class="links">${link(m.weights, "Weights")}${link(m.engine_url, "Engine")}</div></div></details>
  <div class="links">${link(pub + "trials.csv", "Trial data")}${link(pub + "receipts.csv", "Verification records")}</div>`;
}
function coreDetail(m, k) {
  const r = m.results[k];
  return `<h3 class="sub">${esc(m.label)} · ${esc(m.hw)}</h3>
  <div class="stats">${stat("First pass", m.passAt1 + "/" + m.attemptedTasks)}${stat(m.incomplete ? "Passes so far" : "Final score", m.passedWithinAttempts + (m.incomplete ? "" : "/19"))}${stat("Run time", minText(m.duration))}</div>
  ${m.incomplete ? `<p class="warn">Incomplete · ${m.attemptedTasks}/19 attempted · ${m.pendingRetries} retries pending</p>` : ""}
  <details><summary>Run configuration and usage</summary><div class="data">${lines({ "Model ID": m.modelId, Hardware: m.platform.name.replaceAll(" — ", ", "), Engine: m.engine, "Engine version": m.engineVersion, Backend: [m.backend, m.backendVersion].filter(Boolean).join(" "), Profile: m.inferenceProfile, Tag: m.tag, Context: m.contextLength, "Output tokens": fmt(m.totalTokens.output) })}<div class="links">${link(m.runMetaUrl, "Metadata")}${link(m.summaryUrl, "Summary")}</div></div></details>
  ${
    r
      ? `<button data-open="${esc(m.key)}" class="jump">← All 19 tasks</button><h3>${esc(k)}</h3>
  ${trialHead}${r.attempts
    .map(
      (a) =>
        `<details class="attempt" open><summary class="trial">${trial(a.number, a.outcomeType, a.tokens?.output == null ? "n/a" : fmt(a.tokens.output), a.durationMs / 60000)}</summary><div class="data">${lines({ Reward: a.reward, "Agent steps": a.agentSteps, "Input tokens": a.tokens?.input, "Cached tokens": a.tokens?.cached })}<p>${esc(a.reason)}</p>${(
          a.evidence || []
        )
          .filter((v) => v !== a.reason)
          .map((v) => "<p>" + esc(v) + "</p>")
          .join("")}${link(a.transcriptUrl, "Transcript")}</div></details>`,
    )
    .join("")}
  <div class="links">${link(r.resultUrl, "Task result")}${link(taskInfo[k].sourceUrl, "Task definition")}${link(taskInfo[k].instructionUrl, "Instructions")}</div>`
      : `<div class="trial trialHeader" style="grid-template-columns:60% 25% 15%"><span>Task</span><span>Outcome</span><span>Time</span></div>` +
        TASKS.map((t) => {
          const a = m.results[t],
            st = status(m, t);
          return `<button ${a ? `data-open="${esc(m.key)}" data-task="${esc(t)}"` : "disabled"} class="taskline ${st}Row"><span>${esc(t)}</span><span>${states[st]}</span><span>${a ? minText(a.durationMs / 60000) : ""}</span></button>`;
        }).join("")
  }`;
}
const dlg = $("dialog");
function panel() {
  const m = models.find((x) => x.key === get("run")),
    k = get("detail");
  if (!m) {
    if (dlg.open) dlg.close();
    return;
  }
  $("#tip").hidden = true;
  $("#panel").innerHTML =
    `<div class="title"><div><small>${hard ? "HARD-3 · Pi" : "Core-19 · Terminus-2"}</small><h2 id="detailTitle">${hard ? esc(hardName) + " " + m.version : esc(m.name)}</h2></div><button class="close" data-action="close" aria-label="Close details">×</button></div>` +
    (hard ? hardDetail(m, matrix.includes(k) ? k : "heap") : coreDetail(m, TASKS.includes(k) ? k : ""));
  if (!dlg.open) dlg.showModal();
  $("#panel").insertAdjacentHTML(
    "beforeend",
    '<button class="btn copy" data-action="copy">Copy result link</button>',
  );
  dlg.scrollTop = 0;
  $(".close").focus();
}
async function render() {
  const keyboardFocus = document.activeElement?.dataset;
  const request = ++generation;
  state = params();
  hard = (get("suite") || document.body.dataset.suite) === "hard";
  try {
    await loadSuite(hard);
  } catch (e) {
    if (request === generation) {
      $("#controls").innerHTML = "";
      $("#results").innerHTML =
        '<p role="alert">Results could not be loaded. <button class="reset" data-action="retry">Retry</button></p>';
      $("footer").innerHTML = "";
    }
    return;
  }
  if (request !== generation) return;
  models = hard ? HARD : CORE;
  if (!hard) {
    const legacy = models.find((x) => x.id === (get("result") || get("model")));
    if (legacy)
      set({ run: legacy.key, detail: get("task"), result: null, model: null, task: null }, true);
    else if (TASKS.includes(get("task")) && !get("suite")) set({ suite: "core", filters: "1" }, true);
  }
  met = Object.hasOwn(hard ? metrics : mCore, get("metric"))
    ? get("metric")
    : hard
      ? "pass"
      : "duration";
  focus = hard && matrix.includes(get("task")) ? get("task") : "";
  sort = get("sort") || (hard ? "name" : "score");
  dir = +get("dir") || -1;
  $("#hard").classList.toggle("active", hard);
  $("#core").classList.toggle("active", !hard);
  document.title = (hard ? "HARD-3" : "Core-19") + " | Terminal Bench Mini";
  for (const el of document.querySelectorAll(".suites a"))
    el.setAttribute("aria-current", el.id === (hard ? "hard" : "core") ? "page" : "false");
  controls();
  draw();
  panel();
  if (!dlg.open && keyboardFocus) {
    for (const k of ["sort", "field", "action"])
      if (keyboardFocus[k]) {
        $(`[data-${k}="${CSS.escape(keyboardFocus[k])}"]`)?.focus({ preventScroll: true });
        break;
      }
  }
}
function closePanel() {
  set({ run: null, detail: null }, true);
  dlg.close();
  focusBefore?.focus({ preventScroll: true });
}
document.addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  const d = b.dataset;
  if (d.action === "copy") {
    if (!navigator.clipboard) {
      b.textContent = "Copy the address from the browser";
      return;
    }
    navigator.clipboard
      ?.writeText(location.href)
      .then(() => (b.textContent = "Link copied"))
      .catch(() => (b.textContent = "Copy the address from the browser"));
    return;
  }
  if (d.action === "retry") {
    render();
    return;
  }
  if (d.open != null) {
    if (!dlg.open) focusBefore = b;
    set({ run: d.open, detail: d.task }, dlg.open);
    panel();
  } else if (d.action === "close") closePanel();
  else if (d.sort) {
    set({
      sort: d.sort,
      dir:
        sort === d.sort
          ? -dir
          : ["score", "first"].includes(d.sort) || (matrix.includes(d.sort) && met === "pass")
            ? -1
            : 1,
    });
    render();
  } else if (d.action === "filters") {
    set({ filters: get("filters") ? "" : "1" }, true);
    render();
  } else if (d.clear || d.action === "clear") {
    set(d.clear ? { [d.clear]: null } : emptyFilters, true);
    render();
  }
});
document.addEventListener("input", (e) => {
  const k = e.target.dataset.field;
  if (!k) return;
  set({ [k]: e.target.value }, true);
  if (k === "metric" || k === "task") {
    if (k === "metric" && (sort === "metric" || matrix.includes(sort)))
      set({ dir: e.target.value === "pass" ? -1 : 1 }, true);
    render();
  } else draw();
});
dlg.addEventListener("cancel", (e) => {
  e.preventDefault();
  closePanel();
});
dlg.addEventListener("click", (e) => {
  if (e.target === dlg && e.clientX < dlg.getBoundingClientRect().left) closePanel();
});
const tip = $("#tip");
function hover(e) {
  const t = e.target.closest("[data-tip]");
  if (!t || dlg.open || e.pointerType === "touch") return;
  tip.textContent = t.dataset.tip;
  tip.hidden = false;
  const box = t.getBoundingClientRect();
  tip.style.left = Math.max(5, Math.min(innerWidth - tip.offsetWidth - 6, box.left)) + "px";
  tip.style.top = (box.top < 70 ? box.bottom + 6 : box.top - tip.offsetHeight - 4) + "px";
}
for (const ev of ["pointerover", "focusin"]) document.addEventListener(ev, hover);
for (const ev of ["pointerout", "focusout", "scroll", "click"])
  document.addEventListener(ev, () => (tip.hidden = true));
document.addEventListener("keydown", (e) => {
  const mark = e.target.closest(".mark");
  if (!mark || !["ArrowRight", "ArrowLeft", "Home", "End"].includes(e.key)) return;
  e.preventDefault();
  const marks = [...mark.parentElement.children];
  const i = marks.indexOf(mark);
  const next = marks[{ ArrowRight: i + 1, ArrowLeft: i - 1, Home: 0, End: marks.length - 1 }[e.key]];
  if (!next) return;
  mark.tabIndex = -1;
  next.tabIndex = 0;
  next.focus();
});
window.addEventListener("hashchange", render);
render();
