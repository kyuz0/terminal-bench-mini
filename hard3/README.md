# Terminal Bench Mini HARD-3

HARD-3 compares checkpoints and quants by repeating three [Terminal-Bench tasks](suite.json) in fresh Pi sessions. Core-19 remains the default for the Terminus runner. [DeepSeek V4.1 Flash study and downloads](https://kyuz0.github.io/terminal-bench-mini/hard-3/deepseek-v4-1-flash/)

| Task | Independent trials | Work |
|---|---:|---|
| Heap | 5 | Debug a C++ memory allocator |
| GPT-2 | 5 | Implement compact GPT-2 inference in C |
| Coq | 3 | Complete a formal proof |

Each setup runs all 13 trials sequentially, including the remaining repetitions after a pass. Report passes per task and actual denominators. The total weights Heap and GPT-2 more heavily than Coq. It measures consistency on these three problems. It cannot establish a general ranking.

## Reproduce the protocol for checkpoint 1214

Use a dedicated Linux machine with rootless Podman, podman-compose, uv and network access for images and Pi installation. The measured setup uses host networking. Run only on an isolated test host where tasks can safely reach local services. Keep credentials off the host. The runner binds job data and checks actual mounts before Pi starts.

Start one local OpenAI-compatible server separately. Use the advertised model ID and a 524,288-token window. The runner supports the vLLM-AMD, DwarfStar, Gufo and Maya profiles used for 1214. Check server-side weights, DSpark, reasoning support, output fitting and replay against the [reference settings](../docs/hard-3/deepseek-v4-1-flash/profiles.json). The endpoint check can verify the model ID and context length. It cannot inspect the weights or engine flags behind the API.

From the repository root, adapt the example to the running server. Record exact engine and weight revisions, hardware, backend and inference options. Use an unused output directory and one runner per endpoint.

```bash
h3() {
  uv run --no-project --python 3.12 --with harbor==0.20.0 python -m hard3 "$@"
}
config=(
  --endpoint http://127.0.0.1:8080/v1 --model deepseek-v4.1-flash
  --revision DeepSeek-V4.1-Flash-1214@d87feb39c0e0011be15f59f6c0b528b6f796f313
  --quant IQ2_XXS-Q2_K-imatrix --platform gorgon-halo-192GB
  --engine dwarfstar --engine-version image-9ef5eb9e
  --inference-profile ROCm-DSpark-bounded-replay
)
h3 doctor jobs/hard3-q2 "${config[@]}"
h3 run jobs/hard3-q2 "${config[@]}"
```

Doctor checks the runtime, manifest and templates, validates all 13 Harbor job configurations and probes /models without generating tokens. Allow hours to days for a run. Use a persistent shell such as tmux. Pi 0.99.2 runs with high thinking, read/bash/edit/write, temperature 1, top-p 1, top-k disabled and min-p 0.05 for DwarfStar or 0 elsewhere. The extension validates outgoing requests. Agent execution has no wall-clock cutoff. Setup and verification each have a one-hour limit. See the [profile](profile.json) and [Pi settings](settings.json).

## Interrupt and resume

```bash
h3 status jobs/hard3-q2
h3 resume jobs/hard3-q2
h3 export jobs/hard3-q2
```

Stop the active process first and check that its container is gone. Resume uses the saved endpoint, model and profile. It recovers an already scored trial before starting another. For a confirmed infrastructure interruption, inspect the retained files and use the exact slot printed by resume, for example `h3 resume jobs/hard3-q2 --replace gpt2-2`. Never replace a model failure or an agent loop. Ambiguous exceptions and invalid traces need review. Leave the run incomplete if the verdict cannot be established.

The complete export writes trials.csv and metadata.json. Keep the rest of the directory private. A reward of exactly 1 counts as a pass. Count generated output once, including recorded compaction output. Divide all output by all attempts for mean cost per attempt or by passes for cost per solution. With no passes the latter is undefined. A lower bound marks missing usage. Rebuild the public study with `python -m hard3.study` from the repository root.
