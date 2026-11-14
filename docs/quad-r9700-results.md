# Quad R9700 Core-19 results

Published14November2026. Five finished campaigns on four Radeon AI PRO R9700s. Core19/full has19tasks; pass@2allows at most two attempts per task, with a second only after a failure. All five used C1 and the standard3hagent/model-call budgets. Normalized task results, attempt histories and copied transcripts are published alongside the viewer.

| Model / quant | Engine / profile | Passed | Actual attempts |
| --- | --- | ---: | ---: |
|Qwen3.8-Flash-Next FP8/IQ4R|Radiance1.12/MTP3,medium thinking,T1/P0.95|19/19|20|
|DeepSeek-V4-Flash-0731 custom2.875bpw|Affinity0a994fd5/DSpark,max thinking,T1/P0.95|18/19|20|
|DeepSeek-V4.1-Flash-1017 IQ2_XS2.25bpw|Strata c62d5e3a/DSpark,high thinking,T1/P1/K64|17/19|21|
|GLM-5.3-Flash Maya-L|Maya1.1.61/nativeMTP1,max thinking,T1/P1/K64|18/19|20|
|DeepSeek-V4.1-Flash-1017 Maya-S IQ2/IQ3+Q6_K|Maya1.1.61/DSpark5,high thinking,T1/P1/K64|18/19|20|

## Read the scores with their profiles

All campaigns configured262144tokens. The historical Radiance campaign was explicitly authorized before an actual full-depth qualification; its score does not qualify that capacity or a newer Radiance release. Affinity native allocation/residency was checked, and the later Strata/Maya recipes passed actual256Kqualification. A maximum supported context has not been established by these tests. The datasets retain the exact evaluation profiles and suite/task identities.

No infrastructure errors occurred in these five completed campaigns. Affinity and MayaDeepSeek failed extract-elf output-reference coverage; Strata failed extract-elf and overfull-hbox input-file preservation; MayaGLM-Flash failed mteb-retrieve with the wrong benchmark description. Each failed task received its standard conditional second attempt. A score alone does not establish an inference-engine or quantization defect. These are different models/quants/runtimes/profiles, not a controlled engine-only comparison or a guarantee of general coding accuracy.

FullGLM-5.3 UD-IQ2_M/MayaMTP1 is **not a completed result**: the user stopped its campaign after4passes and4runtime-error first attempts. It is excluded from the final-score viewer. Its completed short speed curves are published separately with the runtime limitation; no permanent-fix or sustained-stability claim is made. The withdrawn Strata2.00-bpw artifact/results are excluded; the table uses only the accepted coding-recommended2.25-bpw replacement.

[Open the Core-19 explorer](https://kyuz0.github.io/terminal-bench-mini/). [Speed curves and native-protocol qualifications](https://github.com/kyuz0/local-llm-benchmarks/blob/main/docs/results/quad-r9700-results.md). The speed workload and sampling differ from coding, and native full-prompt timings differ from cached HTTP follow-up timings; token speed does not establish this score.
