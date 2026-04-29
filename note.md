# Notes

## Speculative decoding (DFlash): symptoms vs hypothesis (2026-04)

**Observed**

- Logs and stack traces indicate the speculative / DFlash draft **code path loads and runs**: e.g. engine logs show drafter load, auxiliary layers, embedding/lm-head sharing where applicable; runtime errors prior to patching hit `combine_hidden_states` / `propose_draft_token_ids`, which only arise when **speculative drafting is exercised**, not idle.
- Compared to a **nospec** launcher (`run_vllm_awq_nospec.sh`), **end-to-end** and **decode-phase** `completion_tokens/s` from `bench_translate_nvsmi.py` did **not** show a convincing speedup under the tuned 12 GB-safe settings (`--enforce-eager`, `max-model-len` 4096, moderate `num_speculative_tokens`). Runs can vary slightly run-to-run; some nospec iterations looked slower, some comparable—**there is no clear “free win” yet**.
- `nvidia-smi` **`memory.used`** delta between nospec vs DFlash+served runs was on the **order of ~200 MiB** in informal checks, far smaller than a naive mental model (“second small model ⇒ +several GiB headline”) would suggest—partly explained by fixed **`--gpu-memory-utilization`** budget, weight/KV pooling, embedding/lm-head sharing where applicable, etc., but **the delta alone is not a reliable proof that speculative decode is ineffective**.

**Not yet answered**

- We do **not** have a satisfactory root cause for **why perceived throughput did not clearly improve**, nor for **why reported VRAM did not diverge strongly**, beyond partial explanations (sharing, KV budget, allocator, short completions, **`--enforce-eager`** trading graph speed for memory, speculative overhead vs acceptance).

**Interpretation**

- **Technically**, DFlash/speculative scaffolding appears **active** where the runtime exercises it.
- **Practically** (latency / tok/s vs nospec under current defaults), speculative decode has **not** demonstrably delivered the benefit one would hope—it is fair to operate as if acceleration is **unproven** until measured with speculative-specific metrics (accept rates, profiler, heavier workloads) or configuration changes removed for ablation (`enforce-eager`, token caps, speculative token counts).

---

Update this note when reproducible benchmarks or upstream release notes clarify behavior.
