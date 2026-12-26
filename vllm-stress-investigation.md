# Inside the vLLM Stress Test: From Client Latency to GPU Memory

## 1. Purpose and test design

We intentionally stressed the existing vLLM deployment to understand how latency, scheduling and GPU memory behave as concurrent token demand increases. The goal was to characterize the operating limit and evaluate tuning options before considering additional GPU capacity.

| Workload | Concurrency | Reported behavior | Role in the evaluation |
|---|---:|---|---|
| Short | Tested levels | As expected | Baseline for lower token demand |
| Medium | Tested levels | As expected | Reference for increased token demand |
| Long | 8 | As expected | Long-context baseline |
| Long | 32 | Waiting and TTFT deviations | Intentional stress condition |

The long-context test at concurrency 32 was selected to expose saturation behavior. The evaluation examined client latency, vLLM scheduling and queueing, token demand, KV cache capacity, GPU kernels and NCCL communication.

**Leading finding:** the reported token demand of approximately 290,000 exceeds the reported T4 KV capacity of approximately 64,000–65,000 tokens. This supports a capacity bottleneck if the demand figure represents simultaneous resident KV tokens. The exact causal contribution to TTFT requires time-aligned telemetry.

## 2. Architecture and measurement map

The diagram shows the logical request path and the measurements used or recommended for each layer. The scheduler and KV manager interact repeatedly during execution. GPU and NCCL activity occur within model execution.

![vLLM request path and layer metrics](vllm-investigation-architecture.svg)

```mermaid
flowchart TD
    C["Client<br/>TTFT, ITL, end-to-end latency<br/>Input and output tokens"]
    A["vLLM API and engine<br/>Arrival, admission, inference time"]
    Q["Queue and scheduler<br/>Waiting and running requests<br/>Queue time, scheduled tokens, limits"]
    K["KV cache manager<br/>Allocated blocks, token capacity<br/>Utilization, preemptions"]
    P["Model execution<br/>Prefill chunks and decode steps<br/>Prefill and decode duration"]
    G["GPU execution<br/>Unified attention and other kernels<br/>Kernel duration, bandwidth, compute"]
    N["NCCL communication<br/>Collective duration and overlap"]
    C --> A --> Q
    Q <--> K
    Q --> P --> G
    G <--> N
    P -->|Tokens returned through engine| C
```

This is a logical view. Exact component boundaries and metric names vary by vLLM version and deployment.

## 3. Client layer — locate the symptom

Start with request-level timestamps and token counts. Compare short, medium, long at 8, and long at 32 using the same measurement definitions.

| Metric | Interpretation | Investigation question |
|---|---|---|
| TTFT | Time from request submission to first generated token observed by the client | Does the delay occur before execution or during prefill? |
| ITL | Time between successive observed output tokens | Does streaming slow down or become irregular after the first token? |
| End-to-end latency | Time from submission to completion | Is the increase explained by TTFT, generation duration, or both? |
| Input tokens | Prompt length after tokenization | Are long requests driving higher prefill and KV demand? |
| Output tokens | Number of generated tokens | How long do requests retain and grow their KV state? |
| Throughput | Completed requests/s and input/output tokens/s | Does throughput plateau as offered load rises? |

Report p50, p95 and p99 TTFT and ITL with sample counts. Client-observed ITL may reflect streaming buffering or network delivery. If chunks contain multiple tokens, record chunk timing and use engine-side token timing where available.

## 4. vLLM serving layer — decompose latency

Compare client observations with engine timestamps for the same requests. Collect request queue time, prefill time, decode time, inference time, running and waiting requests, and token counts where the deployed version exposes them.

For TTFT, separate transport and admission overhead, initial waiting, prefill, and first-token delivery. Instrumentation boundaries may overlap. Avoid adding histograms or percentiles as though they were per-request durations.

The stress test reported increased waiting and TTFT deviations. Inspect whether the first-token delay grows with queue time while prefill time stays similar, or whether both rise. Compare request-level traces with engine metrics over the same time window.

## 5. Queue and scheduler — explain waiting

The scheduler selects work subject to available KV blocks, sequence limits, per-step token budgets and scheduling policy. Queueing is a symptom that can have more than one cause.

| Signal | What to check |
|---|---|
| Waiting and running requests | Does the waiting population rise while the running population plateaus? |
| Queue time | Does it rise at the same time as TTFT? |
| Scheduled tokens per step | Is the per-step token budget saturated? |
| Sequence limit | Is the configured active sequence limit reached? |
| KV allocation and preemption | Are requests delayed or preempted when cache blocks are scarce? |

Inspect scheduler policy and priorities if configured. Do not assume that waiting is directly proportional to scheduler weights. Check the actual policy and scheduling traces to identify the binding constraint.

## 6. KV cache — test the capacity explanation

KV cache stores attention keys and values for processed tokens. Active sequences retain their state as generation progresses. Long prompts and long outputs increase potential resident demand.

| Reported quantity | Approximate value |
|---|---:|
| Target concurrent requests | 32 |
| Estimated token requirement | 290,000 |
| Available KV token capacity | 64,000–65,000 |
| Available share of estimated requirement | 22% |
| Requirement / capacity | 4.5× |

**Accounting requirement:** compare peak simultaneous resident KV demand with usable KV capacity. Total tokens processed across the benchmark are not equivalent to resident tokens. Prefix sharing, block rounding, generation progress and model parallelism affect physical allocation.

For conventional transformer attention, approximate KV bytes per token are `2 × attention layers × KV heads × head dimension × bytes per element`. Per-GPU allocation depends on architecture, sharding and cache dtype. Use the engine's actual block count and block size for deployment sizing.

The reported gap suggests a substantial capacity constraint if the figures are comparable. Confirm it using peak allocated blocks, usable blocks, cache utilization and preemption events. A full cache alone can include reusable cached prefixes, so inspect active allocation and reclaim behavior where available.

## 7. Prefill and decode — connect tokens to execution time

Prefill processes prompt tokens and builds KV state. Decode generates subsequent tokens while reading the relevant historical state. Long contexts can increase the cost of both stages.

| Metric | Interpretation |
|---|---|
| Prefill duration | Time spent processing prompt tokens, potentially across chunks |
| Decode duration | Time spent generating output after prefill |
| ITL / time per output token | Token spacing or an aggregate generation-rate measure, depending on definition |
| Input and output length distributions | Explain demand variation and differences between requests |

Compare engine-side token timing with client ITL. A stable decode rate with higher TTFT suggests investigating admission and prefill first. Rising ITL can indicate decode contention, mixed prefill/decode interference, or GPU execution cost. Verify with traces.

## 8. GPU and communication — identify execution costs

GPU profiling identified unified attention as a major kernel contributor. The investigation also examined NCCL communication as a possible contributor.

| GPU signal | How to interpret it |
|---|---|
| Kernel duration and share | Identify expensive kernels separately for prefill and decode |
| Memory bandwidth and compute utilization | Test whether attention is limited by memory traffic or compute |
| GPU memory allocation | Separate model weights, KV blocks and runtime overhead |
| NCCL duration and overlap | Estimate communication exposed on the critical path |

Attention can read substantial KV data during decode. High attention time alone does not prove a memory-bandwidth bottleneck. Capture hardware counters and representative traces before attributing the cost to bandwidth. NCCL timing and overlap were not supplied, so its contribution remains unquantified.

## 9. Tuning experiments and interpretation

| Experiment | Question | Reported outcome and interpretation |
|---|---|---|
| Increase batched token budget to 16,000 with chunked prefill | Can more prefill work per iteration reduce delay? | Did not resolve the stress limitation. A scheduling budget does not directly increase resident KV capacity. |
| Increase GPU memory utilization to 90% and 95% | Can additional memory headroom accommodate the workload? | Reported capacity remained around 64,000–65,000 tokens. The estimated demand was substantially higher. |
| Inspect scheduler and queue behavior | Is waiting associated with admission constraints? | Waiting and TTFT deviations were reported under stress. Check block availability and other limits to isolate the cause. |
| Profile attention and NCCL | Where is GPU time spent? | Unified attention was a major contributor. NCCL impact and bandwidth limits need quantified traces. |

The experiments tested whether the existing deployment could absorb the load through scheduling and memory-budget changes. The reported results did not close the capacity gap. Exact before/after metric deltas are needed to quantify any partial improvement.

## 10. Investigation playbook for performance engineers

1. **Establish the baseline.** Record model, vLLM version, GPU count, parallelism, cache dtype, prompt/output lengths and arrival pattern. Keep workload definitions consistent.
2. **Locate the latency increase.** Compare TTFT and ITL distributions across workload classes and concurrency levels. Use per-request timing to separate waiting from execution.
3. **Correlate engine signals.** Align queue depth, running requests, scheduled tokens, cache utilization and preemptions with the same time windows.
4. **Check the token budget.** Compare peak resident KV demand with usable blocks. Separate prompt, generated, cached and cumulative token counts.
5. **Test one constraint at a time.** Repeat the 16,000-token budget and memory-utilization experiments with fixed workloads. Record throughput, latency and peak memory for each run.
6. **Inspect GPU execution.** Compare prefill and decode traces, attention counters and NCCL overlap. Determine whether execution time also limits throughput.
7. **Define the operating range.** Sweep concurrency and token lengths. Identify the highest load meeting the latency objective before sizing additional memory or replicas.

## 11. Observed evidence from Grafana and GPU profiling

The figures below are the supplied screenshots. Values are approximate visual readings. The Grafana engine panels show an all-source, all-run, all-prompt-class selection, so confirm the run labels before attributing every point exclusively to long-context concurrency 32.

### Figure A — Queue, GPU activity and preemptions

![Request wait, GPU, queue and preemptions](figures/request-wait-gpu-queue.png)

The panel shows a steeply rising request-time series during the active interval, reaching roughly 595 on the displayed scale near 23:42. GPU activity on one displayed device rises and falls during the earlier portion of the window. The panel mixes different units and series. Use the dedicated latency panel in Figure B to interpret queue time and confirm the GPU series labels and units in Grafana.

The rise in waiting-related time alongside GPU activity is consistent with load accumulating faster than requests can be served. This panel alone does not identify which scheduler constraint is binding. Preemption rates should be exported with sufficient decimal precision before interpreting their magnitude.

### Figure B — Where latency accumulates

![vLLM prefill, queue, inference and TTFT timing](figures/latency-breakdown.png)

The displayed five-minute rate-of-sum divided by rate-of-count series show mean durations for the corresponding observations. Near the last plotted point, TTFT is approximately 680 seconds and queue time approximately 595 seconds. The prefill series is much lower, around 30 seconds, and the inference series is around 90 seconds.

The close rise of queue time and TTFT is strong evidence that waiting is a major contributor to the displayed TTFT increase. It does not establish an exact per-request decomposition. Different metrics can observe requests at different lifecycle stages, and inference and prefill durations may overlap. Do not sum these rolling means or infer exact percentages without matched request traces.

### Figure C — Completed requests by workload class

![Requests completed for short, medium and long workloads](figures/requests-completed.png)

The long-workload series has a broader, more variable profile, with displayed peaks around 126. Short and medium show flatter segments near 24–27 in the visible windows. The panel title does not establish whether the values are counts per window, rates or another aggregation. The workloads also span a different displayed time range from Figures A, B and E.

Use this figure as workload context. Check the panel query, aggregation interval and run IDs before comparing completion throughput or attributing differences to concurrency.

### Figure D — GPU kernel and communication profile

![Nsight GPU kernel timeline](figures/gpu-kernel-profile.png)

The displayed Tesla T4 kernel breakdown assigns approximately 85.0% to `kernel_unified_attention` and 5.1% to the displayed NCCL all-reduce kernel. Two visible GEMM groups account for approximately 4.1% and 2.3%. These percentages refer to the profiler's displayed kernel breakdown and selected range. They are not percentages of end-to-end request latency or proof of GPU memory-bandwidth saturation.

The visible tab is labeled `medium_long_run`. Confirm the run configuration and GPU selection before assigning this profile specifically to long-context concurrency 32. Compare equivalent profiling windows across runs and inspect achieved bandwidth, compute utilization and exposed NCCL time to test the execution bottleneck hypothesis.

### Figure E — KV utilization and scheduler behavior

![KV utilization, running and waiting requests, preemptions and latency](figures/engine-kv-scheduler.png)

During the active interval, KV utilization repeatedly approaches 100%. The waiting population peaks around 27 while the running population is generally around 5–7 during much of the busy period. Both fall toward zero as the workload drains. These readings are approximate and the maxima need not occur at the same instant.

The dashboard also shows E2E p95 rising to roughly 15 minutes while decode p95 remains near 3–4 minutes for much of the visible interval. These are separate percentiles and cannot be subtracted to calculate queue time. Generation throughput rises to around 6 tokens/s for much of the active period, with a brief peak near 7.5 tokens/s, before falling.

The conjunction of high KV utilization, a substantial waiting population and relatively few running requests strengthens the capacity-pressure hypothesis. The prefix-cache hit panel appears near zero, but its query and data availability should be checked. The preemption panel shows a small nonzero-looking interval with rounded axis labels, so the event count cannot be reliably read from this image.

### Evidence synthesis

| Observation | Interpretation | Confidence and remaining check |
|---|---|---|
| KV utilization repeatedly near 100% while requests wait | KV capacity is a plausible admission constraint | Strong supporting signal. Correlate active blocks and scheduler allocation failures by run. |
| TTFT and queue-time series rise together | Waiting is a major contributor to observed TTFT | Supported by rolling means. Confirm with request-level timing and consistent labels. |
| Unified attention dominates the displayed kernel breakdown | Attention is a major GPU execution cost | Supported for the displayed profile. Bandwidth limitation and the exact stress-run attribution remain unverified. |
| Decode p95 is relatively stable while E2E p95 increases | Waiting and/or other non-decode phases merit investigation | Percentiles cannot be decomposed by subtraction. |
| Reported 290k demand versus 64k–65k capacity | Potential large resident KV shortfall | Verify peak simultaneous demand and whether both numbers use the same deployment scope. |

Together, the screenshots support investigating KV capacity as the leading admission constraint. They also identify attention as a substantial execution cost. The evidence does not yet establish that cache exhaustion is the sole source of waiting or that attention is bandwidth-bound.

## 12. Remaining evidence for a reproducible conclusion

| Evidence | Why it matters |
|---|---|
| Run IDs and exact workload/concurrency labels for Figures A–E | Establish which observations belong to the same stress test. |
| Prompt/output token distributions and peak active KV blocks | Validate the 290k versus 64k–65k comparison. |
| Baseline and tuned runs with identical workloads | Quantify effects of the 16,000-token budget and 90%/95% memory settings. |
| Client and engine ITL percentiles | Distinguish streaming behavior from generation timing. |
| Scheduler traces and preemption counter deltas | Identify the binding admission constraint and any recomputation. |
| GPU bandwidth/compute counters and NCCL overlap | Separate attention execution cost from memory bandwidth and communication limits. |

Prefer exported time series and queries where available. Remove request content and identifiers when necessary.

## 13. Conclusion

The intentional long-context stress test at concurrency 32 exposed waiting and TTFT deviations after short and medium workloads and long-context concurrency 8 behaved as expected. The reported token-capacity gap makes KV cache memory the leading bottleneck hypothesis. Prefill and GPU memory-budget tuning did not resolve the reported limitation.

The supplied dashboard shows KV utilization repeatedly near 100%, waiting requests peaking around 27, and running requests generally around 5–7 during much of the busy period. The latency panel shows queue time and TTFT rising together. These observations strengthen the case for investigating KV-constrained admission. The supplied GPU profile attributes approximately 85% of displayed kernel time to unified attention, establishing its importance in that profile.

Validate peak resident demand and correlate cache allocation with scheduler waiting before making a definitive causal claim. Confirm the run labels for the screenshots and the scope of the GPU profile. If confirmed, use measured demand and latency objectives to size additional usable KV capacity. A token-capacity ratio alone does not determine the required GPU count.

### Reference

- [vLLM optimization and tuning guide](https://docs.vllm.ai/en/v0.16.0/configuration/optimization/) — chunked prefill, scheduling budgets and memory considerations. Check guidance against the deployed version.
