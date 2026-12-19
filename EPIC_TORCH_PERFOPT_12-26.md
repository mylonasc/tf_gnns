# Torch backend performance investigation — December 2026

**Branch:** `torch-perfopt` · **Parent:** [#13][epic] · **Baseline:** `dd3f85b`

Find **which** supported `tf_gnns` components underperform against PyTorch
Geometric (PyG) on the same workload, **where** the gap appears, and **why**.
Establish a matched baseline and attribute costs before changing the runtime.
Prefer portable Keras 3 changes, then stock Torch. Custom kernels are out of
scope unless the maintainers approve a separate follow-up based on a measured
gap that the stock options cannot close.

## Current implementation plan

### Mixed precision and skew (#18)

On an RTX 4090 a unit-weight 8192-edge hub with a unit projection should
return ~90.5 after normalization. FP16 returned 64, BF16 returned 16, and
zero-weight edges without self-loops produced NaNs in FP16. Promote degree,
gather and message accumulation to float32 before casting back for projection.
Both mixed policies now return 90.5 and finite zero outputs; repeated-source
gradients match the analytical result. 34 Torch and 15 each TensorFlow/JAX GCN
tests passed on CPU. `benchmarks.torch_skew` tracks the performance/memory cost.

The factory MLP evaluator also previously required a float32 compute dtype.
Under mixed precision it therefore fell back to ordinary Keras Functional
dispatch: on the skew benchmark (N=4096, E=32768, width 32) FP16 MPNN
inference was 9.43 ms vs 0.74 ms in float32. The evaluator now uses the
chain's actual compute dtype, accepts concrete FP16/BF16 tensors, and applies
already-resolved kernels without a second Keras autocast; ordinary Keras
execution remains the fallback when a tensor or kernel is incompatible.
After the change, eager FP16 MPNN inference is 1.14 ms uniform / 1.11 ms hub
and forward+grad is 3.24 / 5.73 ms, with incremental peak allocation 15.0 MiB
inference and 49.1 MiB training (down from 41.5/33.0 and 61.8/62.3 MiB).
Eager FP16 GCN is 350/357 µs inference and 748/748 µs forward+grad for
uniform/hub graphs. Relative L2 error vs the float32 reference is about
5e-4 (GCN FP16), 4e-3 (GCN BF16), 1e-3 (MPNN FP16) and 1e-2 (MPNN BF16).
With public JIT, FP16 GCN inference is 280/342 µs with 1.27 MiB incremental
peak, and FP16 MPNN inference is 909/942 µs with 16.0 MiB incremental peak;
training peaks are 4.02 MiB (GCN) and 48.6 MiB (MPNN). Peak values exclude
live parameters, graph storage and compiler allocations already resident.
Mixed-policy outputs and gradients for `SparseGCN` and recurrent MPNN now
match the corresponding Keras child-layer execution in targeted tests.

### First migration checkpoint

`a5acc9b` adds `python -m benchmarks.torch_architectures` and `--reductions
[--jit]`. See [architecture measurements](https://github.com/mylonasc/tf_gnns/issues/18#issuecomment-7864636879)
and [primitive comparison](https://github.com/mylonasc/tf_gnns/issues/19#issuecomment-7864634350).
Large CUDA eager segment/scatter/indexed medians were 129/121/19 µs. Keep
indexed primitives. Shared GCN logic now owns normalization, self-loops,
projection, residuals and topology reuse. Weighted outputs and gradients
matched an archived `477ce2d` for a single convolution, projected residual
stack and GCNv2 at 64/97 nodes. Initial large CUDA residual inference fell
from 734 to 295 µs and GCNv2 from 1467 to 345 µs. The broader matrix below
remains open for cross-device, precision, representation and lifecycle checks.

The factory MLP evaluator now uses the same primitive facade for linear,
activation and normalization operations; ordinary Keras Functional execution
remains the fallback. CUDA 4096-node custom GNCellMLP (tanh and final node
LayerNorm) 2774 → 384 µs. Global three-step Adam 6.07 → 5.68 ms and recurrent
2.72 → 2.69 ms. Verify noisy small-core timings separately. The JAX tests
with TensorFlow input tensors now pass after converting inputs at the portable
segment boundary. Earlier JAX failures below describe the baseline.

### Full-stack MOLHIV comparison

`KERAS_BACKEND=torch python -m benchmarks.torch_molhiv_mpnn dataset/ogbg_molhiv/raw`
compares both decoded heads with matching Torch MLPs + PyG scatter. Initial
logits and gradients passed. At 64 graphs on CUDA, eager 3.15 vs 2.62 ms;
`--jit` 2.60 vs 2.29 ms; `--independent` 3.47 vs 2.86 ms; `--no-residual`
3.21 vs 2.70 ms. At 512 graphs JIT 2.80 vs 2.93 ms (within spread).
Single-thread CPU 64-graph eager `--steps 4`: 7.37 vs 6.75 ms. The remaining
small-batch gap is an optimization target, not a migration regression claim.
A Torch profiler comparison at 64 graphs (10 steps) shows similar CUDA time
(9.43 vs 8.95 ms self CUDA) but higher candidate CPU time (49.3 vs 45.8 ms
self CPU), consistent with dispatch/launch overhead and the eager decoder.
Compiling the decoder separately for inference measured 749 → 760 µs (no
gain), so it was not adopted. Bypassing repeated Dense kernel-property and
hook attribute lookups was neutral within benchmark noise.

### Representation and portability checks

CPU single-thread no-global GraphNet, 64 nodes, 256 edges, width 32, 50
inference calls with matching output nodes: tensor dict 140 → 151 µs,
GraphTuple 2201 → 150 µs, object Graph 10369 → 7556 µs. Tuple evaluation now
reuses the tensor-dict algorithm and writes features back in place. Full tuple
conversion alone costs ~1 ms; use a prepared tensor dict in repeated workloads.
Updated the JAX global tracing diagnostics to require successful shape inference
and compiled training. Full Torch suite passed (146 tests) before the final
tuple refactor; subsequent targeted checks: Torch 37, TensorFlow 23, JAX 29.

Remaining: characterize high-degree/skew and mixed precision, lifecycle and
memory across backends, and check the small MPNN overhead against `477ce2d`
in repeated runs. The phase 5 checkboxes track these cross-cutting gates.

Use `477ce2d` as the optimized reference. First close the coverage gaps in
[#18](https://github.com/mylonasc/tf_gnns/issues/18), then use those measurements
to restore one implementation per GNN architecture in
[#19](https://github.com/mylonasc/tf_gnns/issues/19). Primitive experiments can
start in parallel; measure each affected architecture before replacing its path.

### Phase 5 — remaining architecture experiments (#18)

The findings below are partial. A correctness test does not establish performance
coverage. Check each row only after linking results or documenting exclusions.

| Status | Architecture | Evidence already available | Remaining experiment |
| --- | --- | --- | --- |
| Open | `GraphIndep`, `GNCellMLP` | Functional tests | Time standalone transforms and single-step blocks with/without globals, varied feature widths, custom activations and layer normalization. Separate object conversion, `GraphTuple` and tensor-dict costs where supported. |
| Open | `SparseGCNConv` | Vanilla timings, weighted-edge gradient tests | Isolate root projection, weighted vs unweighted, existing/added self-loops, normalization and projection order. Include trainable edge weights. |
| Open | `SparseGCN`, `GCNv2` | Plain and stateful stacks, dynamic inputs, MOLHIV GCN | Vary depth and width, residuals with/without projection, shortcuts, head, input/interlayer dropout and normalization. Measure fallback paths including hooks, frozen layers and supported precision policies. |
| Open | `GraphNet` | Mean and composite global profiles | Isolate all seven reducer modes, independent global overrides and broadcasts, supplied vs generated globals, optional/custom updates and irregular receiver distributions. |
| Open | `GraphNetMPNN_MLP`, `GraphNetMLP` | Synthetic recurrent mean, independent sum and global composite Adam steps | Hold reducer fixed while varying shared/independent cores, residuals, zero/one/many steps and mixed widths. Compare partial/joint losses and real MOLHIV batches against matching Torch MLPs + PyG scatter, not the NNConv runner. |

- [ ] Run representative cases on CPU/CUDA, eager and public JIT, fixed and
  rotating sizes. Include tiny/large graphs, hubs, empty graphs/neighborhoods,
  duplicate edges, non-contiguous inputs and supported feature/index dtypes.
- [ ] Validate outputs, gradients (including `None`), optimizer and running
  state, stochastic training, inference, callbacks and checkpoint round-trips.
  Record unsupported combinations explicitly rather than inferring parity.
- [ ] Publish per-case commit, command, environment, timings/spread, startup,
  memory, graph breaks and links in #18. Update this table after each batch.

### Phase 6 — backend-agnostic restoration (#19)

1. **Define the boundary.** Inventory `backend_ops.py`, `_torch_gcn.py`,
   `_torch_mlp.py` and `_compile.py`. Keep message passing, topology policy,
   recurrence and residual logic in shared model code. Keep Keras responsible
   for variables, serialization, hooks, RNG and state; isolate compilation policy.
2. **Benchmark portable formulations first.** Compare `keras.ops.segment_sum`
   with additive `scatter_update` for valid IDs, other gather/reduction layouts,
   and functional/stateless Keras execution. A single-thread CPU pilot at
   N=4096/E=32768/D=64 measured 17.4/1.05/0.50 ms for segment sum, scatter
   update and the optimized facade respectively. Reproduce on CUDA and under
   compilation; verify duplicate, empty and out-of-range semantics separately.
3. **Specialize only measured gaps.** Extend the existing facade, using
   `keras.Operation` where symbolic shape/dtype inference is needed. Compare
   wrapper overhead on concrete tensors. Start with gather and segment
   sum/mean/min/max, then shared composite reductions and sparse multiplication
   if justified. Default to portable Keras ops; dispatch to stock Torch only
   inside primitives. Track upstream Keras fixes that could remove each override.
4. **Migrate incrementally.** Start with one `SparseGCNConv` and one no-global
   block, then stacks, normalized training, factory MLPs and global/recurrent
   models. Compare portable, optimized and migrated implementations with the
   same inputs and weights. Retire `_torch_gcn.py` and `_torch_mlp.py` only as
   their coverage and performance checks pass. Log blockers against #19.
5. **Acceptance.** Run TensorFlow, JAX and Torch correctness suites and the
   phase 5 matrix through public Keras APIs. Proposed target: within 5% of
   `477ce2d` or faster on representative end-to-end medians. Repeat noisy or
   5–10% slower cases; resolve regressions above 10% before retiring a path.
   Review memory and compilation cost independently. Publish results and
   remaining exceptions in #19 and the parent issue before merge cleanup.

## Profiling ladder

| Step | Workload and comparison | What to isolate |
| --- | --- | --- |
| 1. Primitives ([#14][primitives]) | Start with `backend_ops.gather`, concat, segment sum/mean/max/min and empty-group variants, then graph pooling. Compare the facade with direct `keras.ops` on Torch, equivalent stock Torch ops, and PyG scatter/pooling where semantics match. | Python/Keras dispatch, index casts and copies, extra reductions and masking, kernel launches, allocation and memory traffic. |
| 2a. Simple layers ([#15][layers]) | Match `GraphIndep` against independent native Torch MLPs; compare a bare `SparseGCNConv` with PyG `GCNConv` and a semantically equivalent Torch reference. Turn on self-loops, normalization and other layer options one at a time. | Keras layer dispatch, edge preparation, projection order, gather/weighted reduction, and post-processing. Time rebuilding vs reusing topology separately. |
| 2b. Single GraphNet blocks ([#15][layers]) | Profile the simplest no-global `GraphNet`/`GNCellMLP` with sum, then mean/max/min and supported composites. Add global broadcasts and node/edge-to-global pooling individually before timing the full block. Use equivalent PyG `MessagePassing` or a labeled native Torch reference. | Edge gather/concat/MLP, receiver reduction, node MLP, global path, and the impact of extra aggregate channels on the downstream MLP. Compare tensor dict and `GraphTuple` separately; only time object-graph dispatch where supported. |
| 3. Complete models ([#16][models]) | Scale to `SparseGCN`/`GCNv2` and `GraphNetMPNN_MLP`/`GraphNetMLP`; vary depth, recurrence, and residuals one at a time. Then reproduce matched GCN and MPNN runs with the existing OGBG-MOLHIV suites. | Does the isolated cost explain end-to-end throughput? Keep batching, graph conversion, transfers, model, and optimizer costs distinct. Confirm which effects remain with static and variable graph shapes. |

## Measurement protocol

### Phase 4: public Keras API compilation ([#17](https://github.com/mylonasc/tf_gnns/issues/17))

1. Make layer `jit_compile=True` opt in to lazy, dynamic Torch compilation
   behind ordinary `layer(graph)`. Keras owns variables, build, hooks and
   serialization. Skip symbolic/meta calls and defer to an enclosing compiler.
2. Start with SparseGCNConv and SparseGCN, then GCNv2 and GraphNet/MPNN.
   Prefer one compiled region for the whole stack or recurrent loop.
3. Check changing sizes, gradients, optimizer updates, fit/evaluate/predict,
   callbacks, save/load and trainer-level JIT. Compare eager and compiled public
   calls against PyG on CPU/CUDA; report startup separately. Direct `.call()`
   is a diagnostic lower bound, not the acceptance benchmark.

### Controls

Phase 4 first run: `python -m benchmarks.torch_dynamic` with Torch backend,
RTX 4090 public `jit_compile=True` 251 µs (IQR 1.7) vs eager 282 and PyG
301; first compiled sweep 0.495 s, one captured graph, zero breaks. CPU
`--small`: 182 vs 196 and PyG 140 µs. Default eager remains useful on CPU.
`f59dc68` covers three GCN layers and both encoder/process stacks. Keep
independent decoders eager: AOTAutograd returned zeros for unused parameters
instead of None. After splitting the decoder, CUDA Inductor matched eager
outputs and parameter gradients for SparseGCN and recurrent MPNN across
32/64/128 nodes. Public API tests cover hooks, training, callbacks, save/load
and both trainer JIT settings via Dynamo. See the later MPNN and stateful
training results for follow-up measurements.

- Use a fresh process with `KERAS_BACKEND=torch`. Start with seeded synthetic
  graphs and prebuilt tensors. Measure CPU eager first, then CUDA eager. Cover
  small and larger workloads with different feature widths, graph sizes and
  batch sizes; add skewed degrees and isolated nodes. Record versions, commit,
  device, thread settings, shapes, seed, precision policy, and commands.
- Match weights, inputs, edge orientation, duplicate edges, self-loops,
  normalization, empty-group handling, output widths, and training mode.
  Compare matching index dtypes where possible and label any mandatory casts
  separately. Check outputs and gradients before timing. Do not report a
  different operation or an unsupported case as a slowdown.
- Separate inference, forward with autograd, backward, and optimizer step.
  Time repeated warmed-up runs without the profiler and report median/spread,
  absolute delta, and ratio against the matched baseline. Synchronize CUDA
  around elapsed-time windows; collect separate `torch.profiler` traces for CPU
  and CUDA time, counts, allocations, transfers and synchronization.
- After eager attribution, compare the same `torch.compile` scope for both
  implementations. Compare fixed shapes first, then real shape variation;
  report compilation/startup, graph breaks, recompiles, and steady state
  separately. Record PyG optional extensions used, if any.
- Use [the benchmark README](benchmarks/README.md) for the integration runs.
  Audit actual defaults, setup and timed boundaries in both GCN and MPNN
  runners before interpreting totals. The checked-in GCN snapshot is not a
  matched Keras-on-Torch vs PyG baseline.

## What to test once bottlenecks are measured

1. **Keras 3:** remove avoidable conversions/casts or intermediate tensors,
   reuse topology or counts when valid, and check existing Keras ops and
   compile-friendly composition. Preserve public behavior across backends.
2. **Stock Torch:** compare `index_select`, `index_add_`, `scatter_reduce_`,
   standard sparse operations where semantically valid, and `torch.compile` on
   the matched path. Isolate any Torch-only fast path and keep the portable
   fallback. Retest correctness and other supported backends before proposing
   changes.
3. **Decision:** rank remaining gaps by repeatability and contribution to
   representative model time. Only propose a custom kernel if a profiler-backed
   residual justifies the correctness, maintenance, and portability costs.

## Findings and exit criteria

### First measurement: eager CPU inference

The [primitive pilot][pilot] includes the script, raw timings and profiler
counts. Three fresh processes ran on one pinned CPU thread (i7-13700F;
Keras 3.14.1, Torch 2.12.0, PyG 2.8.1). All cases passed forward and input
gradient parity. These timings use float32 features and int64 input indices.

| Workload (nodes / edges / width) | Gather vs native Torch | Segment sum vs PyG | Segment mean vs PyG |
| --- | ---: | ---: | ---: |
| 64 / 256 / 32 | 50 vs 2.3 µs (22×) | 94 vs 6.7 µs (14×) | 249 vs 12.7 µs (20×) |
| 4096 / 32768 / 64 | 340 vs 239 µs (1.4×) | 17.13 vs 0.52 ms (33×) | 16.60 vs 0.60 ms (28×) |

Segment reductions are the first lead: direct Keras is also slower, and the
small mean trace shows two `scatter_reduce` calls plus index processing and
scalar reads where PyG uses two `scatter_add_` calls. Gather is a second lead:
the small facade trace shows two dtype copies and bounds handling beyond
native `index_select` on valid nonnegative indices. These are primitive-level
findings, not yet CUDA or model bottlenecks. GCN topology rebuilding remains
an unmeasured hypothesis.

### Matched layer baseline

`KERAS_BACKEND=torch python -m benchmarks.torch_components --steps 10` on
RTX 4090 (same software) and `CUDA_VISIBLE_DEVICES='' ... --steps 3` on CPU.
Large CUDA sum/mean: 184/482 µs vs PyG 11/29 µs; one normalized GCN: 1094
vs 169 µs inference and 1470 vs 325 µs forward+grad. CPU GCN: 13.32 vs
2.05 ms inference. Keras Torch expands IDs across features via repeat_interleave
and filters invalid IDs twice after expansion. Test stock Torch reductions
on unexpanded IDs. OGB runners time PyG batching and use different MPNNs
(NNConv vs GraphNet); do not treat them as matched model evidence.

### Primitive changes

Concrete Torch tensors now use native scatter/index operations with padding
rows for ignored IDs. Changing input IDs to int32 alone did not fix the gap.
First CPU large sum/mean inference: 540/599 µs vs 514/655 µs PyG. CUDA
mean dropped from 482 to 38 µs vs 27 µs PyG. Switched CUDA sum to an expanded
view plus scatter_add after observing higher index_add cost; remeasure with
GCN. Zero extrema need special care to avoid incorrect gradients from a zero
accumulator. [Full primitive update](https://github.com/mylonasc/tf_gnns/issues/14#issuecomment-7842833965).

### GCN

CPU cProfile on 100 small calls showed 2500 Keras symbolic checks; the main
cost was dispatch and repeated adjacency preparation. Concrete float32/64
Torch tensors now take a native path with implicit added diagonal. RTX 4090
large GCN inference/forward+grad: 210/343 µs vs PyG 149/286 (previously
1094/1470). CPU large inference fell to 1.79 ms; the PyG measurement varies
substantially with allocation state. `--compile --gcn-only --steps 15`
on CUDA triggered Dynamo's recompile limit in Keras `any_symbolic_tensors`;
large GCN took 260/455 µs vs 215/479, slower than eager for inference.

### GraphNet

`KERAS_BACKEND=torch python -m benchmarks.torch_graphnet --steps 10` compares
the no-global core with equivalent Torch linear layers and PyG mean scatter.
In 100 original calls, cProfile showed 1200 Keras layer dispatches and 5400
symbolic checks. The factory now uses live Keras parameters with native Torch
matmuls for ordinary float32 linear/ReLU chains, and skips conversion of graph
tensors already on the model device. RTX 4090 small/large one-core inference:
2447/2488 → 164/397 µs vs 129/383. Three recurrent steps plus Adam:
9325/9663 → 1812/2277 µs vs 1665/2158. Baseline was `53e4a61 --steps 4`.

### MOLHIV training

Plain `SparseGCN` can now share topology within a forward only and disable
the root transform for PyG parity. `KERAS_BACKEND=torch python -m
benchmarks.torch_molhiv dataset/ogbg_molhiv/raw --steps 40` (CPU: hide CUDA,
10 steps). Includes reverse edges, graph pooling, BCE, Adam and checks the
first update. CUDA 1/64/512 graphs: 816/819/839 µs vs PyG 950/941/957.
CPU 64 graphs: 1075 vs 1319 µs. CPU single graph inference remains slower
(205 vs 156 µs). Check repeated shapes, trainable edges and regression suite.

### Training correctness

Torch Keras builds a ParameterDict keyed by variable path. Repeated dense names
in update networks silently reduced a two-step recurrent GraphNetMPNN_MLP from
42 trainable variables to 7 optimizer parameters. Scoped update and stage
names restore 42/42 (56/56 for independent cores). Check Adam state for every
trainable variable; older Torch state dicts may lack the missing parameters.

### Validation and remaining work

- [Issue summary](https://github.com/mylonasc/tf_gnns/issues/13#issuecomment-7843064672).
  Benchmark entry points and timing boundaries are in `benchmarks/README.md`.
- CPU Torch tests (121 passed at `64bb8a4`) use `KERAS_BACKEND=torch CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1
  python -c 'import keras,pytest; raise SystemExit(pytest.main(["-q", "tests"]))'`.
  Import Keras first to avoid a native Triton crash during collection in this
  environment. TensorFlow targeted GCN, GraphNet and backend tests passed.
  JAX CPU GCN passed with `JAX_ENABLE_X64=1`; two backend-op tests pass
  TensorFlow EagerTensors directly to JAX and fail on `main` as well.
- No custom kernel proposed. The phase 5 matrix and phase 6 acceptance
  criteria above track remaining work before merge review.

### Global and composite baseline

`KERAS_BACKEND=torch python -m benchmarks.torch_globals --steps 4`, RTX 4090:
64 nodes, 32 channels: global mean 1259 vs 214 µs; mean_max_min_sum 2599 vs
343 µs. CPU `--steps 3`: 762 vs 120 and 1502 vs 194 µs. Tensor-valued
`n_graphs` misses the native path. Four-way pooling repeats bounds checking
four times, computes sums twice and produces infinite extrema for isolated
receivers. MPNN and full GraphNet stacks also ignore the requested core reducer.

Using the number of rows in global features avoids converting a scalar count
from device. Reusing the indices, sum and empty mask across composite reducers
reduced the same small CUDA global mean/four-way calls to 321/477 µs and CPU
to 212/287 µs. Large CUDA four-way global: 480 vs 419 µs PyG. Isolated groups
now return zeros. Core and global reducer overrides are honored; this changes
the expected MLP input width for formerly ignored composite choices.

### Dynamic shapes and small inputs

`KERAS_BACKEND=torch python -m benchmarks.torch_dynamic --check-grad`: CUDA
two-layer GCN rotating 64/195/1024/4096 nodes: eager PyG 300 µs, Keras 282,
compiled PyG 470, compiled Keras wrapper 330. The wrapper hits Dynamo tuple
identity checks. After ordinary build, direct `model.call` took 116 µs eager,
89 µs compiled (one graph, zero breaks); all input/kernel gradient checks
passed. CPU `--small`: eager PyG 160, Keras wrapper 200, prebuilt 56 eager,
42 compiled. These are prepared tensors; use the public wrapper for automatic
conversion and hooks. [Global profile](https://github.com/mylonasc/tf_gnns/issues/15#issuecomment-7844406120).

`torch_globals --mode mean_max_min_sum --compile --steps 15` on CUDA: large
full update 350 vs 333 µs inference and 1088 vs 1016 µs forward+grad. Small
forward+grad 919 vs 956 µs, within the timing spread. Eager global updates
and standalone reducers still have overhead. No custom kernel justified yet.
Validation at 3245e65: 127 Torch tests, 29 targeted TensorFlow tests, native
JAX CPU checks for all three composites including empty groups, and CUDA
output/gradient parity in both benchmark scripts passed.

### General MPNN training (#17)

- `ada697c` fixes explicit input-width constructors and zero-step recurrent
  stacks. Both now match lazy builds, including parameter registration.
- A node-only loss on independent global cores exposed another AOTAutograd
  zero-vs-None mismatch for the final global function. Keep the last independent
  update eager under autograd; verify node/edge objectives after priming Adam
  momentum. Multi-step shared cores can still compile the full loop.
- CUDA four-way global reductions produce gradients as large as 91k. Repeated
  eager runs alone failed pointwise 2e-4 tolerance on 9–55 entries. Relative
  gradient L2 discrepancy was 0.7–1.5e-6 eager/eager and 0.3–1.8e-6 eager/JIT.
- `KERAS_BACKEND=torch python -m benchmarks.torch_mpnn CASE --steps 8` on
  RTX 4090 checks strict unused-gradient parity and bounds CUDA composite
  rounding by max and L2 errors per weight tensor. At 2048 nodes eager/JIT
  Adam times (ms) were recurrent 3.36/2.72, independent 3.25/3.19 (within
  noise), global 7.38/6.07. First compiled passes took 1.2–3.0 s with caches
  present, and an edgeless input triggered specialization. 140 Torch tests
  passed on the MPNN revision; 27 targeted TensorFlow tests passed.

### Normalization and dropout

CPU `SparseGCN([8,4], dropout_rate=.25)` at 64 nodes / 256 edges, 100 eager
inference calls: BatchNorm 1015 → 194 µs, LayerNorm 789 → 185, neither 509 →
165. Use native normalization with Keras affine parameters and running moments
and skip inactive dropout. Public JIT inference matched individual Keras layers
on CUDA at 64 and 97 nodes (one graph and zero breaks per norm). 41 focused
Torch tests passed. Training with active dropout or BatchNorm retains Keras
state updates; see the training results below.

### Active BatchNorm and dropout training (#17)

Baseline `9ca8d2e`, `KERAS_BACKEND=torch python -m benchmarks.torch_stateful`
on RTX 4090 and one CPU thread. Default two 32-wide layers, 25% dropout,
4 edges/node and Adam. Reuse the topology and apply native unseeded dropout
between layers. Use Keras population moments and variable assignments for
running statistics; frozen BatchNorm always uses stored moments.

| Device / nodes | Eager before → after (ms) | JIT before → after (ms) |
| --- | ---: | ---: |
| CUDA / 64 | 2.59 → 1.35 | 4.16 → 0.88 |
| CUDA / 2048 | 2.62 → 1.23 | 4.09 → 0.88 |
| CPU / 64 | 1.97 → 0.89 | 3.37 → 0.75 |
| CPU / 2048 | 3.63 → 2.46 | 6.20 → 2.33 |

11 graphs / 37 breaks became 1 / 0 on both devices. First JIT step took
2.44 s CUDA and 4.76 s CPU with local compiler caches. CUDA Inductor output,
gradients and running stats checked against Keras with dropout off; with it
on, checked finite gradients, stochastic training and deterministic inference.
Residual stacks, seeded/structured masks and hooked layers retain fallbacks.

Record each result with workload, baseline and parity check, latency/spread,
profiler evidence, interpretation, and issue link. Mark unmeasured cases as such.
Close with a ranked bottleneck table and a recommendation (including negative
results), linked to reproducible traces/commands in GitHub. Once ready to merge,
archive this log in the issues and remove this file and the temporary `AGENTS.md`
block in a cleanup commit on `torch-perfopt`.

[epic]: https://github.com/mylonasc/tf_gnns/issues/13
[primitives]: https://github.com/mylonasc/tf_gnns/issues/14
[layers]: https://github.com/mylonasc/tf_gnns/issues/15
[models]: https://github.com/mylonasc/tf_gnns/issues/16
[pilot]: https://github.com/mylonasc/tf_gnns/issues/14#issuecomment-7842465011
