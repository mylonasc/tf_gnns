# OGBG-MOLHIV Benchmark Suites

## Matched Torch backend comparisons

After installing the `bench` group, run from the repository root:

```bash
export KERAS_BACKEND=torch
python -m benchmarks.torch_components --steps 20
python -m benchmarks.torch_architectures --steps 15
python -m benchmarks.torch_architectures --reductions --jit
python -m benchmarks.torch_graphnet --steps 10
python -m benchmarks.torch_mpnn recurrent --steps 8
python -m benchmarks.torch_mpnn independent --steps 8
python -m benchmarks.torch_mpnn global --steps 8
python -m benchmarks.torch_globals --steps 10
python -m benchmarks.torch_dynamic --check-grad
python -m benchmarks.torch_stateful --norm batch --rate 0.25
python -m benchmarks.torch_molhiv dataset/ogbg_molhiv/raw --steps 40
python -m benchmarks.torch_molhiv_mpnn dataset/ogbg_molhiv/raw --steps 8
```

Set `CUDA_VISIBLE_DEVICES=''` before Python starts for CPU. The architecture
sweep checks finite outputs and gradients on seeded synthetic graphs. Use
`--case weighted projection v2` to narrow the cases. `--reductions` compares
Keras segment sum, additive scatter update and the optimized facade, checking
outputs and gradients for valid IDs with duplicates. Omit `--jit` for eager.
`torch_components` uses native Torch references for gather/concat and PyG for
scatter and GCN. Add `--compile --gcn-only` for a separate compilation trial.
`torch_graphnet` uses matching Torch MLPs and PyG scatter; its three-step
training measurement includes Adam. The MOLHIV script reads the original OGB
CSV files, adds reverse edges and checks the first optimizer update. It uses
`SparseGCN([64, 64], batchnorm=False, use_root_transform=False)` to match
vanilla PyG GCN. Both use the same graph pooling, head, loss and optimizer.

Times are median (IQR) microseconds over seven warmed-up windows on preloaded
fixed batches, with CUDA synchronization at window boundaries. These measure
steady-state model cost. The older multi-framework runners below include
PyG batch construction in the timed step and the MPNN runner compares
different architectures (NNConv and GraphNet).

### Cross-framework compiled GPU training (OGBG-MOLHIV)

Matched preloaded 64-graph (`N=1586, E=6830`) and 512-graph (`N=12858, E=55196`)
training steps (forward + backward + Adam) on RTX 4090 (Keras 3.14.1, JAX 0.10.1,
TensorFlow 2.21.0, PyTorch 2.12.0, PyG 2.8.1), using the same 2×64 vanilla GCN
(`SparseGCN`) and 3-step recurrent residual encode-process-decode MPNN
(`GraphNetMPNN_MLP`, width 32, real bond features) as `torch_molhiv.py` and
`torch_molhiv_mpnn.py`:

| Framework / Backend | Compilation mode | GCN (64) | GCN (512) | MPNN (64) | MPNN (512) |
| --- | --- | ---: | ---: | ---: | ---: |
| `tf_gnns` (JAX) | `jax.jit` (whole-step XLA GPU) | **62.6 µs** | **106.9 µs** | **0.54 ms** | 1.03 ms |
| `tf_gnns` (TensorFlow) | `@tf.function(jit_compile=True)` (whole-step XLA GPU) | 133.4 µs | 108.2 µs | 0.73 ms | **0.97 ms** |
| `tf_gnns` (PyTorch) | `torch.compile(mode="reduce-overhead")` (full-step CUDA graphs) | 876 µs | 802 µs | 1.20 ms | 1.24 ms |
| `tf_gnns` (PyTorch) | Eager (GCN) / public layer `jit_compile=True` (MPNN) | 819 µs | 839 µs | 2.60 ms | 2.80 ms |
| PyG / Torch+PyG ref | PyG eager (GCN) / `torch.compile` model-only (MPNN) | 941 µs | 957 µs | 2.29 ms | 2.93 ms |

Whole-step XLA GPU compilation (`jax.jit` on JAX or `@tf.function(jit_compile=True)`
on TensorFlow) is the fastest way to train GraphNets/MPNNs and GCNs overall,
fusing message passing, MLPs, and Adam into a single compiled GPU execution.
Within PyTorch, full-step `torch.compile(mode="reduce-overhead")` (CUDA graphs)
cuts `tf_gnns` MPNN training to 1.20–1.24 ms/step.

### Performance measurement matrix

Environment for the recorded results below: RTX 4090 and Intel Core
i7-13700F (CPU runs pinned to one thread), Python 3.11, Keras 3.14.1,
Torch 2.12.0 and PyG 2.8.1. Unless stated otherwise, times are warmed-up
steady-state medians on prebuilt tensors with CUDA synchronization around
timing windows; compilation/startup is excluded. Ratios above 1.00 mean
`tf_gnns` is slower than the reference in the same row. Reproduce with the
commands at the top of this file.

| Workload | Mode / device | tf_gnns | Reference | Ratio | Verdict |
| --- | --- | ---: | ---: | ---: | --- |
| MOLHIV GCN training, 64 graphs (2×64, pooling+BCE+Adam) | eager, CUDA | 819 µs/step | PyG 941 µs/step | 0.87 | Faster |
| MOLHIV GCN training, 512 graphs | eager, CUDA | 839 µs/step | PyG 957 µs/step | 0.88 | Faster |
| MOLHIV GCN training, 64 graphs | eager, CPU (1 thread) | 1075 µs/step | PyG 1319 µs/step | 0.82 | Faster |
| MOLHIV GCN inference, 1 graph | eager, CPU (1 thread) | 205 µs | PyG 156 µs | 1.31 | Slower |
| MOLHIV MPNN training, 64 graphs (3 recurrent residual steps, joint node+edge heads, BCE+Adam) | eager, CUDA | 3.15 ms/step | Torch MLPs + PyG scatter 2.62 ms/step | 1.20 | Slower (accepted) |
| MOLHIV MPNN training, 64 graphs | public JIT, CUDA | 2.60 ms/step | compiled reference 2.29 ms/step | 1.14 | Slower (accepted) |
| MOLHIV MPNN training, 512 graphs | public JIT, CUDA | 2.80 ms/step | compiled reference 2.93 ms/step | 0.96 | Parity / faster (within spread) |
| MOLHIV MPNN training, 64 graphs | eager, CPU (1 thread) | 7.37 ms/step | reference 6.75 ms/step | 1.09 | Slightly slower |
| Dynamic two-layer GCN inference, rotating 64/195/1024/4096 nodes | eager, CUDA | 282 µs | PyG 300 µs | 0.94 | Faster |
| Dynamic two-layer GCN inference, rotating sizes | public JIT, CUDA | 251 µs | PyG eager 300 µs | 0.84 | Faster (1 graph, 0 breaks) |
| Dynamic GCN inference, 64 nodes only | eager, CPU (1 thread) | 200 µs | PyG 160 µs | 1.25 | Slower |
| GraphNet one mean core, 4096 nodes / 32768 edges / width 64 | eager inference, CUDA | 397 µs | Torch MLPs + PyG scatter 383 µs | 1.04 | Parity |
| GraphNet three recurrent steps + Adam, large graph | eager, CUDA | 2277 µs/step | reference 2158 µs/step | 1.05 | Parity |
| Full global GraphNet, four-way aggregation, large graph | compiled, CUDA | 350 µs inference; 1088 µs fwd+grad | reference 333 µs; 1016 µs | 1.05 / 1.07 | Near parity |
| Segment sum, 4096 / 32768 / 64 | eager, CUDA | 17 µs | PyG 11 µs | 1.55 | Slower (was 184 µs before optimization) |
| Segment mean, 4096 / 32768 / 64 | eager, CUDA | 34 µs | PyG 27 µs | 1.26 | Slower (was 482 µs) |
| Segment sum, 4096 / 32768 / 64 | eager, CPU (1 thread) | 543 µs | PyG ≈520–538 µs | ≈1.01 | Parity |
| Stateful SparseGCN training, BatchNorm + 25% dropout, 2048 nodes | public JIT, CUDA | 0.88 ms/step | before optimization 4.09 ms/step | 0.22 vs before | 1 graph, 0 breaks (was 11/37) |
| Stateful SparseGCN training, BatchNorm + 25% dropout, 2048 nodes | public JIT, CPU (1 thread) | 2.33 ms/step | before optimization 6.20 ms/step | 0.38 vs before | 1 graph, 0 breaks |
| Mixed-precision MPNN, FP16, uniform graph | eager, CUDA | 1.14 ms inference; 3.24 ms fwd+grad | before fix 9.43 ms; 12.20 ms | 0.12 / 0.27 vs before | FP32 accumulation path restored |
| Mixed-precision GCN, FP16, uniform graph | eager, CUDA | 350 µs inference; 748 µs fwd+grad | before fix 738 µs; 1255 µs | 0.47 / 0.60 vs before | Hub saturation fixed |

Representation costs on CPU (single thread, 64 nodes / 256 edges / width 32,
matching outputs): prepared tensor dict 151 µs, `GraphTuple` evaluation
150 µs after sharing the tensor-dict evaluator (was 2201 µs), and object
`Graph` evaluation 7556 µs (was 10369 µs). Full tuple conversion alone costs
about 1 ms, so repeated workloads should reuse prepared tensor dicts. First
compiled sweeps take roughly 0.35–3 s depending on workload and local compiler
cache; they are not included in the steady-state medians above.

### General message-passing training

`torch_molhiv_mpnn` compares the public MPNN with equivalent Torch linear
layers and PyG scatter, using the original atom and bond features. The default
uses three recurrent residual mean updates. Vary `--independent`, `--no-residual`
and `--jit` separately. Both sides use the same initial parameters, joint
node/edge readout, BCE and Adam; initial logits and gradients are checked.
`--jit` compiles the reference network dynamically and uses layer-level JIT
in Keras. Pooling, loss and optimizer remain outside the compiled regions.

`torch_mpnn` compares eager and compiled Keras calls with the same weights on
three uneven graphs. It covers shared mean, independent sum and independent
global four-way aggregation. Checks include node-only, edge-only and joint
objectives, isolated nodes, non-contiguous features and an edgeless batch.
The timed workload trains all outputs with Adam. First forward/backward times
include any shape specialization, including the transition to zero edges.
For partial objectives, unused parameters must have absent gradients: a zero
gradient would let Adam update them from momentum.
For the global CUDA stress case the sum channel amplifies reduction-order
roundoff. Check both maximum and L2 gradient error per parameter tensor against
`2e-4 + 5e-5 * reference_norm` (using the corresponding norm). Forward checks
and other gradients use elementwise absolute and relative tolerances of `2e-4`.

Known limitation (accepted for the first merge): at small batch sizes such as
64 MOLHIV graphs, public MPNN training remains roughly 15–20% slower eager and
about 14% slower compiled than the matched Torch MLPs + PyG scatter reference,
mainly from CPU dispatch/launch overhead and the eager decoder. The decoder
is kept outside AOTAutograd during training so unused output-head parameters
receive absent (`None`) gradients rather than materialized zeros. Revisit if
Keras/Torch compilation gains reliable unused-parameter gradient semantics, or
if whole-network compiled MPNNs become dominant. Larger batches are at parity
in the current benchmarks (512 graphs compiled: 2.80 vs 2.93 ms).

### Torch compilation through the Keras layer API

Set `KERAS_BACKEND=torch` before importing Keras. Compilation is opt-in:

```python
from tf_gnns.models.gcn import SparseGCN

layer = SparseGCN([32, 32], batchnorm=False, jit_compile=True)
output = layer(graph)
```

`SparseGCNConv`, `SparseGCN`, `GCNv2`, `GraphNetMLP` and `GraphNetMPNN_MLP`
accept this flag. The first concrete call builds eagerly; the next starts
dynamic compilation. Keras manages weights and input conversion. The GraphNet
encoder and process loop compile together; independent output heads stay eager
to preserve unused gradients. Compilation has a startup cost and may specialize
on training mode, device or dtype. Use `jit_compile=False` for short jobs.

The separate Keras `model.compile(jit_compile=True)` option controls trainer
compilation. The layer defers to an active Torch compiler. To isolate layer
compilation in `fit`, set the trainer option to `False`. In `torch_dynamic`,
compare the `public-jit` row with eager `tf_gnns`; `prebuilt` is diagnostic.

`torch_stateful` measures two-layer `SparseGCN` training with Adam. Select
`--norm batch`, `--norm layer` or `--norm none` and set dropout with `--rate`.
The first step is reported separately. Graph and break counts are cumulative
within each execution mode. The default unseeded dropout uses Torch random
masks, which can differ between eager and compiled runs. BatchNorm updates
Keras moving statistics with population variance, including singleton batches.

### Global updates and dynamic shapes

`torch_globals` measures receiver aggregation alone and in a full edge, node,
and global update. Use `--mode mean_max_min_sum --compile` to isolate compiled
four-way pooling. All three reducers default to the selected aggregation.
`node_to_global_aggr_fn` and `edge_to_global_aggr_fn` can override the respective
global paths. Empty groups contribute zeros. Correctly honoring a composite
choice in an older configuration that silently used mean changes MLP input
widths; check weight shapes when loading an older checkpoint.

`torch_dynamic` rotates four graph sizes (`--small` repeats only the smallest).
It reports the first sweep separately from warmed-up inference. The first
sweep depends on the local compiler cache. `--check-grad` also compares compiled
input and kernel gradients to eager PyG. For a plain Torch-backed `SparseGCN`
with prepared tensors you can avoid repeated Keras argument handling:

```python
model = SparseGCN([32, 32], batchnorm=False, use_root_transform=False)
model(graph)  # Build once using the normal Keras entry point.
run = torch.compile(model.call, dynamic=True, fullgraph=True)
nodes = run(graph)["nodes"]
```

Here `graph` is a dict of device-resident Torch tensors (`nodes` in float32,
`senders` and `receivers` in int64). Direct `call` bypasses Keras input
conversion, automatic casting and outer layer hooks. Use `model(graph)` when
these are required. For short jobs compare `model.call(graph)` eagerly first;
compilation takes time to amortize.

## Multi-framework runs

These suites benchmark matched training-step performance across:

- `tf_gnns` (Keras multi-backend paths)
- PyG (`torch_geometric`)
- DGL (`dgl`)

Default metric is average wall-clock time for 100 gradient steps.

The results table includes:
- `framework`
- `mode` (eager/compile variants)
- `device` (`cpu` or `cuda`/`gpu`)
- `feature_dtype`, `index_dtype`, `param_dtype`
- `avg_step_ms`, `std_step_ms`, `steps_per_sec`

## Setup

```bash
uv sync --group dev --group bench
```

If your system needs CUDA-specific wheels, install framework packages according
to your platform guidance before running this suite.

### DGL install (manual)

`dgl` is intentionally not pinned in `bench` dependencies because wheel
availability varies by OS, Python, CUDA, and PyTorch build.
Install DGL manually from the official wheel index matching your setup, for
example:

```bash
uv pip install dgl -f https://data.dgl.ai/wheels/torch-2.3/repo.html
```

For CPU-only installs, use the CPU wheel index from DGL docs.

## Run (GCN)

```bash
uv run python benchmarks/ogbg_molhiv/run_suite.py --steps 100 --warmup 20 --batch-size 64 --sample-mode single --tfgnns-backends tensorflow,torch,jax --tfgnns-modes eager,compiled --feature-dtype float32 --index-dtype int32
```

Results are written to `benchmarks/results/ogbg_molhiv_results.csv`.

## Run (MPNN/GraphNet)

```bash
uv run python benchmarks/ogbg_molhiv_mpnn/run_suite.py --steps 100 --warmup 20 --batch-size 64 --sample-mode single --tfgnns-backends tensorflow,torch,jax --tfgnns-modes eager,compiled --feature-dtype float32 --index-dtype auto
```

Results are written to `benchmarks/results/ogbg_molhiv_mpnn_results.csv`.

## Notes on parity

- Benchmarks use node features only (edge features are ignored) for strict
  vanilla GCN parity.
- All frameworks run the same high-level architecture:
  `GCN -> ReLU -> GCN -> ReLU -> GlobalMeanPool -> Linear`.
- The suite validates dataset conversion consistency before timing.
- For fair compile comparisons, prefer `--sample-mode single` to avoid
  shape-driven retracing/recompilation noise.
- Compare rows with the same `device` type. If DGL mode ends with
  `_dgl_cpu_build`, that row is CPU-only and should not be compared to GPU rows.
- The MPNN suite uses edge features in all frameworks. The GCN suite ignores edge
  features for strict vanilla GCN parity.
- The `GraphNetMPNN_MLP` path accepts `tensorflow,torch,jax` backend selections.
- If a backend/mode pair fails at runtime, the suite logs the subprocess error
  and continues with other frameworks.
- DGL benchmarks are disabled by default in both suites. Pass `--include-dgl`
  to enable DGL runs.
