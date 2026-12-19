# `tf_gnns` - A Hackable GraphNets library
![alt-img](https://raw.githubusercontent.com/mylonasc/tf_gnns/main/docs/figures/tfgnns_logo2.png)

**Documentation:** https://mylonasc.github.io/tf_gnns/

A library for easy construction of message-passing networks in Keras 3.

It is largely inspired by this [DeepMind paper](https://arxiv.org/abs/1806.01261) and the corresponding open-source library ([original graph_nets library](https://github.com/deepmind/graph_nets)).
In addition it contains baseline tested implementations for GCNs.

The `tf_gnns` library is backend-agnostic through Keras 3. TensorFlow,
PyTorch, and JAX backends are tested in CI for core tensor operations and
high-level MPNN/GCN smoke tests. The TensorFlow compatibility matrix currently
covers TensorFlow 2.17 through 2.21, and the Torch backend smoke matrix covers
Torch 2.10, 2.11, and 2.12 CPU wheels.

### Initial motivation
This library was initially implemented for GraphNet-style MPNNs and all the other related architectures that can be seen as special cases of Graphnets. 

The `tf_gnns` computations are structured to make them amenable to backend graph compilers such as XLA for TensorFlow/JAX, and `torch.compile` on PyTorch (via opt-in `jit_compile=True` on GCN and GraphNet layers).

`tf_gnns` is built to support arbitrary node/edge/global attributes and update functions. 

### Philosophy and performance

This `tf_gnns` framework explicitly avoids containing custom low-level kernels, as framework operations are often more maintainable and well performing.

The `tf_gnns` computations are formed in a way that allow the graph compilers to create optimized GPU code, that can be reasonably expected to perform as good as the underlying keras-compiled code allows.
Often this is close to the limits of the capabilities of the accelerators. 

The framework takes advantage of graph compilation across backends (XLA on TensorFlow/JAX, and opt-in `torch.compile` via `jit_compile=True` on PyTorch) for creating fused networks. On the Torch backend, matched benchmarks reach parity with or outperform PyTorch Geometric on batched GCN, dynamic-shape GCN, and large GraphNet/MPNN workloads (see `benchmarks/README.md` for the full measurement matrix and caveats).

A set of utility functions for MLP construction with Keras is also provided (i.e., handling input/output sizes for valid networks), replacing Sonnet.

## TensorFlow compatibility and test status

[![Tests](https://github.com/mylonasc/tf_gnns/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/mylonasc/tf_gnns/actions/workflows/tests.yml)
[![Coverage](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/mylonasc/tf_gnns/main/docs/shields/coverage.json)](https://github.com/mylonasc/tf_gnns/blob/main/docs/shields/coverage.json)
[![Docs](https://github.com/mylonasc/tf_gnns/actions/workflows/docs-pages.yml/badge.svg?branch=main)](https://mylonasc.github.io/tf_gnns/)

| TensorFlow | TensorFlow Probability | Status |
|-----|-----|-----|
| 2.17.x | 0.24.x | <img alt="TF 2.17 TFP 0.24" src="https://img.shields.io/github/actions/workflow/status/mylonasc/tf_gnns/tests.yml?branch=main&job=test-tf217&label=TF%202.17%20%7C%20TFP%200.24"> |
| 2.18.x | 0.25.x | <img alt="TF 2.18 TFP 0.25" src="https://img.shields.io/github/actions/workflow/status/mylonasc/tf_gnns/tests.yml?branch=main&job=test-tf218&label=TF%202.18%20%7C%20TFP%200.25"> |
| 2.19.x | 0.25.x | <img alt="TF 2.19 TFP 0.25" src="https://img.shields.io/github/actions/workflow/status/mylonasc/tf_gnns/tests.yml?branch=main&job=test-tf219&label=TF%202.19%20%7C%20TFP%200.25"> |
| 2.20.x | 0.25.x | <img alt="TF 2.20 TFP 0.25" src="https://img.shields.io/github/actions/workflow/status/mylonasc/tf_gnns/tests.yml?branch=main&job=test-tf220&label=TF%202.20%20%7C%20TFP%200.25"> |
| 2.21.x | 0.25.x | <img alt="TF 2.21 TFP 0.25" src="https://img.shields.io/github/actions/workflow/status/mylonasc/tf_gnns/tests.yml?branch=main&job=test-tf221&label=TF%202.21%20%7C%20TFP%200.25"> |

The matrix above is validated by `scripts/run_tf_matrix_tests.sh` and in CI (`.github/workflows/tests.yml`).

## Installing `tf_gnns`
---
**NOTE**

The current tested matrix is TensorFlow `2.17` through `2.21` with the matching TensorFlow Probability versions shown above.

---

Install with `uv` (recommended):
```
uv sync
```

Or install with `pip`:
```
# optional - recommended:
# pip install tensorflow==2.15 
# pip install tensorflow_probability==0.22
pip install tf_gnns
```

Run tests:
```
uv sync --group dev
uv run pytest -v
```

Run tests with coverage and update badge payload:
```
scripts/run_coverage.sh
```

Run compatibility tests across TensorFlow versions:
```
scripts/run_tf_matrix_tests.sh 2.17 2.18 2.19 2.20 2.21
```

## Execution and compilation

`tf_gnns` execution paths are eager by default so they can remain backend-portable with Keras 3.
If you are using the TensorFlow backend and want graph compilation, compile at the application level:

```python
import tensorflow as tf
from tf_gnns.models.graphnet import GraphNetMLP

model = GraphNetMLP(units=32, core_steps=2)

@tf.function
def train_step(graph_tensor_dict):
    with tf.GradientTape() as tape:
        out = model(graph_tensor_dict)
        loss = tf.reduce_mean(out["nodes"])  # example loss
    grads = tape.gradient(loss, model.trainable_variables)
    return loss, grads
```

This keeps library internals backend-agnostic while still allowing TensorFlow users to optimize execution.

On the PyTorch backend (`KERAS_BACKEND=torch`), opt-in layer-level compilation is available via `jit_compile=True` on `SparseGCNConv`, `SparseGCN`, `GCNv2`, `GraphNetMLP`, and `GraphNetMPNN_MLP`:

```python
from tf_gnns.models.gcn import SparseGCN

model = SparseGCN(hidden_units=[64, 64], jit_compile=True)
out = model(graph_tensor_dict)
```

See `benchmarks/README.md` for Torch compilation details, dynamic-shape notes, and benchmark reproduction commands.

### Backend support note

`tf_gnns` targets Keras 3 backend portability. The main CI matrix validates:

- TensorFlow backend across TensorFlow 2.17, 2.18, 2.19, 2.20, and 2.21.
- Torch backend smoke tests across Torch 2.10, 2.11, and 2.12 CPU wheels.
- JAX execution through backend-agnostic smoke tests when JAX is available.

For Torch, the CI job installs the selected CPU Torch wheel last and runs with
`uv run --no-sync` so the version under test is not replaced by uv's lockfile
sync. GPU-enabled Torch/Triton stacks can be more fragile because Keras, Torch,
TensorFlow, and JAX may pull different CUDA dependency versions.

Recommended Torch CPU smoke setup:

```bash
pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.12.0"
KERAS_BACKEND=torch pytest -q tests/test_torch_backend_runtime.py tests/test_notebook_torch_backend_flow.py
```

If you are using a GPU Torch/Triton combo and hit import-time crashes in
`triton` / `torch._dynamo`, first reproduce with CPU wheels or isolate the
backend in a clean environment.

Build the Docker test image for a specific TensorFlow version:
```
docker build --build-arg TENSORFLOW_VERSION=2.17 -t tf-gnns:test .
```

## Use through Docker

You can build a Docker image that uses `tf_gnns` with the following command, based on Ubuntu 22:

```
docker build . -t tf_gnns_215 --network host  --build-arg TENSORFLOW_VERSION=2.15
```

The container implements some logic to sort out the necessary dependencies. Namely, 
 * Numpy 1.x is required for tf <= 2.14
 * Keras 2 support needs to be enabled for tf >= 2.16
 * The `tensorflow_probability` version is selected through a mapping given the tensorflow version.


# Examples

## `tf_gnns` basics
You can inspect some basic functionality in the following Colab notebook:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mylonasc/tf_gnns/blob/main/notebooks/01_tf_gnn_basics.ipynb)


## List sorting example
(Example from the original `deepmind/graph_nets` library)
If you are familiar with the original `graph_nets` library, this example will help you understand how you can transition to `tf_gnns`.

Sort a list of elements.
This notebook and the accompanying code demonstrates how to use the Graph Nets library to learn to sort a list of elements.

A list of elements is treated as a fully connected graph between the elements. 
The network is trained to label the start node, and which (directed) edges correspond to the links to the next largest element, for each node.

After training, prediction ability is tested by comparing output to true sorted lists. Then the network's ability to generalize is tested by using it to sort larger lists.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mylonasc/tf_gnns/blob/main/notebooks/02_list_sorting.ipynb)

## Protein-Protein Interaction example
This example shows how to adapt `torch_geometric` (aka PyG) inputs to `tf_gnns` inputs.
The notebook can be run end-to-end in Google Colab, and out of the box it gives a test-set F1 score that is competitive with SOTA.
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mylonasc/tf_gnns/blob/main/notebooks/03_ProteinProteinInteraction_MPNN.ipynb)

## Keras 3 + Torch backend example
This example demonstrates using the higher-level GraphNet constructs with Keras 3 configured for the PyTorch backend.
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mylonasc/tf_gnns/blob/main/notebooks/04_keras3_torch_backend_graphnet.ipynb)

## GCN models
`tf_gnns` includes sparse GCN implementations for node-classification workloads:

- `SparseGCNConv`: low-level sparse graph convolution layer.
- `SparseGCN`: stacked sparse GCN model.
- `GCNv2`: tunedGNN-style high-level GCN stack with residual paths, normalization, and configurable dropout.

See the OGBN-Arxiv examples:

- `notebooks/06_gcn_ogbn_arxiv_tfgnns.ipynb` (tf_gnns GCN training workflow, including tunedGNN-style configuration)

## Performance

Across Keras 3 backends, `tf_gnns` uses a single backend-agnostic model implementation with no custom CUDA/Triton kernels. On PyTorch, it matches or outperforms PyTorch Geometric on batched GCNs, dynamic-shape GCNs, stateful BatchNorm/dropout GCNs, and large GraphNet/MPNN workloads; remaining gaps are limited to small-batch MPNNs and tiny single-graph CPU eager calls.

**Fastest way to run GraphNets/MPNNs & GCNs (regardless of framework):** whole-step XLA GPU compilation via `tf_gnns` on **JAX (`jax.jit`)** or **TensorFlow (`@tf.function(jit_compile=True)`)** achieves the lowest step times (**63–108 µs/step** for MOLHIV GCNs; **0.54–1.03 ms/step** for 3-step recurrent encode-process-decode MPNNs), fusing message passing, MLPs, and Adam into a single compiled GPU execution. Within PyTorch, full-step **`torch.compile(mode="reduce-overhead")`** (CUDA graphs) cuts `tf_gnns` MPNN training to **1.20–1.24 ms/step**.

<details>
<summary>Cross-framework compiled GPU training benchmarks (GCN &amp; Encode-Process-Decode MPNN)</summary>

Matched OGBG-MOLHIV training steps (forward + backward + Adam, steady-state median on RTX 4090, Keras 3.14.1, JAX 0.10.1, TensorFlow 2.21.0, PyTorch 2.12.0, PyG 2.8.1; preloaded 64- and 512-graph batches, compilation startup excluded):

| Framework / Backend | Compilation mode | GCN (64 graphs) | GCN (512 graphs) | Encode-Process-Decode MPNN (64 graphs) | Encode-Process-Decode MPNN (512 graphs) |
| --- | --- | ---: | ---: | ---: | ---: |
| `tf_gnns` (JAX) | `jax.jit` (whole-step XLA GPU) | **62.6 µs** | **106.9 µs** | **0.54 ms** | 1.03 ms |
| `tf_gnns` (TensorFlow) | `@tf.function(jit_compile=True)` (whole-step XLA GPU) | 133.4 µs | 108.2 µs | 0.73 ms | **0.97 ms** |
| `tf_gnns` (PyTorch) | `torch.compile(mode="reduce-overhead")` (full-step CUDA graphs) | 876 µs | 802 µs | 1.20 ms | 1.24 ms |
| `tf_gnns` (PyTorch) | Eager (GCN) / public layer `jit_compile=True` (MPNN) | 819 µs | 839 µs | 2.60 ms | 2.80 ms |
| PyG / Torch+PyG ref | PyG eager (GCN) / `torch.compile` model-only (MPNN) | 941 µs | 957 µs | 2.29 ms | 2.93 ms |

*Workloads:* 2×64 vanilla GCN (`SparseGCN`, pooling + linear + BCE + Adam) and 3-step recurrent residual encode-process-decode MPNN (`GraphNetMPNN_MLP`, width 32, real bond features, joint node/edge readout + BCE + Adam). Note that XLA and Torch CUDA-graph rows compile the full training step (including Adam), whereas the layer-JIT and PyG reference rows keep loss/optimizer outside compiled regions.

</details>

<details>
<summary>PyTorch vs PyG parity breakdown &amp; caveats</summary>

Steady-state medians on RTX 4090 / i7-13700F (1-thread CPU), same environment as above (full matrix and reproduction commands in `benchmarks/README.md`):

| Workload | Mode / device | `tf_gnns` | Reference | Ratio |
| --- | --- | ---: | ---: | ---: |
| MOLHIV GCN training (64 / 512 graphs) | eager, CUDA | 819 / 839 µs | PyG 941 / 957 µs | 0.87–0.88× (faster) |
| MOLHIV GCN training (64 graphs) | eager, CPU | 1075 µs | PyG 1319 µs | 0.82× (faster) |
| Dynamic 2-layer GCN (rotating 64–4096 nodes) | public JIT, CUDA | 251 µs | PyG eager 300 µs | 0.84× (1 graph, 0 breaks) |
| Stateful `SparseGCN` (BN + 25% dropout, 2048 nodes) | public JIT, CUDA | 0.88 ms/step | pre-opt 4.09 ms/step | 0.22× (1 graph, 0 breaks) |
| Large GraphNet (3 recurrent steps + Adam, 4096/32768) | eager, CUDA | 2.28 ms/step | Torch+PyG 2.16 ms/step | 1.05× (parity) |
| Full global GraphNet (4-way agg, large graph) | compiled, CUDA | 350 µs infer | Torch+PyG 333 µs | 1.05× (near parity) |
| MOLHIV MPNN training (512 graphs) | public JIT, CUDA | 2.80 ms/step | compiled ref 2.93 ms/step | 0.96× (parity/faster) |
| MOLHIV MPNN training (64 graphs) | eager / public JIT, CUDA | 3.15 / 2.60 ms | ref 2.62 / 2.29 ms | 1.20 / 1.14× (small-batch gap) |
| Single-graph MOLHIV GCN inference (1 graph) | eager, CPU | 205 µs | PyG 156 µs | 1.31× (tiny-graph dispatch) |

*Caveats:* Small-batch MPNN overhead (~14% compiled / ~20% eager at 64 graphs) comes from CPU dispatch and keeping the decoder eager during training so unused output heads receive `None` gradients under partial losses; reuse prepared tensor dicts (~151 µs) or `GraphTuple` (~150 µs) rather than object `Graph` (~7.6 ms) in hot loops.

</details>

# Publications using `tf_gnns`
The library has been used so far in the following publications:

\[1\] [Bayesian graph neural networks for strain-based crack localization](https://arxiv.org/abs/2012.06791) 

\[2\] [Remaining Useful Life Estimation Under Uncertainty with Causal GraphNets](https://arxiv.org/abs/2011.11740)

\[3\] [Relational VAE: A Continuous Latent Variable Model for Graph Structured Data](https://arxiv.org/abs/2106.16049)
