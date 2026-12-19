Performance and Benchmarks
==========================

``tf_gnns`` maintains one backend-agnostic implementation per GNN algorithm
across Keras 3 backends (TensorFlow, PyTorch, and JAX), without custom CUDA or
Triton kernels. On the PyTorch backend, narrow stock-Torch indexed, dense, and
normalization primitives (``tf_gnns.backend_ops``, ``tf_gnns._primitives``,
``tf_gnns._mlp``) and opt-in layer-level compilation
(``tf_gnns.models._compile``) remove Keras-Torch dispatch and index-expansion
overhead while keeping all layers, weights, hooks, serialization, and trainer
semantics Keras-owned.

Compilation Across Backends
---------------------------

Execution is eager by default across all backends.

- **TensorFlow:** wrap training or inference steps at the application level
  with ``@tf.function`` (avoiding ``jit_compile=True`` if a specific op does
  not support GPU XLA).
- **PyTorch (``KERAS_BACKEND=torch``):** enable opt-in layer-level
  ``torch.compile`` via ``jit_compile=True`` on ``SparseGCNConv``,
  ``SparseGCN``, ``GCNv2``, ``GraphNetMLP``, and ``GraphNetMPNN_MLP``. Layers
  keep standard ``layer(graph)`` calls and compile dynamic shapes and stateful
  BatchNorm/dropout stacks into a single Dynamo graph with zero graph breaks.
- **JAX (``KERAS_BACKEND=jax``):** trace and compile functions with
  ``jax.jit`` using prepared tensor dictionaries (including global attributes).

.. code-block:: python

   # Example: opt-in Torch compilation behind the standard Keras layer API
   from tf_gnns.models.gcn import SparseGCN

   model = SparseGCN(hidden_units=[64, 64], jit_compile=True)
   out = model(graph_tensor_dict)

PyTorch Backend Measurement Matrix
----------------------------------

All timings below were recorded on an RTX 4090 GPU and Intel Core i7-13700F CPU
(single-threaded CPU runs), Python 3.11, Keras 3.14.1, JAX 0.10.1, TensorFlow
2.21.0, PyTorch 2.12.0, and PyTorch Geometric (PyG) 2.8.1. Values are warmed-up
steady-state medians over seven windows on prebuilt tensors with CUDA
synchronization at window boundaries; first-sweep compilation/startup (typically
0.35–3 s depending on workload and cache) is excluded.

Cross-Framework Compiled GPU Training
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Summary:** The fastest way to run GraphNets/MPNNs and GCNs on GPU—regardless
of framework—is whole-step XLA compilation via ``tf_gnns`` on **JAX
(``jax.jit``)** or **TensorFlow (``@tf.function(jit_compile=True)``)**, reaching
**63–108 us/step** for MOLHIV GCNs and **0.54–1.03 ms/step** for 3-step
recurrent encode-process-decode MPNNs by fusing message passing, MLPs, and Adam
into a single compiled GPU execution. Within PyTorch, compiling the full
training step with ``torch.compile(mode="reduce-overhead")`` (Inductor + CUDA
graphs) reduces ``tf_gnns`` MPNN training to **1.20–1.24 ms/step**.

.. list-table:: Cross-framework compiled CUDA training (OGBG-MOLHIV, forward + backward + Adam)
   :header-rows: 1
   :widths: 22 26 12 12 14 14

   * - Framework / Backend
     - Compilation mode
     - GCN (64)
     - GCN (512)
     - MPNN (64)
     - MPNN (512)
   * - ``tf_gnns`` (JAX)
     - ``jax.jit`` (whole-step XLA GPU)
     - **62.6 us**
     - **106.9 us**
     - **0.54 ms**
     - 1.03 ms
   * - ``tf_gnns`` (TensorFlow)
     - ``@tf.function(jit_compile=True)`` (whole-step XLA GPU)
     - 133.4 us
     - 108.2 us
     - 0.73 ms
     - **0.97 ms**
   * - ``tf_gnns`` (PyTorch)
     - ``torch.compile(mode="reduce-overhead")`` (full-step CUDA graphs)
     - 876 us
     - 802 us
     - 1.20 ms
     - 1.24 ms
   * - ``tf_gnns`` (PyTorch)
     - Eager (GCN) / public layer ``jit_compile=True`` (MPNN)
     - 819 us
     - 839 us
     - 2.60 ms
     - 2.80 ms
   * - PyG / Torch+PyG ref
     - PyG eager (GCN) / ``torch.compile`` model-only (MPNN)
     - 941 us
     - 957 us
     - 2.29 ms
     - 2.93 ms

Detailed PyTorch vs PyG Matrix
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Ratios below ``1.00`` mean ``tf_gnns`` is faster than the matched reference.

.. list-table:: Matched steady-state Torch benchmarks (from ``benchmarks/README.md``)
   :header-rows: 1
   :widths: 34 18 16 16 8 18

   * - Workload
     - Mode / device
     - ``tf_gnns``
     - Reference
     - Ratio
     - Verdict
   * - MOLHIV GCN training, 64 graphs (2x64, pooling + BCE + Adam)
     - eager, CUDA
     - 819 us/step
     - PyG 941 us/step
     - 0.87
     - Faster
   * - MOLHIV GCN training, 512 graphs
     - eager, CUDA
     - 839 us/step
     - PyG 957 us/step
     - 0.88
     - Faster
   * - MOLHIV GCN training, 64 graphs
     - eager, CPU (1 thread)
     - 1075 us/step
     - PyG 1319 us/step
     - 0.82
     - Faster
   * - MOLHIV GCN inference, 1 graph
     - eager, CPU (1 thread)
     - 205 us
     - PyG 156 us
     - 1.31
     - Slower (tiny graph)
   * - Dynamic 2-layer GCN inference (rotating 64/195/1024/4096 nodes)
     - eager, CUDA
     - 282 us
     - PyG 300 us
     - 0.94
     - Faster
   * - Dynamic 2-layer GCN inference (rotating sizes)
     - public JIT, CUDA
     - 251 us
     - PyG eager 300 us
     - 0.84
     - Faster (1 graph, 0 breaks)
   * - Stateful ``SparseGCN`` (BatchNorm + 25% dropout, 2048 nodes)
     - public JIT, CUDA
     - 0.88 ms/step
     - pre-opt 4.09 ms/step
     - 0.22
     - 1 graph, 0 breaks
   * - Stateful ``SparseGCN`` (BatchNorm + 25% dropout, 2048 nodes)
     - public JIT, CPU (1 thread)
     - 2.33 ms/step
     - pre-opt 6.20 ms/step
     - 0.38
     - 1 graph, 0 breaks
   * - GraphNet 1 mean core (4096 nodes / 32768 edges / width 64)
     - eager infer, CUDA
     - 397 us
     - Torch MLPs + PyG scatter 383 us
     - 1.04
     - Parity
   * - GraphNet 3 recurrent steps + Adam (4096 / 32768 / 64)
     - eager, CUDA
     - 2.28 ms/step
     - reference 2.16 ms/step
     - 1.05
     - Parity
   * - Full global GraphNet (4-way aggregation, large graph)
     - compiled, CUDA
     - 350 us infer / 1088 us fwd+grad
     - reference 333 us / 1016 us
     - 1.05 / 1.07
     - Near parity
   * - MOLHIV MPNN training, 512 graphs (3 recurrent steps + Adam)
     - public JIT, CUDA
     - 2.80 ms/step
     - compiled ref 2.93 ms/step
     - 0.96
     - Parity / faster
   * - MOLHIV MPNN training, 64 graphs (3 recurrent steps + Adam)
     - public JIT, CUDA
     - 2.60 ms/step
     - compiled ref 2.29 ms/step
     - 1.14
     - Slower (accepted gap)
   * - MOLHIV MPNN training, 64 graphs
     - eager, CUDA
     - 3.15 ms/step
     - reference 2.62 ms/step
     - 1.20
     - Slower (accepted gap)
   * - Segment sum / mean (4096 / 32768 / 64)
     - eager, CUDA
     - 17 us / 34 us
     - PyG 11 us / 27 us
     - 1.55 / 1.26
     - Down from 184 / 482 us
   * - Mixed-precision FP16 GCN (4096 / 32768 / 32, uniform)
     - eager, CUDA
     - 350 us infer / 748 us fwd+grad
     - pre-fix 738 / 1255 us
     - 0.47 / 0.60
     - FP32 hub accumulation
   * - Mixed-precision FP16 MPNN (4096 / 32768 / 32, uniform)
     - eager, CUDA
     - 1.14 ms infer / 3.24 ms fwd+grad
     - pre-fix 9.43 / 12.20 ms
     - 0.12 / 0.27
     - Compute-dtype MLP path

Input Representation Costs
--------------------------

On a single-threaded CPU microbenchmark (64 nodes, 256 edges, width 32,
no-global mean GraphNet, matching outputs):

- **Prepared tensor dict:** ~151 us
- **``GraphTuple`` evaluation:** ~150 us (shares the tensor-dict evaluator)
- **Object ``Graph`` evaluation:** ~7.56 ms (includes object traversal and conversion)

Converting a ``GraphTuple`` to a new tensor dict takes roughly 1 ms on CPU, so
training loops should reuse prepared tensor dictionaries (or pass
``GraphTuple`` directly rather than rebuilding object ``Graph`` instances per
step).

Known Limitations and Fallbacks
-------------------------------

- **Small-batch MPNN overhead:** At 64 MOLHIV graphs, public MPNN training is
  ~14% slower compiled (~20% eager) than a matched Torch-MLP + PyG-scatter
  reference. This comes primarily from per-step CPU dispatch overhead and
  keeping the decoder eager during training so unused output heads receive
  absent (``None``) gradients under partial losses. Larger batches (512 graphs)
  reach parity.
- **Tiny single-graph CPU inference:** Single-graph eager CPU calls carry
  modest Keras wrapper overhead (~205 us vs 156 us PyG on 1 MOLHIV graph).
- **Safe Keras fallbacks:** Seeded/structured dropout, custom Keras hooks,
  activity regularizers, quantization/LoRA layers, and non-default
  normalization axes automatically fall back to standard Keras child layers for
  full semantic fidelity rather than taking fast paths.
- **Mixed-precision accumulation:** ``SparseGCNConv`` accumulates degrees and
  messages in ``float32`` before casting back to compute dtype to avoid FP16
  and BF16 hub saturation.

Reproducing Benchmarks
----------------------

All benchmark scripts live under ``benchmarks/`` and are documented in
``benchmarks/README.md``. After installing the ``bench`` dependency group:

.. code-block:: bash

   export KERAS_BACKEND=torch
   python -m benchmarks.torch_components --steps 20
   python -m benchmarks.torch_architectures --steps 15
   python -m benchmarks.torch_dynamic --check-grad
   python -m benchmarks.torch_stateful --norm batch --rate 0.25
   python -m benchmarks.torch_graphnet --steps 10
   python -m benchmarks.torch_molhiv dataset/ogbg_molhiv/raw --steps 40
   python -m benchmarks.torch_molhiv_mpnn dataset/ogbg_molhiv/raw --steps 8
