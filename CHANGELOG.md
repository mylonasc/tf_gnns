# Changelog

All notable changes to `tf_gnns` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.4.0] - 2026-12-19

### Added
- Opt-in layer-level Torch compilation (`jit_compile=True`) behind the public Keras 3 API on `SparseGCNConv`, `SparseGCN`, `GCNv2`, `GraphNetMLP`, and `GraphNetMPNN_MLP` ([#20](https://github.com/mylonasc/tf_gnns/pull/20)).
- Shared graph/linear/normalization primitives (`tf_gnns/_primitives.py`, `tf_gnns/_mlp.py`, `tf_gnns/models/_compile.py`) keeping backend-agnostic algorithm implementations with stock Torch indexed/dense operations behind narrow facades ([#20](https://github.com/mylonasc/tf_gnns/pull/20)).
- Matched Torch benchmark suite (`benchmarks/torch_*.py`) and consolidated performance matrix in `benchmarks/README.md` covering primitives, GCN, dynamic shapes, stateful BatchNorm/dropout, mixed precision/skew, GraphNet, and OGBG-MOLHIV GCN/MPNN training ([#20](https://github.com/mylonasc/tf_gnns/pull/20)).
- `CODEOWNERS` and `CHANGELOG.md` ([#24](https://github.com/mylonasc/tf_gnns/pull/24)).

### Changed
- Restored single backend-agnostic implementations for GCN, GraphNet, and MPNN across TensorFlow, PyTorch, and JAX backends, retiring separate Torch algorithm copies (`_torch_gcn.py`, `_torch_mlp.py`) ([#20](https://github.com/mylonasc/tf_gnns/pull/20)).
- Shared the tensor-dict evaluator with `GraphTuple` evaluation, significantly reducing CPU dispatch overhead and enabling JAX global shape inference and compiled training ([#20](https://github.com/mylonasc/tf_gnns/pull/20)).
- Updated `README.md` with current PyTorch backend performance and `jit_compile=True` documentation ([#24](https://github.com/mylonasc/tf_gnns/pull/24)).

### Fixed
- Mixed-precision GCN hub saturation via float32 degree/message accumulation, and mixed-precision MPNN MLP compute-dtype dispatch ([#20](https://github.com/mylonasc/tf_gnns/pull/20)).
- Torch optimizer parameter scoping for recurrent GraphNet layers and absent-gradient preservation for unused output heads under partial losses ([#20](https://github.com/mylonasc/tf_gnns/pull/20)).
- Torch input-to-model device alignment across primitives, GCN, and GraphNet; 1D `segment_composite` slicing; centered BatchNorm population variance stability; fast-path guards for dense/MLP/normalization edge cases; and local dtype policy propagation in `SparseGCN`/`GCNv2` ([#22](https://github.com/mylonasc/tf_gnns/pull/22)).
- Preserved `make_mlp_graphnet_functions` return keys when `edge_to_global_aggregation_function` is unused, and pinned `keras<3.15` for TensorFlow 2.17 NumPy 1.x CI compatibility ([#22](https://github.com/mylonasc/tf_gnns/pull/22)).

### Removed
- Broken `.github/workflows/release-testpypi.yml` workflow ([#24](https://github.com/mylonasc/tf_gnns/pull/24)).

## [0.3.2] - 2026-10-25

### Fixed
- Recurrent GraphNet core global residual updates and shared recurrent block wiring.

## [0.3.1] - 2026-09-14

### Added
- Agent documentation skill, generated API index (`tf_gnns/agent_skill/api_index.json`), and architecture overview docs ([#10](https://github.com/mylonasc/tf_gnns/pull/10)).

## [0.3.0] - 2026-06-17

### Added
- Backend-agnostic MPNN/GCN smoke tests, sparse GCN (`SparseGCNConv`, `SparseGCN`, `GCNv2`), OGBG-MOLHIV benchmark suites, and Torch 2.10–2.12 CI smoke matrix ([#6](https://github.com/mylonasc/tf_gnns/pull/6), [#7](https://github.com/mylonasc/tf_gnns/pull/7), [#8](https://github.com/mylonasc/tf_gnns/pull/8), [#9](https://github.com/mylonasc/tf_gnns/pull/9)).

## [0.2.0] - 2026-05-15

### Changed
- Ported core library to Keras 3 multi-backend execution (TensorFlow, PyTorch, JAX) and migrated project packaging to `uv` ([#2](https://github.com/mylonasc/tf_gnns/pull/2), [#3](https://github.com/mylonasc/tf_gnns/pull/3)).

[Unreleased]: https://github.com/mylonasc/tf_gnns/compare/v0.4.0...HEAD
[0.4.0]: https://github.com/mylonasc/tf_gnns/compare/v0.3.2...v0.4.0
[0.3.2]: https://github.com/mylonasc/tf_gnns/compare/v0.3.1...v0.3.2
[0.3.1]: https://github.com/mylonasc/tf_gnns/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/mylonasc/tf_gnns/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/mylonasc/tf_gnns/compare/v0.1.9.1...v0.2.0
