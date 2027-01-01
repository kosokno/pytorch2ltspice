# Changelog

All notable changes to this project will be documented in this file.

## 0.1.5 - 2027.01.01

- Reject unsupported layers instead of silently omitting them from the exported network.
- Support `nn.Linear(bias=False)` by exporting a zero bias.
- Validate explicit recurrent input ports: require `CLK` and keep it separate from model features.
- Validate input/output dimensions and port names, including case-insensitive duplicates and collisions with generated internal nodes.
- Preserve small weights and biases with significant-digit formatting across Linear, RNNCell, GRUCell, and LSTMCell; reject non-finite coefficients.
- Keep legacy spare input-port support for models whose first size-defining layer is Linear.
- Fix the Gaussian policy test notebook's explicit CLK port for recurrent models.
- Add automated Python-side regression tests for the exporter; declare pandas as a runtime dependency for sampling utilities.
- Restore the existing modelgen output-activation regression test, synchronizing reference and generated model weights before comparison.

## 0.1.4 - 2026.03.21

- Fixed `build_model_from_sequential` so recurrent `forward()` paths do not apply `output_activation` twice.
- Added regression coverage for generated RNNCell, GRUCell, and LSTMCell models with output activation.

## 0.1.3 - 2026.01.04

- Added output_activation/output_mask support in generate_ltspice_subckt and export_model_to_ltspice.
- Added output_activation support in build_model_from_sequential.
- Modified siggen.py to include filename text in generated LTspice symbol.

## 0.1.2 - 2025.12.29

- Added utilities: `siggen`, `modelgen`, and `sampling`.
- Moved developer tools from `tools/modelgen` to `tools/utils_test`.
- Updated example code to use the new utilities.

## 0.1.1 - 2025.12.28

- Renamed `Pytorch2LTspice.py` to `pytorch2ltspice.py`.

## 0.1.0 - 2025.12.14

- Initial release.
