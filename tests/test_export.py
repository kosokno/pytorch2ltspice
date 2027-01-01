"""Exporter-level regression checks (no LTspice installation required)."""

import re

import numpy as np
import pytest
import torch
from torch import nn

from pytorch2ltspice import export_model_to_ltspice
from pytorch2ltspice.pytorch2ltspice import (
    extract_layers,
    generate_ltspice_subckt,
    _format_coefficient,
)


def netlist(model, **kwargs):
    return generate_ltspice_subckt(extract_layers(model), **kwargs)


@pytest.mark.parametrize("layer", [nn.LeakyReLU(), nn.Dropout(), nn.Identity()])
def test_unsupported_layer_fails_instead_of_silent_omission(layer, tmp_path):
    model = nn.Sequential(nn.Linear(2, 2), layer, nn.Linear(2, 1))
    destination = tmp_path / "model.sp"
    with pytest.raises(NotImplementedError, match=r"index 1"):
        export_model_to_ltspice(model, filename=destination)
    assert not destination.exists()


def test_custom_layer_subclass_is_not_silently_exported_as_base_layer():
    class CustomLinear(nn.Linear):
        def forward(self, x):
            return super().forward(x) + 1

    with pytest.raises(NotImplementedError, match="CustomLinear"):
        netlist(nn.Sequential(CustomLinear(2, 1)))


@pytest.mark.parametrize("model", [nn.Sequential(), nn.Sequential(nn.ReLU())])
def test_model_without_size_defining_layer_is_rejected(model):
    with pytest.raises(ValueError):
        netlist(model)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_linear_without_bias_and_small_weights(dtype, tmp_path):
    layer = nn.Linear(2, 1, bias=False).to(dtype)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[1.23456789e-8, -0.123456789012345]], dtype=dtype))
    model = nn.Sequential(layer)
    extracted = extract_layers(model)[0]
    np.testing.assert_array_equal(extracted["b"], np.zeros(1))
    assert extracted["b"].dtype == extracted["W"].dtype

    target = tmp_path / "biasless.sp"
    export_model_to_ltspice(model, filename=target, verbose=False)
    text = target.read_text(encoding="ascii")
    assert text.splitlines()[0] == ".SUBCKT NETLISTSUBCKT NNIN1 NNIN2 NNOUT1"
    # Read the coefficients emitted in the B-source, then compare the affine
    # calculation against PyTorch. This is not an LTspice simulation.
    line = next(line for line in text.splitlines() if line.startswith("B1_1 "))
    values = [float(value) for value in re.findall(r"V\(NNIN\d+\)\*\(([^)]+)\)", line)]
    assert len(values) == 2
    assert values[0] != 0.0
    np.testing.assert_array_equal(np.asarray(values, dtype=extracted["W"].dtype), extracted["W"][0])
    x = torch.tensor([[2.0, -3.0]], dtype=dtype)
    np.testing.assert_allclose(x.numpy() @ np.asarray(values), model(x).detach().numpy().ravel(),
                               rtol=1e-6, atol=1e-12)


@pytest.mark.parametrize("value", [np.float32(1.23456789e-12), np.float32(12345.678),
                                     np.float64(1.2345678901234567e-12),
                                     np.float64(-0.12345678901234567)])
def test_coefficient_round_trips(value):
    assert type(value)(float(_format_coefficient(value))) == value


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_coefficients_are_rejected(value):
    layer = nn.Linear(1, 1)
    with torch.no_grad():
        layer.weight.fill_(value)
    with pytest.raises(ValueError, match="finite"):
        netlist(nn.Sequential(layer))


@pytest.mark.parametrize("cell", [nn.RNNCell, nn.GRUCell, nn.LSTMCell])
@pytest.mark.parametrize("bias", [True, False])
def test_recurrent_small_coefficients_and_auto_clk(cell, bias):
    recurrent = cell(2, 2, bias=bias)
    with torch.no_grad():
        recurrent.weight_ih.fill_(1.23456789e-8)
        recurrent.weight_hh.fill_(-2.3456789e-8)
        if bias:
            recurrent.bias_ih.fill_(3.456789e-8)
            recurrent.bias_hh.fill_(4.567891e-8)
    model = nn.Sequential(recurrent, nn.Linear(2, 1), nn.Tanh())
    text = netlist(model)
    assert text.splitlines()[0] == ".SUBCKT NETLISTSUBCKT NNIN1 NNIN2 CLK NNOUT1"
    assert ".machine" in text and ".endmachine" in text
    assert "V(CLK)" in text
    assert "V(NNIN1)*(" + _format_coefficient(recurrent.weight_ih.detach().numpy()[0, 0]) + ")" in text
    assert _format_coefficient(recurrent.weight_hh.detach().numpy()[0, 0]) in text
    if bias:
        # RNN/GRU/LSTM all contain at least one affine gate with summed input/hidden biases.
        bias_sum = float(recurrent.bias_ih[0].detach()) + float(recurrent.bias_hh[0].detach())
        assert _format_coefficient(bias_sum) in text


@pytest.mark.parametrize("cell", [nn.RNNCell, nn.GRUCell, nn.LSTMCell])
def test_explicit_recurrent_ports_require_clk(cell):
    model = nn.Sequential(cell(2, 2), nn.Linear(2, 1))
    with pytest.raises(ValueError, match="CLK"):
        netlist(model, input_ports=["VIN", "VOUT"])


@pytest.mark.parametrize("model", [
    nn.Sequential(nn.GRUCell(2, 3), nn.Linear(3, 1)),
    nn.Sequential(nn.Linear(2, 3), nn.GRUCell(3, 3), nn.Linear(3, 1)),
    nn.Sequential(nn.ReLU(), nn.LSTMCell(2, 3), nn.Linear(3, 1)),
])
@pytest.mark.parametrize("ports", [["CLK", "CIN", "VIN"], ["CIN", "clk", "VIN"], ["CIN", "VIN", "CLK"]])
def test_clk_is_never_a_data_feature_and_port_order_is_preserved(model, ports):
    original = ports.copy()
    text = netlist(model, input_ports=ports)
    assert ports == original
    assert text.splitlines()[0] == ".SUBCKT NETLISTSUBCKT " + " ".join(ports) + " NNOUT1"
    assert "V(CIN)" in text and "V(VIN)" in text
    # Only the state-transition rules should read the clock.
    assert all(line.startswith(".rule") for line in text.splitlines() if "V(CLK)" in line)
    assert text.splitlines().count(".machine") == 1


@pytest.mark.parametrize("kwargs", [
    {"input_ports": ["in", "IN"]},
    {"input_ports": ["in", ""]},
    {"input_ports": ["in with space", "b"]},
    {"input_ports": ["in", "0"]},
    {"input_ports": ["in"]},
    {"input_ports": "IN"},
    {"output_ports": []},
    {"output_ports": ["o"]},
    {"output_ports": ["x", "X"]},
    {"input_ports": ["A", "B"], "output_ports": ["a", "out"]},
    {"input_ports": ["L1_1", "B"]},
    {"output_ports": ["L1_1", "out"]},
])
def test_invalid_ports(kwargs):
    model = nn.Sequential(nn.Linear(2, 2))
    with pytest.raises(ValueError):
        netlist(model, **kwargs)


def test_legacy_unused_trailing_input():
    model = nn.Sequential(nn.Linear(2, 1))
    text = netlist(model, input_ports=["A", "B", "SPARE"])
    assert text.splitlines()[0] == ".SUBCKT NETLISTSUBCKT A B SPARE NNOUT1"
    assert "V(SPARE)" not in text


def test_numeric_dimension_mismatch_fails():
    model = nn.Sequential(nn.Linear(2, 3), nn.Linear(2, 1))
    with pytest.raises(ValueError, match="expects 2 inputs"):
        netlist(model)


@pytest.mark.parametrize("recurrent", [False, True])
def test_output_mask_and_activation(recurrent):
    layers = [nn.GRUCell(2, 3), nn.Linear(3, 2)] if recurrent else [nn.Linear(2, 2)]
    model = nn.Sequential(*layers)
    text = netlist(model, output_ports=["MU", "LOGSIGMA"],
                   output_mask=[True, False], output_activation=["tanh", None])
    assert text.splitlines()[0].endswith(" MU")
    assert " LOGSIGMA " not in text
    assert re.search(r"^B_OUT MU 0 V=\(TANH\(", text, flags=re.MULTILINE)
    if not recurrent:
        assert "B1_2 " not in text


@pytest.mark.parametrize("out_dim", [1, 2])
@pytest.mark.parametrize("preset", ["mlp", "rnn", "gru", "lstm"])
def test_existing_utils_test_model_configurations(out_dim, preset):
    # Same model topology as tools/utils_test/utils_test.ipynb.
    layers = {
        "mlp": [nn.Linear(9, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU()],
        "rnn": [nn.RNNCell(9, 32)],
        "gru": [nn.GRUCell(9, 32)],
        "lstm": [nn.Linear(9, 32), nn.Tanh(), nn.LSTMCell(32, 32)],
    }[preset]
    model = nn.Sequential(*layers, nn.Linear(32, out_dim), nn.Tanh())
    text = netlist(model)
    expected = [".SUBCKT", "NETLISTSUBCKT"] + [f"NNIN{i}" for i in range(1, 10)]
    if preset != "mlp":
        expected.append("CLK")
    expected += [f"NNOUT{i}" for i in range(1, out_dim + 1)]
    assert text.splitlines()[0].split() == expected
    assert text.endswith(".ENDS NETLISTSUBCKT")


@pytest.mark.parametrize("cell", [nn.RNNCell, nn.GRUCell, nn.LSTMCell])
def test_recurrent_generated_model_output_activation_once(cell, tmp_path):
    # v0.1.4 fixed repeated output activation in the generated forward path.
    from pytorch2ltspice.utils import build_model_from_sequential

    sequence = nn.Sequential(cell(2, 3), nn.Linear(3, 2))
    model_class = build_model_from_sequential(
        "ActivationTest",
        sequence,
        out_dir=tmp_path,
        out_py_name="activation_test",
        output_activation=["tanh", "identity"],
    )
    model = model_class().eval()
    x = torch.tensor([[0.2, -0.3], [0.4, 0.5], [-0.7, 0.9]])
    with torch.no_grad():
        state = None
        expected = []
        for row in x:
            y, state = model.step(row.unsqueeze(0), state)
            expected.append(y)
        torch.testing.assert_close(model(x), torch.cat(expected, dim=0))
    # The same model can be exported with a custom clock port and an output mask.
    text = netlist(model.model, input_ports=["IN1", "IN2", "CLK"],
                   output_activation=["tanh", "identity"], output_mask=[True, False])
    assert text.splitlines()[0] == ".SUBCKT NETLISTSUBCKT IN1 IN2 CLK NNOUT1"
