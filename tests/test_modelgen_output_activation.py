from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pytorch2ltspice.utils.modelgen import build_model_from_sequential


def _apply_output_activation(y: torch.Tensor, acts: list[str] | None) -> torch.Tensor:
    if not acts:
        return y

    parts = torch.unbind(y, dim=-1)
    out_parts: list[torch.Tensor] = []
    for part, spec in zip(parts, acts):
        if spec is None:
            out_parts.append(part)
            continue

        spec_str = str(spec).strip().lower()
        if spec_str in ("", "identity"):
            out = part
        elif spec_str == "sigmoid":
            out = torch.sigmoid(part)
        elif spec_str == "tanh":
            out = torch.tanh(part)
        elif spec_str == "relu":
            out = torch.relu(part)
        elif spec_str.startswith("clamp(") and spec_str.endswith(")"):
            inner = spec_str[len("clamp(") : -1].strip()
            min_v, max_v = (float(piece.strip()) for piece in inner.split(","))
            out = torch.clamp(part, min=min_v, max=max_v)
        else:
            raise ValueError(f"Unknown output activation: {spec}")
        out_parts.append(out)
    return torch.stack(out_parts, dim=-1)


def _reference_step(
    seq: nn.Sequential,
    x: torch.Tensor,
    state,
    output_activation: list[str] | None,
):
    current = x
    next_states = []
    cell_state_index = 0

    for layer in seq:
        if isinstance(layer, nn.LSTMCell):
            previous = None if state is None else state[cell_state_index]
            if previous is None:
                h_prev = current.new_zeros((current.size(0), layer.hidden_size))
                c_prev = current.new_zeros((current.size(0), layer.hidden_size))
            else:
                h_prev, c_prev = previous
            h_next, c_next = layer(current, (h_prev, c_prev))
            current = h_next
            next_states.append((h_next, c_next))
            cell_state_index += 1
        elif isinstance(layer, (nn.RNNCell, nn.GRUCell)):
            previous = None if state is None else state[cell_state_index]
            if previous is None:
                h_prev = current.new_zeros((current.size(0), layer.hidden_size))
            else:
                h_prev = previous
            h_next = layer(current, h_prev)
            current = h_next
            next_states.append(h_next)
            cell_state_index += 1
        else:
            current = layer(current)

    current = _apply_output_activation(current, output_activation)
    return current, next_states or None


def _reference_forward(
    seq: nn.Sequential,
    x: torch.Tensor,
    output_activation: list[str] | None,
) -> torch.Tensor:
    if x.dim() == 1:
        out, _ = _reference_step(seq, x.unsqueeze(0), None, output_activation)
        return out.squeeze(0)

    if x.dim() == 2:
        state = None
        outputs = []
        for step_idx in range(x.size(0)):
            out, state = _reference_step(seq, x[step_idx].unsqueeze(0), state, output_activation)
            outputs.append(out)
        return torch.cat(outputs, dim=0)

    if x.dim() == 3:
        state = None
        outputs = []
        for step_idx in range(x.size(1)):
            out, state = _reference_step(seq, x[:, step_idx, :], state, output_activation)
            outputs.append(out.unsqueeze(1))
        return torch.cat(outputs, dim=1)

    raise ValueError("Expected rank 1, 2, or 3 input.")


class ModelGenOutputActivationTests(unittest.TestCase):
    def _assert_generated_matches_reference(self, cell_kind: str) -> None:
        torch.manual_seed(7)

        if cell_kind == "rnn":
            cell = nn.RNNCell(4, 3, nonlinearity="tanh")
        elif cell_kind == "gru":
            cell = nn.GRUCell(4, 3)
        elif cell_kind == "lstm":
            cell = nn.LSTMCell(4, 3)
        else:
            raise ValueError(f"Unknown cell kind: {cell_kind}")

        seq = nn.Sequential(
            cell,
            nn.Linear(3, 2),
        )
        seq.eval()

        output_activation = ["sigmoid", "tanh"]

        with tempfile.TemporaryDirectory() as tmpdir:
            generated_cls = build_model_from_sequential(
                f"Generated_{cell_kind}",
                seq,
                Path(tmpdir),
                output_activation=output_activation,
            )
            generated = generated_cls()
            # Model generation creates a new instance; compare identical parameters.
            generated.model.load_state_dict(seq.state_dict())
            generated.eval()

            samples = [
                torch.randn(4),
                torch.randn(5, 4),
                torch.randn(2, 5, 4),
            ]

            with torch.no_grad():
                step_input = torch.randn(2, 4)
                expected_step, _ = _reference_step(seq, step_input, None, output_activation)
                actual_step, _ = generated.step(step_input, None)
                self.assertTrue(
                    torch.allclose(actual_step, expected_step, atol=1e-6, rtol=1e-5),
                    msg=f"step() mismatch for {cell_kind}",
                )

                for sample in samples:
                    expected = _reference_forward(seq, sample, output_activation)
                    actual = generated(sample)
                    self.assertTrue(
                        torch.allclose(actual, expected, atol=1e-6, rtol=1e-5),
                        msg=f"forward() mismatch for {cell_kind} and shape {tuple(sample.shape)}",
                    )

    def test_recurrent_forward_applies_output_activation_once(self) -> None:
        for cell_kind in ("rnn", "gru", "lstm"):
            with self.subTest(cell_kind=cell_kind):
                self._assert_generated_matches_reference(cell_kind)


if __name__ == "__main__":
    unittest.main()
