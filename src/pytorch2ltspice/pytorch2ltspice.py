"""
pytorch2ltspice
===============

Utility to convert PyTorch nn.Sequential models (Linear, Activations, RNNCell/GRUCell/LSTMCell)
into LTspice-compatible subcircuits.

This script extracts weights/biases from a trained model and generates an .SUBCKT netlist
with behavioral sources and .machine-based recurrent cells. Intended for power electronics
control and reinforcement learning research where PyTorch-trained policies are deployed
inside LTspice simulations.

Author: github.com/kosokno
License: MIT

Change Log:
2025-06-10:
- Initial release.

2025-09-13:
- Multi-output support.
  - `export_model_to_ltspice` and `generate_ltspice_subckt` now take
    `output_ports=None` and auto-assign NNOUT* when not provided (removed `output_port`).
- Recurrent support: Added nn.RNNCell, nn.GRUCell, nn.LSTMCell.
  - Auto ports: inputs use NNIN* (+ CLK if any Cell exists; Cell states are internal).
  - Outputs: NNOUT*; Cell state nets are internal only.
- Activation: Added TANH handling.

2025-12-14:
- Changed module name from "Pytorch2LTspice" to "pytorch2ltspice"

2026-01-04:
- Added output_activation/output_mask support in generate_ltspice_subckt and export_model_to_ltspice.


Notes:
- No default input voltage sources are emitted.
  - Parent circuits must drive NNIN* explicitly (legacy "default sources" were removed in earlier versions).
- Recurrent Cells with .machine + CLK gating:
  - If any Cell layer exists, `CLK` is automatically added when input_ports is omitted;
    custom input_ports must explicitly include CLK.
  - Each Cell uses a three-state (LO/LATCH/HI) .machine with LH*/LC* latches to capture previous outputs in the LATCH phase;
    no external SAMPLEHOLD subcircuits are emitted.
- Feature node selection for Cells:
  - For RNN/GRU/LSTM cells, the feature vector X is formed from data nodes only.
  - The external control pin `CLK` is excluded from the feature vector; hidden states are internal.
  - A strict length check enforces `len(features) == input_size` to catch wiring mistakes early.
- GRU candidate state n and r-gate:
  - The reset gate r is applied element-wise AFTER forming (W_hh_n h + b_hh_n):
    ñ = tanh(W_in x + b_in + r ⊙ (W_hh_n h + b_hh_n)).
- Multi-cell support and port naming:
  - With any Cell present, per-cell namespaces are used for internal states; externally only `CLK` and NNIN*/NNOUT* are exposed.
- CLK thresholds:
  - .rule uses V(CLK) > .5 / > .9 as margin to avoid metastability around latch transitions.
- State node initialization:
  - HOUT*/LH* (and COUT*/LC* for LSTM) have 1k pull-downs to guarantee a defined 0 V initial value.
"""

import math
import torch
import torch.nn as nn
import numpy as np
from typing import List, Optional

def extract_layers(model):
    """
    Extract layer info from an nn.Sequential model.
    - Linear: export weights (W) and bias (b)
    - Activations: ReLU / Sigmoid / Tanh
    - Unknown layers raise NotImplementedError.
    - Cells: nn.RNNCell / nn.GRUCell / nn.LSTMCell (weights/biases, input_size, hidden_size, etc.)
    Only nn.Sequential is supported.
    """ 
    layers_info = []
    if isinstance(model, nn.Sequential):
        for index, module in enumerate(model):
            if type(module) is nn.Linear:
                W = module.weight.detach().cpu().numpy()
                b = (
                    module.bias.detach().cpu().numpy()
                    if module.bias is not None
                    else np.zeros(W.shape[0], dtype=W.dtype)
                )
                layers_info.append({"type": "linear", "W": W, "b": b})
            elif type(module) is nn.ReLU:
                layers_info.append({"type": "activation", "act": "ReLU"})
            elif type(module) is nn.Sigmoid:
                layers_info.append({"type": "activation", "act": "Sigmoid"})
            elif type(module) is nn.Tanh:
                layers_info.append({"type": "activation", "act": "Tanh"})
            elif type(module) is nn.RNNCell:
                W_ih = module.weight_ih.detach().cpu().numpy()
                W_hh = module.weight_hh.detach().cpu().numpy()
                b_ih = module.bias_ih.detach().cpu().numpy() if module.bias_ih is not None else np.zeros(W_ih.shape[0])
                b_hh = module.bias_hh.detach().cpu().numpy() if module.bias_hh is not None else np.zeros(W_hh.shape[0])
                layers_info.append({
                    "type": "rnncell",
                    "W_ih": W_ih,
                    "W_hh": W_hh,
                    "b_ih": b_ih,
                    "b_hh": b_hh,
                    "input_size": int(module.input_size),
                    "hidden_size": int(module.hidden_size),
                    "nonlin": getattr(module, "nonlinearity", "tanh"),
                })
            elif type(module) is nn.GRUCell:
                W_ih = module.weight_ih.detach().cpu().numpy()
                W_hh = module.weight_hh.detach().cpu().numpy()
                b_ih = module.bias_ih.detach().cpu().numpy() if module.bias_ih is not None else np.zeros(W_ih.shape[0])
                b_hh = module.bias_hh.detach().cpu().numpy() if module.bias_hh is not None else np.zeros(W_hh.shape[0])
                layers_info.append({
                    "type": "grucell",
                    "W_ih": W_ih,
                    "W_hh": W_hh,
                    "b_ih": b_ih,
                    "b_hh": b_hh,
                    "input_size": int(module.input_size),
                    "hidden_size": int(module.hidden_size),
                })
            elif type(module) is nn.LSTMCell:
                W_ih = module.weight_ih.detach().cpu().numpy()
                W_hh = module.weight_hh.detach().cpu().numpy()
                b_ih = module.bias_ih.detach().cpu().numpy() if module.bias_ih is not None else np.zeros(W_ih.shape[0])
                b_hh = module.bias_hh.detach().cpu().numpy() if module.bias_hh is not None else np.zeros(W_hh.shape[0])
                layers_info.append({
                    "type": "lstmcell",
                    "W_ih": W_ih,
                    "W_hh": W_hh,
                    "b_ih": b_ih,
                    "b_hh": b_hh,
                    "input_size": int(module.input_size),
                    "hidden_size": int(module.hidden_size),
                })
            else:
                raise NotImplementedError(
                    f"Unsupported layer at index {index}: {type(module).__name__}."
                )
        if not layers_info:
            raise ValueError("The sequential model must contain at least one supported layer.")
        return layers_info
    else:
        raise ValueError("Currently, only nn.Sequential models are supported.")

def _format_coefficient(value):
    """Format a finite coefficient without fixed decimal-place rounding."""
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Model weights and biases must be finite.")
    precision = 9 if isinstance(value, (np.float16, np.float32)) else 17
    return format(number, f".{precision}g")


def _validate_ports(ports, label):
    """Validate port names using LTspice's case-insensitive node naming."""
    if isinstance(ports, (str, bytes)):
        raise ValueError(f"{label} must be a sequence of port names.")
    ports = list(ports)
    for port in ports:
        if (
            not isinstance(port, str)
            or not port
            or not port.isascii()
            or not port.isprintable()
            or any(ch.isspace() for ch in port)
            or port == "0"
        ):
            raise ValueError(f"Invalid {label} name: {port!r}.")
    names = [port.upper() for port in ports]
    if len(names) != len(set(names)):
        raise ValueError(f"Duplicate {label} names (case-insensitive).")
    return ports


def generate_dot_product_expression(input_nodes, weights, neuron_index):
    """
    Generates a dot product expression for the LTspice behavioral source.
    For example: "V(NNIN1)*(-0.179081)+V(NNIN2)*(-0.068428)+..."
    """
    terms = []
    for i, node in enumerate(input_nodes):
        w_val = weights[neuron_index, i]
        # Force uppercase for node names.
        terms.append(f"V({node.upper()})*({_format_coefficient(w_val)})")
    expr = "+".join(terms)
    return expr.upper()

def _infer_output_count(layers_info):
    count = None
    for layer in layers_info:
        if layer["type"] == "linear":
            count = layer["W"].shape[0]
        elif layer["type"] in ("rnncell", "grucell", "lstmcell"):
            count = layer["hidden_size"]
    return count or 0


def _build_activation_expr(expr, spec):
    if spec is None:
        return expr
    spec_str = str(spec).strip().lower()
    if spec_str in ("", "identity"):
        return expr
    if spec_str == "sigmoid":
        return f"(1/(1+EXP(-({expr}))))"
    if spec_str == "tanh":
        return f"(TANH({expr}))"
    if spec_str == "relu":
        return f"(IF(({expr})>0,({expr}),0))"
    if spec_str.startswith("clamp(") and spec_str.endswith(")"):
        inner = spec_str[len("clamp("):-1].strip()
        pieces = [p.strip() for p in inner.split(",")]
        if len(pieces) != 2:
            raise ValueError("clamp expects clamp(min,max).")
        min_v = float(pieces[0])
        max_v = float(pieces[1])
        return f"(IF(({expr})<({min_v}),({min_v}),IF(({expr})>({max_v}),({max_v}),({expr}))))"
    raise ValueError(f"Unknown output activation: {spec}")


def generate_ltspice_subckt(
    layers_info,
    subckt_name="NETLISTSUBCKT",
    input_ports=None,
    output_ports=None,
    output_activation: Optional[List[str]] = None,
    output_mask: Optional[List[bool]] = None,
):
    """
    Generates an LTspice subcircuit netlist from the extracted layer information.
    For linear layers, creates behavioral sources that compute the dot product 
    (input*weight + bias). For activation layers, creates behavioral sources implementing
    ReLU / Sigmoid / Tanh. The final output is connected to the external output ports.
    
    If input_ports is not provided, they are auto-generated in the format "NNIN1, NNIN2, ..." 
    based on the input dimension of the first linear layer.

    If at least one recurrent Cell layer (RNNCell/GRUCell/LSTMCell) exists, a `CLK` pin is added
    when input_ports is omitted. Explicit input_ports must include CLK (case-insensitive).
    CLK may appear anywhere in the input list and is not a model feature.
    The Cell layers are implemented with `.machine` blocks
    that use a three-state LO/LATCH/HI sequence, capturing the previous outputs on LH*/LC* latch
    nodes during the LATCH phase and updating new values only when the machine reaches HI.
    No external SAMPLEHOLD elements are emitted.

    output_activation: Optional list of per-output activation specs applied at the final outputs.
      - None is allowed to disable output activation (default).
      - Supported: identity, sigmoid, tanh, relu, clamp(min,max).
      - Length must match the model output dimension.
    output_mask: Optional list of booleans selecting which outputs are exposed.
      - Length must match the model output dimension, and at least one True is required.
      - When provided, header ports are reduced to the selected outputs.
      - Examples:
        output_activation = ["tanh", None, "clamp(-1,1)"]
        output_mask = [True, False, True]
    """
    netlist_lines = []
    internal_nodes = set()

    full_output_count = _infer_output_count(layers_info)
    if not full_output_count:
        raise ValueError("Model must contain a Linear or recurrent Cell layer with nonzero output size.")
    if output_mask is not None:
        if len(output_mask) != full_output_count:
            raise ValueError(
                f"Output mask length ({len(output_mask)}) does not match model output dimension ({full_output_count})."
            )
        if not any(output_mask):
            raise ValueError("Output mask must contain at least one True.")
    if output_activation is not None:
        if len(output_activation) != full_output_count:
            raise ValueError(
                f"Output activation length ({len(output_activation)}) does not match model output dimension ({full_output_count})."
            )

    # Analyze recurrent cells for multi-cell support
    cell_layers = [
        {"idx": i+1, "type": ly["type"], "hidden_size": ly["hidden_size"]}
        for i, ly in enumerate([l for l in layers_info if l["type"] in ("rnncell", "grucell", "lstmcell")])
    ]
    total_cells = len(cell_layers)
    # Use clearer flag name: any recurrent cell exists
    has_any_cell = (total_cells > 0)
    last_linear_idx = None
    for idx, layer in enumerate(layers_info):
        if layer["type"] == "linear":
            last_linear_idx = idx
    enable_output_prune = (output_mask is not None and not has_any_cell and last_linear_idx is not None)
    selected_indices = [i for i, m in enumerate(output_mask) if m] if output_mask is not None else []
    
    # Determine the model input size from the first size-defining layer.
    # Keep legacy support for unused trailing custom ports before a Linear layer.
    first_layer = next(
        layer for layer in layers_info
        if layer["type"] in ("linear", "rnncell", "grucell", "lstmcell")
    )
    input_dim = (
        first_layer["W"].shape[1] if first_layer["type"] == "linear"
        else first_layer["input_size"]
    )
    if input_dim <= 0:
        raise ValueError("Model input dimension must be positive.")

    if input_ports is None:
        input_ports = [f"NNIN{i+1}" for i in range(input_dim)]
        if has_any_cell:
            input_ports.append("CLK")
    input_ports = _validate_ports(input_ports, "input port")
    input_names = [port.upper() for port in input_ports]
    if has_any_cell and "CLK" not in input_names:
        raise ValueError("Recurrent models require a CLK input port when input_ports is specified.")

    # CLK is a control pin, never a feature. Its position in the header is preserved.
    current_nodes = [node for node in input_names if not (has_any_cell and node == "CLK")]
    if len(current_nodes) < input_dim or (
        first_layer["type"] != "linear" and len(current_nodes) != input_dim
    ):
        raise ValueError(
            f"Model expects {input_dim} data inputs but {len(current_nodes)} were provided."
        )
    current_nodes = current_nodes[:input_dim]

    linear_layer_count = 0
    activation_layer_count = 0
    cell_layer_index = 0   # counts recurrent cells for unique naming

    # Process each layer
    pruned_outputs = False
    for layer_idx, layer in enumerate(layers_info):
        if layer["type"] == "linear":
            linear_layer_count += 1
            W = layer["W"]
            b = layer["b"]
            out_dim = W.shape[0]
            in_dim = W.shape[1]
            # External spare inputs were already trimmed. Internal dimensions must match.
            if len(current_nodes) != in_dim:
                raise ValueError(
                    f"Linear layer expects {in_dim} inputs but {len(current_nodes)} nodes are available."
                )
            in_nodes = current_nodes[:in_dim]
            new_nodes = []
            netlist_lines.append(f"* LAYER {linear_layer_count}: LINEAR")
            if enable_output_prune and layer_idx == last_linear_idx:
                iter_indices = selected_indices
                pruned_outputs = True
            else:
                iter_indices = list(range(out_dim))
            for j in iter_indices:
                # Define unique internal node names.
                node_name = f"L{linear_layer_count}_{j+1}".upper()
                new_nodes.append(node_name)
                internal_nodes.add(node_name)
                dot_expr = generate_dot_product_expression(in_nodes, W, j)
                # Build expression using parentheses
                expr = f"({dot_expr}+({_format_coefficient(b[j])}))".upper()
                # Use the parameter "V=" in the behavioral voltage source line.
                netlist_lines.append(f"B{linear_layer_count}_{j+1} {node_name} 0 V={expr}")
            current_nodes = new_nodes
        elif layer["type"] == "activation":
            activation_layer_count += 1
            new_nodes = []
            netlist_lines.append(f"* ACTIVATION LAYER {activation_layer_count}: {layer['act'].upper()}")
            for j, old_node in enumerate(current_nodes):
                node_name = f"L_ACT{activation_layer_count}_{j+1}".upper()
                new_nodes.append(node_name)
                internal_nodes.add(node_name)
                if layer["act"].upper() == "RELU":
                    # Use standard LTspice if() function with uppercase letters.
                    expr = f"(IF(V({old_node})>0,V({old_node}),0))".upper()
                elif layer["act"].upper() == "SIGMOID":
                    # Use standard logistic function
                    expr = f"(1/(1+EXP(-V({old_node}))))".upper()
                elif layer["act"].upper() == "TANH":
                    # Use LTspice built-in TANH
                    expr = f"(TANH(V({old_node})))".upper()
                else:
                    raise NotImplementedError(f"Unsupported activation: {layer['act']}")
                netlist_lines.append(f"B_ACT{activation_layer_count}_{j+1} {node_name} 0 V={expr}")
            current_nodes = new_nodes
            last_semantics = None
        elif layer["type"] == "rnncell":
            netlist_lines.append("* RNNCell (.machine gated; inline compute)")
            cell_layer_index += 1
            in_dim = layer["input_size"]
            h_dim = layer["hidden_size"]
            _feats = current_nodes
            if len(_feats) != in_dim:
                raise ValueError(f"Cell input_size={in_dim} but feature nodes={len(_feats)}")
            X = _feats[:in_dim]
            W_ih = layer["W_ih"]; W_hh = layer["W_hh"]
            b_ih = layer["b_ih"]; b_hh = layer["b_hh"]
            act = str(layer.get("nonlin", "tanh")).lower()
            out_nodes = []
            lh_nodes = []
            for j in range(h_dim):
                out_node = f"HOUT{cell_layer_index}_{j+1}".upper()
                latch_node = f"LH{cell_layer_index}_{j+1}".upper()
                out_nodes.append(out_node)
                lh_nodes.append(latch_node)
                internal_nodes.update((out_node, latch_node))
                netlist_lines.append(f"R_RNN{cell_layer_index}_{j+1} {out_nodes[j]} 0 1k")
                netlist_lines.append(f"R_RNN{cell_layer_index}_LH{j+1} {lh_nodes[j]} 0 1k")
            netlist_lines.append(".machine")
            netlist_lines.append(".state LO 0")
            netlist_lines.append(".state LATCH 1")
            netlist_lines.append(".state HI 2")
            netlist_lines.append(".rule LO LATCH V(CLK)>.5")
            netlist_lines.append(".rule LATCH HI V(CLK)>.9")
            netlist_lines.append(".rule * LO V(CLK)<.5")
            for j in range(h_dim):
                netlist_lines.append(f".output ({lh_nodes[j]}) IF((state==1), V({out_nodes[j]}), V({lh_nodes[j]}))")
            for j in range(h_dim):
                a_terms_x = '+'.join([f"V({X[i]})*({_format_coefficient(W_ih[j,i])})" for i in range(in_dim)])
                a_terms_h = '+'.join([f"V({lh_nodes[i]})*({_format_coefficient(W_hh[j,i])})" for i in range(h_dim)])
                bias_val = float(b_ih[j]) + float(b_hh[j])
                if a_terms_x and a_terms_h:
                    a_sum = f"{a_terms_x}+{a_terms_h}+({_format_coefficient(bias_val)})"
                elif a_terms_x:
                    a_sum = f"{a_terms_x}+({_format_coefficient(bias_val)})"
                elif a_terms_h:
                    a_sum = f"{a_terms_h}+({_format_coefficient(bias_val)})"
                else:
                    a_sum = f"({_format_coefficient(bias_val)})"
                if act == "relu":
                    next_h = f"(IF(({a_sum})>0,({a_sum}),0))"
                else:
                    next_h = f"(TANH({a_sum}))"
                netlist_lines.append(f".output ({out_nodes[j]}) IF((state==2), {next_h}, V({out_nodes[j]}))")
            netlist_lines.append(".endmachine")
            current_nodes = [n.upper() for n in out_nodes]
            saved_h_nodes = current_nodes[:]
            last_semantics = "h_only"
        elif layer["type"] == "grucell":
            netlist_lines.append("* GRUCell (.machine gated; inline compute; r_i precompute)")
            cell_layer_index += 1
            in_dim = layer["input_size"]
            H = layer["hidden_size"]

            # Use processed features for X; exclude CLK and latched state nets
            _feats = current_nodes
            if len(_feats) != in_dim:
                raise ValueError(f"Cell input_size={in_dim} but feature nodes={len(_feats)}")
            X = _feats[:in_dim]

            W_ih = layer["W_ih"]; W_hh = layer["W_hh"]
            b_ih = layer["b_ih"]; b_hh = layer["b_hh"]
            Wi_r, Wi_z, Wi_n = W_ih[0:H,:],   W_ih[H:2*H,:],   W_ih[2*H:3*H,:]
            Wh_r, Wh_z, Wh_n = W_hh[0:H,:],   W_hh[H:2*H,:],   W_hh[2*H:3*H,:]
            bi_r, bi_z, bi_n = b_ih[0:H],     b_ih[H:2*H],     b_ih[2*H:3*H]
            bh_r, bh_z, bh_n = b_hh[0:H],     b_hh[H:2*H],     b_hh[2*H:3*H]

            out_nodes = []
            lh_nodes = []
            for j in range(H):
                node_name = f"HOUT{cell_layer_index}_{j+1}".upper()
                latch_name = f"LH{cell_layer_index}_{j+1}".upper()
                out_nodes.append(node_name)
                lh_nodes.append(latch_name)
                internal_nodes.update((node_name, latch_name))
                netlist_lines.append(f"R_GRU{cell_layer_index}_{j+1} {node_name} 0 1k")
                netlist_lines.append(f"R_GRU{cell_layer_index}_LH{j+1} {latch_name} 0 1k")

            r_nodes = [f"GRU{cell_layer_index}_R{i+1}" for i in range(H)]
            z_nodes = [f"GRU{cell_layer_index}_Z{i+1}" for i in range(H)]
            nx_nodes = [f"GRU{cell_layer_index}_NX{i+1}" for i in range(H)]
            hh_nodes = [f"GRU{cell_layer_index}_HH{i+1}" for i in range(H)]
            nh_nodes = [f"GRU{cell_layer_index}_NH{i+1}" for i in range(H)]
            n_nodes = [f"GRU{cell_layer_index}_N{i+1}" for i in range(H)]
            internal_nodes.update(r_nodes + z_nodes + nx_nodes + hh_nodes + nh_nodes + n_nodes)

            for i in range(H):
                netlist_lines.append(f"R_GRU{cell_layer_index}_R{i+1} {r_nodes[i]} 0 1k")
            for j in range(H):
                netlist_lines.append(f"R_GRU{cell_layer_index}_Z{j+1} {z_nodes[j]} 0 1k")
                netlist_lines.append(f"R_GRU{cell_layer_index}_NX{j+1} {nx_nodes[j]} 0 1k")
                netlist_lines.append(f"R_GRU{cell_layer_index}_HH{j+1} {hh_nodes[j]} 0 1k")
                netlist_lines.append(f"R_GRU{cell_layer_index}_NH{j+1} {nh_nodes[j]} 0 1k")
                netlist_lines.append(f"R_GRU{cell_layer_index}_N{j+1} {n_nodes[j]} 0 1k")
            netlist_lines.append(".machine")
            netlist_lines.append(".state LO 0")
            netlist_lines.append(".state LATCH 1")
            netlist_lines.append(".state HI 2")
            netlist_lines.append(".rule LO LATCH V(CLK)>.5")
            netlist_lines.append(".rule LATCH HI V(CLK)>.9")
            netlist_lines.append(".rule * LO V(CLK)<.5")
            for j in range(H):
                netlist_lines.append(f".output ({lh_nodes[j]}) IF((state==1), V({out_nodes[j]}), V({lh_nodes[j]}))")

            for i in range(H):
                ar_x = '+'.join([f"V({X[p]})*({_format_coefficient(Wi_r[i,p])})" for p in range(in_dim)]) if in_dim>0 else ''
                ar_h = '+'.join([f"V({lh_nodes[q]})*({_format_coefficient(Wh_r[i,q])})" for q in range(H)]) if H>0 else ''
                ar_bias = f"({_format_coefficient(float(bi_r[i]) + float(bh_r[i]))})"
                if ar_x and ar_h:
                    ar_sum = f"{ar_x}+{ar_h}+{ar_bias}"
                elif ar_x:
                    ar_sum = f"{ar_x}+{ar_bias}"
                elif ar_h:
                    ar_sum = f"{ar_h}+{ar_bias}"
                else:
                    ar_sum = f"{ar_bias}"
                rexp = f"(1/(1+EXP(-({ar_sum}))))"
                netlist_lines.append(f".output ({r_nodes[i]}) IF((state==2), {rexp}, V({r_nodes[i]}))")

            for j in range(H):
                az_x = '+'.join([f"V({X[p]})*({_format_coefficient(Wi_z[j,p])})" for p in range(in_dim)]) if in_dim>0 else ''
                az_h = '+'.join([f"V({lh_nodes[q]})*({_format_coefficient(Wh_z[j,q])})" for q in range(H)]) if H>0 else ''
                az_bias = f"({_format_coefficient(float(bi_z[j]) + float(bh_z[j]))})"
                if az_x and az_h:
                    az_sum = f"{az_x}+{az_h}+{az_bias}"
                elif az_x:
                    az_sum = f"{az_x}+{az_bias}"
                elif az_h:
                    az_sum = f"{az_h}+{az_bias}"
                else:
                    az_sum = f"{az_bias}"
                zexpr = f"(1/(1+EXP(-({az_sum}))))"
                netlist_lines.append(f".output ({z_nodes[j]}) IF((state==2), {zexpr}, V({z_nodes[j]}))")

            for j in range(H):
                nx_x = '+'.join([f"V({X[p]})*({_format_coefficient(Wi_n[j,p])})" for p in range(in_dim)]) if in_dim>0 else ''
                nx_bias = f"({_format_coefficient(bi_n[j])})"
                if nx_x:
                    nx_sum = f"{nx_x}+{nx_bias}"
                else:
                    nx_sum = f"{nx_bias}"
                netlist_lines.append(f".output ({nx_nodes[j]}) IF((state==2), ({nx_sum}), V({nx_nodes[j]}))")

            for j in range(H):
                hh_terms = '+'.join([f"({_format_coefficient(Wh_n[j,i])})*V({lh_nodes[i]})" for i in range(H)]) if H>0 else ''
                hh_bias  = f"({_format_coefficient(bh_n[j])})"
                if hh_terms:
                    hh_sum = f"{hh_terms}+{hh_bias}"
                else:
                    hh_sum = f"{hh_bias}"
                netlist_lines.append(f".output ({hh_nodes[j]}) IF((state==2), ({hh_sum}), V({hh_nodes[j]}))")
                netlist_lines.append(f".output ({nh_nodes[j]}) IF((state==2), ( V({r_nodes[j]}) * V({hh_nodes[j]}) ), V({nh_nodes[j]}))")

            for j in range(H):
                netlist_lines.append(f".output ({n_nodes[j]}) IF((state==2), TANH( V({nx_nodes[j]}) + V({nh_nodes[j]}) ), V({n_nodes[j]}))")

            for j in range(H):
                update = f"( (1 - V({z_nodes[j]})) * V({n_nodes[j]}) + V({z_nodes[j]}) * V({lh_nodes[j]}) )"
                netlist_lines.append(f".output ({out_nodes[j]}) IF((state==2), {update}, V({out_nodes[j]}))")

            netlist_lines.append(".endmachine")

            current_nodes = [n.upper() for n in out_nodes]
            saved_h_nodes = current_nodes[:]
            last_semantics = "h_only"
        elif layer["type"] == "lstmcell":
            netlist_lines.append("* LSTMCell (.machine gated; inline compute)")
            cell_layer_index += 1
            in_dim = layer["input_size"]
            H = layer["hidden_size"]
            # Use processed features for X (exclude CLK and latched state nets)
            _feats = current_nodes
            if len(_feats) != in_dim:
                raise ValueError(f"Cell input_size={in_dim} but feature nodes={len(_feats)}")
            X = _feats[:in_dim]
            W_ih = layer["W_ih"]; W_hh = layer["W_hh"]
            b_ih = layer["b_ih"]; b_hh = layer["b_hh"]
            Wi_i, Wi_f, Wi_g, Wi_o = W_ih[0:H,:], W_ih[H:2*H,:], W_ih[2*H:3*H,:], W_ih[3*H:4*H,:]
            Wh_i, Wh_f, Wh_g, Wh_o = W_hh[0:H,:], W_hh[H:2*H,:], W_hh[2*H:3*H,:], W_hh[3*H:4*H,:]
            bi_i, bi_f, bi_g, bi_o = b_ih[0:H], b_ih[H:2*H], b_ih[2*H:3*H], b_ih[3*H:4*H]
            bh_i, bh_f, bh_g, bh_o = b_hh[0:H], b_hh[H:2*H], b_hh[2*H:3*H], b_hh[3*H:4*H]
            c_nodes = []
            h_nodes = []
            lc_nodes = []
            lh_nodes = []
            for j in range(H):
                c_name = f"COUT{cell_layer_index}_{j+1}".upper()
                h_name = f"HOUT{cell_layer_index}_{j+1}".upper()
                lc_name = f"LC{cell_layer_index}_{j+1}".upper()
                lh_name = f"LH{cell_layer_index}_{j+1}".upper()
                c_nodes.append(c_name)
                h_nodes.append(h_name)
                lc_nodes.append(lc_name)
                lh_nodes.append(lh_name)
                internal_nodes.update((c_name, h_name, lc_name, lh_name))
                netlist_lines.append(f"R_LSTM{cell_layer_index}_C{j+1} {c_name} 0 1k")
                netlist_lines.append(f"R_LSTM{cell_layer_index}_H{j+1} {h_name} 0 1k")
                netlist_lines.append(f"R_LSTM{cell_layer_index}_LC{j+1} {lc_name} 0 1k")
                netlist_lines.append(f"R_LSTM{cell_layer_index}_LH{j+1} {lh_name} 0 1k")
            netlist_lines.append(".machine")
            netlist_lines.append(".state LO 0")
            netlist_lines.append(".state LATCH 1")
            netlist_lines.append(".state HI 2")
            netlist_lines.append(".rule LO LATCH V(CLK)>.5")
            netlist_lines.append(".rule LATCH HI V(CLK)>.9")
            netlist_lines.append(".rule * LO V(CLK)<.5")
            for j in range(H):
                netlist_lines.append(f".output ({lh_nodes[j]}) IF((state==1), V({h_nodes[j]}), V({lh_nodes[j]}))")
                netlist_lines.append(f".output ({lc_nodes[j]}) IF((state==1), V({c_nodes[j]}), V({lc_nodes[j]}))")
            for j in range(H):
                ai = "+".join([f"V({X[i]})*({_format_coefficient(Wi_i[j,i])})" for i in range(in_dim)]) + "+" + "+".join([f"V({lh_nodes[i]})*({_format_coefficient(Wh_i[j,i])})" for i in range(H)]) + f"+({_format_coefficient(float(bi_i[j]) + float(bh_i[j]))})"
                af = "+".join([f"V({X[i]})*({_format_coefficient(Wi_f[j,i])})" for i in range(in_dim)]) + "+" + "+".join([f"V({lh_nodes[i]})*({_format_coefficient(Wh_f[j,i])})" for i in range(H)]) + f"+({_format_coefficient(float(bi_f[j]) + float(bh_f[j]))})"
                ag = "+".join([f"V({X[i]})*({_format_coefficient(Wi_g[j,i])})" for i in range(in_dim)]) + "+" + "+".join([f"V({lh_nodes[i]})*({_format_coefficient(Wh_g[j,i])})" for i in range(H)]) + f"+({_format_coefficient(float(bi_g[j]) + float(bh_g[j]))})"
                ao = "+".join([f"V({X[i]})*({_format_coefficient(Wi_o[j,i])})" for i in range(in_dim)]) + "+" + "+".join([f"V({lh_nodes[i]})*({_format_coefficient(Wh_o[j,i])})" for i in range(H)]) + f"+({_format_coefficient(float(bi_o[j]) + float(bh_o[j]))})"
                iexpr = f"(1/(1+EXP(-({ai}))))"
                fexpr = f"(1/(1+EXP(-({af}))))"
                gexpr = f"(TANH({ag}))"
                oexpr = f"(1/(1+EXP(-({ao}))))"
                cnext = f"(({fexpr})*V({lc_nodes[j]}) + ({iexpr})*({gexpr}))"
                hnext = f"(({oexpr})*TANH({cnext}))"
                netlist_lines.append(f".output ({c_nodes[j]}) IF((state==2), {cnext}, V({c_nodes[j]}))")
                netlist_lines.append(f".output ({h_nodes[j]}) IF((state==2), {hnext}, V({h_nodes[j]}))")
            netlist_lines.append(".endmachine")
            current_nodes = [n.upper() for n in h_nodes]
            saved_h_nodes = current_nodes[:]
            saved_c_nodes = [n.upper() for n in c_nodes]
            last_semantics = "lstm_h"
        else:
            raise NotImplementedError(f"Unsupported layer type: {layer['type']}")

    # Determine output ports and build header
    final_count = len(current_nodes)
    expected_final_count = len(selected_indices) if pruned_outputs else full_output_count
    if final_count != expected_final_count:
        raise ValueError("Generated output dimension does not match the model output dimension.")
    if output_ports is None:
        output_ports = [f"NNOUT{i+1}" for i in range(full_output_count)]
    output_ports = _validate_ports(output_ports, "output port")
    if len(output_ports) != full_output_count:
        raise ValueError(
            f"Output port count ({len(output_ports)}) does not match model output dimension ({full_output_count}). "
            f"Pass a list of {full_output_count} names to output_ports."
        )
    if output_mask is not None:
        header_ports = [output_ports[i] for i in selected_indices]
    else:
        header_ports = output_ports
    output_names = {port.upper() for port in header_ports}
    if set(input_names) & output_names:
        raise ValueError("Input and output port names must be distinct.")
    conflicts = (set(input_names) | output_names) & internal_nodes
    if conflicts:
        raise ValueError(f"Port names conflict with generated internal nodes: {', '.join(sorted(conflicts))}.")
    header = f".SUBCKT {subckt_name} " + " ".join(input_ports) + (" " + " ".join(header_ports) if header_ports else "")
    # Insert header at top of file
    netlist_lines.insert(0, header)

    # Connect the final internal node(s) to the external output port(s) using behavioral sources.
    if final_count == 0:
        netlist_lines.append("* No final nodes to connect")
    else:
        if output_mask is not None:
            if pruned_outputs:
                selected_nodes = current_nodes
            else:
                selected_nodes = [current_nodes[i] for i in selected_indices]
            selected_ports = [output_ports[i] for i in selected_indices]
            selected_acts = [output_activation[i] for i in selected_indices] if output_activation is not None else None
        else:
            selected_nodes = current_nodes
            selected_ports = output_ports
            selected_acts = output_activation

        if len(selected_nodes) == 1 and len(selected_ports) == 1:
            final_node = selected_nodes[0]
            netlist_lines.append(f"* Connect final internal node {final_node} to external output {selected_ports[0]}")
            expr = f"V({final_node})"
            if selected_acts:
                expr = _build_activation_expr(expr, selected_acts[0])
            netlist_lines.append(f"B_OUT {selected_ports[0]} 0 V={expr}".upper())
        else:
            netlist_lines.append("* Connect final internal nodes to multiple external outputs")
            for idx, (node, outp) in enumerate(zip(selected_nodes, selected_ports), start=1):
                expr = f"V({node})"
                if selected_acts:
                    expr = _build_activation_expr(expr, selected_acts[idx - 1])
                netlist_lines.append(f"B_OUT{idx} {outp} 0 V={expr}".upper())
    # Add alias outputs for hidden state (HOUT*) if defined
    # States are internal and updated via the .machine; no alias B-sources are emitted.
    netlist_lines.append(f".ENDS {subckt_name}")
    return "\n".join(netlist_lines)

def export_model_to_ltspice(
    model,
    filename="MODEL_SUBCKT.SP",
    subckt_name="NETLISTSUBCKT",
    input_ports=None,
    output_ports=None,
    output_activation: Optional[List[str]] = None,
    output_mask: Optional[List[bool]] = None,
    verbose=True,
):
    """
    Extracts parameters from an nn.Sequential PyTorch model and exports an LTspice subcircuit
    netlist to a file. The file is written in ASCII encoding.
    - If output_ports is None, NNOUT* ports are auto-assigned; mismatch with model output size raises ValueError.
    - Explicit input_ports for recurrent models must include CLK. Extra trailing data ports
      are allowed when the first size-defining layer is Linear, for legacy schematic compatibility.
    - output_activation applies optional per-output activation at the final outputs (see generate_ltspice_subckt).
    - output_mask selects which outputs are exported while keeping the full output dimension checks.
    - Examples:
      output_activation=["tanh", None, "clamp(-1,1)"], output_mask=[True, False, True]
    """
    layers_info = extract_layers(model)
    netlist = generate_ltspice_subckt(
        layers_info,
        subckt_name,
        input_ports,
        output_ports=output_ports,
        output_activation=output_activation,
        output_mask=output_mask,
    )
    with open(filename, "w", encoding="ascii") as f:
        f.write(netlist)
    if verbose:
        print(f"Exported model to LTspice subcircuit netlist in '{filename}'.")

if __name__ == "__main__":
    # Example 1: MLP (Linear -> ReLU -> Linear -> ReLU -> Linear)
    MLP_model = nn.Sequential(
        nn.Linear(19, 32),
        nn.ReLU(),
        nn.Linear(32, 16),
        nn.ReLU(),
        nn.Linear(16, 1),
        nn.Sigmoid()
    )
    MLP_model.eval()
    export_model_to_ltspice(MLP_model, filename="TEST_MODEL_MLP.SP", subckt_name="TESTMLP")

    # Example 2: GRUCell -> Linear -> Tanh
    GRU_model = nn.Sequential(
        nn.GRUCell(input_size=5, hidden_size=4),
        nn.Linear(4, 1),
        nn.Tanh()
    )
    GRU_model.eval()
    export_model_to_ltspice(GRU_model, filename="TEST_MODEL_GRUCELL.SP", subckt_name="TESTGRUCELL")
    
    # Example 3: LSTMCell -> Linear -> Tanh
    LSTM_model = nn.Sequential(
        nn.LSTMCell(input_size=5, hidden_size=4),
        nn.Linear(4, 1),
        nn.Tanh()
    )
    LSTM_model.eval()
    export_model_to_ltspice(LSTM_model, filename="TEST_MODEL_LSTMCELL.SP", subckt_name="TESTLSTMCELL")

    # Example 4: RNNCell -> Linear -> Tanh
    RNN_model = nn.Sequential(
        nn.RNNCell(input_size=5, hidden_size=4),
        nn.Linear(4, 1),
        nn.Tanh()
    )
    RNN_model.eval()
    export_model_to_ltspice(RNN_model, filename="TEST_MODEL_RNNCELL.SP", subckt_name="TESTRNNCELL")

    # Example 5: Linear -> ReLU -> GRUCell -> Linear -> Tanh
    LinGRU_model = nn.Sequential(
        nn.Linear(7, 32),
        nn.ReLU(),
        nn.GRUCell(input_size=32, hidden_size=32),
        nn.Linear(32, 1),
        nn.Tanh()
    )
    LinGRU_model.eval()
    export_model_to_ltspice(LinGRU_model, filename="TEST_MODEL_LINGRUCELL.SP", subckt_name="TESTLINGRUCELL")

    # Example 6: Linear -> ReLU -> LSTMCell -> Linear -> Tanh
    LinLSTM_model = nn.Sequential(
        nn.Linear(7, 32),
        nn.ReLU(),
        nn.LSTMCell(input_size=32, hidden_size=32),
        nn.Linear(32, 1),
        nn.Tanh()
    )
    LinLSTM_model.eval()
    export_model_to_ltspice(LinLSTM_model, filename="TEST_MODEL_LINLSTMCELL.SP", subckt_name="TESTLINLSTMCELL")

    # Example 7: Linear -> ReLU -> LSTMCell -> LSTMCell -> Linear -> Tanh
    MultiLSTM_model = nn.Sequential(
        nn.Linear(7, 16),
        nn.ReLU(),
        nn.LSTMCell(input_size=16, hidden_size=16),
        nn.LSTMCell(input_size=16, hidden_size=16),
        nn.Linear(16, 1),
        nn.Tanh()
    )
    MultiLSTM_model.eval()
    export_model_to_ltspice(MultiLSTM_model, filename="TEST_MODEL_MULTILSTMCELL.SP", subckt_name="TESTMULTILSTMCELL")


