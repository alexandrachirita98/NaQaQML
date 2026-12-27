from __future__ import annotations

import pennylane as qml
import torch

from .base import HybridQCNN
from .config import EntanglingPattern, QCNNConfig

# default.qubit is PennyLane's dense state-vector simulator. The wire count is
# fixed at import, so an n_qubits ablation needs the device built per instance.
_device = qml.device('default.qubit', wires=QCNNConfig.N_QUBITS)


# CNOT (control, target) pairs for one entangling layer.
def _entangling_pairs(pattern: str, n_qubits: int) -> list[tuple[int, int]]:
    if pattern not in QCNNConfig.ENTANGLING_PATTERNS:
        raise ValueError(
            f'unknown entangling pattern {pattern!r}; '
            f'expected one of {QCNNConfig.ENTANGLING_PATTERNS}'
        )
    if pattern == EntanglingPattern.NONE or n_qubits < 2:
        return []

    chain = [(q, q + 1) for q in range(n_qubits - 1)]
    if pattern == EntanglingPattern.CHAIN:
        return chain
    if pattern == EntanglingPattern.BRICK:
        # The even pairs commute, so hardware executes them in one step:
        # depth 2 rather than n - 1, at the cost of the closing gate.
        return chain[::2] + chain[1::2]
    # RING: the chain, plus the wrap-around. At n == 2 the closing gate would
    # duplicate the chain's only pair, so the ring degenerates to the chain.
    if n_qubits > 2:
        return chain + [(n_qubits - 1, 0)]
    return chain


# The gate sequence, shared by both QNodes so the state-vector circuit the
# tests assert on is the same circuit the model runs.
def _apply_circuit(angles: torch.Tensor, weights: torch.Tensor, pattern: str) -> None:

    # Encode the input angles into the quantum state using RY rotations.
    for qubit in range(QCNNConfig.N_QUBITS):
        qml.RY(angles[:, qubit], wires=qubit)

    # Variational block: rotate, then entangle, once per layer. Keeping the
    # entangler inside the layer loop matters -- back-to-back CNOT layers with
    # no rotation between them partly cancel, and a rotation layer that never
    # sees an entangled state cannot use the correlation the previous one built.
    pairs = _entangling_pairs(pattern, QCNNConfig.N_QUBITS)
    for layer in range(QCNNConfig.DEPTH):
        for qubit in range(QCNNConfig.N_QUBITS):
            qml.RY(weights[layer, qubit], wires=qubit)

        for control, target in pairs:
            qml.CNOT(wires=[control, target])


# |0...0> is the device's implicit starting state. backprop differentiates the
# circuit as torch ops, so gradients reach pre_net without the parameter-shift
# rule. Mari Eq. (14): one local <Z> per qubit, each in [-1, 1].
@qml.qnode(_device, interface='torch', diff_method='backprop')
def _expval_circuit(angles: torch.Tensor, weights: torch.Tensor, pattern: str):
    _apply_circuit(angles, weights, pattern)
    return [qml.expval(qml.PauliZ(q)) for q in range(QCNNConfig.N_QUBITS)]


# Test-only: <Z> values cannot witness entanglement, so the ablation assertions
# need the amplitudes. Same gates, different measurement.
@qml.qnode(_device, interface='torch', diff_method='backprop')
def _encode_circuit(angles: torch.Tensor, weights: torch.Tensor, pattern: str):
    _apply_circuit(angles, weights, pattern)
    return qml.state()


class NaQaHQCNN(HybridQCNN):

    def __init__(
        self,
        in_channels: int,
        n_classes: int,
        entangling_pattern: str = QCNNConfig.ENTANGLING_PATTERN,
        no_entanglement: bool = False,
    ) -> None:
        super().__init__(in_channels, n_classes)
        # The ablation reads as a flag rather than a string callers have to
        # remember to pass, so the no-entanglement arm cannot be set by typo.
        pattern = EntanglingPattern.NONE if no_entanglement else entangling_pattern
        if pattern not in QCNNConfig.ENTANGLING_PATTERNS:
            raise ValueError(
                f'unknown entangling pattern {pattern!r}; '
                f'expected one of {QCNNConfig.ENTANGLING_PATTERNS}'
            )
        self.entangling_pattern = pattern

    # Mari Eq. (14). The QNode returns one (B,) tensor per qubit; stack to
    # (B, n_qubits) and match the classical layers' dtype -- expectation values
    # come back float64 and nn.Linear holds float32.
    def _quantum_features(self, angles: torch.Tensor) -> torch.Tensor:
        expvals = _expval_circuit(angles, self.q_weights, self.entangling_pattern)
        return torch.stack(expvals, dim=1).to(angles.dtype)
