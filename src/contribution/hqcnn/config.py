from __future__ import annotations

import math

# CNOT topology for the variational block.
#   RING  closes q_{n-1} -> q_0, so no qubit sits at an edge.
#   BRICK is the Xanadu reference implementation's even-then-odd pairs.
#   CHAIN is Mari Eq. (13).
#   NONE  is the no-entanglement ablation.
class EntanglingPattern:
    RING = 'ring'
    BRICK = 'brick'
    CHAIN = 'chain'
    NONE = 'none'

    @classmethod
    def all(cls) -> tuple[str, ...]:
        return (cls.RING, cls.BRICK, cls.CHAIN, cls.NONE)


class QCNNConfig:
    # This class contains configuration parameters for the QCNN model.
    IMAGE_SIZE = 28
    # The number of channels in the first convolutional layer.
    CONV1_CHANNELS = 8
    # The number of channels in the second convolutional layer.
    CONV2_CHANNELS = 16
    # The kernel size for the convolutional layers.
    KERNEL_SIZE = 3
    # The padding size for the convolutional layers.
    PADDING = 1
    # The size of the pooling window.
    POOL_SIZE = 2
    # The number of pooling layers.
    N_POOLS = 2
    # The bottleneck width: how many of the 784 features reach the circuit.
    N_QUBITS = 4
    # Angle bound; Mari Eq. (11) uses pi/2.
    # Why pi?
    # Because the RY rotation is periodic with period 2pi, and the circuit is symmetric under a global phase shift of pi.
    # So we can restrict the angles to [-pi, pi] without loss of generality.
    ANGLE_SCALE = math.pi
    # Trainable layers in the variational block.
    DEPTH = 2
    # CNOT topology; see EntanglingPattern above.
    ENTANGLING_PATTERN = EntanglingPattern.RING
    ENTANGLING_PATTERNS = EntanglingPattern.all()
    # Rotations per qubit per layer: RY only -- Mari Eq. (12).
    ROTATIONS_PER_LAYER = 1

    # The number of fully connected layers.
    @classmethod
    def spatial_size(cls) -> int:
        return cls.IMAGE_SIZE // cls.POOL_SIZE ** cls.N_POOLS

    # The number of features after flattening the output of the convolutional layers.
    @classmethod
    def flat_features(cls) -> int:
        return cls.CONV2_CHANNELS * cls.spatial_size() ** 2

    # The number of trainable circuit angles: rotations * n_qubits * depth.
    @classmethod
    def circuit_parameters(cls) -> int:
        return cls.ROTATIONS_PER_LAYER * cls.N_QUBITS * cls.DEPTH

    # Two-qubit gates per entangling layer. Ring closes the register, so it
    # spends one more CNOT than the open-boundary patterns.
    @classmethod
    def two_qubit_gates_per_layer(cls, pattern: str | None = None) -> int:
        pattern = cls.ENTANGLING_PATTERN if pattern is None else pattern
        if pattern not in cls.ENTANGLING_PATTERNS:
            raise ValueError(
                f'unknown entangling pattern {pattern!r}; '
                f'expected one of {cls.ENTANGLING_PATTERNS}'
            )
        if pattern == EntanglingPattern.NONE or cls.N_QUBITS < 2:
            return 0
        # At two qubits the ring's closing gate would duplicate the chain's
        # only pair, so the circuit drops it and the ring becomes the chain.
        if pattern == EntanglingPattern.RING and cls.N_QUBITS > 2:
            return cls.N_QUBITS
        return cls.N_QUBITS - 1
