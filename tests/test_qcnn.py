from __future__ import annotations

import pytest
import torch

from contribution.hqcnn.qcnn import NaQaHQCNN, _encode_circuit, _entangling_pairs
from contribution.hqcnn.config import EntanglingPattern, QCNNConfig

BATCH = 8
ATOL = 1e-6


@pytest.fixture
def model() -> NaQaHQCNN:
    return NaQaHQCNN(in_channels=3, n_classes=7).eval()


@pytest.fixture
def images() -> torch.Tensor:
    torch.manual_seed(0)
    return torch.randn(BATCH, 3, QCNNConfig.IMAGE_SIZE, QCNNConfig.IMAGE_SIZE)


@pytest.mark.parametrize('in_channels', [1, 3])
def test_accepts_both_dataset_channel_counts(in_channels):
    model = NaQaHQCNN(in_channels=in_channels, n_classes=7).eval()
    x = torch.randn(BATCH, in_channels, QCNNConfig.IMAGE_SIZE, QCNNConfig.IMAGE_SIZE)
    assert model._extract_features(x).shape == (BATCH, QCNNConfig.flat_features())


def test_first_conv_block_halves_and_widens(model, images):
    half = QCNNConfig.IMAGE_SIZE // QCNNConfig.POOL_SIZE
    assert model.features[:4](images).shape == (BATCH, QCNNConfig.CONV1_CHANNELS, half, half)


def test_second_conv_block_halves_and_widens_again(model, images):
    size = QCNNConfig.spatial_size()
    assert model.features(images).shape == (BATCH, QCNNConfig.CONV2_CHANNELS, size, size)


def test_flatten_keeps_the_batch_axis(model, images):
    features = model._extract_features(images)
    assert features.ndim == 2
    assert features.shape[0] == BATCH


def test_flat_features_matches_the_actual_extractor_output(model, images):
    assert model._extract_features(images).shape[1] == QCNNConfig.flat_features()


def test_pooling_layer_count_matches_the_config():
    model = NaQaHQCNN(in_channels=3, n_classes=7)
    pools = [m for m in model.features if isinstance(m, torch.nn.MaxPool2d)]
    assert len(pools) == QCNNConfig.N_POOLS


def test_pre_net_crushes_784_to_n_qubits(model, images):
    angles = model.pre_net(model._extract_features(images))
    assert angles.shape == (BATCH, QCNNConfig.N_QUBITS)


def test_squash_bounds_angles_to_one_turn(model, images):
    angles = model._squash(model.pre_net(model._extract_features(images)))
    assert angles.shape == (BATCH, QCNNConfig.N_QUBITS)
    assert angles.abs().max().item() <= QCNNConfig.ANGLE_SCALE + ATOL


def test_squash_bounds_absurd_inputs():
    extreme = torch.tensor([-1e9, -1e3, 0.0, 1e3, 1e9])
    squashed = NaQaHQCNN._squash(extreme)
    assert torch.isfinite(squashed).all()
    assert NaQaHQCNN._squash(extreme.double()).abs().max().item() <= QCNNConfig.ANGLE_SCALE
    assert squashed.abs().max().item() <= QCNNConfig.ANGLE_SCALE + ATOL


def test_squash_is_odd_and_zero_preserving():
    z = torch.tensor([0.3, -1.7, 4.2])
    torch.testing.assert_close(NaQaHQCNN._squash(-z), -NaQaHQCNN._squash(z))
    torch.testing.assert_close(NaQaHQCNN._squash(torch.zeros(3)), torch.zeros(3))


def test_squash_adds_no_parameters(model):
    named = dict(model.named_parameters())
    assert not [k for k in named if 'squash' in k]


def test_head_takes_the_bottleneck_width_not_the_feature_width(model):
    assert model.classifier.in_features == QCNNConfig.N_QUBITS
    assert model.classifier.out_features == 7


def test_gradients_reach_the_convolutions_through_the_squash(model, images):
    angles = model._squash(model.pre_net(model._extract_features(images)))
    angles.sum().backward()

    first_conv = model.features[0]
    assert first_conv.weight.grad is not None
    assert torch.isfinite(first_conv.weight.grad).all()
    assert first_conv.weight.grad.abs().sum() > 0


@pytest.mark.parametrize('pattern', QCNNConfig.ENTANGLING_PATTERNS)
def test_every_configured_pattern_builds(pattern):
    model = NaQaHQCNN(in_channels=3, n_classes=7, entangling_pattern=pattern)
    assert model.entangling_pattern == pattern


def test_unknown_pattern_is_rejected():
    with pytest.raises(ValueError, match='unknown entangling pattern'):
        NaQaHQCNN(in_channels=3, n_classes=7, entangling_pattern='all-to-all')


def test_no_entanglement_flag_overrides_the_pattern():
    model = NaQaHQCNN(in_channels=3, n_classes=7,
                      entangling_pattern=EntanglingPattern.RING, no_entanglement=True)
    assert model.entangling_pattern == EntanglingPattern.NONE


def test_ring_closes_the_register_and_brick_does_not():
    ring = _entangling_pairs(EntanglingPattern.RING, QCNNConfig.N_QUBITS)
    brick = _entangling_pairs(EntanglingPattern.BRICK, QCNNConfig.N_QUBITS)
    closing = (QCNNConfig.N_QUBITS - 1, 0)
    assert closing in ring
    assert closing not in brick
    assert len(ring) == len(brick) + 1


def test_brick_and_chain_share_a_coupling_graph_but_differ_in_order():
    brick = _entangling_pairs(EntanglingPattern.BRICK, QCNNConfig.N_QUBITS)
    chain = _entangling_pairs(EntanglingPattern.CHAIN, QCNNConfig.N_QUBITS)
    assert set(brick) == set(chain)
    assert brick != chain


def test_brick_applies_even_pairs_before_odd_pairs():
    brick = _entangling_pairs(EntanglingPattern.BRICK, 6)
    assert brick == [(0, 1), (2, 3), (4, 5), (1, 2), (3, 4)]


def test_no_entanglement_emits_no_two_qubit_gates():
    assert _entangling_pairs(EntanglingPattern.NONE, QCNNConfig.N_QUBITS) == []


@pytest.mark.parametrize('pattern', QCNNConfig.ENTANGLING_PATTERNS)
def test_reported_gate_count_matches_the_emitted_pairs(pattern):
    emitted = len(_entangling_pairs(pattern, QCNNConfig.N_QUBITS))
    assert QCNNConfig.two_qubit_gates_per_layer(pattern) == emitted


def test_entanglement_changes_the_state_and_none_leaves_a_product_state():
    torch.manual_seed(0)
    angles = torch.rand(BATCH, QCNNConfig.N_QUBITS) * QCNNConfig.ANGLE_SCALE
    weights = torch.rand(QCNNConfig.DEPTH, QCNNConfig.N_QUBITS)

    states = {
        pattern: _encode_circuit(angles, weights, pattern)
        for pattern in QCNNConfig.ENTANGLING_PATTERNS
    }

    # A product state factorises, so its 2x2 reshape has rank 1 at every cut.
    # Entangled states do not, which is what the ablation is meant to isolate.
    def max_schmidt_rank(state):
        half = QCNNConfig.N_QUBITS // 2
        block = state.reshape(state.shape[0], 2 ** half, -1)
        return int(torch.linalg.matrix_rank(block, atol=ATOL).max().item())

    assert max_schmidt_rank(states[EntanglingPattern.NONE]) == 1
    for pattern in (EntanglingPattern.RING, EntanglingPattern.BRICK,
                    EntanglingPattern.CHAIN):
        assert max_schmidt_rank(states[pattern]) > 1

    assert not torch.allclose(states[EntanglingPattern.RING],
                              states[EntanglingPattern.BRICK], atol=ATOL)


def test_expectation_values_are_one_per_qubit_and_bounded(model, images):
    z = model._quantum_features(
        model._squash(model.pre_net(model._extract_features(images))))
    assert z.shape == (BATCH, QCNNConfig.N_QUBITS)
    assert z.dtype == torch.float32
    assert z.min().item() >= -1.0 - ATOL
    assert z.max().item() <= 1.0 + ATOL


def test_ground_state_measures_all_plus_one(model):
    # Zero angles and zero weights leave every qubit in |0>, where <Z> = +1.
    # The entangler cannot change that: CNOT acts trivially on |0...0>.
    with torch.no_grad():
        model.q_weights.zero_()
        z = model._quantum_features(torch.zeros(2, QCNNConfig.N_QUBITS))
    torch.testing.assert_close(z, torch.ones_like(z))


def test_ry_pi_flips_only_its_own_qubit():
    # Without an entangler the circuit is a product, so RY(pi) on one wire must
    # send that qubit's <Z> to -1 and leave every other qubit at +1. This is the
    # assertion that catches a wire-index or PauliZ-target mix-up.
    model = NaQaHQCNN(in_channels=3, n_classes=7, no_entanglement=True).eval()
    with torch.no_grad():
        model.q_weights.zero_()
        for flipped in range(QCNNConfig.N_QUBITS):
            angles = torch.zeros(1, QCNNConfig.N_QUBITS)
            angles[0, flipped] = torch.pi
            z = model._quantum_features(angles)[0]
            expected = torch.ones(QCNNConfig.N_QUBITS)
            expected[flipped] = -1.0
            torch.testing.assert_close(z, expected)


def test_angle_order_matches_readout_order():
    # Shuffling the angles must shuffle the readout the same way, or the stack
    # order and the measured wire order disagree. Only the uniform circuit is
    # permutation-equivariant: per-qubit weights and the ring both break the
    # symmetry, so they are removed to isolate the wire-order claim.
    model = NaQaHQCNN(in_channels=3, n_classes=7, no_entanglement=True).eval()
    angles = torch.tensor([[0.3, -1.1, 2.0, 0.7]])
    order = [2, 0, 3, 1]
    with torch.no_grad():
        model.q_weights.zero_()
        straight = model._quantum_features(angles)[0][order]
        shuffled = model._quantum_features(angles[:, order])[0]
    torch.testing.assert_close(straight, shuffled)


@pytest.mark.parametrize('in_channels', [1, 3])
def test_forward_returns_one_logit_per_class(in_channels):
    # The head is the difference between n_qubits and n_classes columns, and
    # both are plausible shapes -- a missing classifier call shows up here.
    n_classes = 7
    model = NaQaHQCNN(in_channels=in_channels, n_classes=n_classes).eval()
    x = torch.randn(BATCH, in_channels, QCNNConfig.IMAGE_SIZE, QCNNConfig.IMAGE_SIZE)
    logits = model(x)
    assert logits.shape == (BATCH, n_classes)
    assert torch.isfinite(logits).all()


def test_forward_returns_raw_logits_not_probabilities(model, images):
    # CrossEntropyLoss applies log_softmax itself; a softmax inside forward
    # would double-apply it and silently flatten the gradients.
    logits = model(images)
    assert not torch.allclose(logits.sum(dim=1), torch.ones(BATCH), atol=1e-3)
    assert not torch.allclose(logits.exp().sum(dim=1), torch.ones(BATCH), atol=1e-3)


def test_every_trainable_block_receives_gradient(images):
    # One real backward pass over the whole dressed circuit: conv -> pre_net ->
    # circuit -> head. q_weights is the one that silently failed before the
    # encoding loop was restored, so it is asserted by name.
    model = NaQaHQCNN(in_channels=3, n_classes=7)
    loss = torch.nn.CrossEntropyLoss()(model(images), torch.randint(0, 7, (BATCH,)))
    loss.backward()

    tracked = {
        'conv0': model.features[0].weight,
        'pre_net': model.pre_net.weight,
        'q_weights': model.q_weights,
        'classifier': model.classifier.weight,
    }
    for name, tensor in tracked.items():
        assert tensor.grad is not None, name
        assert torch.isfinite(tensor.grad).all(), name
        assert tensor.grad.abs().sum() > 0, name


def test_no_parameter_is_left_out_of_the_optimizer(model):
    # q_weights must be an nn.Parameter, not a bare tensor, or the optimizer
    # never sees the circuit and the quantum block stays frozen at init.
    registered = dict(model.named_parameters())
    assert 'q_weights' in registered
    assert registered['q_weights'].requires_grad
    assert registered['q_weights'].numel() == QCNNConfig.circuit_parameters()


def test_a_training_step_changes_every_block_including_the_circuit(images):
    # The end-to-end guard before real training: one SGD step must move the
    # circuit angles, not just the classical layers.
    torch.manual_seed(0)
    model = NaQaHQCNN(in_channels=3, n_classes=7)
    optimiser = torch.optim.SGD(model.parameters(), lr=0.1)
    before = {k: v.detach().clone() for k, v in model.named_parameters()}

    optimiser.zero_grad()
    torch.nn.CrossEntropyLoss()(model(images), torch.randint(0, 7, (BATCH,))).backward()
    optimiser.step()

    moved = {k for k, v in model.named_parameters() if not torch.equal(before[k], v)}
    assert 'q_weights' in moved
    assert 'pre_net.weight' in moved
    assert 'classifier.weight' in moved
    assert 'features.0.weight' in moved


def test_loss_decreases_on_a_single_batch(images):
    # Overfitting one batch is the cheapest evidence that the hybrid stack can
    # learn at all. If this stalls, training on the real dataset will too.
    torch.manual_seed(0)
    model = NaQaHQCNN(in_channels=3, n_classes=7)
    labels = torch.randint(0, 7, (BATCH,))
    optimiser = torch.optim.Adam(model.parameters(), lr=0.05)
    criterion = torch.nn.CrossEntropyLoss()

    first = criterion(model(images), labels).item()
    for _ in range(30):
        optimiser.zero_grad()
        criterion(model(images), labels).backward()
        optimiser.step()
    last = criterion(model(images), labels).item()

    assert last < first


def test_eval_mode_is_deterministic(model, images):
    # BatchNorm in train mode makes the output batch-dependent; training loops
    # that forget model.eval() produce unrepeatable validation numbers.
    torch.testing.assert_close(model(images), model(images))


def test_batchnorm_makes_train_mode_batch_dependent(model, images):
    # The converse of the above, stated so the eval() requirement is not taken
    # on faith: a single sample scored alone differs from the same sample
    # scored inside a batch while the running statistics are still updating.
    model.train()
    batched = model(images)[0]
    alone = model(images[:1])[0]
    assert not torch.allclose(batched, alone, atol=1e-3)


def test_a_single_sample_batch_survives_eval(model):
    # Batch size 1 breaks BatchNorm in train mode, and the angle broadcasting
    # through the QNode is the other place a degenerate batch axis can collapse.
    logits = model(torch.randn(1, 3, QCNNConfig.IMAGE_SIZE, QCNNConfig.IMAGE_SIZE))
    assert logits.shape == (1, 7)
    assert torch.isfinite(logits).all()


def test_samples_are_scored_independently(model, images):
    # Angle broadcasting is per-sample: reordering the batch must reorder the
    # logits and nothing else. A weight tensor given a batch axis by mistake,
    # or a reshape that mixes samples, fails here.
    order = torch.randperm(BATCH)
    torch.testing.assert_close(model(images)[order], model(images[order]))


def test_saturated_angles_still_produce_finite_gradients():
    # tanh saturates at +-pi, so extreme pre_net outputs are the realistic
    # worst case for vanishing or NaN gradients entering the circuit.
    model = NaQaHQCNN(in_channels=3, n_classes=7)
    angles = model._squash(torch.full((BATCH, QCNNConfig.N_QUBITS), 1e4))
    model._quantum_features(angles).sum().backward()
    assert torch.isfinite(model.q_weights.grad).all()


@pytest.mark.parametrize('pattern', QCNNConfig.ENTANGLING_PATTERNS)
def test_every_pattern_trains_end_to_end(pattern, images):
    # Each ablation arm has to survive a backward pass, including 'none':
    # the no-entanglement circuit is what the headline result is compared to.
    model = NaQaHQCNN(in_channels=3, n_classes=7, entangling_pattern=pattern)
    torch.nn.CrossEntropyLoss()(model(images), torch.randint(0, 7, (BATCH,))).backward()
    assert model.q_weights.grad.abs().sum() > 0
    assert torch.isfinite(model.q_weights.grad).all()
