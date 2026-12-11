"""Grover's algorithm for a search space with multiple marked elements."""

import math

from qiskit import QuantumCircuit
from qiskit.circuit.library import DiagonalGate
from qiskit.primitives import StatevectorSampler


def build_oracle(num_qubits, marked_states):
    num_states = 1 << num_qubits
    diagonal = [1.0] * num_states
    for state in marked_states:
        diagonal[state] = -1.0

    oracle = QuantumCircuit(num_qubits, name="oracle")
    oracle.append(DiagonalGate(diagonal), range(num_qubits))
    return oracle


def build_diffusion(num_qubits):
    """Return the Grover diffusion operator  H^n (2|0><0| - I) H^n."""
    diffusion = QuantumCircuit(num_qubits, name="diffusion")
    diffusion.h(range(num_qubits))
    diffusion.x(range(num_qubits))

    if num_qubits == 1:
        diffusion.z(0)
    else:
        diffusion.h(num_qubits - 1)
        diffusion.mcx(list(range(num_qubits - 1)), num_qubits - 1)
        diffusion.h(num_qubits - 1)

    diffusion.x(range(num_qubits))
    diffusion.h(range(num_qubits))
    return diffusion


def optimal_iterations(num_qubits, num_marked):
    """Number of Grover iterations that maximises the marked-state probability."""
    num_states = 1 << num_qubits
    theta = math.asin(math.sqrt(num_marked / num_states))
    return max(1, round(math.pi / (4 * theta) - 0.5))


def grovers_algorithm(num_qubits, marked_states, iterations=None):
    """Build a Grover circuit that amplifies a set of marked states."""
    marked_states = list(marked_states)
    if not marked_states:
        raise ValueError("at least one marked state is required")
    if iterations is None:
        iterations = optimal_iterations(num_qubits, len(marked_states))

    oracle = build_oracle(num_qubits, marked_states)
    diffusion = build_diffusion(num_qubits)

    circuit = QuantumCircuit(num_qubits, name="grover")
    circuit.h(range(num_qubits))
    for _ in range(iterations):
        circuit.compose(oracle, inplace=True)
        circuit.compose(diffusion, inplace=True)
    circuit.measure_all()
    return circuit, iterations


def run(num_qubits, marked_states, shots=1024, iterations=None):
    """Run Grover's algorithm and return the measured bitstring counts."""
    circuit, iterations = grovers_algorithm(num_qubits, marked_states, iterations)
    sampler = StatevectorSampler()
    result = sampler.run([circuit], shots=shots).result()
    counts = result[0].data.meas.get_counts()
    return counts, iterations



