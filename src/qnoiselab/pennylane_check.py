"""Optional cross-framework verification using PennyLane's default.mixed backend."""
import numpy as np
from .simulator import Noise, simulate

def check(n, gates, noise=Noise(), scale=1.0):
    import pennylane as qml
    device=qml.device("default.mixed",wires=n)
    p=0 if scale==0 else 1-(1-noise.depolarizing)**scale
    d=0 if scale==0 else 1-(1-noise.damping)**scale

    @qml.qnode(device)
    def circuit():
        for gate in gates:
            qml.QubitUnitary(gate.u,wires=gate.wires)
            for wire in gate.wires:
                # PennyLane p denotes total nonidentity Pauli probability.
                if p:
                    qml.DepolarizingChannel(3*p/4,wires=wire)
                if d:
                    qml.AmplitudeDamping(d,wires=wire)
        return qml.density_matrix(wires=range(n))

    return float(np.max(np.abs(np.asarray(circuit())-simulate(n,gates,noise,scale))))
