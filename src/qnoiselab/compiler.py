"""Conservative gate fusion pass for ideal circuits (not noise-equivalent)."""
import numpy as np
from .simulator import Gate

def fuse_adjacent(gates, atol=1e-12):
    """Fuse consecutive unitaries on identical ordered wires; cancel identities.

    Produces general unitary gates, not a hardware-native decomposition.
    This pass preserves ideal circuit action within numerical tolerance only.
    """
    stack=[]
    for g in gates:
        mat=g.u.copy()
        if stack and stack[-1].wires==g.wires:
            mat=mat @ stack.pop().u
        if not np.allclose(mat,np.eye(mat.shape[0]),atol=atol,rtol=0):
            stack.append(Gate(mat,g.wires))
    return stack
