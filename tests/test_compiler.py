import numpy as np
from qnoiselab.compiler import fuse_adjacent
from qnoiselab.simulator import Gate, CX, X, I, ry, rz, embed_reference

def circuit_matrix(gates,n):
    result=np.eye(2**n,dtype=complex)
    for gate in gates:
        result=embed_reference(gate.u,gate.wires,n) @ result
    return result

def test_fusion_equivalence_all_input_states():
    gates=[Gate(ry(.7),(0,)),Gate(rz(.3),(0,)),Gate(CX,(2,0)),Gate(CX,(2,0)),Gate(X,(1,)),Gate(X,(1,))]
    fused=fuse_adjacent(gates)
    assert len(fused)==1
    np.testing.assert_allclose(circuit_matrix(gates,3),circuit_matrix(fused,3),atol=1e-13)

def test_reversed_controls_not_fused():
    gates=[Gate(CX,(0,1)),Gate(CX,(1,0))]
    assert len(fuse_adjacent(gates))==2

def test_remove_explicit_identity():
    assert fuse_adjacent([Gate(I,(0,))])==[]
