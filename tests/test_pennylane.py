import pytest
pytest.importorskip("pennylane")
from qnoiselab.pennylane_check import check
from qnoiselab.simulator import Gate, CX, Noise, ry, rz

def test_pennylane_cross_check():
    gates=[Gate(ry(.7),(2,)),Gate(CX,(2,0)),Gate(rz(-.2),(1,)),Gate(CX,(0,1))]
    assert check(3,gates,Noise(.04,.02),2.) < 1e-10
