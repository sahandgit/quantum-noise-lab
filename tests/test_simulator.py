import numpy as np
import pytest
from qnoiselab.simulator import *

def test_zero_density():
    assert np.trace(zero_density(3)) == 1
    with pytest.raises(ValueError):
        zero_density(0)

def test_bell_state():
    h=(X+Z)/np.sqrt(2)
    rho=simulate(2,[Gate(h,(0,)),Gate(CX,(0,1))])
    v=np.array([1,0,0,1])/np.sqrt(2)
    np.testing.assert_allclose(rho,np.outer(v,v),atol=1e-14)

def test_damping_analytic():
    rho=simulate(1,[Gate(X,(0,))],Noise(damping=.3))
    np.testing.assert_allclose(rho,np.diag([.3,.7]))

def test_depolarizing_analytic():
    rho=simulate(1,[Gate(X,(0,))],Noise(depolarizing=.4))
    np.testing.assert_allclose(rho,np.diag([.2,.8]))

@pytest.mark.parametrize("scale",[0,1,2.5])
def test_reference_with_reversed_nonadjacent_wires(scale):
    gates=[Gate(ry(.7),(2,)),Gate(CX,(2,0)),Gate(rz(-.2),(1,)),Gate(CX,(0,1))]
    noise=Noise(.03,.04)
    a=simulate(3,gates,noise,scale)
    b=simulate_reference(3,gates,noise,scale)
    np.testing.assert_allclose(a,b,atol=1e-13)
    np.testing.assert_allclose(a,a.conj().T,atol=1e-13)
    np.testing.assert_allclose(np.trace(a),1,atol=1e-13)
    assert np.linalg.eigvalsh(a).min() >= -1e-13

def test_semigroup_scaling():
    gate=Gate(I,(0,))
    for noise in (Noise(.2,0), Noise(0,.2)):
        a=simulate(1,[Gate(X,(0,)),gate],noise,scale=2)
        # Apply same channel twice on the initially prepared state per gate.
        b=simulate(1,[Gate(X,(0,)),gate,gate,gate],noise,scale=1)
        np.testing.assert_allclose(a,b,atol=1e-14)

def test_energy_ground_bound():
    terms=ising_terms(3)
    theta=np.random.default_rng(3).normal(size=(2,6))
    rho=simulate(3,ising_ansatz(3,theta))
    ground=np.linalg.eigvalsh(sum(c*p for c,p in terms))[0]
    assert energy(rho,terms)>=ground-1e-12

def test_validation():
    with pytest.raises(ValueError):
        Noise(-.2)
    with pytest.raises(ValueError):
        simulate(2,[Gate(X,(2,))])
    with pytest.raises(ValueError):
        Noise().channels(-1)
