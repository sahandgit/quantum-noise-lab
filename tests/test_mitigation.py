import numpy as np
import pytest
from qnoiselab.mitigation import allocate,richardson,estimate

def test_richardson_cancels_polynomial():
    x=np.array([1,2,3])
    w=richardson(x)
    np.testing.assert_allclose(w,[3,-3,1])
    for power in range(3):
        assert abs(w @ x**power-(power==0)) < 1e-14

def test_repeated_scales():
    with pytest.raises(ValueError):
        richardson([1,1])

def test_integer_allocation_budget():
    n=allocate(np.array([[0,1,2],[3,4,5]]),111,minimum=2)
    assert n.sum()==111 and n.min()>=2
    assert n[-1,-1]>n[0,0]

def test_allocation_zero_weight():
    np.testing.assert_equal(allocate([0.,0.],8),[4,4])

@pytest.mark.parametrize("mode",["uniform","coefficient","pilot"])
def test_deterministic_estimate(mode):
    value=np.array([[1.,-1.],[1.,1.]])
    coeff=np.array([[2.,1.],[-1.,2.]])
    result=estimate(value,coeff,1000,np.random.default_rng(1),50,mode)
    np.testing.assert_allclose(result,2)

def test_sampling_unbiased():
    mu=np.array([[.2,-.4],[.5,.6]])
    coeff=np.array([[2.,1.],[-1.,2.]])
    for mode in ["uniform","coefficient","pilot"]:
        y=estimate(mu,coeff,5000,np.random.default_rng(4),4000,mode)
        assert abs(y.mean()-np.sum(mu*coeff))<5*y.std()/np.sqrt(len(y))

def test_invalid_budget():
    with pytest.raises(ValueError):
        estimate(np.zeros((3,4)),np.ones((3,4)),12,np.random.default_rng(),mode="pilot")
