"""Tensor-local density matrices and an independent full-matrix reference engine."""
from dataclasses import dataclass
import numpy as np

I = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]], complex)
Z = np.diag([1., -1.]).astype(complex)
CX = np.array([[1,0,0,0], [0,1,0,0], [0,0,0,1], [0,0,1,0]], complex)

def ry(theta):
    c, s = np.cos(theta/2), np.sin(theta/2)
    return np.array([[c,-s],[s,c]], complex)

def rz(theta):
    return np.diag(np.exp(np.array([-1j,1j])*theta/2))

@dataclass(frozen=True)
class Gate:
    u: np.ndarray
    wires: tuple[int, ...]

@dataclass(frozen=True)
class Noise:
    """Single-qubit channel parameters per gate, applied on every active wire."""
    depolarizing: float = 0.0
    damping: float = 0.0

    def __post_init__(self):
        if not (0 <= self.depolarizing <= 1 and 0 <= self.damping <= 1):
            raise ValueError("Noise probabilities must lie in [0,1]")

    def channels(self, scale):
        if scale < 0 or not np.isfinite(scale):
            raise ValueError("Invalid noise scale")
        # Semigroup-preserving probability scaling, including limits at rate 1.
        p = 0. if scale == 0 else 1-(1-self.depolarizing)**scale
        d = 0. if scale == 0 else 1-(1-self.damping)**scale
        out = []
        if p:
            out.append([np.sqrt(1-3*p/4)*I, *(np.sqrt(p/4)*v for v in (X,Y,Z))])
        if d:
            out.append([np.diag([1,np.sqrt(1-d)]), np.array([[0,np.sqrt(d)],[0,0]])])
        return out

def zero_density(n):
    if not isinstance(n,int) or not 1 <= n <= 10:
        raise ValueError("Choose a qubit count in 1..10")
    rho = np.zeros((2**n, 2**n), complex)
    rho[0,0] = 1
    return rho

def _validate(wires, n, mat):
    if not wires or len(set(wires)) != len(wires) or not all(0 <= w < n for w in wires):
        raise ValueError("Invalid wires")
    if mat.shape != (2**len(wires),)*2:
        raise ValueError("Gate dimension incompatible with wires")

def _left(mat, tensor, axes):
    """Apply matrix on selected tensor axes (wire order is significant)."""
    front = np.moveaxis(tensor, axes, range(len(axes)))
    result = mat @ front.reshape(mat.shape[1], -1)
    return np.moveaxis(result.reshape(front.shape), range(len(axes)), axes)

def conjugate(rho, mat, wires, n):
    _validate(wires,n,mat)
    t = _left(mat, rho.reshape((2,)*(2*n)), wires)
    t = _left(mat.conj(),t, tuple(w+n for w in wires))
    return t.reshape(rho.shape)

def simulate(n, gates, noise=Noise(), scale=1.):
    rho = zero_density(n)
    channels = noise.channels(scale)
    for gate in gates:
        rho = conjugate(rho, gate.u, gate.wires, n)
        for w in gate.wires:
            for channel in channels:
                rho = sum(conjugate(rho, k, (w,), n) for k in channel)
    return rho

def embed_reference(mat, wires, n):
    """Independent bit-index embedding; intentionally not using tensor-axis routines."""
    _validate(wires,n,mat)
    out = np.zeros((2**n,)*2, complex)
    for j in range(2**n):
        bits = [(j >> (n-1-w)) & 1 for w in range(n)]
        src = sum(bits[w] << (len(wires)-1-i) for i,w in enumerate(wires))
        for dst in range(2**len(wires)):
            new = bits.copy()
            for i,w in enumerate(wires):
                new[w] = (dst >> (len(wires)-1-i)) & 1
            row = sum(b << (n-1-w) for w,b in enumerate(new))
            out[row,j] = mat[dst,src]
    return out

def simulate_reference(n, gates, noise=Noise(), scale=1.):
    rho = zero_density(n)
    def apply(mat,wires,left):
        full = embed_reference(mat,wires,n)
        return full @ left @ full.conj().T
    for gate in gates:
        rho = apply(gate.u,gate.wires,rho)
        for w in gate.wires:
            for channel in noise.channels(scale):
                rho = sum(apply(k,(w,),rho) for k in channel)
    return rho

def ising_ansatz(n, theta):
    theta = np.asarray(theta, dtype=float)
    if theta.ndim != 2 or theta.shape[1] != 2*n or not np.all(np.isfinite(theta)):
        raise ValueError("theta must have shape (layers,2*n)")
    gates = []
    for layer in theta:
        for w in range(n):
            gates.extend([Gate(ry(layer[w]),(w,)), Gate(rz(layer[w+n]),(w,))])
        gates.extend(Gate(CX,(w,w+1)) for w in range(n-1))
    return gates

def pauli(word):
    out = np.array([[1]], complex)
    for ch in word:
        out = np.kron(out,{"I":I,"X":X,"Y":Y,"Z":Z}[ch])
    return out

def ising_terms(n, field=0.8):
    terms = []
    for i in range(n-1):
        word = "I"*i+"ZZ"+"I"*(n-i-2)
        terms.append((-1.,pauli(word)))
    for i in range(n):
        terms.append((-field,pauli("I"*i+"X"+"I"*(n-i-1))))
    return terms

def means(rho, terms):
    return np.array([np.trace(rho @ p).real for _,p in terms])

def energy(rho, terms):
    return float(means(rho,terms) @ np.array([c for c,_ in terms]))
