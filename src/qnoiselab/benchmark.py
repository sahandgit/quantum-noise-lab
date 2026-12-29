"""CLI: fixed circuit, independent reference checks, explicit total-shot benchmarks."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from .simulator import Noise, ising_ansatz, ising_terms, simulate, simulate_reference, energy, means
from .mitigation import richardson, estimate

def optimize(n, layers, terms, seed):
    rng=np.random.default_rng(seed)
    guess=rng.normal(0,0.4,(layers,2*n))
    def objective(flat):
        return energy(simulate(n,ising_ansatz(n,flat.reshape(layers,2*n))),terms)
    fit=minimize(objective,guess.ravel(),method="L-BFGS-B",options={"maxiter":100,"ftol":1e-10})
    return fit.x.reshape(layers,2*n), bool(fit.success), int(fit.nfev)

def run(out, seed=2026, trials=1000, shots=12000):
    if trials < 2 or shots < 1000:
        raise ValueError("Use at least two trials and 1000 shots")
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    n,layers=4,2
    terms=ising_terms(n)
    c=np.array([v for v,_ in terms])
    theta, success,nfev=optimize(n,layers,terms,seed)
    gates=ising_ansatz(n,theta)
    ideal=energy(simulate(n,gates),terms)
    ground=float(np.linalg.eigvalsh(sum(v*p for v,p in terms))[0])
    rates=[0.002,0.008,0.02,0.05,0.10]
    scaling=[1.,2.,3.]
    methods=[("Raw",1,"uniform"),("Linear ZNE",2,"uniform"),
             ("Quadratic ZNE",3,"uniform"),("Quadratic ZNE coefficient",3,"coefficient"),
             ("Quadratic ZNE pilot",3,"pilot")]
    rows=[]
    max_reference_error=0.
    for ir,rate in enumerate(rates):
        noise=Noise(rate,rate/2)
        states=[simulate(n,gates,noise,s) for s in scaling]
        for s,rho in zip(scaling,states):
            ref=simulate_reference(n,gates,noise,s)
            max_reference_error=max(max_reference_error,float(np.max(np.abs(rho-ref))))
        probabilities=np.array([means(r,terms) for r in states])
        for j,(label,order,mode) in enumerate(methods):
            values=probabilities[:order]
            coeff=richardson(scaling[:order])[:,None]*c[None,:]
            exact=float(np.sum(coeff*values))
            estimates=estimate(values,coeff,shots,np.random.default_rng(np.random.SeedSequence([seed,ir,j])),
                               trials,mode,pilot_per_cell=16)
            error=estimates-ideal
            rows.append({"rate":rate,"method":label,"exact_estimate":exact,
                         "exact_bias":exact-ideal,"mean":float(estimates.mean()),
                         "empirical_bias":float(error.mean()),"std":float(estimates.std(ddof=1)),
                         "rmse":float(np.sqrt(np.mean(error**2))),
                         "shots":shots})
    report={"seed":seed,"qubits":n,"layers":layers,"gates":len(gates),"trials":trials,
            "shots_per_trial":shots,"optimizer_success":success,"optimizer_evaluations":nfev,
            "noise_scales":scaling,"damping_rate_relative_to_depolarizing":0.5,
            "pilot_shots_per_cell":16,"ideal_circuit_energy":ideal,"exact_ground_energy":ground,
            "ansatz_gap":ideal-ground,"max_reference_matrix_element_error":max_reference_error,
            "theta":theta.tolist(),"results":rows}
    (out/"benchmark.json").write_text(json.dumps(report,indent=2)+"\n")
    plot(report,out/"benchmark.png")
    print(f"Ideal circuit energy {ideal:.6f}; ground {ground:.6f}; reference max error {max_reference_error:.3g}")
    for rate in rates:
        sub=[r for r in rows if r["rate"]==rate]
        print(f"p={rate:g}: "+", ".join(f"{r['method']} RMSE={r['rmse']:.4f}" for r in sub))
    return report

def plot(report,path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4.6),layout="constrained")
    methods=list(dict.fromkeys(r["method"] for r in report["results"]))
    for method in methods:
        rows=[r for r in report["results"] if r["method"]==method]
        rates=[r["rate"] for r in rows]
        axes[0].plot(rates,[max(abs(r["exact_bias"]),1e-15) for r in rows],"o-",label=method)
        axes[1].plot(rates,[r["rmse"] for r in rows],"o-",label=method)
    for ax,title,ylabel in zip(axes,["Infinite-shot systematic error","Finite-shot total error"],
                               ["Absolute bias in energy","Energy RMSE"]):
        ax.set(xscale="log",yscale="log",xlabel="Local depolarizing probability per gate wire",ylabel=ylabel,title=title)
        ax.grid(alpha=.26)
    axes[1].legend(fontsize=8)
    fig.suptitle(f"4-qubit Ising circuit | {report['shots_per_trial']:,} shots/trial, {report['trials']:,} trials")
    fig.savefig(path,dpi=170)
    plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",default="results")
    p.add_argument("--seed",type=int,default=2026)
    p.add_argument("--trials",type=int,default=1000)
    p.add_argument("--shots",type=int,default=12000)
    a=p.parse_args()
    run(a.out,a.seed,a.trials,a.shots)

if __name__=="__main__":
    main()
