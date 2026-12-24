"""Two further numbers for the half-torus illustration (same finite model).

1. The charge moved across the line x = -1/2 by W = exp(2 pi i B), summed over the
   quarter of the torus around one end of that line: trace of W* L1 W - L1 there.
2. The effect of independent measurement errors on the entries of the cut matrix B.

Run:  python checks.py
"""
import json
import numpy as np
from fig_entanglement import qwz, projector, dimer_projector

L, M, W = 16, -1.0, 4.0


def charge(P, L):
    n = L * L                                   # region y < L/2, two orbitals
    xi, U = np.linalg.eigh(P[:n, :n])
    Wm = (U * np.exp(2j * np.pi * xi)) @ U.conj().T
    xs = np.tile(np.repeat(np.arange(L), 2), L // 2)
    ys = np.repeat(np.arange(L // 2), 2 * L)
    L1 = (xs < L // 2).astype(float)
    diag = (np.abs(Wm) ** 2 * L1[:, None]).sum(axis=0) - L1     # (W* L1 W - L1)(s,s)
    near_x = (xs < L // 4) | (xs >= L - L // 4)                 # around x = -1/2
    out = {}
    for name, near_y in (("cut_y0", ys < L // 4), ("cut_yL2", ys >= L // 4)):
        out[name] = round(float(diag[near_x & near_y].sum()), 3)
    out["whole_region"] = round(float(diag.sum()), 6)
    return out


def main():
    rng = np.random.default_rng(7)
    pot = rng.uniform(-W / 2, W / 2, size=(L, L))
    t = rng.uniform(0, 2 * np.pi, size=(L, L))
    clean = np.zeros((L, L))
    res = {"charge": {}}
    Ps = {"clean": projector(qwz(L, L, M, clean, 0.0))[0],
          "disordered": projector(qwz(L, L, M, pot, 0.0))[0],
          "dimers": dimer_projector(L, L, t)}
    for k, P in Ps.items():
        res["charge"][k] = charge(P, L)
    B = Ps["clean"][:L * L, :L * L]
    xi = np.linalg.eigvalsh(B)
    sel = (xi > 0.1) & (xi < 0.9)
    res["noise"] = []
    r = np.random.default_rng(1)
    for sigma in (0.0016, 0.005, 0.01):
        errs, norms = [], []
        for _ in range(5):
            A = (r.standard_normal(B.shape) + 1j * r.standard_normal(B.shape)) / np.sqrt(2)
            E = sigma * (A + A.conj().T) / np.sqrt(2)          # E|E_ij|^2 = sigma^2
            xi2 = np.linalg.eigvalsh(B + E)
            errs.append(np.abs(xi2[sel] - xi[sel]).max())
            norms.append(np.linalg.norm(E, 2))
        res["noise"].append({"sigma": sigma, "matrix_size": B.shape[0],
                             "max_error_of_eigenvalues_in_0.1_0.9": round(float(max(errs)), 4),
                             "error_norm": round(float(max(norms)), 4),
                             "2_sigma_sqrt_m": round(2 * sigma * np.sqrt(B.shape[0]), 4)})
    with open("checks_numbers.json", "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
