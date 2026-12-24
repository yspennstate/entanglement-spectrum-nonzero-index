"""Sizes and resolution for the two proposed measurements (same finite models).

1. Cone model: sample size, number of resonators near the apex, chiral charge and
   the inverse participation ratio of the core mode.
2. Half torus: effect of a finite linewidth on the reconstructed cut matrix, and
   the windowed charge on smaller samples.

Run:  python sizes.py
"""
import json
import numpy as np
from fig_entanglement import qwz
from fig_disclination import hamiltonian, core_charge, analyse, G5


def cones():
    out = []
    for R in (5.0, 7.0, 9.0):
        for n in range(4):
            res = analyse(n, R, 2.0, 0.25)
            H, r, th = hamiltonian(n, R, 2.0)
            E, V = np.linalg.eigh(H)
            order = np.argsort(np.abs(E))
            pair = V[:, order[:2]]
            chir = np.kron(np.eye(len(r)), G5)
            w, U = np.linalg.eigh(pair.conj().T @ chir @ pair)
            states = pair @ U
            weight_in = [(np.abs(states[np.repeat(r < R / 2, 4), k]) ** 2).sum() for k in (0, 1)]
            core = states[:, int(np.argmax(weight_in))]
            out.append({"R": R, "n": n, "sites": len(r), "resonators": 4 * len(r),
                        "resonators_inside_R_over_2": int(4 * (r < R / 2).sum()),
                        "charge_R_over_2": round(core_charge(res, R / 2), 3),
                        "split_pair_abs_E": float(np.abs(E[order[0]])),
                        "next_abs_E": round(float(np.abs(E[order[2]])), 3),
                        "core_mode_sum_psi4": round(float((np.abs(core) ** 4).sum()), 3),
                        "core_mode_weight_inside_R_over_2": round(float(max(weight_in)), 3)})
    return out


def charge_from(B, L):
    xi, U = np.linalg.eigh(B)
    Wm = (U * np.exp(2j * np.pi * xi)) @ U.conj().T
    xs = np.tile(np.repeat(np.arange(L), 2), L // 2)
    ys = np.repeat(np.arange(L // 2), 2 * L)
    L1 = (xs < L // 2).astype(float)
    diag = (np.abs(Wm) ** 2 * L1[:, None]).sum(axis=0) - L1
    near = ((xs < L // 4) | (xs >= L - L // 4)) & (ys < L // 4)
    return float(diag[near].sum()), xi


def linewidth():
    L, out = 16, []
    pot = np.random.default_rng(7).uniform(-2.0, 2.0, size=(L, L))
    for name, v in (("clean", np.zeros((L, L))), ("disordered", pot)):
        E, V = np.linalg.eigh(qwz(L, L, -1.0, v, 0.0))
        n = L * L                                        # half filling and region size
        mu = 0.5 * (E[n - 1] + E[n])
        A = V[:n]                                        # amplitudes in y < L/2
        q0, xi0 = charge_from((A[:, :n] @ A[:, :n].conj().T), L)
        sel = (xi0 > 0.1) & (xi0 < 0.9)
        for gamma in (0.02, 0.05, 0.2, 0.5):
            w = 0.5 + np.arctan(2 * (mu - E) / gamma) / np.pi
            B = (A * w) @ A.conj().T
            q, xi = charge_from(B, L)
            out.append({"sample": name, "linewidth": gamma, "half_spacing_at_cutoff": float(0.5 * (E[n] - E[n - 1])),
                        "windowed_charge": round(q, 3), "windowed_charge_exact_P": round(q0, 3),
                        "max_error_eigenvalues_0.1_0.9": round(float(np.abs(xi[sel] - xi0[sel]).max()), 4)})
    return out


def small_tori():
    out = []
    for L in (8, 12, 16):
        E, V = np.linalg.eigh(qwz(L, L, -1.0, np.zeros((L, L)), 0.0))
        A = V[: L * L, : L * L]
        q, xi = charge_from(A @ A.conj().T, L)
        out.append({"L": L, "resonators": 2 * L * L, "region": L * L, "windowed_charge": round(q, 3),
                    "eigenvalues_in_0.1_0.9_both_cuts": int(((xi > 0.1) & (xi < 0.9)).sum())})
    return out


if __name__ == "__main__":
    result = {"cones": cones(), "linewidth": linewidth(), "small_tori": small_tori()}
    with open("sizes_numbers.json", "w") as f:
        json.dump(result, f, indent=1)
    for key, rows in result.items():
        print(key)
        for row in rows:
            print("  ", row)
