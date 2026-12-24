"""Illustration: entanglement eigenvalues of a half torus against the twist angle.

Three insulators on a 16 x 16 torus (256 sites, two orbitals per site, half filling):
  (a) Qi-Wu-Zhang Chern insulator, clean, M = -1;
  (b) the same with on-site disorder of width W;
  (c) a disordered insulator with index zero made of vertical dimers with random angles.
The cut region is 0 <= y < Ly/2, so there are two cuts.  A twist phi is put on the
bonds that close the torus in x.  This is a finite model and not evidence for any
statement about the infinite lattice.

Run:  python fig_entanglement.py            (figure and numbers)
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SX = np.array([[0, 1], [1, 0]], complex)
SY = np.array([[0, -1j], [1j, 0]], complex)
SZ = np.array([[1, 0], [0, -1]], complex)


def idx(x, y, Lx):
    return 2 * (y * Lx + x)


def qwz(Lx, Ly, M, pot, phi):
    H = np.zeros((2 * Lx * Ly, 2 * Lx * Ly), complex)
    Tx = (SZ - 1j * SX) / 2
    Ty = (SZ - 1j * SY) / 2
    for y in range(Ly):
        for x in range(Lx):
            i = idx(x, y, Lx)
            H[i:i + 2, i:i + 2] += M * SZ + pot[y, x] * np.eye(2)
            for (x2, y2, T) in (((x + 1) % Lx, y, Tx * (np.exp(1j * phi) if x == Lx - 1 else 1)),
                                (x, (y + 1) % Ly, Ty)):
                j = idx(x2, y2, Lx)
                H[i:i + 2, j:j + 2] += T
                H[j:j + 2, i:i + 2] += T.conj().T
    return H


def projector(H):
    E, V = np.linalg.eigh(H)
    n = H.shape[0] // 2                       # half filling
    occ = V[:, :n]
    return occ @ occ.conj().T, E[n] - E[n - 1]


def dimer_projector(Lx, Ly, t):
    """v_x = cos t |x,y,a> + sin t |x,y+1,b>; one vector per site; index zero."""
    P = np.zeros((2 * Lx * Ly, 2 * Lx * Ly), complex)
    for y in range(Ly):
        for x in range(Lx):
            v = np.zeros(2 * Lx * Ly, complex)
            v[idx(x, y, Lx)] = np.cos(t[y, x])
            v[idx(x, (y + 1) % Ly, Lx) + 1] = np.sin(t[y, x])
            P += np.outer(v, v.conj())
    return P


def cut_spectrum(P, Lx, Ly):
    """Eigenvalues of P restricted to y < Ly/2, and the cut each eigenvector sits at."""
    n = 2 * Lx * (Ly // 2)
    xi, U = np.linalg.eigh(P[:n, :n])
    w = (np.abs(U) ** 2).reshape(Ly // 2, 2 * Lx, n).sum(axis=1)   # weight per row
    lower = w[:Ly // 4].sum(axis=0)           # weight near the cut at y = 0
    return xi, lower


def main():
    Lx = Ly = 16
    M, W = -1.0, 4.0
    rng = np.random.default_rng(7)
    pot = rng.uniform(-W / 2, W / 2, size=(Ly, Lx))
    t = rng.uniform(0, 2 * np.pi, size=(Ly, Lx))
    phis = np.linspace(0, 2 * np.pi, 41)
    clean = np.zeros((Ly, Lx))
    data = {"clean": [], "disordered": [], "dimers": []}
    gaps = {"clean": [], "disordered": []}
    dim = cut_spectrum(dimer_projector(Lx, Ly, t), Lx, Ly)
    for phi in phis:
        for name, v in (("clean", clean), ("disordered", pot)):
            P, g = projector(qwz(Lx, Ly, M, v, phi))
            gaps[name].append(g)
            data[name].append(cut_spectrum(P, Lx, Ly))
        # the dimers never cross the x seam, so the twist does not act on them
        data["dimers"].append(dim)

    plt.rcParams.update({"font.size": 9, "text.color": "black", "axes.labelcolor": "black",
                         "xtick.color": "black", "ytick.color": "black"})
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.0), sharey=True)
    titles = ["(a) Chern insulator, clean",
              "(b) Chern insulator, disorder $W=%.1f$" % W,
              "(c) index zero, random dimers"]
    for ax, key, title in zip(axes, data, titles):
        for k, phi in enumerate(phis):
            xi, low = data[key][k]
            keep = (xi > 0.02) & (xi < 0.98)
            a = keep & (low >= 0.5)
            b = keep & (low < 0.5)
            ax.plot(np.full(a.sum(), phi / (2 * np.pi)), xi[a], "o", ms=2.2, mfc="black", mec="black", mew=0)
            ax.plot(np.full(b.sum(), phi / (2 * np.pi)), xi[b], "s", ms=2.6, mfc="none", mec="0.45", mew=0.6)
        ax.set_title(title, fontsize=8.5)
        ax.set_xlabel(r"twist $\varphi/2\pi$")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel(r"entanglement eigenvalue $\xi$")
    h = [plt.Line2D([], [], marker="o", ls="", color="black", ms=4, label="eigenvector at the cut $y=0$"),
         plt.Line2D([], [], marker="s", ls="", mfc="none", mec="0.45", ms=4, label="eigenvector at the cut $y=L/2$")]
    fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig("fig_entanglement.pdf")
    fig.savefig("fig_entanglement.png", dpi=250)

    # numbers quoted in the text
    out = {"Lx": Lx, "Ly": Ly, "M": M, "W": W,
           "min_gap_clean": float(min(gaps["clean"])),
           "min_gap_disordered": float(min(gaps["disordered"]))}
    for key in data:
        counts = [[int((((d[0] > 0.1) & (d[0] < 0.9)) & sel).sum())
                   for sel in (d[1] >= 0.5, d[1] < 0.5)] for d in data[key]]
        c = np.array(counts)
        out[key + "_mean_count_0.1_0.9_per_cut"] = c.mean(axis=0).tolist()
    # largest hole in (0.05, 0.95) of the spectrum at one twist, per panel
    for key in data:
        holes = []
        for d in data[key]:
            x = d[0][(d[0] > 0.05) & (d[0] < 0.95)]
            holes.append(float(np.diff(np.concatenate(([0.05], x, [0.95]))).max()))
        out[key + "_largest_spacing_at_one_twist"] = [min(holes), max(holes)]
    # scaling of the count with the length of the cut
    scale = []
    for L in (8, 12, 16, 20, 24):
        cs = []
        for seed in range(3):
            r = np.random.default_rng(100 + seed)
            v = r.uniform(-W / 2, W / 2, size=(16, L))
            P, _ = projector(qwz(L, 16, M, v, 0.3))
            xi, _ = cut_spectrum(P, L, 16)
            cs.append(int(((xi > 0.1) & (xi < 0.9)).sum()))
        P, _ = projector(qwz(L, 16, M, np.zeros((16, L)), 0.3))
        xi, _ = cut_spectrum(P, L, 16)
        scale.append({"L": L, "clean_two_cuts": int(((xi > 0.1) & (xi < 0.9)).sum()),
                      "disordered_two_cuts": cs})
    out["count_scaling"] = scale
    # smallest operator-norm error of the clean cut matrix under a temperature T
    E, V = np.linalg.eigh(qwz(Lx, Ly, M, clean, 0.0))
    P0 = (V[:, :256] * 1.0) @ V[:, :256].conj().T
    mu = 0.5 * (E[255] + E[256])
    out["thermal"] = []
    for ratio in (10, 5, 3):
        T = (E[256] - mu) / ratio
        PT = (V * (1 / (np.exp((E - mu) / T) + 1))) @ V.conj().T
        out["thermal"].append({"halfgap_over_T": ratio,
                               "norm_PT_minus_P": float(np.linalg.norm(PT - P0, 2)),
                               "bound": float(1 / (np.exp(ratio) + 1))})
    with open("fig_entanglement_numbers.json", "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
