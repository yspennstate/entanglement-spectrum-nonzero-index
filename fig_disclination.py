"""Illustration: core zero mode of the disclination model on finite cones.

Model: E. Prodan, arXiv:2104.02029v3, eqs. (4.16) and (5.2)-(5.5), in the
nearest-neighbour form (5.5) evaluated bond by bond.  n quarters of the square
lattice are removed (n = 0 is the flat plane with the same angular texture), the
sample is the disk r < R, four orbitals per site, M = 2.  This is a finite model
of at most about 250 sites and not evidence for any statement about the infinite
lattice.

Run:  python fig_disclination.py
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SX = np.array([[0, 1], [1, 0]], complex)
SY = np.array([[0, -1j], [1j, 0]], complex)
SZ = np.array([[1, 0], [0, -1]], complex)
I2 = np.eye(2)
G = [np.kron(SX, SX), np.kron(SX, SY), np.kron(SX, SZ)]
G4 = np.kron(SY, I2)
G5 = np.kron(SZ, I2)          # chiral symmetry: G5 H G5 = -H


def lattice(n, R):
    """Sites (q, i, j): quadrant q < 4-n, coordinates (i+1/2, j+1/2) inside it."""
    sites = [(q, i, j) for q in range(4 - n) for i in range(int(R) + 1) for j in range(int(R) + 1)
             if np.hypot(i + .5, j + .5) < R]
    index = {s: k for k, s in enumerate(sites)}
    bonds = []                 # (from, to, mid radius, mid angle, direction angle)
    for (q, i, j), k in index.items():
        base = q * np.pi / 2
        for (i2, j2, um, vm, d) in ((i + 1, j, i + 1.0, j + .5, 0.0), (i, j + 1, i + .5, j + 1.0, np.pi / 2)):
            if (q, i2, j2) in index:
                bonds.append((k, index[(q, i2, j2)], np.hypot(um, vm), base + np.arctan2(vm, um), base + d))
        # seam: the site (1/2, v) of quadrant q touches the site (v, 1/2) of quadrant q+1
        if i == 0:
            other = ((q + 1) % (4 - n), j, 0)
            if other in index:
                bonds.append((k, index[other], j + .5, base + np.pi / 2, base + np.pi))
    r = np.array([np.hypot(i + .5, j + .5) for _, i, j in sites])
    th = np.array([q * np.pi / 2 + np.arctan2(j + .5, i + .5) for q, i, j in sites])
    return sites, bonds, r, th


def hamiltonian(n, R, M):
    alpha = (4 - n) / 4
    h = np.sqrt(1 - alpha ** 2)
    sites, bonds, r, th = lattice(n, R)
    H = np.zeros((4 * len(sites), 4 * len(sites)), complex)
    for a, b, _, mid, direction in bonds:
        beta = mid / alpha
        e_r = np.array([alpha * np.cos(beta), alpha * np.sin(beta), -h])
        e_t = np.array([-np.sin(beta), np.cos(beta), 0.0])
        e = np.cos(direction - mid) * e_r + np.sin(direction - mid) * e_t
        T = -0.5j * sum(e[m] * G[m] for m in range(3)) + 0.5 * G4
        H[4 * a:4 * a + 4, 4 * b:4 * b + 4] += T
        H[4 * b:4 * b + 4, 4 * a:4 * a + 4] += T.conj().T
    for k in range(len(sites)):
        beta = th[k] / alpha
        normal = np.array([h * np.cos(beta), h * np.sin(beta), alpha])
        H[4 * k:4 * k + 4, 4 * k:4 * k + 4] += (np.sin(beta) * sum(normal[m] * G[m] for m in range(3))
                                                + (M + np.cos(beta)) * G4)
    return H, r, th


def analyse(n, R, M, delta):
    H, r, th = hamiltonian(n, R, M)
    chir = np.kron(np.eye(len(r)), G5)
    assert np.abs(H - H.conj().T).max() < 1e-12
    assert np.abs(chir @ H + H @ chir).max() < 1e-12
    E, V = np.linalg.eigh(H)
    weight = np.exp(-(E / delta) ** 2)
    sign = np.tile(np.diag(G5).real, len(r))
    dens = (np.abs(V) ** 2 @ weight).reshape(-1, 4).sum(axis=1)       # low-energy density per site
    chiral = ((np.abs(V) ** 2 * sign[:, None]) @ weight).reshape(-1, 4).sum(axis=1)
    return {"E": E, "r": r, "th": th, "dens": dens, "chiral": chiral, "sites": len(r)}


def core_charge(res, rho):
    return float(res["chiral"][res["r"] < rho].sum())


def main():
    R, M, delta = 9.0, 2.0, 0.25
    res = {n: analyse(n, R, M, delta) for n in range(4)}

    plt.rcParams.update({"font.size": 9, "text.color": "black", "axes.labelcolor": "black",
                         "xtick.color": "black", "ytick.color": "black"})
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 6.2))

    # (a), (b): the low-energy density on the unrolled lattice
    for ax, n, tag in ((axes[0, 0], 1, "a"), (axes[0, 1], 3, "b")):
        d = res[n]
        x, y = d["r"] * np.cos(d["th"]), d["r"] * np.sin(d["th"])
        ax.plot(x, y, ".", ms=1.6, color="0.6")
        ax.scatter(x, y, s=330 * d["dens"], facecolor="black", edgecolor="none")
        for end in (0.0, (4 - n) * np.pi / 2):      # the two edges that are glued
            ax.plot([0, R * np.cos(end)], [0, R * np.sin(end)], ls="--", lw=0.8, color="black")
        ax.plot(0, 0, "+", ms=8, color="black")
        ax.set_aspect("equal")
        ax.set_xlim(-R - .5, R + .5)
        ax.set_ylim(-R - .5, R + .5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title("(%s) $n=%d$, cut and unrolled: low-frequency weight" % (tag, n), fontsize=8.5)

    ax = axes[1, 0]
    for n in range(4):
        E = res[n]["E"]
        low = E[np.argsort(np.abs(E))[:30]]
        ax.plot(np.full(len(low), n), low, "_", color="black", ms=14, mew=0.9)
    ax.axhline(0, color="0.6", lw=0.5, ls=":")
    ax.set_xticks(range(4))
    ax.set_xlim(-.5, 3.5)
    ax.set_ylim(-1.1, 1.1)
    ax.set_xlabel("quarters removed $n$")
    ax.set_ylabel("eigenfrequency (hopping units)")
    ax.set_title("(c) spectrum near zero", fontsize=8.5)

    ax = axes[1, 1]
    rho = np.linspace(0.5, R + 0.1, 120)
    styles = [("-", "0.0", 2.4), ("--", "0.45", 1.6), ("-.", "0.0", 1.1), (":", "0.0", 1.6)]
    total_sign = np.sign(core_charge(res[0], R / 2))
    for n, (ls, col, lw) in zip(range(4), styles):
        ax.plot(rho, [total_sign * core_charge(res[n], x) for x in rho], ls=ls, color=col, lw=lw,
                label="$n=%d$" % n)
    for k in (2, 3):
        ax.axhline(k, color="0.55", lw=0.8, ls=(0, (1, 3)))
        ax.text(0.6, k + 0.06, "conjectured value for $n=%d$" % k, fontsize=7.5)
    ax.set_ylim(-0.3, 3.5)
    ax.set_xlim(0, R + .1)
    ax.set_xlabel(r"radius $\rho$ (lattice spacings)")
    ax.set_ylabel(r"chiral charge inside $\rho$")
    ax.set_title("(d) chirality of the low modes", fontsize=8.5)
    ax.legend(frameon=False, fontsize=7.5, loc="center", bbox_to_anchor=(0.5, 0.47), ncol=4,
              handlelength=2.2, columnspacing=0.9)

    fig.tight_layout()
    fig.savefig("fig_disclination.pdf")
    fig.savefig("fig_disclination.png", dpi=250)

    out = {"R": R, "M": M, "delta": delta, "cones": {}}
    for n in range(4):
        d = res[n]
        a = np.sort(np.abs(d["E"]))
        out["cones"][n] = {"sites": d["sites"], "lowest_abs_E": [float(v) for v in a[:5]],
                           "charge_R_over_3": core_charge(d, R / 3), "charge_R_over_2": core_charge(d, R / 2),
                           "charge_2R_over_3": core_charge(d, 2 * R / 3), "charge_all": core_charge(d, R + 1),
                           "max_site_weight": float(d["dens"].max())}
    # sensitivity: other values of M (other degrees of the far-field map) and other sizes
    out["controls"] = []
    for M2 in (4.0, 2.0, 0.0):
        for n in range(4):
            for R2 in (7.0, 9.0):
                d = analyse(n, R2, M2, delta)
                out["controls"].append({"M": M2, "n": n, "R": R2, "charge_R_over_2": round(core_charge(d, R2 / 2), 3)})
    # the chiral count with a small onsite term that breaks the chiral symmetry
    H, r, th = hamiltonian(1, R, M)
    E0, V0 = np.linalg.eigh(H)
    core = np.repeat(r < R / 2, 4)
    out["breaking"] = []
    for eps in (0.0, 0.1):
        E, V = np.linalg.eigh(H + eps * np.kron(np.eye(len(r)), G5))
        w = (np.abs(V[core]) ** 2).sum(axis=0)
        cand = [(float(E[k]), float(w[k])) for k in np.argsort(np.abs(E))[:6]]
        out["breaking"].append({"onsite_chiral_term": eps, "lowest_(E,core_weight)": cand})
    with open("fig_disclination_numbers.json", "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
