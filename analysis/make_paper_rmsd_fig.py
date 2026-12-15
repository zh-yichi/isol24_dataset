"""
Figure and table rows of the ISOL24 subset for the paper (paper/lno_rmsd_isol24.png):
root-mean-square deviation of LNO-AFQMC/pt2CCSD from the canonical AFQMC/pt2CCSD over the 22
molecules (total energies) and the 11 reactions (isomerization energies), without and with the
dMP2 correction and after the extrapolation against dMP2. Same data and definitions as the
"RMSD summary for LNO-AFQMC/pt2CCSD" of lno_vs_ref_small.ipynb.

    python make_paper_rmsd_fig.py
"""
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "..", "paper", "lno_rmsd_isol24.png")
THRESHES = ["1e-5", "3e-6", "1e-6"]
HA2KCAL, MH = 627.5094740631, 1e3
CHEM_AC = 1.0  # kcal/mol


def lin_ext(x, y, y_err):
    """Weighted linear fit y = a + b x; the intercept and its error."""
    A = np.column_stack([np.ones_like(x), x])
    W = np.diag(1.0 / np.asarray(y_err) ** 2)
    cov = np.linalg.inv(A.T @ W @ A)
    a, b = cov @ (A.T @ W @ y)
    return a, np.sqrt(cov[0, 0])


ref = {}
for f in glob.glob(os.path.join(ROOT, "afqmc", "small", "*", "result.json")):
    r = json.load(open(f))
    ref[r["tag"]] = r
lno = {}
for f in glob.glob(os.path.join(ROOT, "lno_afqmc", "lno_small", "*", "thresh_*", "summary.json")):
    s = json.load(open(f))
    lno[(s["tag"], os.path.basename(os.path.dirname(f)).replace("thresh_", ""))] = s
tags = sorted(ref, key=lambda t: (ref[t]["nao"], ref[t]["nelectron"], t))
reactions = sorted({t.split("_")[0] for t in tags})
ie = np.array([tags.index(rx + "_educt") for rx in reactions])
ip = np.array([tags.index(rx + "_product") for rx in reactions])

# correlation energies (the HF energy is the same in both calculations)
e_ref = np.array([ref[t]["e_corr_mp2"] * 0 + ref[t]["e_afqmc"] - (ref[t]["e_uhf"] if ref[t]["reference"] == "UHF" else ref[t]["e_rhf"]) for t in tags])
s_ref = np.array([ref[t]["e_afqmc_err"] for t in tags])
mp2_ref = np.array([ref[t]["e_corr_mp2"] for t in tags])
e_lno = np.array([[lno[(t, eta)]["e_lno_afqmc"] for t in tags] for eta in THRESHES])
s_lno = np.array([[lno[(t, eta)]["e_lno_afqmc_err"] for t in tags] for eta in THRESHES])
dmp2 = mp2_ref[None, :] - np.array([[lno[(t, eta)]["e_lno_mp2"] for t in tags] for eta in THRESHES])
e_cor = e_lno + dmp2
ext = np.array([lin_ext(dmp2[:, i], e_lno[:, i], s_lno[:, i]) for i in range(len(tags))])
e_ext, s_ext = ext[:, 0], ext[:, 1]

rms = lambda v: float(np.sqrt(np.mean(np.asarray(v) ** 2)))
iso = lambda e: HA2KCAL * (e[..., ip] - e[..., ie])
iso_err = lambda s: HA2KCAL * np.sqrt(s[..., ip] ** 2 + s[..., ie] ** 2)

panels = {
    "abs": dict(unit=r"m$E_h$", title="(a) total energies, 22 molecules", chem=CHEM_AC / HA2KCAL * MH,
                raw=[rms(MH * (e_lno[k] - e_ref)) for k in range(3)], cor=[rms(MH * (e_cor[k] - e_ref)) for k in range(3)],
                ext=rms(MH * (e_ext - e_ref)),
                sig=[rms(MH * np.sqrt(s_lno[k] ** 2 + s_ref ** 2)) for k in range(3)] + [rms(MH * np.sqrt(s_ext ** 2 + s_ref ** 2))]),
    "iso": dict(unit="kcal/mol", title="(b) isomerization energies, 11 reactions", chem=CHEM_AC,
                raw=[rms(iso(e_lno[k]) - iso(e_ref)) for k in range(3)], cor=[rms(iso(e_cor[k]) - iso(e_ref)) for k in range(3)],
                ext=rms(iso(e_ext) - iso(e_ref)),
                sig=[rms(np.sqrt(iso_err(s_lno[k]) ** 2 + iso_err(s_ref) ** 2)) for k in range(3)]
                    + [rms(np.sqrt(iso_err(s_ext) ** 2 + iso_err(s_ref) ** 2))]),
}

# largest LCS of a molecule relative to its correlated orbitals, and the table of the paper
act = np.array([ref[t]["nao"] - ref[t]["frozen"] for t in tags])
print("correlated orbitals:", act.min(), "to", act.max(), " electrons:", min(ref[t]["nelectron"] for t in tags), "to", max(ref[t]["nelectron"] for t in tags),
      " basis functions:", min(ref[t]["nao"] for t in tags), "to", max(ref[t]["nao"] for t in tags),
      " fragments:", min(lno[(t, "1e-5")]["nfrag"] for t in tags), "to", max(lno[(t, "1e-5")]["nfrag"] for t in tags))
for k, eta in enumerate(THRESHES):
    big = np.array([max(lno[(t, eta)]["lno_size"]) for t in tags])
    print(f"xi = {eta}: largest LCS {big.min()} to {big.max()} orbitals, {100 * (big / act).min():.0f}% to {100 * (big / act).max():.0f}% of the correlated orbitals (mean {100 * (big / act).mean():.0f}%)")
for key, p in panels.items():
    print(f"\n{p['title']} [{p['unit']}]: RMSD raw, +dMP2, RMS sigma")
    for k, eta in enumerate(THRESHES):
        print(f"  {eta:>5}  {p['raw'][k]:.2f}  {p['cor'][k]:.2f}  {p['sig'][k]:.2f}")
    print(f"  {'EXT':>5}  {p['ext']:.2f}     -  {p['sig'][3]:.2f}")

fig, axes = plt.subplots(2, 1, figsize=(5.0, 6.4))
x = np.arange(4)
w = 0.36
for ax, p in zip(axes, panels.values()):
    ax.bar(x[:3] - w / 2, p["raw"], width=0.92 * w, color="C0", label="LNO-AFQMC/pt2CCSD")
    ax.bar(x[:3] + w / 2, p["cor"], width=0.92 * w, color="C1", label=r"LNO-AFQMC/pt2CCSD+$\Delta_{\mathrm{MP2}}$")
    ax.bar(x[3], p["ext"], width=0.92 * w, color="C3", label="EXT-LNO-AFQMC/pt2CCSD")
    # RMS statistical error of the compared quantities, in parentheses on top of each bar
    for xb, h, sg in ([(x[k] - w / 2, p["raw"][k], p["sig"][k]) for k in range(3)]
                      + [(x[k] + w / 2, p["cor"][k], p["sig"][k]) for k in range(3)] + [(x[3], p["ext"], p["sig"][3])]):
        ax.annotate(f"({sg:.2f})", (xb, h), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.6), zorder=5)
    ax.axhline(p["chem"], color="grey", ls=":", lw=1.2, label="Chemical accuracy")
    ax.set_xticks(x)
    ax.set_xticklabels(THRESHES + ["EXT"])
    ax.set_ylabel(f"RMSD ({p['unit']})")
    ax.set_title(p["title"], loc="left", fontsize=10)
    ax.set_ylim(0, 1.12 * max(p["raw"]))
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_axisbelow(True)
axes[1].set_xlabel("LNO-threshold")
axes[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT, dpi=200)
print("\nwritten", os.path.normpath(OUT))
