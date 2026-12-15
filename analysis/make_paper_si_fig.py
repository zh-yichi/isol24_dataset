"""
SI figure of the ISOL24 subset (paper/supplementary/lno_abs_isol24.png): deviation of the LNO-AFQMC/pt2CCSD
energy of each of the 22 molecules from the canonical AFQMC/pt2CCSD, without and with the dMP2 correction,
at the three LNO thresholds. Same data and definitions as lno_vs_ref_small.ipynb and make_paper_si_tables.py.

    python make_paper_si_fig.py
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
OUT = os.path.join(ROOT, "..", "paper", "supplementary", "lno_abs_isol24.png")
THRESHES = ["1e-5", "3e-6", "1e-6"]
C_THRESH = {"1e-5": "#a6c8f0", "3e-6": "#2a78d6", "1e-6": "#143f73"}  # one hue, light -> dark with tighter threshold
MH = 1e3
CHEM_AC = MH / 627.5094740631

plt.rcParams.update({"font.size": 10, "axes.labelsize": 10, "legend.fontsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9})

ref, lno = {}, {}
for f in glob.glob(os.path.join(ROOT, "afqmc", "small", "*", "result.json")):
    r = json.load(open(f))
    ref[r["tag"]] = r
for f in glob.glob(os.path.join(ROOT, "lno_afqmc", "lno_small", "*", "thresh_*", "summary.json")):
    s = json.load(open(f))
    lno[(s["tag"], os.path.basename(os.path.dirname(f)).replace("thresh_", ""))] = s
reactions = sorted({t.split("_")[0] for t in ref})
tags = [f"{rx}_{k}" for rx in reactions for k in ("educt", "product")]
hf = lambda t: ref[t]["e_uhf"] if ref[t]["reference"] == "UHF" else ref[t]["e_rhf"]

e_ref = np.array([ref[t]["e_afqmc"] - hf(t) for t in tags])
s_ref = np.array([ref[t]["e_afqmc_err"] for t in tags])
e_lno = np.array([[lno[(t, x)]["e_lno_afqmc"] for t in tags] for x in THRESHES])
s_lno = np.array([[lno[(t, x)]["e_lno_afqmc_err"] for t in tags] for x in THRESHES])
dmp2 = np.array([ref[t]["e_corr_mp2"] for t in tags])[None, :] - np.array([[lno[(t, x)]["e_lno_mp2"] for t in tags] for x in THRESHES])
d_raw = MH * (e_lno - e_ref)
d_cor = MH * (e_lno + dmp2 - e_ref)
sig = MH * np.sqrt(s_lno ** 2 + s_ref ** 2)   # LNO and canonical stochastic errors in quadrature

fig, axes = plt.subplots(2, 1, figsize=(10, 6.6), sharex=True)
x = np.arange(len(tags))
w = 0.27
for ax, d, title in zip(axes, (d_raw, d_cor), (r"(a) LNO-AFQMC/pt2CCSD", r"(b) LNO-AFQMC/pt2CCSD+$\Delta_{\mathrm{MP2}}$")):
    for k, eta in enumerate(THRESHES):
        m, e = eta.split("e")
        ax.bar(x + (k - 1) * w, d[k], width=0.92 * w, color=C_THRESH[eta], label=rf"$\xi = {m}\times10^{{{e}}}$",
               yerr=sig[k], error_kw=dict(ecolor="#333", elinewidth=0.8, capsize=1.5))
    ax.axhline(0, color="#555", lw=0.8)
    ax.axhline(CHEM_AC, color="grey", ls=":", lw=1.2, label="Chemical accuracy")
    ax.axhline(-CHEM_AC, color="grey", ls=":", lw=1.2)
    ax.set_title(title, loc="left", fontsize=10)
    ax.set_ylabel(r"Error in $E_{\mathrm{corr}}$ (m$E_h$)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    for j in range(1, len(reactions)):   # separate the reactions
        ax.axvline(2 * j - 0.5, color="#ccc", lw=0.6)
axes[0].legend(ncol=4, loc="upper left")
axes[0].set_ylim(-2.5, 1.22 * d_raw.max())
axes[1].set_xticks(x)
axes[1].set_xticklabels([f"{int(t.split('_')[0])} {t.split('_')[1]}" for t in tags], rotation=60, ha="right")
axes[1].set_xlim(-0.6, len(tags) - 0.4)
fig.tight_layout()
fig.savefig(OUT, dpi=200)
print("written", os.path.normpath(OUT))
