"""
Rows of the ISOL24 tables of the SI (paper/supplementary/si.tex, Sec. "A subset of the ISOL24 data set").
Same data and definitions as make_paper_rmsd_fig.py.

    python make_paper_si_tables.py
"""
import glob
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
THRESHES = ["1e-5", "3e-6", "1e-6"]
HA2KCAL, MH = 627.5094740631, 1e3


def lin_ext(x, y, y_err):
    A = np.column_stack([np.ones_like(x), x])
    W = np.diag(1.0 / np.asarray(y_err) ** 2)
    cov = np.linalg.inv(A.T @ W @ A)
    a, b = cov @ (A.T @ W @ y)
    return a, np.sqrt(cov[0, 0])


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
formula = lambda t: (re.sub(r"(\d+)", r"$_{\1}$", re.search(r"(?:educt|product)\s+(\S+)", ref[t]["comment"]).group(1))
                     + ("$^+$" if ref[t]["charge"] == 1 else ""))

e_ref = np.array([ref[t]["e_afqmc"] - hf(t) for t in tags])
s_ref = np.array([ref[t]["e_afqmc_err"] for t in tags])
mp2_ref = np.array([ref[t]["e_corr_mp2"] for t in tags])
e_lno = np.array([[lno[(t, x)]["e_lno_afqmc"] for t in tags] for x in THRESHES])
s_lno = np.array([[lno[(t, x)]["e_lno_afqmc_err"] for t in tags] for x in THRESHES])
dmp2 = mp2_ref[None, :] - np.array([[lno[(t, x)]["e_lno_mp2"] for t in tags] for x in THRESHES])
e_cor = e_lno + dmp2
ext = np.array([lin_ext(dmp2[:, i], e_lno[:, i], s_lno[:, i]) for i in range(len(tags))])
e_ext, s_ext = ext[:, 0], ext[:, 1]
pe = lambda v, s, d: f"${v:.{d}f}({s * 10 ** d:.0f})$"

print("% ---- Table A: the molecules and their canonical energies")
for i, t in enumerate(tags):
    rx, kind = t.split("_")
    r = ref[t]
    print(f"{int(rx)} & {kind} & {formula(t)} & {r['nao']} & {r['nelectron'] - 2 * r['frozen']} & {r['reference']} & "
          f"${hf(t):.6f}$ & ${r['e_corr_mp2']:.6f}$ & ${r['e_corr_ccsd']:.6f}$ & {pe(e_ref[i], s_ref[i], 5)} \\\\")

print("\n% ---- Table B: largest LCS and deviation of the LNO-AFQMC/pt2CCSD correlation energy from canonical (mEh)")
pd = lambda v, sg: f"${v:+.2f}({sg * 100:.0f})$"
for i, t in enumerate(tags):
    rx, kind = t.split("_")
    cells = []
    for k, x in enumerate(THRESHES):
        cells += [str(max(lno[(t, x)]["lno_size"])), pd(MH * (e_lno[k, i] - e_ref[i]), MH * s_lno[k, i]),
                  f"${MH * (e_cor[k, i] - e_ref[i]):+.2f}$"]
    print(f"{int(rx)} & {kind} & {ref[t]['nao'] - ref[t]['frozen']} & {lno[(t, '1e-5')]['nfrag']} & " + " & ".join(cells)
          + f" & {pd(MH * (e_ext[i] - e_ref[i]), MH * s_ext[i])} \\\\")

print("\n% ---- Table C: isomerization energies E(product) - E(educt), kcal/mol (total energies incl. HF)")
ie = np.arange(0, len(tags), 2)
ip = ie + 1
ehf = np.array([hf(t) for t in tags])
iso = lambda e: HA2KCAL * ((e + ehf)[ip] - (e + ehf)[ie])
ierr = lambda s: HA2KCAL * np.sqrt(s[ip] ** 2 + s[ie] ** 2)
d_ref, sd_ref = iso(e_ref), ierr(s_ref)
for j, rx in enumerate(reactions):
    cells = [pe(d_ref[j], sd_ref[j], 1)]
    for k in range(3):
        cells += [pe(iso(e_lno[k])[j], ierr(s_lno[k])[j], 1), f"${iso(e_lno[k])[j] - d_ref[j]:+.1f}$",
                  f"${iso(e_cor[k])[j] - d_ref[j]:+.1f}$"]
    cells += [pe(iso(e_ext)[j], ierr(s_ext)[j], 1), f"${iso(e_ext)[j] - d_ref[j]:+.1f}$"]
    print(f"{int(rx)} & " + " & ".join(cells) + " \\\\")
rms = lambda v: float(np.sqrt(np.mean(np.asarray(v) ** 2)))
print("RMSD & & " + " & ".join(f"& ${rms(iso(e_lno[k]) - d_ref):.2f}$ & ${rms(iso(e_cor[k]) - d_ref):.2f}$" for k in range(3))
      + f" & & ${rms(iso(e_ext) - d_ref):.2f}$ \\\\")
print("total-energy RMSD (mEh):", [f"{rms(MH * (e_lno[k] - e_ref)):.2f}/{rms(MH * (e_cor[k] - e_ref)):.2f}" for k in range(3)],
      f"EXT {rms(MH * (e_ext - e_ref)):.2f}")
print("fragments:", sorted({lno[(t, '1e-5')]['nfrag'] for t in tags}), " UHF refs:", [t for t in tags if ref[t]['reference'] == 'UHF'])
