"""Builds analysis_protocol.ipynb, the full analysis pipeline.

Run from this folder:  python build_notebook.py analysis_protocol.ipynb
Then run the notebook top to bottom. See ../README.md for the data it expects.
"""
import sys
from pathlib import Path

import nbformat as nbf

OUT = Path(sys.argv[1])
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Declared Provenance (Human vs AI): analysis

Full analysis of the experiment, from the raw files to the results. Python only. Every step is explained in `../docs/analysis_notes.md`.

**Inputs (read-only):** `data/raw/session_logs/P*.csv` (one file per session, written by `script.py`),
`data/raw/questionnaire/questionnaire_manual.csv`, `data/raw/heart_rate/` (Firstbeat IBI),
`data/participants.csv` (which IBI file belongs to whom, and split points for files holding two participants).

**Outputs:** `data/processed/trials.csv`, `data/processed/pairs.csv`, `figures/`, `results/`.

0. Setup and frozen decisions
1. Trial table and design check
2. H1: NES (crossed random effects; position as a covariate only if it improves the model)
3. H2: heart-rate preprocessing (first 60 s dropped)
4. H2a: synchrony above chance
5. H2b: Human vs AI, dyadic model on same-condition pairs
6. Box plots of NES
7. Assumptions, outliers and sensitivity analyses
8. Summary table
""")

md(r"""
## 0. Setup and frozen decisions

All analysis choices are fixed in `DECISIONS` below, before any Human vs AI comparison is computed, to avoid choosing the analysis after seeing the result.

**Main choices**
- Each model has a single fixed effect of interest: the label (Human vs AI). Participant and recording are random effects (the stories are a sample of possible stimuli).
- H1: the position of the audio (listening order, 1st–4th) is a covariate, added only if a model comparison shows that it improves the model.
- H2: the first 60 s of each audio are not analysed (in the early sessions participants stood up before each audio, which produces a shared HR transient).
- H2b: only pairs of listeners who heard the same recording in the same condition (both Human = HH, or both AI = AA), with a random effect for each person in the pair.

**Deviations from the protocol**
- No G1/G2 groups: `script.py` assigned Human/AI at random for each participant (2 + 2).
- Python only: statsmodels `MixedLM` (variance components) instead of lme4; Wald z instead of Satterthwaite, together with LRT and permutation tests.
- H2b uses pairs of listeners instead of each listener's average correlation with all the others (those averages share the same people, so they are not independent).
- Heart rate for 21 of 22 participants (one recording stopped during the first story); 79 of 88 segments analysed after the 5% rule.
""")

code(r'''
import warnings
from datetime import datetime
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import neurokit2 as nk
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import signal, stats
from scipy.interpolate import interp1d
from scipy.linalg import solve_triangular
from statsmodels.regression.mixed_linear_model import MixedLM, VCSpec
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor

warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.width", 170)
pd.set_option("display.max_columns", 30)

ROOT = Path.cwd().parent if Path.cwd().name in ("analysis", "code") else Path.cwd()
RAW, PROC, FIG, RES = ROOT / "data" / "raw", ROOT / "data" / "processed", ROOT / "figures", ROOT / "results"
for d in (PROC, FIG, RES):
    d.mkdir(parents=True, exist_ok=True)

DECISIONS = {
    "participants": "codes P + experimenter digit + session number of that experimenter; pilots (P..p) excluded",
    "nes_score": "mean of the 12 items, items 1, 2, 5, 6, 9, 10 reverse-scored",
    "h1_model": "NES ~ Human + (1|Participant) + (1|Recording)  [crossed random intercepts]",
    "h1_position": "covariate C(Position) added only if the ML LRT (3 df) against the model without it gives p < 0.05",
    "h1_test": "LRT (ML) with/without Human; Wald z from REML; label permutation within participant (5000)",
    "artefact_tool": "NeuroKit2 signal_fixpeaks, method='Kubios', iterative",
    "hr": "HR = 60 / RR, linear interp1d over the session at 10 Hz (cubic = sensitivity)",
    "segment": "audio onset + 60 s to audio onset + 240 s (180 s); first 60 s dropped (stand-up / onset transient)",
    "detrend": "linear trend removed from the analysed window",
    "exclusion": "segment excluded if > 5% of its beats were corrected, or if the HR recording does not cover it",
    "pair_measure": "Pearson r between the two listeners' segments of the same recording, Fisher z",
    "h2a_test": "circular time-shift permutation of the mean pairwise z, 5000 shifts per recording, BH FDR over 4",
    "h2b_pairs": "only same-condition pairs of the same recording: HH (both Human) and AA (both AI); mixed pairs not used",
    "h2b_model": "z ~ Human + (1|person_i) + (1|person_j) + (1|Recording); one shared person variance (multi-membership)",
    "h2b_test": "LRT (ML) with/without Human; label permutation within participant (2000), pairs re-selected for every permutation, GLS t",
    "outliers": ">= 3 SD: kept, analysis repeated without them",
    "alpha": 0.05,
}

FS, SEG_S, TRIM, TRIM_SENS = 10, 240, 60, (30, 0)
RECS = ["V1", "V2", "V3", "V4"]
COL = {"AI": "#d95f02", "Human": "#1b9e77"}
N_PERM_NES, N_PERM_PAIRS, N_SHIFT, N_SIM = 5000, 2000, 5000, 1000
OPTIMIZERS = ("bfgs", "lbfgs", "powell", "nm")
RNG = np.random.default_rng(2026)
for k, v in DECISIONS.items():
    print(f"{k:16s} {v}")
''')

md(r"""
## 1. Trial table and design check

Each session log (`script.py` output) and the questionnaire are merged by participant and position; recording and label must match in both files.
The participant code inside each log must match its file name. Labels are written `HUMAN`/`Human` in different files and are normalised.
""")

code(r'''
def pid_key(p):
    # P + experimenter digit + session number (for example P0nn = experimenter 0, session nn)
    return int(p[1]), int(p[2:])


logs = []
for f in sorted((RAW / "session_logs").glob("P*.csv")):
    d = pd.read_csv(f)
    if not d["participant"].iloc[0].endswith("p"):
        assert (d["participant"] == f.name.split("_")[0]).all(), f"participant code does not match file name: {f.name}"
        logs.append(d.assign(log_file=f.name))
log = pd.concat(logs, ignore_index=True)
log = log[log["status"] == "done"].rename(columns={"participant": "participant_id", "trial": "position"})
log["recording"] = "V" + log["stimulus"].str.extract(r"Dialogo_(\d)", expand=False)
LABEL = {"HUMAN": "Human", "AI": "AI"}
log["label"] = log["label"].str.upper().map(LABEL)

nes_raw = pd.read_csv(RAW / "questionnaire" / "questionnaire_manual.csv")
ITEMS = [f"nes_{i:02d}" for i in range(1, 13)]
nes_raw = nes_raw.dropna(subset=ITEMS, how="all")
nes_raw = nes_raw[~nes_raw["participant_id"].str.endswith("p")]
nes_raw["recording"] = "V" + nes_raw["recording"].astype(int).astype(str)
nes_raw["label"] = nes_raw["label"].str.upper().map(LABEL)

trials = log.merge(nes_raw[["participant_id", "position", "recording", "label"] + ITEMS],
                   on=["participant_id", "position"], how="outer", suffixes=("", "_q"), indicator=True)
print("Rows only in one file:"); print(trials.loc[trials["_merge"] != "both", ["participant_id", "position", "_merge"]].to_string() or "  none")
trials = trials[trials["_merge"] == "both"].drop(columns="_merge")
mismatch = trials[(trials["recording"] != trials["recording_q"]) | (trials["label"] != trials["label_q"])]
assert mismatch.empty, mismatch
assert trials[ITEMS].isin(range(1, 8)).all().all(), "answers outside 1-7"

trials = (trials.rename(columns={"participant_id": "participant", "label": "condition"})
                [["participant", "position", "recording", "condition", "start_iso", "duration_s", "log_file"] + ITEMS])
trials["audio_start"] = pd.to_datetime(trials["start_iso"])
trials["experimenter"] = trials["participant"].str[1].astype(int)
trials["human"] = (trials["condition"] == "Human").astype(int)
PIDS = sorted(trials["participant"].unique(), key=pid_key)
trials["participant"] = pd.Categorical(trials["participant"], PIDS, ordered=True)
trials = trials.sort_values(["participant", "position"]).reset_index(drop=True)
trials["participant"] = trials["participant"].astype(str)

print(f"\n{len(PIDS)} participants, {len(trials)} trials")
print("\nLabel per participant x recording:")
print(trials.pivot(index="participant", columns="recording", values="condition").loc[PIDS].T.to_string())
print("\nCondition x Recording:"); print(pd.crosstab(trials["condition"], trials["recording"]))
print("\nCondition x Position:"); print(pd.crosstab(trials["condition"], trials["position"]))
''')

md(r"""
## 2. H1: Narrative Engagement Scale

- Items 1, 2, 5, 6, 9, 10 reverse-scored (`8 − x`); score = mean of the 12 items. Cronbach's α; subscales exploratory.
- **Model** `NES ~ Human + (1|Participant) + (1|Recording)`. Human vs AI is the only fixed effect of interest.
  Participant and recording are **crossed** random intercepts (every participant hears every recording). In statsmodels they are fitted as variance components in a single group.
- **Position** (order of the audio, 1st–4th) is a **covariate**. Model comparison (ML, LRT with 3 df, and AIC): `NES ~ Human` vs `NES ~ Human + C(Position)`.
  The covariate is kept only if it improves the model (LRT p < 0.05). Human − AI within each position is shown as a description (table and figure 09).
- Tests: LRT (ML) for Human; Wald z (REML); permutation of the labels within each participant (keeps each person's 2 + 2), statistic = GLS t of Human with the covariance of the null model. Paired t / Wilcoxon on per-participant means as a simple check.
""")

code(r'''
REV = [1, 2, 5, 6, 9, 10]
SUBSCALES = {"understanding": [1, 5, 9], "attention": [2, 6, 10], "emotional": [3, 7, 11], "presence": [4, 8, 12]}
scored = trials[ITEMS].astype(float).copy()
for i in REV:
    scored[f"nes_{i:02d}"] = 8 - scored[f"nes_{i:02d}"]
trials["nes"] = scored.mean(axis=1)
for name, items in SUBSCALES.items():
    trials[f"nes_{name}"] = scored[[f"nes_{i:02d}" for i in items]].mean(axis=1)


def cronbach_alpha(X):
    X = np.asarray(X, float)
    k = X.shape[1]
    return k / (k - 1) * (1 - X.var(axis=0, ddof=1).sum() / X.sum(axis=1).var(ddof=1))


alphas = {"NES (12 items)": cronbach_alpha(scored)}
for name, items in SUBSCALES.items():
    alphas[name] = cronbach_alpha(scored[[f"nes_{i:02d}" for i in items]])
alpha_df = pd.Series(alphas, name="cronbach_alpha").round(3)
print(alpha_df.to_string())
print("\nDescriptives by condition (trials):")
print(trials.groupby("condition")[["nes"] + [f"nes_{s}" for s in SUBSCALES]].agg(["mean", "std"]).round(2).T)
''')

code(r'''
def jitter_scatter(ax, df, xcol, dv, xticks):
    for j, cond in enumerate(["AI", "Human"]):
        g = df[df["condition"] == cond]
        ax.scatter(g[xcol] + (j - 0.5) * 0.25 + RNG.uniform(-0.05, 0.05, len(g)), g[dv], color=COL[cond], label=cond, s=22, alpha=0.8)
    ax.set_xticks(range(1, len(xticks) + 1)); ax.set_xticklabels(xticks)


def paired_plot(ax, df, dv, ylabel):
    m = df.pivot_table(index="participant", columns="condition", values=dv)
    for _, r in m.iterrows():
        ax.plot([0, 1], [r["AI"], r["Human"]], "o-", color="grey", alpha=0.5, ms=4)
    ax.plot([0, 1], [m["AI"].mean(), m["Human"].mean()], "s-", color="k", lw=2.5, label="mean")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["AI", "Human"]); ax.set_xlim(-0.3, 1.3)
    ax.set_ylabel(ylabel); ax.legend(loc="lower left", fontsize=8)


trials["rec_num"] = trials["recording"].str[1].astype(int)
fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
paired_plot(ax[0], trials, "nes", "NES (1-7)"); ax[0].set_title(f"Mean per participant (n = {len(PIDS)})")
jitter_scatter(ax[1], trials, "rec_num", "nes", RECS); ax[1].set_title("Every trial, by recording"); ax[1].legend()
jitter_scatter(ax[2], trials, "position", "nes", ["1", "2", "3", "4"]); ax[2].set_title("Every trial, by position")
for a in ax[1:]:
    a.set_ylabel("NES (1-7)")
fig.tight_layout(); fig.savefig(FIG / "01_nes.png", dpi=150); plt.show()
''')

code(r'''
def fit_vc(formula, df, vc, reml):
    # Crossed random intercepts = variance components inside one group (statsmodels MixedLM).
    df = df.assign(_g=1)
    return best_fit(smf.mixedlm(formula, df, groups="_g", re_formula="0", vc_formula=vc), reml, formula)


def best_fit(model, reml, what):
    # Every optimizer is tried and the converged fit with the highest likelihood is kept
    # (a single optimizer can stop at a worse point and still report convergence).
    fits = []
    for opt in OPTIMIZERS:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = model.fit(reml=reml, method=[opt])
            if r.converged:
                fits.append(r)
        except (np.linalg.LinAlgError, ValueError):
            continue
    if not fits:
        raise RuntimeError(f"no optimizer converged: {what}")
    return max(fits, key=lambda r: r.llf)


def vc_table(r):
    return dict(zip([f"var_{n}" for n in r.model.exog_vc.names], np.round(r.vcomp, 5)), var_residual=round(r.scale, 5))


def lmm_lrt(df, full, null, vc, term):
    reml = fit_vc(full, df, vc, True)
    ml1, ml0 = fit_vc(full, df, vc, False), fit_vc(null, df, vc, False)
    lr = 2 * (ml1.llf - ml0.llf)
    df_lr = len(ml1.fe_params) - len(ml0.fe_params)
    out = {"model": reml, "null_reml": fit_vc(null, df, vc, True), "n_obs": len(df), "lr": lr, "df_lr": df_lr,
           "p_lrt": stats.chi2.sf(lr, df_lr), **vc_table(reml)}
    if term is not None:
        out.update(beta=reml.fe_params[term], se=reml.bse_fe[term], p_wald=reml.pvalues[term])
    return out


def null_cov(r, Zs):
    # Marginal covariance V = residual * I + sum(variance_k * Z_k Z_k') of a fitted model.
    V = r.scale * np.eye(len(r.model.endog))
    for name, s2 in zip(r.model.exog_vc.names, r.vcomp):
        V += s2 * Zs[name] @ Zs[name].T
    return V


def gls_perm_test(y, X0, x_obs, x_perm, V):
    # GLS t of the tested column given X0 and fixed V (Frisch-Waugh, whitened); permutation p two-sided.
    W = np.linalg.inv(np.linalg.cholesky(V))
    yw, X0w = W @ y, W @ X0
    M = lambda A: A - X0w @ np.linalg.lstsq(X0w, A, rcond=None)[0]
    ry = M(yw[:, None])[:, 0]
    t = lambda X: (M(W @ X) * ry[:, None]).sum(0) / np.sqrt((M(W @ X) ** 2).sum(0))
    t_obs, t_null = t(x_obs[:, None])[0], t(x_perm)
    return {"t_gls": t_obs, "n_perm": x_perm.shape[1], "p_perm": (1 + (np.abs(t_null) >= abs(t_obs)).sum()) / (x_perm.shape[1] + 1)}


def permute_labels(df, n, rng=RNG):
    # Each column = Human labels shuffled within each participant (keeps everyone's 2 + 2).
    out = np.empty((len(df), n))
    for _, idx in df.groupby("participant").indices.items():
        lab = df["human"].to_numpy()[idx]
        out[idx] = np.array([rng.permutation(lab) for _ in range(n)]).T
    return out


def dummies(s):
    return pd.get_dummies(s).to_numpy(float)


def paired_tests(df, dv):
    m = df.dropna(subset=[dv]).pivot_table(index="participant", columns="condition", values=dv).dropna()
    d = m["Human"] - m["AI"]
    t, w = stats.ttest_rel(m["Human"], m["AI"]), stats.wilcoxon(m["Human"], m["AI"])
    return {"n": len(d), "mean_diff": d.mean(), "t": t.statistic, "df": len(d) - 1, "p_t": t.pvalue,
            "dz": d.mean() / d.std(ddof=1), "W": w.statistic, "p_wilcoxon": w.pvalue, "shapiro_diff_p": stats.shapiro(d).pvalue}


def show(res):
    for k, v in res.items():
        if k not in ("model", "null_reml"):
            print(f"  {k:16s} {v:.4f}" if isinstance(v, float) else f"  {k:16s} {v}")


VC_NES = {"participant": "0 + C(participant)", "recording": "0 + C(recording)"}

# Model comparison for the position covariate (ML): does C(Position) improve the model with Human?
pos_cmp = lmm_lrt(trials, "nes ~ human + C(position)", "nes ~ human", VC_NES, None)
ml_pos, ml_nopos = (fit_vc(f, trials, VC_NES, False) for f in ("nes ~ human + C(position)", "nes ~ human"))
aic = lambda r: -2 * r.llf + 2 * (len(r.fe_params) + len(r.vcomp) + 1)
USE_POSITION = pos_cmp["p_lrt"] < DECISIONS["alpha"]
print(f"Position covariate: LRT chi2({pos_cmp['df_lr']}) = {pos_cmp['lr']:.3f}, p = {pos_cmp['p_lrt']:.4f}; "
      f"AIC without = {aic(ml_nopos):.1f}, with = {aic(ml_pos):.1f}  ->  position {'kept' if USE_POSITION else 'not kept'}\n")

COV = " + C(position)" if USE_POSITION else ""
H1_FULL, H1_NULL = "nes ~ human" + COV, "nes ~ 1" + COV
h1 = lmm_lrt(trials, H1_FULL, H1_NULL, VC_NES, "human")
print(f"H1 LMM (crossed random intercepts): {H1_FULL}"); show(h1)
print(h1["model"].summary())

Z_NES = {"participant": dummies(trials["participant"]), "recording": dummies(trials["recording"])}
X0 = h1["null_reml"].model.exog
h1_perm = gls_perm_test(trials["nes"].to_numpy(), X0, trials["human"].to_numpy(float),
                        permute_labels(trials, N_PERM_NES), null_cov(h1["null_reml"], Z_NES))
print("H1 label permutation:"); show(h1_perm)
h1_paired = paired_tests(trials, "nes")
print("H1 paired tests (per-participant means):"); show(h1_paired)
''')

code(r'''
# Description: Human - AI inside each position (listening order); is the label effect the same at every position?
strata = (trials.groupby(["position", "condition"])["nes"].agg(["mean", "std", "count"]).unstack("condition"))
strata.columns = [f"{a}_{b}" for a, b in strata.columns]
strata["diff_Human_minus_AI"] = strata["mean_Human"] - strata["mean_AI"]
pooled_cmh = np.average(strata["diff_Human_minus_AI"], weights=1 / (1 / strata["count_Human"] + 1 / strata["count_AI"]))
strata.round(3).to_csv(RES / "nes_by_position.csv")
print(strata.round(3).to_string())
print(f"\nPooled within-stratum difference (weighted by stratum size): {pooled_cmh:.3f}  |  LMM beta: {h1['beta']:.3f}")

fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
for j, cond in enumerate(["AI", "Human"]):
    se = strata[f"std_{cond}"] / np.sqrt(strata[f"count_{cond}"])
    ax[0].errorbar(strata.index + (j - 0.5) * 0.12, strata[f"mean_{cond}"], yerr=1.96 * se, fmt="o-", color=COL[cond], label=cond, capsize=3)
ax[0].set_xticks([1, 2, 3, 4]); ax[0].set_xlabel("position"); ax[0].set_ylabel("NES (mean, 95% CI)"); ax[0].legend()
ax[0].set_title("NES by label within each position stratum")
ax[1].bar(strata.index, strata["diff_Human_minus_AI"], color="grey")
ax[1].axhline(0, color="k", lw=0.6); ax[1].axhline(pooled_cmh, color="k", ls="--", lw=1, label="pooled")
ax[1].set_xticks([1, 2, 3, 4]); ax[1].set_xlabel("position"); ax[1].set_ylabel("Human - AI (NES)"); ax[1].legend()
ax[1].set_title("Difference per stratum")
fig.tight_layout(); fig.savefig(FIG / "09_nes_by_position.png", dpi=150); plt.show()
''')

md(r"""
## 3. H2: heart-rate preprocessing

1. **Import.** Beat times = device start + cumulative raw RR. `participants.csv` says which file belongs to whom; files with two participants are cut at the electrode swap (`hr_start_min`/`hr_end_min`; empty = whole file).
2. **Artefacts.** NeuroKit2 Kubios, iterative, on each participant's raw RR; every corrected beat is logged.
3. **HR** = 60/RR, interpolated over the session at 10 Hz (linear; cubic = sensitivity).
4. **Segments** are aligned with the device clock and the log time of each audio (the stand-up is not used for alignment).
   The **first 60 s are dropped**: in the early sessions participants stood up before each audio, which produces a shared HR transient that would inflate synchrony; the analysed window is 60–240 s, linearly detrended.
5. **Exclusion**: > 5% corrected beats in the analysed window, or HR not recorded for the whole window.
""")

code(r'''
man = pd.read_csv(ROOT / "data" / "participants.csv", dtype={"heart_rate_file": str}).set_index("participant_id")


def read_ibi(path):
    lines = path.read_text().splitlines()
    start = datetime.strptime(next(l for l in lines if l.startswith("Start time")).split(": ", 1)[1], "%d.%m.%Y %H:%M:%S")
    head = next(i for i, l in enumerate(lines) if l.startswith("RR;"))
    df = pd.read_csv(path, sep=";", skiprows=head, usecols=[0, 1, 2])
    df.columns = ["rr_raw", "rr_fb", "fb_flag"]
    rr = df["rr_raw"].fillna(df["rr_fb"])
    keep = rr.notna().to_numpy()
    return start, np.cumsum(rr[keep].to_numpy(float)), df["fb_flag"].fillna(0).to_numpy()[keep] != 0


KUBIOS_TYPES = ("ectopic", "missed", "extra", "longshort")


def kubios_correct(peaks_ms):
    p, n_prev, flagged = peaks_ms.copy(), np.inf, []
    counts = dict.fromkeys(KUBIOS_TYPES, 0)
    while True:
        info, p_new = nk.signal_fixpeaks(p, sampling_rate=1000, iterative=False, method="Kubios")
        idx = {k: np.asarray(info[k], int) for k in KUBIOS_TYPES}
        n = sum(len(v) for v in idx.values())
        if n == 0 or n >= n_prev:
            break
        for k, v in idx.items():
            counts[k] += len(v)
            flagged.append(p[np.clip(v, 0, len(p) - 1)])
        p, n_prev = np.asarray(p_new, np.int64), n
    flagged = np.unique(np.concatenate(flagged)) if flagged else np.array([], np.int64)
    return p, flagged, counts


HR_PIDS = [p for p in PIDS if p in man.index and isinstance(man.loc[p, "heart_rate_file"], str)
           and (RAW / "heart_rate" / man.loc[p, "heart_rate_file"]).exists()]
print("HR file available:", ", ".join(HR_PIDS))
print("No HR file yet:   ", ", ".join(p for p in PIDS if p not in HR_PIDS) or "none")

SESS = {}
for pid in HR_PIDS:
    start, t_ms, fb_flag = read_ibi(RAW / "heart_rate" / man.loc[pid, "heart_rate_file"])
    a = float(man.loc[pid, "hr_start_min"]) * 60000 if pd.notna(man.loc[pid, "hr_start_min"]) else -np.inf
    b = float(man.loc[pid, "hr_end_min"]) * 60000 if pd.notna(man.loc[pid, "hr_end_min"]) else np.inf
    m = (t_ms >= a) & (t_ms < b)
    peaks = np.round(t_ms[m]).astype(np.int64)
    clean, flagged, counts = kubios_correct(peaks)
    t_beat, hr_beat = clean[1:] / 1000, 60000 / np.diff(clean)
    grid = np.arange(np.ceil(t_beat[0] * FS), np.floor(t_beat[-1] * FS) + 1) / FS
    SESS[pid] = {"start": start, "grid": grid, "beats_t": peaks / 1000, "flagged_t": flagged / 1000,
                 "fb_flag_t": t_ms[m][fb_flag[m]] / 1000, "counts": counts,
                 "hr_linear": interp1d(t_beat, hr_beat, kind="linear")(grid),
                 "hr_cubic": interp1d(t_beat, hr_beat, kind="cubic")(grid)}

sess_qc = pd.DataFrame({
    pid: {"device_start": S["start"], "session_min": round((S["grid"][-1] - S["grid"][0]) / 60, 1),
          "beats": len(S["beats_t"]), **S["counts"],
          "pct_corrected_nk": round(100 * len(S["flagged_t"]) / len(S["beats_t"]), 2),
          "pct_flagged_firstbeat": round(100 * len(S["fb_flag_t"]) / len(S["beats_t"]), 2)}
    for pid, S in SESS.items()}).T
print(sess_qc.to_string())
''')

code(r'''
N_FULL = FS * SEG_S
SEG_RAW = {"linear": {}, "cubic": {}}      # full 240 s, not detrended
SEGINFO = {}
rows = []
for i, r in trials.iterrows():
    key = (r["participant"], r["recording"])
    row = {"idx": i, "hr_recorded": False}
    if r["participant"] in SESS:
        S = SESS[r["participant"]]
        off = (r["audio_start"] - S["start"]).total_seconds()
        i0 = int(round((off - S["grid"][0]) * FS))
        row["offset_s"] = off
        if i0 >= 0 and i0 + N_FULL <= len(S["grid"]):
            row["hr_recorded"] = True
            for kind in SEG_RAW:
                SEG_RAW[kind][key] = S[f"hr_{kind}"][i0:i0 + N_FULL]
            SEGINFO[key] = (S, off)
    rows.append(row)
trials = trials.drop(columns=[c for c in ("hr_recorded", "offset_s") if c in trials]).join(pd.DataFrame(rows).set_index("idx"))


def pct_bad(key, trim, which="flagged_t"):
    S, off = SEGINFO[key]
    w = lambda t: ((t >= off + trim) & (t < off + SEG_S)).sum()
    return 100 * w(S[which]) / w(S["beats_t"])


def segments(trim, kind="linear"):
    return {k: signal.detrend(v[trim * FS:], type="linear") for k, v in SEG_RAW[kind].items()}


def include_rule(trim, which="flagged_t"):
    return {k: pct_bad(k, trim, which) <= 5 for k in SEGINFO}


trials["pct_corrected"] = [pct_bad((p, r), TRIM) if (p, r) in SEGINFO else np.nan for p, r in zip(trials["participant"], trials["recording"])]
trials["pct_flagged_firstbeat"] = [pct_bad((p, r), TRIM, "fb_flag_t") if (p, r) in SEGINFO else np.nan
                                   for p, r in zip(trials["participant"], trials["recording"])]
trials["include_isc"] = trials["hr_recorded"] & (trials["pct_corrected"] <= 5)
trials["exclusion_reason"] = np.select(
    [~trials["participant"].isin(HR_PIDS), ~trials["hr_recorded"], trials["pct_corrected"] > 5],
    ["no HR file yet", "HR recording does not cover the audio", "> 5% corrected beats"], "")
exclusions = trials.loc[trials["participant"].isin(HR_PIDS), ["participant", "position", "recording", "condition", "pct_corrected",
                                                             "pct_flagged_firstbeat", "include_isc", "exclusion_reason"]].round(2)
exclusions.to_csv(RES / "exclusions.csv", index=False)
print(exclusions[~exclusions["include_isc"]].to_string(index=False) or "no exclusions")
print(f"\nSegments used in H2: {trials['include_isc'].sum()} of {trials['participant'].isin(HR_PIDS).sum()} (participants with an HR file)")
SEG = segments(TRIM)
INCLUDE = {k: bool(v) for k, v in zip(zip(trials["participant"], trials["recording"]), trials["include_isc"])}
''')

code(r'''
# Visual QC: each participant's session with the audio windows (light = dropped first 60 s)
fig, axes = plt.subplots(len(SESS), 1, figsize=(15, 2.2 * len(SESS)))
for ax, pid in zip(np.atleast_1d(axes), SESS):
    S = SESS[pid]
    lo, hi = np.percentile(S["hr_linear"], [0.5, 99.5])
    ax.plot(S["grid"] / 60, S["hr_linear"], lw=0.6, color="k")
    ax.plot(S["flagged_t"] / 60, np.full(len(S["flagged_t"]), lo - 8), "|", color="red", ms=6, label="corrected by NeuroKit2")
    for _, r in trials[trials["participant"] == pid].iterrows():
        if pd.isna(r["offset_s"]):
            continue
        a = r["offset_s"] / 60
        ax.axvspan(a, a + TRIM / 60, color=COL[r["condition"]], alpha=0.08)
        ax.axvspan(a + TRIM / 60, a + 4, color=COL[r["condition"]], alpha=0.25)
        ax.text(a + 0.1, hi + 2, f"{r['position']}: {r['recording']} {r['condition']} ({r['pct_corrected']:.1f}%)", fontsize=7)
    ax.set_ylim(lo - 12, hi + 8); ax.set_ylabel(f"{pid}\nHR (bpm)", fontsize=8)
np.atleast_1d(axes)[0].legend(loc="upper right", fontsize=7); np.atleast_1d(axes)[-1].set_xlabel("minutes from device start")
fig.tight_layout(); fig.savefig(FIG / "02_qc_full_session.png", dpi=110); plt.show()
''')

code(r'''
# Onset check: HR around each audio onset (stand-up peak in the early sessions, none in the later protocol)
PRE, POST = 150, 120
lags = np.arange(-PRE * FS, POST * FS) / FS
ncol = 5
nrow = int(np.ceil(len(SESS) / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(16, 2.8 * nrow), squeeze=False)
for ax, pid in zip(axes.flat, SESS):
    S = SESS[pid]
    for _, r in trials[trials["participant"] == pid].iterrows():
        if pd.isna(r["offset_s"]):
            continue
        idx = np.round((r["offset_s"] + lags - S["grid"][0]) * FS).astype(int)
        ok = (idx >= 0) & (idx < len(S["grid"]))
        y = np.full(len(lags), np.nan); y[ok] = S["hr_linear"][idx[ok]]
        ax.plot(lags, y, lw=0.7)
    ax.axvline(0, color="k", lw=0.8); ax.axvspan(0, TRIM, color="grey", alpha=0.2)
    ax.set_title(pid, fontsize=9)
for ax in axes.flat[len(SESS):]:
    ax.axis("off")
fig.supxlabel("s from audio onset (grey = dropped window)"); fig.supylabel("HR (bpm)")
fig.tight_layout(); fig.savefig(FIG / "03_onset_check.png", dpi=120); plt.show()
''')

code(r'''
# Every segment, before any averaging (top: full 240 s with the dropped part shaded; bottom: analysed, detrended)
t_full, t_an = np.arange(N_FULL) / FS, np.arange(TRIM * FS, N_FULL) / FS
fig, axes = plt.subplots(2, 4, figsize=(16, 6.5), sharex=True)
for j, rec in enumerate(RECS):
    for key in [k for k in SEG_RAW["linear"] if k[1] == rec]:
        cond = trials.loc[(trials["participant"] == key[0]) & (trials["recording"] == rec), "condition"].iloc[0]
        style = dict(color=COL[cond], lw=0.7, alpha=0.8 if INCLUDE[key] else 0.15)
        axes[0, j].plot(t_full, SEG_RAW["linear"][key], **style)
        axes[1, j].plot(t_an, SEG[key], **style)
    axes[0, j].axvspan(0, TRIM, color="grey", alpha=0.2)
    axes[0, j].set_title(rec); axes[1, j].set_xlabel("s from audio onset")
axes[0, 0].set_ylabel("HR (bpm)"); axes[1, 0].set_ylabel("detrended HR (bpm)")
fig.suptitle("Green = labelled Human, orange = labelled AI; faded = excluded; grey = first 60 s, dropped")
fig.tight_layout(); fig.savefig(FIG / "04_segments_per_recording.png", dpi=150); plt.show()
''')

md(r"""
## 4. H2a: synchrony above chance

For each recording, the Pearson r between every pair of listeners (analysed window), Fisher z. Statistic = mean pairwise z.
Null: every signal circularly shifted by an independent random amount, 5000 times. p = (1 + #null ≥ observed) / 5001, one-sided; BH FDR over the 4 recordings.
""")

code(r'''
def pair_table(seg, include):
    info = trials.set_index(["participant", "recording"])
    rows, mats = [], {}
    for rec in RECS:
        pids = [p for p in HR_PIDS if include.get((p, rec), False)]
        R = np.corrcoef(np.vstack([seg[(p, rec)] for p in pids]))
        mats[rec] = (pids, R)
        for a, b in combinations(range(len(pids)), 2):
            i, j = info.loc[(pids[a], rec)], info.loc[(pids[b], rec)]
            rows.append({"recording": rec, "p_i": pids[a], "p_j": pids[b], "r": R[a, b], "z": np.arctanh(R[a, b]),
                         "cond_i": i["condition"], "cond_j": j["condition"], "pos_i": i["position"], "pos_j": j["position"]})
    df = pd.DataFrame(rows)
    hi, hj = df["cond_i"] == "Human", df["cond_j"] == "Human"
    df["pair_type"] = np.where(hi & hj, "HH", np.where(~hi & ~hj, "AA", "HA"))
    df["human"] = (df["pair_type"] == "HH").astype(int)
    return df, mats


def same_condition(df):
    # H2b uses only pairs who heard the recording in the same condition: HH (human = 1) and AA (human = 0).
    return df[df["pair_type"] != "HA"].reset_index(drop=True)


def circular_shift_test(X, n_shift=N_SHIFT, rng=RNG):
    iu = np.triu_indices(X.shape[0], 1)
    mean_z = lambda Y: np.arctanh(np.clip(np.corrcoef(Y)[iu], -0.999999, 0.999999)).mean()
    obs, T = mean_z(X), X.shape[1]
    null = np.array([mean_z(np.vstack([np.roll(x, s) for x, s in zip(X, rng.integers(1, T, X.shape[0]))])) for _ in range(n_shift)])
    return obs, null, (1 + (null >= obs).sum()) / (n_shift + 1)


def synchrony_tests(seg, include, n_shift=N_SHIFT):
    out, nulls = [], {}
    for rec in RECS:
        pids = [p for p in HR_PIDS if include.get((p, rec), False)]
        obs, null, p = circular_shift_test(np.vstack([seg[(p, rec)] for p in pids]), n_shift)
        out.append({"recording": rec, "m": len(pids), "pairs": len(pids) * (len(pids) - 1) // 2, "mean_z": obs,
                    "mean_r": np.tanh(obs), "null_mean_z": null.mean(), "null_95_z": np.quantile(null, 0.95), "p": p})
        nulls[rec] = null
    out = pd.DataFrame(out)
    out["p_fdr"] = multipletests(out["p"], method="fdr_bh")[1]
    return out, nulls


pairs, pair_mats = pair_table(SEG, INCLUDE)
sync, sync_null = synchrony_tests(SEG, INCLUDE)
sync.to_csv(RES / "synchrony_tests.csv", index=False)
print(sync.round(4).to_string(index=False))
''')

code(r'''
fig, axes = plt.subplots(2, 4, figsize=(17, 8))
for j, rec in enumerate(RECS):
    pids, R = pair_mats[rec]
    R = R.copy(); np.fill_diagonal(R, np.nan)
    im = axes[0, j].imshow(R, vmin=-0.6, vmax=0.6, cmap="RdBu_r")
    axes[0, j].set_xticks(range(len(pids))); axes[0, j].set_xticklabels(pids, fontsize=6, rotation=90)
    axes[0, j].set_yticks(range(len(pids))); axes[0, j].set_yticklabels(pids, fontsize=6)
    axes[0, j].set_title(f"{rec}: pairwise r (m = {len(pids)})")
    s = sync[sync["recording"] == rec].iloc[0]
    axes[1, j].hist(sync_null[rec], bins=50, color="grey", alpha=0.7)
    axes[1, j].axvline(s["mean_z"], color="red", lw=2)
    axes[1, j].set_title(f"p = {s['p']:.4f}, FDR p = {s['p_fdr']:.4f}", fontsize=10)
    axes[1, j].set_xlabel("mean pairwise z")
fig.colorbar(im, ax=axes[0, :], shrink=0.7)
fig.suptitle("Bottom: red = observed mean pairwise z, grey = chance (circular shifts)", y=0.02)
fig.savefig(FIG / "05_isc_synchrony.png", dpi=150, bbox_inches="tight"); plt.show()
''')

md(r"""
## 5. H2b: Human vs AI, dyadic model on same-condition pairs

One row per **pair of listeners who heard the same recording in the same condition**: both with the Human label (HH) or both with the AI label (AA).
DV = Fisher z of the Pearson correlation between the two listeners' HR (analysed window). Mixed pairs (one Human, one AI) are not used.

`z ~ Human + (1|person_i) + (1|person_j) + (1|Recording)`

- `Human` = 1 for HH pairs, 0 for AA pairs: the **only fixed effect**. β = difference in synchrony between pairs who both believe the story is human and pairs who both believe it is AI.
- **Multi-membership**: each person appears in many pairs, as member i or j. The person random effect has one variance and enters every row twice (one column per person, with a 1 for both members), so the dependency between pairs that share a person is modelled. Recording is a crossed random intercept.
- Fitted with statsmodels `MixedLM` and a hand-built variance-component design (`VCSpec`), validated below on simulated data with the same structure.
- Tests: LRT (ML) for `Human`; permutation of the labels within each participant (2000). After every permutation the same-condition pairs are selected again from the permuted labels; statistic = GLS t with the covariance of the null model (fitted once on all pairs).
""")

code(r'''
def pair_design(pairs, fixed, rec_random=True):
    persons = sorted(set(pairs["p_i"]) | set(pairs["p_j"]), key=pid_key)
    col = {p: k for k, p in enumerate(persons)}
    n = len(pairs)
    Zp = np.zeros((n, len(persons)))
    Zp[np.arange(n), pairs["p_i"].map(col)] = 1
    Zp[np.arange(n), pairs["p_j"].map(col)] = 1
    Zr = dummies(pairs["recording"])
    X = pairs[fixed].astype(float).copy()
    X.insert(0, "Intercept", 1.0)
    Zs = {"person": Zp}
    if rec_random:
        Zs["recording"] = Zr
    else:
        for k, rec in enumerate(sorted(pairs["recording"].unique())[1:], start=1):
            X[f"rec_{rec}"] = Zr[:, k]
    return X, Zs


def fit_pairs(y, X, Zs, reml):
    spec = VCSpec(list(Zs), [[[f"{n}{k}" for k in range(Z.shape[1])]] for n, Z in Zs.items()], [[Z] for Z in Zs.values()])
    model = MixedLM(np.asarray(y, float), X, groups=np.ones(len(X)), exog_re=np.zeros((len(X), 0)), exog_vc=spec)
    return best_fit(model, reml, "pair model")


def pair_lmm(pairs, test=("human",), cov=(), rec_random=True):
    X1, Zs = pair_design(pairs, list(test) + list(cov), rec_random)
    X0 = X1.drop(columns=list(test))
    reml1, reml0 = fit_pairs(pairs["z"], X1, Zs, True), fit_pairs(pairs["z"], X0, Zs, True)
    ml1, ml0 = fit_pairs(pairs["z"], X1, Zs, False), fit_pairs(pairs["z"], X0, Zs, False)
    lr = 2 * (ml1.llf - ml0.llf)
    out = {"model": reml1, "null_reml": reml0, "Zs": Zs, "X0": X0, "n_pairs": len(pairs), "lr": lr, "df_lr": len(test),
           "p_lrt": stats.chi2.sf(lr, len(test)), **vc_table(reml1)}
    if len(test) == 1:
        t = test[0]
        out.update(beta=reml1.fe_params[t], se=reml1.bse_fe[t], p_wald=reml1.pvalues[t])
    return out


def pair_perm(pairs_all, n_perm=N_PERM_PAIRS, rng=RNG):
    # Labels shuffled within participant (all HR participants, 2 + 2 kept). For every permutation the same-condition
    # pairs (HH, AA) are selected again and the GLS t of Human is computed on them, with the covariance V of the
    # null model z ~ 1 + random effects fitted once on all pairs (V restricted to the selected pairs).
    X, Zs = pair_design(pairs_all, [])
    V = null_cov(fit_pairs(pairs_all["z"], X, Zs, True), Zs)
    tr = trials[trials["participant"].isin(HR_PIDS)].reset_index(drop=True)
    pos = {k: i for i, k in enumerate(zip(tr["participant"], tr["recording"]))}
    ii = np.array([pos[k] for k in zip(pairs_all["p_i"], pairs_all["recording"])])
    jj = np.array([pos[k] for k in zip(pairs_all["p_j"], pairs_all["recording"])])
    z = pairs_all["z"].to_numpy()

    def t_gls(lab):
        hi, hj = lab[ii], lab[jj]
        S = np.flatnonzero(hi == hj)
        L = np.linalg.cholesky(V[np.ix_(S, S)])
        yw = solve_triangular(L, z[S], lower=True)
        one, xw = (solve_triangular(L, a, lower=True) for a in (np.ones(len(S)), hi[S]))
        rx = xw - one * (one @ xw) / (one @ one)
        ry = yw - one * (one @ yw) / (one @ one)
        return (rx @ ry) / np.sqrt(rx @ rx)

    t_obs = t_gls(tr["human"].to_numpy(float))
    P = permute_labels(tr, n_perm, rng)
    t_null = np.array([t_gls(P[:, b]) for b in range(n_perm)])
    return {"t_gls": t_obs, "n_perm": n_perm, "p_perm": (1 + (np.abs(t_null) >= abs(t_obs)).sum()) / (n_perm + 1)}
''')

code(r'''
# Validation on simulated data with the real structure of the same-condition pairs: does the model recover known parameters?
same = same_condition(pairs)
def simulate(pairs, beta, s2_person, s2_rec, s2_res, rng):
    X, Zs = pair_design(pairs, ["human"])
    y = (0.1 + beta * pairs["human"].to_numpy() + Zs["person"] @ rng.normal(0, np.sqrt(s2_person), Zs["person"].shape[1])
         + Zs["recording"] @ rng.normal(0, np.sqrt(s2_rec), 4) + rng.normal(0, np.sqrt(s2_res), len(pairs)))
    return pairs.assign(z=y)


TRUE = dict(beta=0.03, s2_person=0.005, s2_rec=0.002, s2_res=0.02)
sim_rng = np.random.default_rng(7)
sim = []
for b in range(N_SIM):
    s = pair_lmm(simulate(same, rng=sim_rng, **TRUE))
    s0 = pair_lmm(simulate(same, rng=sim_rng, **{**TRUE, "beta": 0.0}))
    sim.append({"beta": s["beta"], "covered": abs(s["beta"] - TRUE["beta"]) <= 1.96 * s["se"], "var_person": s["var_person"],
                "var_recording": s["var_recording"], "var_residual": s["var_residual"], "type1_lrt": s0["p_lrt"] < 0.05})
sim = pd.DataFrame(sim)
print("True values:", TRUE)
print(sim.agg(["mean", "std"]).round(4).to_string())
''')

code(r'''
h2 = pair_lmm(same)
print(f"H2 dyadic LMM on same-condition pairs ({(same['human'] == 1).sum()} HH, {(same['human'] == 0).sum()} AA):")
show({k: v for k, v in h2.items() if k not in ("Zs", "X0")})
print(h2["model"].summary())
h2_perm = pair_perm(pairs)
print("H2 label permutation:"); show(h2_perm)
print("\nMean pair z by pair type (HA = mixed pairs, not used in the model):")
print(pairs.groupby("pair_type")["z"].agg(["mean", "std", "count"]).round(4))
print("\nBy recording:")
print(same.groupby(["recording", "pair_type"])["z"].agg(["mean", "count"]).unstack().round(4))
''')

code(r'''
fig, axes = plt.subplots(1, 5, figsize=(17, 4), sharey=True)
for ax, rec in zip(axes, ["all"] + RECS):
    d = same if rec == "all" else same[same["recording"] == rec]
    groups = [d.loc[d["human"] == k, "z"] for k in (0, 1)]
    ax.boxplot(groups, positions=[0, 1], widths=0.5, showfliers=False, medianprops=dict(color="k"))
    for k, g in enumerate(groups):
        ax.scatter(k + RNG.uniform(-0.15, 0.15, len(g)), g, s=8, alpha=0.5, color=[COL["AI"], COL["Human"]][k])
    ax.axhline(0, color="grey", lw=0.6, ls=":")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["AA", "HH"]); ax.set_title(f"{rec} (pairs = {len(d)})")
axes[0].set_ylabel("pair synchrony (Fisher z)")
fig.suptitle(f"Synchrony of same-condition pairs: HH - AA = {h2['beta']:.3f}, LRT p = {h2['p_lrt']:.3f}")
fig.tight_layout(); fig.savefig(FIG / "06_pairs_condition.png", dpi=150); plt.show()
''')

md(r"""
## 6. Box plots of NES

NES by label: all trials, per-participant means, and recording × label. (Synchrony by pair type is in figure 06.)
""")

code(r'''
def boxplot_by(ax, groups, labels, colors, ylabel, title, rng=np.random.default_rng(0)):
    bp = ax.boxplot(groups, positions=range(len(groups)), widths=0.55, patch_artist=True, medianprops=dict(color="k", lw=1.5), showfliers=False)
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c); patch.set_alpha(0.35)
    for x, g in enumerate(groups):
        ax.scatter(x + rng.uniform(-0.12, 0.12, len(g)), g, color=colors[x], s=16, zorder=3, edgecolor="k", lw=0.3)
    ax.set_xticks(range(len(groups))); ax.set_xticklabels(labels); ax.set_ylabel(ylabel); ax.set_title(title)


CONDS = ["AI", "Human"]
pm = trials.groupby(["participant", "condition"])["nes"].mean().reset_index()
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
boxplot_by(axes[0], [trials.loc[trials["condition"] == c, "nes"] for c in CONDS], CONDS, [COL[c] for c in CONDS], "NES (1-7)", "NES: all trials")
boxplot_by(axes[1], [pm.loc[pm["condition"] == c, "nes"] for c in CONDS], CONDS, [COL[c] for c in CONDS], "NES (1-7)", "NES: per-participant means")
g, l, c = [], [], []
for rec in RECS:
    for cond in CONDS:
        g.append(trials.loc[(trials["recording"] == rec) & (trials["condition"] == cond), "nes"]); l.append(f"{rec}\n{cond}"); c.append(COL[cond])
boxplot_by(axes[2], g, l, c, "NES (1-7)", "NES: recording x label"); axes[2].tick_params(axis="x", labelsize=8)
fig.tight_layout(); fig.savefig(FIG / "07_boxplots.png", dpi=150); plt.show()
''')

md(r"""
## 7. Assumptions, outliers and sensitivity analyses

- **LMM assumptions**: residual normality (Q-Q, Shapiro-Wilk), residuals vs fitted, VIF of the fixed predictors.
- **Outliers** ≥ 3 SD: kept; analysis repeated without them.
- **H1 sensitivity**: `C(Recording)` fixed instead of random; random slope of Human per participant (uncorrelated, `||`); with (or without) the position covariate, whichever the main model does not use.
- **H2 sensitivity**: first 30 s / 0 s dropped instead of 60 s; cubic interpolation; Firstbeat flags for the 5% rule; `Recording` fixed.
""")

code(r'''
def vif(X):
    X = np.asarray(X, float)
    return max(variance_inflation_factor(X, i) for i in range(1, X.shape[1]))


fig, axes = plt.subplots(2, 2, figsize=(10, 8))
assump = {}
for row, (name, mdl) in enumerate([("H1 NES", h1["model"]), ("H2 pairs", h2["model"])]):
    resid, fitted = mdl.resid, mdl.fittedvalues
    stats.probplot(resid, dist="norm", plot=axes[row, 0]); axes[row, 0].set_title(f"{name}: residual Q-Q")
    axes[row, 1].scatter(fitted, resid, s=8); axes[row, 1].axhline(0, color="k", lw=0.6)
    axes[row, 1].set_xlabel("fitted"); axes[row, 1].set_ylabel("residuals"); axes[row, 1].set_title(f"{name}: residuals vs fitted")
    assump[name] = {"shapiro_resid_p": stats.shapiro(resid).pvalue, "max_vif": vif(mdl.model.exog)}
fig.tight_layout(); fig.savefig(FIG / "08_lmm_diagnostics.png", dpi=150); plt.show()
assump_df = pd.DataFrame(assump).T
print(assump_df.round(3))

out_nes = trials.loc[((trials["nes"] - trials["nes"].mean()) / trials["nes"].std()).abs() >= 3, ["participant", "recording", "nes"]]
out_pairs = same.loc[((same["z"] - same["z"].mean()) / same["z"].std()).abs() >= 3, ["recording", "p_i", "p_j", "z"]]
print(f"\nNES outliers >= 3 SD: {len(out_nes)}"); print(out_nes.to_string() if len(out_nes) else "")
print(f"Pair outliers >= 3 SD: {len(out_pairs)}"); print(out_pairs.to_string() if len(out_pairs) else "")
''')

code(r'''
# H1 sensitivity
h1_rows = [{"analysis": "main: Recording random", **{k: h1[k] for k in ("n_obs", "beta", "se", "p_wald", "p_lrt")}, "p_perm": h1_perm["p_perm"]}]
r = lmm_lrt(trials, H1_FULL + " + C(recording)", H1_NULL + " + C(recording)", {"participant": "0 + C(participant)"}, "human")
h1_rows.append({"analysis": "Recording fixed", **{k: r[k] for k in ("n_obs", "beta", "se", "p_wald", "p_lrt")}})
alt_cov = "" if USE_POSITION else " + C(position)"
r = lmm_lrt(trials, "nes ~ human" + alt_cov, "nes ~ 1" + alt_cov, VC_NES, "human")
h1_rows.append({"analysis": "without position covariate" if USE_POSITION else "with position covariate",
                **{k: r[k] for k in ("n_obs", "beta", "se", "p_wald", "p_lrt")}})
try:
    r = lmm_lrt(trials, H1_FULL, H1_NULL, {**VC_NES, "slope": "0 + C(participant):human"}, "human")
    h1_rows.append({"analysis": "random slope Human | participant (||)", **{k: r[k] for k in ("n_obs", "beta", "se", "p_wald", "p_lrt")},
                    "var_slope": r.get("var_slope")})
except RuntimeError as e:
    h1_rows.append({"analysis": f"random slope: {e}"})
if len(out_nes):
    d = trials.drop(index=out_nes.index)
    r = lmm_lrt(d, H1_FULL, H1_NULL, VC_NES, "human")
    h1_rows.append({"analysis": "without outliers", **{k: r[k] for k in ("n_obs", "beta", "se", "p_wald", "p_lrt")}})
sens_h1 = pd.DataFrame(h1_rows)
sens_h1.to_csv(RES / "sensitivity_h1.csv", index=False)
print(sens_h1.round(4).to_string(index=False))
''')

code(r'''
# H2 sensitivity
def h2_row(label, seg, include, rec_random=True, perm=True):
    pr, _ = pair_table(seg, include)
    syn, _ = synchrony_tests(seg, include)
    res = pair_lmm(same_condition(pr), rec_random=rec_random)
    row = {"analysis": label, "pairs_HH_AA": res["n_pairs"], **{f"p_sync_{a}": b for a, b in zip(syn["recording"], syn["p_fdr"])},
           "beta_HH_minus_AA": res["beta"], "se": res["se"], "p_wald": res["p_wald"], "p_lrt": res["p_lrt"]}
    if perm:
        row["p_perm"] = pair_perm(pr)["p_perm"]
    return row


h2_rows = [{"analysis": f"main: first {TRIM} s dropped", "pairs_HH_AA": len(same), **{f"p_sync_{a}": b for a, b in zip(sync["recording"], sync["p_fdr"])},
            "beta_HH_minus_AA": h2["beta"], "se": h2["se"], "p_wald": h2["p_wald"], "p_lrt": h2["p_lrt"], "p_perm": h2_perm["p_perm"]}]
for tr in TRIM_SENS:
    h2_rows.append(h2_row(f"first {tr} s dropped", segments(tr), include_rule(tr)))
h2_rows.append(h2_row("cubic interpolation", segments(TRIM, "cubic"), INCLUDE))
h2_rows.append(h2_row("5% rule with Firstbeat flags", SEG, {k: v and SEGINFO.get(k) is not None for k, v in include_rule(TRIM, "fb_flag_t").items()}))
r = pair_lmm(same, rec_random=False)
h2_rows.append({"analysis": "Recording fixed", "pairs_HH_AA": len(same), "beta_HH_minus_AA": r["beta"], "se": r["se"], "p_wald": r["p_wald"], "p_lrt": r["p_lrt"]})
if len(out_pairs):
    d = same.drop(index=out_pairs.index).reset_index(drop=True)
    r = pair_lmm(d)
    h2_rows.append({"analysis": "without outlier pairs", "pairs_HH_AA": len(d), "beta_HH_minus_AA": r["beta"], "se": r["se"], "p_wald": r["p_wald"], "p_lrt": r["p_lrt"]})
sens_h2 = pd.DataFrame(h2_rows)
sens_h2.to_csv(RES / "sensitivity_h2.csv", index=False)
print("(p_sync_* = FDR-corrected synchrony tests)")
print(sens_h2.round(4).to_string(index=False))
''')

md("## 8. Summary table and output files")

code(r'''
summary = pd.DataFrame([
    {"hypothesis": "H1 NES", "test": f"model comparison: position covariate (LRT chi2, 3 df) -> {'kept' if USE_POSITION else 'not kept'}", "estimate": pos_cmp["lr"], "SE": np.nan, "p": pos_cmp["p_lrt"]},
    {"hypothesis": "H1 NES", "test": "LMM beta Human vs AI (Wald z, REML)", "estimate": h1["beta"], "SE": h1["se"], "p": h1["p_wald"]},
    {"hypothesis": "H1 NES", "test": "LRT with/without Human (chi2, 1 df)", "estimate": h1["lr"], "SE": np.nan, "p": h1["p_lrt"]},
    {"hypothesis": "H1 NES", "test": f"label permutation ({N_PERM_NES}), GLS t", "estimate": h1_perm["t_gls"], "SE": np.nan, "p": h1_perm["p_perm"]},
    {"hypothesis": "H1 NES", "test": f"paired t-test, t({h1_paired['df']}); dz = {h1_paired['dz']:.2f}", "estimate": h1_paired["mean_diff"], "SE": np.nan, "p": h1_paired["p_t"]},
    {"hypothesis": "H1 NES", "test": "paired Wilcoxon", "estimate": h1_paired["W"], "SE": np.nan, "p": h1_paired["p_wilcoxon"]},
    *[{"hypothesis": "H2a synchrony", "test": f"circular shift {r.recording} (m = {r.m}); FDR p = {r.p_fdr:.4f}", "estimate": r.mean_z, "SE": np.nan, "p": r.p}
      for r in sync.itertuples()],
    {"hypothesis": "H2b pairs", "test": f"dyadic LMM beta HH vs AA pairs ({len(same)} pairs; Wald z, REML)", "estimate": h2["beta"], "SE": h2["se"], "p": h2["p_wald"]},
    {"hypothesis": "H2b pairs", "test": "LRT with/without Human (chi2, 1 df)", "estimate": h2["lr"], "SE": np.nan, "p": h2["p_lrt"]},
    {"hypothesis": "H2b pairs", "test": f"label permutation ({N_PERM_PAIRS}), GLS t", "estimate": h2_perm["t_gls"], "SE": np.nan, "p": h2_perm["p_perm"]},
])
summary.to_csv(RES / "summary.csv", index=False)
print(f"H1: {len(PIDS)} participants, {len(trials)} trials  |  H2: {pairs[['p_i', 'p_j']].stack().nunique()} participants, "
      f"{len(pairs)} pairs (H2a), {len(same)} same-condition pairs (H2b)")
print(summary.round(4).to_string(index=False))

out_cols = ["participant", "experimenter", "position", "recording", "condition", "start_iso", "nes", *[f"nes_{s}" for s in SUBSCALES], *ITEMS,
            "hr_recorded", "pct_corrected", "pct_flagged_firstbeat", "include_isc", "exclusion_reason"]
trials[out_cols].to_csv(PROC / "trials.csv", index=False)
pairs.to_csv(PROC / "pairs.csv", index=False)
sess_qc.to_csv(RES / "session_quality.csv")
alpha_df.to_csv(RES / "cronbach_alpha.csv")
sim.agg(["mean", "std"]).to_csv(RES / "pair_model_simulation.csv")
print("\nFiles written:", *sorted(p.relative_to(ROOT).as_posix() for d in (PROC, RES, FIG) for p in d.iterdir()), sep="\n  ")
''')

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
nbf.write(nb, OUT)
print("written", OUT, len(cells), "cells")
