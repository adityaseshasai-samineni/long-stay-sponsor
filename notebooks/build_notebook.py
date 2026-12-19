"""Builds notebooks/long_stay_sponsor.ipynb (the Kaggle notebook) from the cells below.

Keeping the source here makes diffs readable; the .ipynb is generated and committed with
its outputs. Usage (from the project root):
    uv run python notebooks/build_notebook.py            # write the notebook
    uv run jupyter nbconvert --to notebook --execute --inplace notebooks/long_stay_sponsor.ipynb
"""
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md("""
# Long-Stay Sponsor: who needs a sponsor, and how much?

**The product:** PetFinder.my listings that are likely to wait 100+ days for a home get a
concrete, costed sponsorship goal and a place in a donor feed ranked by need.

**What the data science does here**

1. Predicts how long a listed pet will wait (5 adoption-speed classes, calibrated).
2. Turns the prediction into a **need score** that rescuers can't raise by uploading a worse listing.
3. Turns expected days in care into a ringgit goal, using published Malaysian shelter and clinic prices.
4. Tells rescuers which changes are *supported by evidence* within the same rescuer, and says so when nothing is.

Everything is validated with folds **grouped by rescuer**. The final model runs in the
browser as ONNX (about 240 KB compressed), so serving costs close to nothing.

*Rough version. Every cover photo is scored here with the shipped photo model; that
model's own training (section 8) is summarised from the project's scripts.*

**To run:** attach the *PetFinder.my Adoption Prediction* competition data and turn internet on
(the first cell fetches the project code from GitHub).
""")

md("## 1. Setup")
code("""
import contextlib, io, json, os, shutil, subprocess, sys, tempfile, time, warnings
from pathlib import Path
t_start = time.time()

# Library deprecation notices only; they also print local file paths.
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

REPO_URL = "https://github.com/adityaseshasai-samineni/long-stay-sponsor.git"
WORK = Path(tempfile.gettempdir()) / "long-stay-sponsor"  # not /kaggle/working: nothing derived from the data is saved as output

def shallow(root, pattern, depth=4):
    root = Path(root)
    for d in range(depth):
        yield from root.glob("/".join(["*"] * d + [pattern]))

def find_repo():
    here = Path.cwd()
    for p in [here, *here.parents]:
        if (p / "ml" / "features.py").exists():
            return p
    for f in shallow("/kaggle/input", "ml/features.py"):      # attached as a Kaggle dataset
        dst = WORK
        shutil.copytree(f.parents[1], dst, dirs_exist_ok=True) # inputs are read-only
        return dst
    if REPO_URL:
        if not (WORK / "ml" / "features.py").exists():
            subprocess.run(["git", "clone", "-q", "--depth", "1", REPO_URL, str(WORK)], check=True)
        return WORK
    raise FileNotFoundError("project code not found: attach it as a dataset or set REPO_URL")

REPO = find_repo()

def find_adoption_data():
    local = REPO / "data" / "raw" / "adoption"
    if (local / "train" / "train.csv").exists():
        return local
    for f in shallow("/kaggle/input", "train/train.csv"):
        with open(f, encoding="utf-8") as fh:
            if "AdoptionSpeed" in fh.readline():
                return f.parents[1]
    raise FileNotFoundError("attach the PetFinder.my Adoption Prediction data")

os.environ["LSS_RAW"] = str(find_adoption_data())
if not (REPO / "artifacts/photo/adopt_appeal.csv").exists() and not (REPO / "ml/data/adopt_photo_signals.csv.gz").exists():
    # Score every cover photo with the model the website ships (section 8).
    try:
        import onnxruntime
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnxruntime"], check=True)
    print(subprocess.run([sys.executable, str(REPO / "ml/score_photos.py")], check=True,
                         capture_output=True, text=True).stdout.strip())
sys.path.insert(0, str(REPO / "ml"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

pd.set_option("display.precision", 3)
BLUE, GREY, PLUM = "#257de0", "#8a94a0", "#8e3b5f"
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 10})
print("code:", "found", "| data:", "found")
""")

md("""
## 2. The data

14,993 listings from PetFinder.my (about 2018–19). The target `AdoptionSpeed` has five
classes: same day, 1–7 days, 8–30 days, 31–90 days, and **not adopted after 100 days**.
That last class is the one that needs sponsors.
""")
code("""
from features import (CLASS_LABELS, LGBM_CATEGORICAL, LONG_STAY, REPORTS, TARGET, calibration_segments,
                      descriptions, load_train, photo_signals, tabular_frame)

df = load_train()
y = df[TARGET].to_numpy()
groups = df["RescuerID"].to_numpy()
is_long = (y == LONG_STAY).astype(int)
per_rescuer = pd.Series(groups).value_counts()

print(f"{len(df):,} listings, {len(per_rescuer):,} rescuers; "
      f"the 10 busiest rescuers posted {per_rescuer.head(10).sum() / len(df):.0%} of all listings")
fig, ax = plt.subplots(figsize=(6.5, 2.6))
counts = np.bincount(y, minlength=5)
bars = ax.bar(CLASS_LABELS, counts, color=[BLUE] * 4 + [PLUM], width=0.65)
ax.bar_label(bars, [f"{c / len(y):.0%}" for c in counts], padding=2)
ax.set_title("More than a quarter of pets were still waiting after 100 days", loc="left", fontsize=11, pad=16)
ax.grid(axis="x", visible=False); ax.set_yticks([]); ax.spines["left"].set_visible(False)
plt.show()
""")

md("""
## 3. Validation: group by rescuer, or fool yourself

A few rescuers post hundreds of listings with their own phone, style and network. If a
rescuer is in both training and validation, the model can recognise *them*. In the product
it meets new rescuers, so every score below uses folds where no rescuer is on both sides.
The cell measures how much an ungrouped split would flatter the model.
""")
code("""
from sklearn.model_selection import StratifiedKFold
from cv import ece, fit_lgbm, make_folds, score

params = json.loads((REPORTS / "stay_tuning.json").read_text())["best_params"]  # tuned in ml/tune_stay.py
X_tab = tabular_frame(df)
folds = make_folds(y, groups)

def cv_auc(fold_list):
    out = []
    for tr, va in fold_list:
        m = fit_lgbm(X_tab.iloc[tr], y[tr], groups[tr], LGBM_CATEGORICAL, params)
        out.append(roc_auc_score(is_long[va], m.predict_proba(X_tab.iloc[va])[:, LONG_STAY]))
    return np.mean(out)

leaky = cv_auc(list(StratifiedKFold(5, shuffle=True, random_state=0).split(X_tab, y)))
honest = cv_auc(folds)
print(f"AUC for '100+ days', listing fields only:  ungrouped folds {leaky:.3f}   grouped by rescuer {honest:.3f}")
""")

md("""
## 4. Baselines and the model, one fold loop

Arms, from simple to the shipped model:

| Arm | Inputs |
|---|---|
| Class mix | none: always predicts the average |
| Rule table | species × age band × photo-count band |
| Logistic regression | listing fields + TF-IDF of the description |
| LightGBM | listing fields |
| + text | + two out-of-fold description scores |
| + photo appeal | + predicted appeal of the cover photo (trained on Pawpularity only) |

The need score (section 6) comes from the last arm's model, run on a *standard
presentation*, so it is computed in the same loop.
""")
code("""
from train_stay import fit_logreg, fit_prior, fit_rules
from need import eligible, standard_presentation, standardize
from text_model import fit_matrix, text_features

appeal = photo_signals().set_index("PetID")["appeal"]
X_tab["appeal"] = df["PetID"].map(appeal).to_numpy(float)   # NaN = no photo
base_cols = [c for c in X_tab.columns if c != "appeal"]
T = fit_matrix(descriptions(df))[1]
ctx = {"df": df, "X_tab": X_tab[base_cols], "desc": descriptions(df), "groups": groups}

ARMS = ["Class mix", "Rule table", "Logistic regression", "LightGBM", "+ text", "+ photo appeal"]
oof = {a: np.zeros((len(y), 5)) for a in ARMS}
need_raw, elig = np.zeros((len(y), 5)), np.zeros(len(y), bool)
rows = []
for f, (tr, va) in enumerate(folds):
    t0 = time.time()
    Sa, Sb = text_features(T, y, groups, tr, va)            # out-of-fold inside the training rows
    Xa = pd.concat([X_tab.iloc[tr].reset_index(drop=True), Sa], axis=1)
    Xb = pd.concat([X_tab.iloc[va].reset_index(drop=True), Sb], axis=1)
    for name, fit in [("Class mix", fit_prior), ("Rule table", fit_rules), ("Logistic regression", fit_logreg)]:
        oof[name][va] = fit(tr, va, y[tr], ctx)
    for name, cols in [("LightGBM", base_cols), ("+ text", [c for c in Xa if c != "appeal"]),
                       ("+ photo appeal", list(Xa))]:
        m = fit_lgbm(Xa[cols], y[tr], groups[tr], LGBM_CATEGORICAL, params)
        oof[name][va] = m.predict_proba(Xb[cols])
    need_raw[va] = m.predict_proba(standardize(Xb, standard_presentation(Xa)))
    elig[va] = eligible(Xb)
    rows += [{"fold": f, "arm": a, **score(y[va], oof[a][va], y[tr])} for a in ARMS]
    print(f"fold {f}: {time.time() - t0:.0f}s")

res = pd.DataFrame(rows).groupby("arm").agg(["mean", "std"]).loc[ARMS]
table = pd.DataFrame({"AUC 100+ days": res["auc_long_stay"]["mean"], "± fold sd": res["auc_long_stay"]["std"],
                      "QWK": res["qwk_ev"]["mean"], "log loss": res["logloss"]["mean"],
                      "Brier 100+ days": res["brier_long_stay"]["mean"]})
per_fold = pd.DataFrame(rows).pivot(index="fold", columns="arm", values="logloss")
for a, b in [("LightGBM", "+ text"), ("+ text", "+ photo appeal")]:
    print(f"'{b}' lowers log loss vs '{a}' in {(per_fold[b] < per_fold[a]).sum()} of 5 folds")
table.style.format("{:.3f}").highlight_max(subset=["AUC 100+ days", "QWK"], color="#dcebfb")
""")

md("""
**Reading it:** a three-column rule table already gets a long way, so the models have to
earn their place. The steps after logistic regression are small, and the spread between
folds is larger than any of them. So the fair test is the paired one printed above the
table: how many of the same folds each addition improves.
""")

md("""
## 5. Are the probabilities honest?

The goals are built from probabilities, so calibration matters more than ranking. The
calibrator is a multinomial logistic regression on the log-probabilities plus five listing
segments (no photo, very young, 6–36 months, groups of 4+, cats). Here it is
cross-fitted: each fold's calibrator never sees that fold.
""")
code("""
from calibrate_stay import Vector

seg = calibration_segments(df).to_numpy(float)
P_raw = oof["+ photo appeal"]
P = np.zeros_like(P_raw); need = np.zeros_like(need_raw)
from need import standardize_segments
seg_cols = list(calibration_segments(df).columns)
for f, (_, va) in enumerate(folds):
    other = np.setdiff1d(np.arange(len(y)), va)
    cal = Vector(True).fit(P_raw[other], y[other], seg[other])
    P[va] = cal.predict(P_raw[va], seg[va])
    need[va] = cal.predict(need_raw[va], standardize_segments(seg[va], seg_cols))
p_long = P[:, LONG_STAY]

SEGS = {"no photo": df.PhotoAmt == 0, "age 0–2 months": df.Age <= 2, "age 6–12 months": df.Age.between(6, 12),
        "group of 4+": df.Quantity >= 4, "dogs": df.Type == 1, "cats": df.Type == 2}
gap = lambda p, m: 100 * (p[m].mean() - is_long[m].mean())
gaps = pd.DataFrame({k: {"raw": gap(P_raw[:, LONG_STAY], m.to_numpy()), "calibrated": gap(p_long, m.to_numpy())}
                     for k, m in SEGS.items()}).T
print("predicted minus observed share waiting 100+ days, in points:")
display(gaps.style.format("{:+.1f}"))
print(f"expected calibration error for '100+ days': raw {ece(P_raw[:, LONG_STAY], is_long):.4f}, "
      f"calibrated {ece(p_long, is_long):.4f}")
fig, ax = plt.subplots(figsize=(3.8, 3.6))
for p, c, lab in [(P_raw[:, LONG_STAY], GREY, "raw"), (p_long, BLUE, "calibrated")]:
    b = pd.qcut(p, 10, labels=False)
    g = pd.DataFrame({"p": p, "y": is_long, "b": b}).groupby("b").mean()
    ax.plot(g.p, g.y, "o-", color=c, lw=2, ms=6, label=lab)
ax.plot([0, 0.8], [0, 0.8], color="#444", lw=1, ls=":")
ax.set_xlabel("predicted chance of 100+ days"); ax.set_ylabel("share that did wait 100+ days")
ax.set_title("Predicted vs observed, by decile", loc="left", fontsize=11); ax.legend(frameon=False)
plt.show()
""")

md("""
**Reading it:** the raw model is already well calibrated overall, with an average error
around one percentage point. Whether the calibrator nudges that up or down depends on how
the folds fall, so we claim no gain there. Its job is the table above: removing the bias in
specific groups, such as listings with no photo, so that no group's goals are systematically off.
""")

md("""
## 6. A need score nobody can game

If the feed ranked pets by the plain prediction, a listing with no photo would jump the
queue, and a rescuer could move their pet up by uploading *less*. The need score answers a
different question: *how long would this pet wait if its listing were presented normally?*
It runs the same model with the listing effort (photos, description, name, appeal) set to a
standard value. Pets also need 3+ photos and 20+ words to enter the feed.
""")
code("""
photos = df["PhotoAmt"].to_numpy()
need_long = need[:, LONG_STAY]

def summary(s):
    top = s >= np.quantile(s, 0.9)
    return {"AUC 100+ days": roc_auc_score(is_long, s),
            "correlation with photo count": pd.Series(s).corr(pd.Series(photos), method="spearman"),
            "no-photo share of top 10%": (photos[top] == 0).mean(),
            "waited 100+ days, top 10%": is_long[top].mean()}

out = pd.DataFrame({"plain prediction": summary(p_long), "need score": summary(need_long)}).T
print(f"eligible for the feed: {elig.mean():.0%} of listings, {elig[is_long == 1].mean():.0%} of long-stayers")
out.style.format("{:.3f}")
""")
md("""
The need score gives up some accuracy and in return stops rewarding weak listings: the
no-photo share of the top 10% drops from about 13% to 2%, and the link with photo count
nearly disappears.
""")

md("""
## 7. What actually helps? Compare listings from the *same* rescuer

Rescuers who post more photos also differ in other ways, so a plain comparison overstates
what adding photos does. These estimates use only differences **between listings of the same
rescuer** (rescuer fixed effects, pet controls, standard errors clustered by rescuer). The
app shows a tip only when its 95% interval excludes zero.
""")
code("""
import photo_within, whatif_effects
with contextlib.redirect_stdout(io.StringIO()):
    photo_within.main(); whatif_effects.main()
w = json.loads((REPORTS / "whatif_effects.json").read_text())
eff = pd.DataFrame(w["within_rescuer"]).T.join(pd.DataFrame(w["naive_between_rescuers"]).T["pp"].rename("naive"))
a = w["appeal_within"]
eff.loc[f"cover appeal (+{a['per_points']:.0f} points)"] = [a["pp"], a["lo"], a["hi"], a["naive_pp"]]
eff["excludes 0"] = np.where((eff.lo > 0) | (eff.hi < 0), "yes", "")
eff.rename(columns={"pp": "within rescuer (pp)", "lo": "95% low", "hi": "95% high",
                    "naive": "naive comparison (pp)"}).style.format("{:.1f}", subset=pd.IndexSlice[:, [
    "within rescuer (pp)", "95% low", "95% high", "naive comparison (pp)"]])
""")
md("""
Change in the share of pets still waiting after 100 days, in percentage points (negative =
faster adoption). The reference levels are 1–2 photos and under 20 words.

- **Posting without any photo costs about 13 points**, and a more appealing cover goes with
  shorter waits. Free adoption helps a little.
- **More photos beyond the first two, longer descriptions and giving the pet a name show no
  clear effect** once the same rescuer is compared, even though the naive numbers look good.
  Neither do vaccination and deworming.
- **"Sterilised" goes with *longer* waits.** Sterilised pets differ in ways the controls
  don't fully capture (their median age is 12 months, against 2 for the others), so the app never presents it as advice.
""")

md("""
## 8. The photo model (summary)

Cover photos are scored by a ridge regression on MobileNetV2 features, trained only on the
Pawpularity photos, so no adoption outcome leaks into the photo score. The shipped version
is int8-quantised and 2.4 MB. It runs in the browser, and the photos never leave the device.
""")
code("""
pa = json.loads((REPORTS / "photo_appeal.json").read_text())
ps = json.loads((REPORTS / "photo_stay.json").read_text())
print("Long-stay rate by predicted cover appeal (thirds):",
      {k: f"{v:.0%}" for k, v in ps["long_stay_rate_by_appeal_tercile"].items()})
keep = ["mean", "photo stats (6)", "hand labels (12, not available in app)", "mnv2_int8", "effl4_int8"]
tab = pd.DataFrame(pa["results"]).set_index("model").loc[keep, ["rmse", "r2", "pair_acc_gap20", "onnx_mb"]]
tab.columns = ["RMSE", "R²", "picks the better of 2 photos", "MB"]
tab.rename(index={"mnv2_int8": "MobileNetV2 int8 (shipped)", "effl4_int8": "EfficientNet-Lite4 int8"}).style.format(
    {"RMSE": "{:.2f}", "R²": "{:.3f}", "picks the better of 2 photos": "{:.0%}", "MB": "{:.1f}"}, na_rep="")
""")

md("""
## 9. From days to ringgit

Goal for the next 30 days = expected days in care × daily cost + vet items not yet done
(vaccination, deworming, sterilisation, injury treatment). Prices are published Malaysian
ones, such as SPCA Selangor's price lists and shelter budgets reported in the press. Each is
listed with its source in `ml/cost_prices.json`.
""")
code("""
from cost_model import care_day_stats, funding_goal

goal30 = funding_goal(df, P, waited=0.0, horizon=30.0)
care90 = care_day_stats(P, np.zeros(len(df)), 90.0)["mean"]
print(f"vet items make up {goal30['one_off'].sum() / goal30['goal'].sum():.0%} of all 30-day goals")
by = pd.DataFrame({"actual wait": pd.Categorical.from_codes(y, CLASS_LABELS),
                   "predicted care days (next 90)": care90, "30-day goal, RM": goal30["goal"]})
by.groupby("actual wait", observed=True).mean().style.format("{:.0f}")
""")
md("""
The prediction carries through to the money: pets that did wait 100+ days were predicted to
need more days of care. Most of a 30-day goal is still vet items read straight from the
listing (share printed above). That part is arithmetic, not machine learning.
""")

md("""
## 10. Where the model is wrong
""")
code("""
size = pd.Series(groups).map(per_rescuer).to_numpy()
segs = {"dogs": df.Type == 1, "cats": df.Type == 2, "0–3 months": df.Age <= 3, "3+ years": df.Age >= 36,
        "no photo": df.PhotoAmt == 0, "group of 4+": df.Quantity >= 4, "rescuer with 1 listing": size == 1,
        "rescuer with 30+ listings": size >= 30, "outside Selangor/KL": ~df.State.isin([41326, 41401])}
pd.DataFrame({k: {"listings": int(m.sum()), "AUC 100+ days": roc_auc_score(is_long[m], p_long[m]),
                  "observed 100+": is_long[m].mean(), "predicted 100+": p_long[m].mean()}
              for k, m in ((k, np.asarray(v)) for k, v in segs.items())}).T.style.format(
    {"listings": "{:.0f}", "AUC 100+ days": "{:.3f}", "observed 100+": "{:.1%}", "predicted 100+": "{:.1%}"})
""")
md("""
**The biggest miss is rescuer size.** Within species, age and group size, predictions match
what happened. But pets from people with a single listing wait 100+ days far more often than
predicted, and pets from busy rescuers less often. The model never sees who posts a listing,
so it can't know. Adding the rescuer's listing count raised AUC by about 0.02 in an early
test, but this data has no dates: the count includes listings posted *after* each pet, which
leaks the future, so it was left out. PetFinder.my knows each rescuer's history at posting
time, so this is the first feature to add with live data. Until then, need is understated
for people with a single listing.
""")
code("""
from cv import ev_cut_classes

pred = np.zeros(len(y), int)
for tr, va in folds:
    pred[va] = ev_cut_classes(P[va], y[tr])
cm = pd.crosstab(pd.Series(y, name="actual").map(dict(enumerate(CLASS_LABELS))),
                 pd.Series(pred, name="predicted").map(dict(enumerate(CLASS_LABELS))), normalize="index")
print(f"exact class: {np.mean(pred == y):.0%}; within one class: {np.mean(np.abs(pred - y) <= 1):.0%}")
cm.loc[CLASS_LABELS, CLASS_LABELS].style.format("{:.0%}").background_gradient(cmap="Blues", axis=1)
""")
md("""
Exact classes are hard: adoption depends on who happens to look that week. The product
therefore never shows a single predicted date. It shows the spread of waits, and uses the
probability of a long wait, which is calibrated, for money.
""")

md("""
## 11. Would need ranking change where the money goes? (simulation, synthetic donors)

There is no donation data, so this is a **simulation with invented donor behaviour**, not
evidence about real donors. Donors scroll the feed, prefer appealing photos, and give
RM15–100. The question is only how the order of the feed shifts money between pets.
""")
code("""
import feed_sim
ART = REPO / "artifacts"; ART.mkdir(exist_ok=True)
pd.DataFrame(P, columns=[f"p{k}" for k in range(5)]).assign(PetID=df.PetID, y=y).to_csv(
    ART / "oof_cal_vector_seg_text.csv", index=False)
pd.DataFrame({"PetID": df.PetID, "p_long_full": p_long, "p_long_need": need_long, "eligible": elig,
              **{f"need_p{k}": need[:, k] for k in range(5)}}).to_csv(ART / "oof_need.csv", index=False)
with contextlib.redirect_stdout(io.StringIO()):
    feed_sim.main()
sim = json.loads((REPORTS / "feed_sim.json").read_text())
base = pd.DataFrame({k: {"raised (RM thousand)": v["raised"]["mean"] / 1000,
                         "share to 100+ day pets": v["long_share_of_money"]["mean"]}
                     for k, v in sim["results"]["base"].items()}).T
display(base.loc[["newest", "random", "appeal", "need", "need, rotating"]].style.format(
    {"raised (RM thousand)": "{:.0f}", "share to 100+ day pets": "{:.0%}"}))
rot = pd.DataFrame({s: {"newest first": r["newest"]["long_share_of_money"]["mean"],
                        "need, rotating": r["need, rotating"]["long_share_of_money"]["mean"]}
                    for s, r in sim["results"].items()}).T
print("Share of money reaching 100+ day pets, under different assumptions about donors:")
display(rot.style.format("{:.0%}"))
""")
md("""
In every scenario, need ranking sends far more of the money to pets that really did wait
100+ days. It does **not** raise more in total: ranking by photo appeal raises the most and
sends the least to long-stayers. The case for need ranking is where the money goes, not how
much comes in. The final notebook will put a ringgit value on that trade.
""")

md("""
## 12. Limitations

- **Age of the data:** listings are from about 2018–19, with no dates, so the model can't be
  tested over time. Prices, fees and adoption habits have changed.
- **Waits are in bands**, not exact days. Days in care assume pets are adopted evenly within
  each band, and everything past 100 days is extrapolated.
- **The within-rescuer estimates are still observational.** They remove what is constant
  about a rescuer, not what changes between their listings.
- **Photo appeal was learned from page views** of another PetFinder.my product (Pawpularity),
  not from donations.
- **Donor behaviour is invented.** Real click and donation data is the first thing to collect
  after launch, along with recalibration on current listings.
- **Shelter prices understate what an individual rescuer pays** for retail food or boarding.
""")
code("""print(f"Finished in {(time.time() - t_start) / 60:.1f} minutes")""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
out = Path(__file__).with_name("long_stay_sponsor.ipynb")
nbf.write(nb, out)
print(f"{out.name}: {len(cells)} cells")
