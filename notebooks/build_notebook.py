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

**The problem:** pets still waiting after 100 days are 28% of PetFinder.my listings and take at
least 59% of the money spent on food and routine care (section 9). A donor can't see who they will be.

**The product:** listings likely to wait get a costed goal in ringgit, a place in a donor feed ranked
by need, and monthly sponsorships that run until adoption.
[Live demo](https://adityaseshasai-samineni.github.io/long-stay-sponsor/) (invented pets, simulated payments) and
[code](https://github.com/adityaseshasai-samineni/long-stay-sponsor).

**What the data science does here**

1. Predicts how long a listed pet will wait (5 adoption-speed classes, calibrated).
2. Turns the prediction into a **need score** that rescuers can't raise by uploading a worse listing.
3. Turns expected days in care into a ringgit goal, using published Malaysian shelter and clinic prices.
4. Sizes monthly sponsorships by the expected wait, so payments cover the care (tested in section 10).
5. Tells rescuers which changes are *supported by evidence* within the same rescuer, and says so when nothing is.
6. Spots copied photos and texts, so a person can check them before anyone gives money.

Everything is validated with folds **grouped by rescuer**. The final model runs in the
browser as ONNX (about 240 KB compressed), so serving costs close to nothing.

Everything below is computed here from the competition data, except three summaries read from the
project's scripts because they need other data or long runs: the photo model's own training (section 8),
the copy check (section 13) and the published prices and benchmarks (sources listed with them).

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
segments (no photo, very young, 6–36 months, groups of 4+, cats) and the rescuer's history:
how many pets they had listed before this one. Here it is cross-fitted: each fold's
calibrator never sees that fold.

**Why history, and how without cheating.** Pets from people with few listings wait longer, and the
listing itself doesn't show it. PetFinder.my knows the count when a pet is posted, but this data has no
dates, and a rescuer's *total* would leak the future: someone who goes on to list 30 pets also had a
first one. So each rescuer's listings are put in a **random order**, and the calibrator sees only how
many came before. That is right on average if the order says nothing about the wait, which can't be
checked here. The project's script repeats it with ten random orders; below, the first one.
""")
code("""
from features import earlier_listings
from need_score import HISTORY, cross_calibrate

P_raw = oof["+ photo appeal"]
earlier = earlier_listings(df)
P_old, need_old = cross_calibrate(P_raw, need_raw, y, groups, df)         # without history
P, need = cross_calibrate(P_raw, need_raw, y, groups, df, earlier)        # with history: used in the app
p_long = P[:, LONG_STAY]

hist = {}
for name, p_, n_ in [("without history", P_old, need_old), ("with history (used in the app)", P, need)]:
    s_ = pd.DataFrame([score(y[va], p_[va], y[tr]) for tr, va in folds])
    hist[name] = {"AUC 100+ days": s_.auc_long_stay.mean(), "QWK": s_.qwk_ev.mean(), "log loss": s_.logloss.mean(),
                  "need score, AUC": np.mean([roc_auc_score(is_long[va], n_[va, LONG_STAY]) for _, va in folds]), "folds": s_.logloss}
better = (hist["with history (used in the app)"]["folds"] < hist["without history"]["folds"]).sum()
print(f"history lowers log loss in {better} of 5 folds")
display(pd.DataFrame(hist).T.drop(columns="folds").astype(float).style.format("{:.3f}"))
in_group = {k: (earlier >= a) & (earlier <= b) for k, (a, b) in HISTORY.items()}
display(pd.DataFrame({k: {"listings": m.sum(), "waited 100+ days": is_long[m].mean(), "predicted without history": P_old[m, LONG_STAY].mean(),
                          "predicted with history": p_long[m].mean()} for k, m in in_group.items()}).T.style.format(
    {"listings": "{:.0f}"} | {c: "{:.1%}" for c in ("waited 100+ days", "predicted without history", "predicted with history")}))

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
**Reading it:** history is worth more than the text and the photo together, in log loss and in AUC. Without it,
first listings are understated by about 8 points and pets from busy rescuers overstated by about 10.

The raw model is already well calibrated overall, with an average error
around one percentage point. Whether the calibrator nudges that up or down depends on how
the folds fall, so we claim no gain there. Its job is the table above: removing the bias in
specific groups, such as listings with no photo or a rescuer's first listing, so that no group's goals are systematically off.
""")

md("""
## 6. A need score nobody can game

If the feed ranked pets by the plain prediction, a listing with no photo would jump the
queue, and a rescuer could move their pet up by uploading *less*. The need score answers a
different question: *how long would this pet wait if its listing were presented normally?*
It runs the same model with the listing effort (photos, description, name, appeal) set to a
standard value.

Pets also need one photo and ten words to enter the feed. Our first version asked for 3 photos and 20 words.
That sounds reasonable, but section 7 finds no clear benefit from more photos or longer text, and the cell
below shows what that bar would have cost.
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
words = X_tab["desc_words"].to_numpy()
for name, ok in [("3 photos and 20 words (first version)", (photos >= 3) & (words >= 20)), ("1 photo and 10 words (used in the app)", elig)]:
    print(f"{name}: lets in {ok.mean():.0%} of listings and {ok[is_long == 1].mean():.0%} of the pets that waited 100+ days")
top = need_long >= np.quantile(need_long, 0.9); top_old = need_old[:, LONG_STAY] >= np.quantile(need_old[:, LONG_STAY], 0.9)
print(f"rescuers' first listings: {(earlier == 0).mean():.0%} of all listings, {(earlier[top] == 0).mean():.0%} of the top tenth by need ({(earlier[top_old] == 0).mean():.0%} without history)")
out.style.format("{:.3f}")
""")
md("""
The need score gives up some accuracy and in return stops rewarding weak listings: the
no-photo share of the top 10% drops from about 13% to 4%, and most of the link with photo count
disappears.

**A side effect to watch:** first listings now fill most of the top tenth, because they really do wait longer.
That would also reward opening a new account. At launch the count has to follow the person who passed the
identity check, not the account.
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
## 9. Long waits are where the money goes

Every day of waiting costs food and routine care. Two price sets are used: a shelter that buys in bulk,
and a person caring for a pet at home. Prices are published Malaysian ones (shelter budgets in the
press, SPCA Selangor's price list, retail pet food), each listed with its source in
`ml/cost_prices.json`. Only the first 90 days are counted, because the data says nothing after day
100, so the cost of the longest waits is a **minimum**.
""")
code("""
# Later sections reuse these out-of-fold predictions through the project's own scripts.
ART = REPO / "artifacts"; ART.mkdir(exist_ok=True)
pd.DataFrame(P, columns=[f"p{k}" for k in range(5)]).assign(PetID=df.PetID, y=y).to_csv(
    ART / "oof_cal_vector_seg_text.csv", index=False)
pd.DataFrame({"PetID": df.PetID, "p_long_full": p_long, "p_long_need": need_long, "eligible": elig, "earlier": earlier,
              **{f"need_p{k}": need[:, k] for k in range(5)}}).to_csv(ART / "oof_need.csv", index=False)

def run(module, *args):
    with contextlib.redirect_stdout(io.StringIO()):
        module.main(*args)

import wait_costs
run(wait_costs)
wc = json.loads((REPORTS / "wait_costs.json").read_text())["carers"]
w = pd.DataFrame(wc["individual"]["by_wait"]).T
fig, ax = plt.subplots(figsize=(7, 2.7))
pos = np.arange(len(w))[::-1]
ax.barh(pos + 0.19, 100 * w.listings_share, 0.34, color=GREY, label="share of listings")
ax.barh(pos - 0.19, 100 * w.care_cost_share, 0.34, color=BLUE, label="share of food and care cost")
for i, (l, k) in enumerate(zip(w.listings_share, w.care_cost_share)):
    ax.text(100 * l + 0.8, pos[i] + 0.19, f"{l:.0%}", va="center", fontsize=9)
    ax.text(100 * k + 0.8, pos[i] - 0.19, f"{k:.0%}", va="center", fontsize=9)
ax.set_yticks(pos, w.index); ax.set_xticks([]); ax.grid(False); ax.spines["bottom"].set_visible(False)
ax.set_title("Wait before adoption", loc="left", fontsize=11); ax.legend(frameon=False, loc="upper right"); ax.set_xlim(0, 72)
plt.show()
print(f"one pet waiting 100+ days costs {wc['individual']['ratio_100plus_to_first_week']:.0f} times as much to feed and care for "
      f"as one adopted in its first week")
print("\\nShare of all care costs that belongs to the listings ranked first:")
pd.DataFrame(wc["individual"]["care_cost_reached_by_ranking_first"]).T[["any order", "need score", "perfect knowledge"]].style.format("{:.0%}")
""")
md("""
**Reading it:** pets waiting 100+ days are a bit over a quarter of listings and well over half of the
cost. Ranking by need finds much of that cost early, though far from all of it: the last column is
what a perfect forecast would reach.
""")

md("""
## 10. From days to ringgit

**One-off goal:** expected days in care × daily cost + vet items not yet done (vaccination, deworming,
sterilisation, injury treatment).

**Monthly sponsorship:** expected cost over 90 days ÷ expected number of payments (today, then every 30
days while the pet waits). The test draws each pet's adoption day inside its **true** class, then
compares what the plan would have collected with what the care would have cost. 100% is right.
""")
code("""
from cost_model import care_day_stats, funding_goal
import monthly_plan

goal30 = funding_goal(df, P, waited=0.0, horizon=30.0, carer="individual")
care90 = care_day_stats(P, np.zeros(len(df)), 90.0)["mean"]
print(f"vet items make up {goal30['one_off'].sum() / goal30['goal'].sum():.0%} of all 30-day goals")
by = pd.DataFrame({"actual wait": pd.Categorical.from_codes(y, CLASS_LABELS),
                   "predicted care days (next 90)": care90, "30-day goal, RM": goal30["goal"]})
display(by.groupby("actual wait", observed=True).mean().style.format("{:.0f}"))
run(monthly_plan)
mp = json.loads((REPORTS / "monthly_plan.json").read_text())
print("Collected / cost of care, monthly plan:")
pd.DataFrame(mp["coverage"]).T.drop(columns="listings").style.format("{:.0%}")
""")
md("""
**Reading it:** most of a 30-day goal is vet items read straight from the listing. That part is
arithmetic, not machine learning. The model earns its place in the monthly plan: sized by the predicted
wait, payments cover the cost in every group, while the same wait for everyone undercharges pets that go
home quickly and overcharges the ones that wait. Simply billing the 30-day goal each month
charges for the same vet items again and again. The gain over "same wait for all" is a few percent in
each group, and nothing overall.
""")

md("""
## 11. Does the ranking still help if our donors are wrong? (simulation, synthetic donors)

There is no donation data, so donors here are **invented**: they scroll the feed, prefer appealing
photos, and give. Instead of trusting one set of made-up numbers, every one of them is drawn at
random from a wide range, and each feed order meets the same donors. What holds in all of these
worlds doesn't depend on our guesses. "Need, rotating" is what the app uses: need, with pets that have
been shown many times moving down so that others get a turn.
""")
code("""
import feed_sensitivity
run(feed_sensitivity, 150)
fs = json.loads((REPORTS / "feed_sensitivity.json").read_text())
print(f"{fs['worlds']} worlds; ranges:", fs["ranges"])
cmp = fs["compared_with_newest_first"]
orders = ["appeal", "random", "longest waiting, rotating", "need", "need, rotating"]
fig, axes = plt.subplots(1, 2, figsize=(9, 3.1), sharey=True)
for ax, key, title in zip(axes, ["raised_ratio", "money_reaching_100plus_day_pets_ratio"],
                          ["Total raised", "Money reaching pets that waited 100+ days"]):
    for i, o in enumerate(orders):
        r, col = cmp[o][key], BLUE if o == "need, rotating" else GREY
        ax.plot([r["p5"], r["p95"]], [i, i], color=col, lw=2); ax.plot(r["median"], i, "o", color=col, ms=8)
        ax.annotate(f"{r['median']:.2f}×", (r["median"], i), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=9)
    ax.axvline(1, color="#444", lw=1, ls=":"); ax.set_title(title, loc="left", fontsize=11); ax.set_ylim(-0.5, 4.6); ax.grid(axis="y", visible=False)
    ax.set_xlabel("times newest first (median, 90% range)")
axes[0].set_yticks(range(5), ["best photo first", "random order", "longest waiting, rotating", "need", "need, rotating (ours)"])
plt.tight_layout(); plt.show()
rv = fs["need_against_longest_waiting"]; q = rv["money_reaching_100plus_day_pets_ratio"]
print(f"ours against longest waiting, rotating: {q['median']:.2f}x as much money to 100+ day pets "
      f"(90% of worlds: {q['p5']:.2f} to {q['p95']:.2f}), more in {rv['worlds_where_need_sends_more']:.0%} of worlds")
pd.DataFrame({o: {"more reaches 100+ day pets": c["worlds_with_more_to_100plus_day_pets"],
                  "raises at least as much": c["worlds_that_raise_at_least_as_much"]} for o, c in cmp.items()}).T.style.format(
    "{:.0%}").set_caption("Share of worlds where, compared with newest first…")
""")
md("""
**Reading it:** the rotating need order raises about as much as newest-first and sends far more of it to
the pets that really wait. Need without rotation raises less, because the same few pets fill up.
Best-photo-first raises the most, but the extra money goes to pets that would have found a
home soon anyway. This says how money moves **between** pets. It is not a forecast of how much people will give.

**Most of the gain needs no model.** Putting the longest-waiting pets first, with the same rotation, gets most of the way.
The model adds a little on top in most worlds, not all. Its clearer advantage is time, shown next.
""")

md("""
### Where the model beats "longest waiting first"

Imagine opening the feed on a random day:
every listing was posted 0 to 90 days ago, and pets already adopted are gone. Who among the rest will still be
there on day 100? The app's score also uses the days waited: it asks how likely the wait is *given* how long it has lasted.
""")
code("""
import early_need
with contextlib.redirect_stdout(io.StringIO()):
    early_need.main()
en = pd.DataFrame(json.loads((REPORTS / "early_need.json").read_text())).T
en.style.format("{:.0%}").format("{:,.0f}", subset=["in the feed"]).format("{:.3f}", subset=["AUC, days waited", "AUC, need"])
""")
md("""
**Reading it:** once a pet has waited a month or more, the calendar already says most of it and the model adds less. Its
value is **early**: among pets listed for under 30 days, the model's top tenth is right about 7 times in 10, against 5 in 10
for days waited. That is a month or more of care that can be funded sooner.
""")

md("""
## 12. Funds raised against running cost

An estimate per 1,000 visitors to the sponsor pages, from published benchmarks with a low, central and
high value for each input. Most benchmarks are from US charities, and PetFinder.my's visitors come to
adopt, so the central case assumes **half** the average giving rate. Sources and every assumption are in
`ml/funding_inputs.json`.
""")
code("""
import funding_model
run(funding_model)
fm = json.loads((REPORTS / "funding_model.json").read_text())
inputs = json.loads((REPO / "ml/funding_inputs.json").read_text())
f = pd.DataFrame(fm["funds"])
display(pd.DataFrame(fm["inputs"]).rename(index={"share_who_give": "visitors who give", "gift_rm": "gift, RM",
        "share_monthly": "of those, monthly", "payments_first_year": "payments in year 1"}))
pd.DataFrame({
    "raised, RM": f.loc["raised_rm"], "payment fees, RM": f.loc["payment_fees_rm"],
    "hosting at 10,000 visitors a month, RM": fm["hosting_rm_per_1000_visitors"]["10,000 visitors a month"],
    "staff time and identity checks, RM": {c: v["central"]["total_rm"] for c, v in fm["staff_per_1000_visitors"].items()},
    "share left for pets": {c: v["central"] for c, v in fm["share_left_for_pets_at_10000_visitors"].items()},
    "days of food and care for one pet at home": {c: v["individual"] for c, v in fm["pet_days_of_food_and_care_per_1000_visitors"].items()},
    "share of funds from monthly sponsors": f.loc["from_monthly_share"],
}).T.style.format("{:,.2f}").set_caption("Per 1,000 visitors")
""")
code("""
for k, v in inputs["sources"].items():
    print(f"- {v['title']}: {v['url']}")
""")
md("""
**Reading it:** the range is wide because nobody has measured giving on this platform. Two things hold
across it. Hosting is tiny next to the funds, so the real running costs are payment fees and people's time. And a
small share of monthly sponsors brings in a large share of the money, which is why the app offers
monthly first.

**People cost more than computers.** Staff time and identity checks come to far more than hosting, and in the
low case they take a large share of what is raised. So identity checks should start only once a pet has
gifts waiting, and the checks need funding from tips or PetFinder.my's own budget. The minutes per
check are our assumptions.
""")

md("""
## 13. Copied and fake listings (summary)

Money attracts copies. Each new listing's photos are compared with earlier ones in two ways: a 256-bit
fingerprint, and the embedding the photo model already computes. A match with another rescuer's listing
goes to a person. Nothing is rejected automatically, because many matches are innocent. Full
method and code: `ml/duplicates.py`.
""")
code("""
dup = json.loads((REPORTS / "duplicates.json").read_text())
r, c_ = dup["real_repeats"], dup["covers_flagged_between_rescuers"]
print(f"{r['identical_files_in_2plus_listings']} of {r['photos']:,} photos appear in 2+ listings, {r['of_those_between_rescuers']} of them shared by different rescuers")
print(f"{c_['share']:.1%} of cover photos would be flagged for a person to check; of {dup['manual_check']['fingerprint_pairs_viewed'] + dup['manual_check']['lookalike_pairs_viewed']} flagged pairs viewed, all were real matches")
pd.DataFrame({k: v for k, v in dup["edited_copies_found"].items() if isinstance(v, dict)}).T.rename(
    columns={"lookalike": "look-alike"}).style.format("{:.0%}").set_caption("Share of 1,200 edited copies found")
""")
md("""
Two more checks stop listings that aren't a pet at all. The photo model's own ImageNet classifier knows 118 dog breeds and
5 kinds of house cat; a listing goes to a person when **none** of its photos looks like one. A description goes to a person
when fewer than half its words are ones the text model has seen (tested with the words of other rescuers only).
Code: `ml/listing_checks.py`. The pictures without a pet are a small, easy set (wallpapers, objects, people, textures,
screenshots), so expect a lower catch rate from someone who tries. A photo of *another* dog or cat passes.
""")
code("""
lc = json.loads((REPORTS / "listing_checks.json").read_text()); a, b = lc["pet"], lc["words"]
print(f"no photo shows a pet: {a['listings_with_no_photo_above']:.1%} of {a['covers']:,} real listings would be held; "
      f"{a['non_pet_caught']} of {a['non_pet_pictures']} pictures without a pet caught")
print(f"unreadable text: {b['flagged']} of {b['descriptions_checked']:,} real descriptions would be held; "
      f"{b['nonsense_caught']} of {b['nonsense_examples']} nonsense examples caught")
""")

md("""
## 14. Where the model is wrong
""")
code("""
size = pd.Series(groups).map(per_rescuer).to_numpy()  # the total, known only afterwards: a check, not an input
segs = {"dogs": df.Type == 1, "cats": df.Type == 2, "0–3 months": df.Age <= 3, "3+ years": df.Age >= 36,
        "no photo": df.PhotoAmt == 0, "group of 4+": df.Quantity >= 4, "rescuer's only listing": size == 1,
        "rescuer with 30+ in total": size >= 30, "outside Selangor/KL": ~df.State.isin([41326, 41401])}
pd.DataFrame({k: {"listings": int(m.sum()), "AUC 100+ days": roc_auc_score(is_long[m], p_long[m]),
                  "observed 100+": is_long[m].mean(), "predicted 100+": p_long[m].mean()}
              for k, m in ((k, np.asarray(v)) for k, v in segs.items())}).T.style.format(
    {"listings": "{:.0f}", "AUC 100+ days": "{:.3f}", "observed 100+": "{:.1%}", "predicted 100+": "{:.1%}"})
""")
md("""
**The biggest miss was rescuer history, and it is mostly fixed.** Before section 5's correction, people whose pet
was their only listing had 32% predicted against 44% observed. Most of that gap has closed. What is left can't
be fixed at posting time: nobody knows yet whether a first-time rescuer will list again.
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
## 15. Limitations

- **Age of the data.** Listings are from about 2018–19 and have no dates, so the model can't be tested
  over time. Prices, adoption habits and the platform have changed since. The ranking may carry over
  better than the exact probabilities.
- **Waits are in bands**, not exact days. Days in care assume pets are adopted evenly within each band,
  and nothing is known after day 100.
- **Rescuer history rests on an assumption:** the data has no dates, so the order of each rescuer's listings is
  random here (section 5). If people's first pets differ from their later ones, the correction will be off.
- **The within-rescuer estimates are still observational.** They remove what is constant
  about a rescuer, not what changes between their listings.
- **Photo appeal was learned from page views** of another PetFinder.my product (Pawpularity),
  not from donations.
- **Donors are invented, and the funds estimate rests on other charities' numbers.** Neither says what
  PetFinder.my's visitors will do.
- **Prices for people caring at home are rough:** one retail food price, an assumed 250 g a day and general clinic
  price guides. Boarding is not included.
- **Almost all descriptions are in English**, so text in other languages is scored less reliably.

## 16. What to measure after launch

1. **Calibration every month:** of pets predicted to wait 100+ days with 30% chance, do about 30% wait? Refit the
   calibrator first, and the model only if ranking (AUC) also drops.
2. **Rescuer history:** refit the correction with the real number of earlier listings, known at posting time.
3. **The feed order:** show a share of visitors newest-first, and compare total raised and money reaching
   long waits. That replaces section 11 with real donors.
4. **Giving:** share of visitors who give, gift size, and how long monthly sponsors stay. That replaces the
   benchmarks in section 12.
5. **Copy checks:** share flagged, and how many of those were real.
""")
code("""print(f"Finished in {(time.time() - t_start) / 60:.1f} minutes")""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
out = Path(__file__).with_name("long_stay_sponsor.ipynb")
nbf.write(nb, out)
print(f"{out.name}: {len(cells)} cells")
