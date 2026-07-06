import pandas as pd
import numpy as np
import json
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss

matches = pd.read_csv("/home/claude/matches.csv")
balls = pd.read_csv("/home/claude/balls.csv")

# ---------- 1. Win-probability model (2nd innings / chase state) ----------
inn2 = balls[balls.innings == 2].copy()
inn2 = inn2.merge(matches[["match_id", "winner", "team_b"]], on="match_id")
inn2["chasing_team_wins"] = (inn2["winner"] == inn2["team_b"]).astype(int)

MAX_BALLS = 300  # 50 overs
inn2["balls_left"] = MAX_BALLS - inn2["balls_bowled"]
inn2["runs_needed"] = inn2["target"] - inn2["score"]
inn2["wickets_left"] = 10 - inn2["wickets"]
inn2["crr"] = np.where(inn2["balls_bowled"] > 0, inn2["score"] / inn2["balls_bowled"] * 6, 0)
inn2["rrr"] = np.where(inn2["balls_left"] > 0, inn2["runs_needed"] / inn2["balls_left"] * 6, 99)
inn2["rrr"] = inn2["rrr"].clip(0, 36)
inn2 = inn2[inn2["runs_needed"] > 0]  # drop balls after the chase is already over

features = ["balls_left", "runs_needed", "wickets_left", "crr", "rrr", "target"]
X = inn2[features].values
y = inn2["chasing_team_wins"].values

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

mean = Xtr.mean(axis=0)
std = Xtr.std(axis=0)
Xtr_s = (Xtr - mean) / std
Xte_s = (Xte - mean) / std

clf = LogisticRegression(max_iter=1000)
clf.fit(Xtr_s, ytr)

pred_proba = clf.predict_proba(Xte_s)[:, 1]
pred_label = (pred_proba >= 0.5).astype(int)

metrics = dict(
    auc=round(roc_auc_score(yte, pred_proba), 4),
    accuracy=round(accuracy_score(yte, pred_label), 4),
    brier=round(brier_score_loss(yte, pred_proba), 4),
    n_train=len(Xtr), n_test=len(Xte)
)
print("Model metrics:", metrics)

model_export = dict(
    features=features,
    mean=mean.tolist(),
    std=std.tolist(),
    coef=clf.coef_[0].tolist(),
    intercept=float(clf.intercept_[0]),
    metrics=metrics
)
with open("/home/claude/win_model.json", "w") as f:
    json.dump(model_export, f, indent=2)

# ---------- 2. Player performance aggregation ----------
bat = balls.copy()
bat["is_dot"] = bat["runs"] == 0
batter_stats = bat.groupby("batter").agg(
    runs=("runs", "sum"),
    balls_faced=("runs", "count"),
    outs=("is_wicket", "sum"),
    fours=("runs", lambda s: (s == 4).sum()),
    sixes=("runs", lambda s: (s == 6).sum()),
).reset_index()
batter_stats["strike_rate"] = (batter_stats["runs"] / batter_stats["balls_faced"] * 100).round(2)
batter_stats["average"] = (batter_stats["runs"] / batter_stats["outs"].replace(0, np.nan)).round(2)
batter_stats["average"] = batter_stats["average"].fillna(batter_stats["runs"])
batter_stats = batter_stats.merge(
    balls[["batter", "batting_team"]].drop_duplicates("batter").rename(columns={"batting_team": "team"}),
    on="batter", how="left"
)
top_batters = batter_stats.sort_values("runs", ascending=False).head(15)

bowl = balls.copy()
bowl["is_wicket"] = bowl["is_wicket"].astype(bool)
bowler_stats = bowl.groupby("bowler").agg(
    balls_bowled=("runs", "count"),
    runs_conceded=("runs", "sum"),
    wickets=("is_wicket", "sum"),
).reset_index()
bowler_stats["overs"] = (bowler_stats["balls_bowled"] // 6) + (bowler_stats["balls_bowled"] % 6) / 6
bowler_stats["economy"] = (bowler_stats["runs_conceded"] / (bowler_stats["balls_bowled"] / 6)).round(2)
bowler_stats["strike_rate"] = (bowler_stats["balls_bowled"] / bowler_stats["wickets"].replace(0, np.nan)).round(1)
bowler_stats = bowler_stats.merge(
    balls[["bowler", "bowling_team"]].drop_duplicates("bowler").rename(columns={"bowling_team": "team"}),
    on="bowler", how="left"
)
top_bowlers = bowler_stats.sort_values("wickets", ascending=False).head(15)

# ---------- 3. Team performance ----------
team_rows = []
for team in matches["team_a"].tolist() + matches["team_b"].tolist():
    pass
teams = sorted(set(matches["team_a"]) | set(matches["team_b"]))
for team in teams:
    played = matches[(matches.team_a == team) | (matches.team_b == team)]
    wins = (played["winner"] == team).sum()
    n = len(played)
    scores = []
    for _, m in played.iterrows():
        scores.append(m["score_a"] if m["team_a"] == team else m["score_b"])
    team_rows.append(dict(
        team=team, matches=n, wins=int(wins), losses=int(n - wins),
        win_pct=round(wins / n * 100, 1) if n else 0,
        avg_score=round(float(np.mean(scores)), 1) if scores else 0
    ))
team_stats = pd.DataFrame(team_rows).sort_values("win_pct", ascending=False)

# ---------- 4. Sample match trajectory (full per-ball, for counterfactual replay) ----------
sample_match_id = inn2["match_id"].value_counts().index[0]
traj = inn2[inn2.match_id == sample_match_id].copy().sort_values("balls_bowled")
Xs = (traj[features].values - mean) / std
traj["win_prob"] = clf.predict_proba(Xs)[:, 1]
sample_meta = matches[matches.match_id == sample_match_id].iloc[0].to_dict()

# ---------- 5. Clutch Index ----------
# Pressure ball = required run rate is running meaningfully hotter than current run rate
# (i.e. the chasing team needs to accelerate right now to stay on track).
PRESSURE_GAP = 1.0
inn2["pressure_ball"] = (inn2["rrr"] - inn2["crr"]) > PRESSURE_GAP

MIN_PRESSURE_BALLS = 15
MIN_NORMAL_BALLS = 40
SHRINKAGE_K = 40  # dampens the index toward 0 when the pressure-ball sample is thin

def clutch_for_batters():
    rows = []
    for batter, g in inn2.groupby("batter"):
        pres = g[g.pressure_ball]
        norm = g[~g.pressure_ball]
        if len(pres) < MIN_PRESSURE_BALLS or len(norm) < MIN_NORMAL_BALLS:
            continue
        sr_pres = pres["runs"].sum() / len(pres) * 100
        sr_norm = norm["runs"].sum() / len(norm) * 100
        dis_pres = pres["is_wicket"].mean()
        dis_norm = norm["is_wicket"].mean()
        # Clutch index: relative change in scoring rate under pressure, penalised for
        # taking on much more dismissal risk to get there.
        sr_delta_pct = (sr_pres - sr_norm) / max(sr_norm, 1) * 100
        risk_penalty = (dis_pres - dis_norm) * 100  # extra dismissal % under pressure
        raw_index = sr_delta_pct - risk_penalty * 1.5
        shrink = len(pres) / (len(pres) + SHRINKAGE_K)
        clutch_index = round(raw_index * shrink, 1)
        team = g["batting_team"].iloc[0]
        rows.append(dict(
            player=batter, team=team, role="batter",
            pressure_balls=int(len(pres)), sr_pressure=round(sr_pres, 1), sr_normal=round(sr_norm, 1),
            dismissal_pct_pressure=round(dis_pres * 100, 1), dismissal_pct_normal=round(dis_norm * 100, 1),
            clutch_index=clutch_index
        ))
    return pd.DataFrame(rows)

def clutch_for_bowlers():
    rows = []
    for bowler, g in inn2.groupby("bowler"):
        pres = g[g.pressure_ball]
        norm = g[~g.pressure_ball]
        if len(pres) < MIN_PRESSURE_BALLS or len(norm) < MIN_NORMAL_BALLS:
            continue
        econ_pres = pres["runs"].sum() / len(pres) * 6
        econ_norm = norm["runs"].sum() / len(norm) * 6
        wkt_rate_pres = pres["is_wicket"].mean()
        wkt_rate_norm = norm["is_wicket"].mean()
        # Clutch index for bowlers: how much they tighten economy under pressure,
        # boosted by taking more wickets when it matters.
        econ_delta_pct = (econ_norm - econ_pres) / max(econ_norm, 1) * 100
        wicket_bonus = (wkt_rate_pres - wkt_rate_norm) * 100
        raw_index = econ_delta_pct + wicket_bonus * 2
        shrink = len(pres) / (len(pres) + SHRINKAGE_K)
        clutch_index = round(raw_index * shrink, 1)
        team = g["bowling_team"].iloc[0]
        rows.append(dict(
            player=bowler, team=team, role="bowler",
            pressure_balls=int(len(pres)), econ_pressure=round(econ_pres, 2), econ_normal=round(econ_norm, 2),
            wicket_pct_pressure=round(wkt_rate_pres * 100, 1), wicket_pct_normal=round(wkt_rate_norm * 100, 1),
            clutch_index=clutch_index
        ))
    return pd.DataFrame(rows)

clutch_batters = clutch_for_batters().sort_values("clutch_index", ascending=False)
clutch_bowlers = clutch_for_bowlers().sort_values("clutch_index", ascending=False)

print("Clutch batters qualifying:", len(clutch_batters))
print("Clutch bowlers qualifying:", len(clutch_bowlers))

dashboard_data = dict(
    top_batters=top_batters[["batter", "team", "runs", "balls_faced", "strike_rate", "average", "fours", "sixes"]].to_dict("records"),
    top_bowlers=top_bowlers[["bowler", "team", "overs", "runs_conceded", "wickets", "economy"]].to_dict("records"),
    team_stats=team_stats.to_dict("records"),
    clutch_batters=clutch_batters.head(10).to_dict("records"),
    clutch_bowlers=clutch_bowlers.head(10).to_dict("records"),
    sample_trajectory=dict(
        meta=sample_meta,
        balls=[
            dict(
                over=int(r.over), ball_in_over=int(r.ball_in_over), balls_bowled=int(r.balls_bowled),
                runs=int(r.runs), is_wicket=bool(r.is_wicket), score=int(r.score), wickets=int(r.wickets),
                win_prob=round(float(r.win_prob), 4), target=int(r.target)
            )
            for r in traj.itertuples()
        ]
    ),
    model_metrics=metrics,
    pressure_gap_threshold=PRESSURE_GAP
)
with open("/home/claude/dashboard_data.json", "w") as f:
    json.dump(dashboard_data, f, indent=2, default=str)

print("Teams:", len(team_stats))
print("Top batter:", top_batters.iloc[0]["batter"], top_batters.iloc[0]["runs"])
print("Top bowler:", top_bowlers.iloc[0]["bowler"], top_bowlers.iloc[0]["wickets"])
print("Sample match:", sample_meta["team_a"], "vs", sample_meta["team_b"], "-> winner:", sample_meta["winner"])
