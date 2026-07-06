"""
Synthetic ODI cricket data generator.
Builds realistic ball-by-ball data for a league of teams/players, grounded in
known real-world ODI statistical patterns (powerplay/middle/death phase run
rates, wicket probability curves, chase pressure effects). Used to:
  1) produce a ball-by-ball dataset for training a win-probability model
  2) produce player & team performance tables for the dashboard
"""
import numpy as np
import pandas as pd
import json

rng = np.random.default_rng(42)

TEAMS = ["India", "Australia", "England", "South Africa",
         "New Zealand", "Pakistan", "Sri Lanka", "West Indies"]

FIRST_NAMES = ["Rahul","Virat","Rohit","Steve","David","Pat","Joe","Ben","Jos",
               "Quinton","Kagiso","Temba","Kane","Trent","Devon","Babar","Shaheen",
               "Wanindu","Dimuth","Jason","Nicholas","Shai","Aiden","Mitchell",
               "Glenn","Marnus","Jonny","Moeen","Adil","Lungi","Rassie","Aiden",
               "Ross","Tom","Mohammad","Shadab","Charith","Kusal","Shimron","Alzarri"]
LAST_NAMES = ["Sharma","Kohli","Patel","Smith","Warner","Cummins","Root","Stokes",
              "Buttler","de Kock","Rabada","Bavuma","Williamson","Boult","Conway",
              "Azam","Afridi","Fernando","Karunaratne","Roy","Pooran","Hope",
              "Markram","Starc","Maxwell","Labuschagne","Bairstow","Ali","Rashid",
              "Ngidi","van der Dussen","Markram","Taylor","Latham","Rizwan",
              "Khan","Asalanka","Mendis","Hetmyer","Joseph"]

def make_players():
    players = []
    pid = 0
    for team in TEAMS:
        # each team: 6 top-order/middle batters, 2 all-rounders, 3 bowlers
        for role_group, n in [("batter", 6), ("allrounder", 2), ("bowler", 3)]:
            for _ in range(n):
                name = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
                if role_group == "batter":
                    bat_skill = rng.uniform(0.55, 0.95)
                    bowl_skill = rng.uniform(0.0, 0.15)
                elif role_group == "allrounder":
                    bat_skill = rng.uniform(0.45, 0.75)
                    bowl_skill = rng.uniform(0.45, 0.75)
                else:
                    bat_skill = rng.uniform(0.05, 0.25)
                    bowl_skill = rng.uniform(0.55, 0.95)
                players.append(dict(
                    player_id=pid, name=name, team=team, role=role_group,
                    bat_skill=round(bat_skill, 3), bowl_skill=round(bowl_skill, 3)
                ))
                pid += 1
    return pd.DataFrame(players)

players_df = make_players()

def phase_of(over):
    if over < 10: return "powerplay"
    if over < 40: return "middle"
    return "death"

# base ball-outcome probabilities by phase: [0,1,2,3,4,6,OUT]
BASE_PROBS = {
    "powerplay": np.array([0.34, 0.34, 0.06, 0.01, 0.14, 0.04, 0.07]),
    "middle":    np.array([0.40, 0.36, 0.06, 0.01, 0.09, 0.03, 0.05]),
    "death":     np.array([0.24, 0.28, 0.05, 0.01, 0.16, 0.14, 0.12]),
}

def ball_outcome(phase, bat_skill, bowl_skill, pressure=0.0):
    probs = BASE_PROBS[phase].copy()
    # better batters: fewer outs, more boundaries; better bowlers reverse it
    net = bat_skill - bowl_skill
    probs[4] *= (1 + 0.5 * net)   # fours
    probs[5] *= (1 + 0.6 * net)   # sixes
    probs[6] *= (1 - 0.6 * net)   # out
    # chase pressure nudges batters to take more risk (more boundaries AND more outs)
    probs[4] *= (1 + 0.3 * pressure)
    probs[5] *= (1 + 0.4 * pressure)
    probs[6] *= (1 + 0.35 * pressure)
    probs = np.clip(probs, 0.001, None)
    probs /= probs.sum()
    idx = rng.choice(7, p=probs)
    outcomes = [0, 1, 2, 3, 4, 6, "OUT"]
    return outcomes[idx]

def simulate_innings(batting_order, bowlers, target=None):
    score, wickets, balls = 0, 0, 0
    striker_idx = 0
    history = []  # per-ball dict
    max_balls = 50 * 6
    while balls < max_balls and wickets < 10:
        if target is not None and score >= target:
            break
        over = balls // 6
        phase = phase_of(over)
        bowler = bowlers[(over) % len(bowlers)]
        batter = batting_order[striker_idx]
        pressure = 0.0
        if target is not None:
            balls_left = max_balls - balls
            runs_needed = target - score
            req_rr = (runs_needed / balls_left * 6) if balls_left > 0 else 99
            cur_rr = (score / balls * 6) if balls > 0 else 0
            pressure = np.clip((req_rr - cur_rr) / 6, -0.5, 1.5)
        outcome = ball_outcome(phase, batter["bat_skill"], bowler["bowl_skill"], pressure)
        balls += 1
        if outcome == "OUT":
            wickets += 1
            runs = 0
            striker_idx += 1
            if striker_idx >= len(batting_order):
                break
        else:
            runs = outcome
            score += runs
            if runs % 2 == 1:
                pass  # strike rotation ignored for simplicity at team level
        history.append(dict(
            over=over, ball_in_over=(balls - 1) % 6 + 1, balls_bowled=balls,
            batter=batter["name"], bowler=bowler["name"], runs=runs,
            is_wicket=(outcome == "OUT"), score=score, wickets=wickets
        ))
    return score, wickets, balls, history

def simulate_match(match_id, team_a, team_b):
    players_a = players_df[players_df.team == team_a].to_dict("records")
    players_b = players_df[players_df.team == team_b].to_dict("records")
    order_a = [p for p in players_a if p["role"] != "bowler"] + [p for p in players_a if p["role"] == "bowler"]
    order_b = [p for p in players_b if p["role"] != "bowler"] + [p for p in players_b if p["role"] == "bowler"]
    bowlers_a = [p for p in players_a if p["role"] in ("bowler", "allrounder")]
    bowlers_b = [p for p in players_b if p["role"] in ("bowler", "allrounder")]

    score1, wkts1, balls1, hist1 = simulate_innings(order_a, bowlers_b, target=None)
    score2, wkts2, balls2, hist2 = simulate_innings(order_b, bowlers_a, target=score1 + 1)

    winner = team_b if score2 >= score1 + 1 else team_a
    margin = (10 - wkts2, None) if score2 >= score1 + 1 else (None, score1 - score2)

    for h in hist1:
        h.update(match_id=match_id, innings=1, batting_team=team_a, bowling_team=team_b, target=None)
    for h in hist2:
        h.update(match_id=match_id, innings=2, batting_team=team_b, bowling_team=team_a, target=score1 + 1)

    match_summary = dict(
        match_id=match_id, team_a=team_a, team_b=team_b,
        score_a=score1, wkts_a=wkts1, score_b=score2, wkts_b=wkts2,
        winner=winner
    )
    return match_summary, hist1 + hist2

N_MATCHES = 260
match_summaries = []
all_balls = []
match_id = 0
for _ in range(N_MATCHES):
    a, b = rng.choice(TEAMS, size=2, replace=False)
    summary, balls = simulate_match(match_id, a, b)
    match_summaries.append(summary)
    all_balls.extend(balls)
    match_id += 1

matches_df = pd.DataFrame(match_summaries)
balls_df = pd.DataFrame(all_balls)

matches_df.to_csv("/home/claude/matches.csv", index=False)
balls_df.to_csv("/home/claude/balls.csv", index=False)

print("Matches:", len(matches_df))
print("Balls:", len(balls_df))
print(matches_df.head())
