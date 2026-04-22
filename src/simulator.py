import numpy as np
import pandas as pd
from itertools import combinations
import random

WORLD_CUP_TEAMS = [
    "Australia", "Iraq", "Iran", "Japan", "Jordan", "South Korea", "Qatar", "Saudi Arabia", "Uzbekistan",
    "Algeria", "Cape Verde", "DR Congo", "Ivory Coast", "Egypt", "Ghana", "Morocco", "Senegal", "South Africa", "Tunisia",
    "Canada", "Mexico", "United States", "Panama", "Curaçao", "Haiti",
    "Argentina", "Brazil", "Colombia", "Ecuador", "Paraguay", "Uruguay",
    "New Zealand",
    "Austria", "Belgium", "Bosnia and Herzegovina", "Croatia", "Czech Republic", "England", "France", "Germany",
    "Netherlands", "Norway", "Portugal", "Scotland", "Spain", "Sweden", "Switzerland", "Turkey"
]

def predict_match(home, away, model, scaler, state, is_neutral=True):
    team_stats = state['team_stats']
    h2h_stats = state['h2h_stats']
    elo_ratings = state['elo_ratings']
    
    # Reconstruct features for home and away
    def get_team_form(team, last_n=5):
        past_matches = team_stats.get(team, [])
        if not past_matches:
            return 0.0, 0.0
            
        recent = past_matches[-last_n:]
        w = np.linspace(0.5, 1.5, len(recent))
        w = w / w.sum()
        
        pts = sum(m[0] * wt for m, wt in zip(recent, w))
        gd = sum((m[1] - m[2]) * wt for m, wt in zip(recent, w))
        return pts, gd
        
    hf, hgd = get_team_form(home)
    af, agd = get_team_form(away)
    
    h_elo = elo_ratings.get(home, 1500)
    a_elo = elo_ratings.get(away, 1500)
    
    teams = tuple(sorted([home, away]))
    past_h2h = h2h_stats.get(teams, [])
    if not past_h2h:
        h2h_home_win_rate = 0.5
    else:
        wins = sum(1 for res in past_h2h if res == 1.0)
        draws = sum(1 for res in past_h2h if res == 0.5)
        win_rate_t0 = (wins + 0.5*draws) / len(past_h2h)
        if home == teams[0]:
            h2h_home_win_rate = win_rate_t0
        else:
            h2h_home_win_rate = 1.0 - win_rate_t0
            
    X_input = pd.DataFrame([[
        hf, af, hgd, agd, h_elo, a_elo, h2h_home_win_rate, int(is_neutral), 3.0
    ]], columns=[
        'home_form', 'away_form', 'home_goal_diff', 'away_goal_diff', 
        'home_elo', 'away_elo', 'h2h_home_win_rate', 'neutral', 'tournament_weight'
    ])
    
    X_scaled = scaler.transform(X_input)
    probs = model.predict_proba(X_scaled)[0]
    classes = model.classes_
    prob_dict = {c: p for c, p in zip(classes, probs)}
    
    # Extract probabilities and cast to pure float (float64) to fix precision mismatch from XGBoost float32
    p_a = float(prob_dict.get(0, 0.0))
    p_d = float(prob_dict.get(1, 0.0))
    p_h = float(prob_dict.get(2, 0.0))
    
    # Normalize to ensure they sum to exactly 1.0 for np.random.choice
    total = p_a + p_d + p_h
    if total > 0:
        p_a = p_a / total
        p_d = p_d / total
        p_h = 1.0 - (p_a + p_d)
    else:
        # Fallback if something is extremely wrong
        p_a, p_d, p_h = 0.33, 0.33, 0.34
        
    return p_a, p_d, p_h
    
def simulate_world_cup(model, scaler, state):
    logs = []
    logs.append("\nStarting FIFA World Cup 2026 Simulation...")
    
    teams = WORLD_CUP_TEAMS.copy()
    
    random.seed(42)
    np.random.seed()
    
    shuffled_teams = teams.copy()
    random.shuffle(shuffled_teams)
    
    groups = [shuffled_teams[i:i+4] for i in range(0, 48, 4)]
    group_standings = []
    
    group_winners = []
    group_runners_up = []
    
    for i, group in enumerate(groups):
        standings = {team: {'pts': 0, 'gd': 0, 'gs': 0} for team in group}
        
        for home, away in combinations(group, 2):
            prob_a, prob_d, prob_h = predict_match(home, away, model, scaler, state, is_neutral=True)
            outcome = np.random.choice([0, 1, 2], p=[prob_a, prob_d, prob_h])
            
            if outcome == 2:
                hg, ag = np.random.choice([1, 2, 3]), np.random.choice([0, 1])
                if hg <= ag: hg = ag + 1
                standings[home]['pts'] += 3
                standings[home]['gd'] += (hg - ag)
                standings[home]['gs'] += hg
                standings[away]['gd'] -= (hg - ag)
                standings[away]['gs'] += ag
            elif outcome == 1:
                hg = ag = np.random.choice([0, 1, 2])
                standings[home]['pts'] += 1
                standings[home]['gs'] += hg
                standings[away]['pts'] += 1
                standings[away]['gs'] += ag
            else:
                hg, ag = np.random.choice([0, 1]), np.random.choice([1, 2, 3])
                if ag <= hg: ag = hg + 1
                standings[away]['pts'] += 3
                standings[away]['gd'] += (ag - hg)
                standings[away]['gs'] += ag
                standings[home]['gd'] -= (ag - hg)
                standings[home]['gs'] += hg
                
        sorted_group = sorted(standings.items(), key=lambda x: (x[1]['pts'], x[1]['gd'], x[1]['gs']), reverse=True)
        group_standings.append(sorted_group)
        group_winners.append(sorted_group[0][0])
        group_runners_up.append(sorted_group[1][0])
        
    advanced_teams = []
    third_placed = []
    
    for grp in group_standings:
        advanced_teams.append(grp[0][0])
        advanced_teams.append(grp[1][0])
        third_placed.append(grp[2])
        
    third_placed_sorted = sorted(third_placed, key=lambda x: (x[1]['pts'], x[1]['gd'], x[1]['gs']), reverse=True)
    for t in third_placed_sorted[:8]:
        advanced_teams.append(t[0])
        
    logs.append(f"\n{len(advanced_teams)} Teams advanced to Round of 32")
    
    def simulate_knockout_round(teams_in_round, round_name):
        logs.append(f"\n--- {round_name} ---")
        winners = []
        losers = []
        round_matches = []
        for i in range(0, len(teams_in_round), 2):
            t1 = teams_in_round[i]
            t2 = teams_in_round[i+1]
            prob_a, prob_d, prob_h = predict_match(t1, t2, model, scaler, state, is_neutral=True)
            
            p_t1 = prob_h + (prob_d * (prob_h / (prob_h + prob_a + 1e-9)))
            p_t2 = prob_a + (prob_d * (prob_a / (prob_h + prob_a + 1e-9)))
            
            total = p_t1 + p_t2
            p_t1 = p_t1 / total
            p_t2 = 1.0 - p_t1
            
            winner = np.random.choice([t1, t2], p=[p_t1, p_t2])
            loser = t2 if winner == t1 else t1
            logs.append(f"{t1} vs {t2} => {winner}")
            winners.append(winner)
            losers.append(loser)
            round_matches.append({'t1': t1, 't2': t2, 'winner': winner})
        return winners, losers, round_matches

    r16, _, r32_matches = simulate_knockout_round(advanced_teams, "Round of 32")
    qf, _, r16_matches = simulate_knockout_round(r16, "Round of 16")
    sf, _, qf_matches = simulate_knockout_round(qf, "Quarter-finals")
    finalists, sf_losers, sf_matches = simulate_knockout_round(sf, "Semi-finals")
    
    third_place_winner, _, _ = simulate_knockout_round(sf_losers, "Third-Place Match")
    third_place = third_place_winner[0]
    
    champion_list, final_losers, final_match = simulate_knockout_round(finalists, "Final")
    champion = champion_list[0]
    runner_up = final_losers[0]
    
    # Player Awards Approximation
    star_players = {
        "Argentina": ["Lionel Messi", "Julian Alvarez", "Lautaro Martinez"],
        "France": ["Kylian Mbappe", "Antoine Griezmann"],
        "Brazil": ["Vinicius Jr", "Rodrygo", "Neymar"],
        "England": ["Harry Kane", "Jude Bellingham", "Phil Foden"],
        "Spain": ["Lamine Yamal", "Alvaro Morata", "Pedri"],
        "Germany": ["Jamal Musiala", "Florian Wirtz", "Leroy Sane"],
        "Portugal": ["Cristiano Ronaldo", "Bruno Fernandes"],
        "Netherlands": ["Cody Gakpo", "Xavi Simons"],
        "Italy": ["Federico Chiesa", "Nicolo Barella"],
        "Belgium": ["Kevin De Bruyne", "Romelu Lukaku"]
    }
    
    golden_ball = np.random.choice(star_players.get(champion, [f"Star Player of {champion}"]))
    # Golden boot can come from winner or runner up
    boot_team = np.random.choice([champion, runner_up], p=[0.7, 0.3])
    golden_boot = np.random.choice(star_players.get(boot_team, [f"Top Striker of {boot_team}"]))
    
    logs.append(f"\n--- SIMULATED WORLD CUP 2026 CHAMPION: {champion.upper()} ---")
    log_str = "\n".join(logs)
    print(log_str)
    
    results = {
        "champion": champion,
        "runner_up": runner_up,
        "third_place": third_place,
        "group_winners": group_winners,
        "group_runners_up": group_runners_up,
        "golden_ball": golden_ball,
        "golden_boot": golden_boot,
        "logs": log_str,
        "bracket": {
            "Round of 32": r32_matches,
            "Round of 16": r16_matches,
            "Quarter-finals": qf_matches,
            "Semi-finals": sf_matches,
            "Final": final_match
        }
    }
    
    return results
