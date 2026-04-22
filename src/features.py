import pandas as pd
import numpy as np
from tqdm import tqdm

def create_features(df):
    print("Engineering features with Elo Ratings and EMA Form...")
    team_stats = {} # team: list of (points, goals_scored, goals_conceded)
    h2h_stats = {} 
    elo_ratings = {} # team: current_elo
    
    # New columns
    home_form = []
    away_form = []
    home_goal_diff = []
    away_goal_diff = []
    home_elo = []
    away_elo = []
    h2h_home_win_rate = []
    
    tournament_weights = {
        'FIFA World Cup': 3.0,
        'UEFA Euro': 2.5,
        'Copa América': 2.5,
        'African Cup of Nations': 2.5,
        'AFC Asian Cup': 2.5,
        'CONCACAF Gold Cup': 2.5,
        'FIFA World Cup qualification': 2.0,
        'Friendly': 1.0
    }
    
    def get_k_factor(weight):
        return 20 * weight
        
    for idx, row in tqdm(df.iterrows(), total=len(df)):
        home = row['home_team']
        away = row['away_team']
        weight = tournament_weights.get(row['tournament'], 1.5)
        
        # Initialize Elo if new
        if home not in elo_ratings: elo_ratings[home] = 1500
        if away not in elo_ratings: elo_ratings[away] = 1500
        
        home_elo.append(elo_ratings[home])
        away_elo.append(elo_ratings[away])
        
        # Form (Exponential Moving Average approximation)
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
        
        home_form.append(hf)
        away_form.append(af)
        home_goal_diff.append(hgd)
        away_goal_diff.append(agd)
        
        # H2H
        teams = tuple(sorted([home, away]))
        past_h2h = h2h_stats.get(teams, [])
        if not past_h2h:
            h2h_home_win_rate.append(0.5)
        else:
            wins = sum(1 for res in past_h2h if res == 1.0)
            draws = sum(1 for res in past_h2h if res == 0.5)
            win_rate_t0 = (wins + 0.5*draws) / len(past_h2h)
            if home == teams[0]:
                h2h_home_win_rate.append(win_rate_t0)
            else:
                h2h_home_win_rate.append(1.0 - win_rate_t0)
                    
        # Match Outcome & Updates
        h_score = row['home_score']
        a_score = row['away_score']
        
        if h_score > a_score:
            h_pts, a_pts = 3, 0
            h2h_res = 1.0 if home == teams[0] else 0.0
            s_home, s_away = 1.0, 0.0
        elif h_score == a_score:
            h_pts, a_pts = 1, 1
            h2h_res = 0.5
            s_home, s_away = 0.5, 0.5
        else:
            h_pts, a_pts = 0, 3
            h2h_res = 0.0 if home == teams[0] else 1.0
            s_home, s_away = 0.0, 1.0
            
        # Update Elo
        r_home = elo_ratings[home]
        r_away = elo_ratings[away]
        
        e_home = 1 / (1 + 10 ** ((r_away - r_home) / 400))
        e_away = 1 / (1 + 10 ** ((r_home - r_away) / 400))
        
        k = get_k_factor(weight)
        gd_multiplier = np.log(abs(h_score - a_score) + 1) * 0.75 + 1.0 if h_score != a_score else 1.0
        
        elo_ratings[home] = r_home + k * gd_multiplier * (s_home - e_home)
        elo_ratings[away] = r_away + k * gd_multiplier * (s_away - e_away)
            
        if home not in team_stats: team_stats[home] = []
        if away not in team_stats: team_stats[away] = []
        if teams not in h2h_stats: h2h_stats[teams] = []
        
        team_stats[home].append((h_pts, h_score, a_score))
        team_stats[away].append((a_pts, a_score, h_score))
        h2h_stats[teams].append(h2h_res)
        
    df['home_form'] = home_form
    df['away_form'] = away_form
    df['home_goal_diff'] = home_goal_diff
    df['away_goal_diff'] = away_goal_diff
    df['home_elo'] = home_elo
    df['away_elo'] = away_elo
    df['h2h_home_win_rate'] = h2h_home_win_rate
    df['tournament_weight'] = df['tournament'].map(tournament_weights).fillna(1.5)
    
    state = {
        'team_stats': team_stats,
        'h2h_stats': h2h_stats,
        'elo_ratings': elo_ratings
    }
    
    return df, state
