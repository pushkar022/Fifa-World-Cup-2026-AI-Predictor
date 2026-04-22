import streamlit as st
import joblib
import pandas as pd
from src.simulator import predict_match, WORLD_CUP_TEAMS
from src.config import load_config
import os
import matplotlib.pyplot as plt

st.set_page_config(page_title="FIFA World Cup 2026 AI Predictor", page_icon="🏆", layout="wide")

# Inject Custom CSS for Premium Look
st.markdown("""
<style>
    /* Gradient Title */
    .title-text {
        font-family: 'Inter', sans-serif;
        font-weight: 800;
        font-size: 3rem;
        background: -webkit-linear-gradient(45deg, #FFD700, #FF8C00);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0px;
    }
    
    /* Subtitle */
    .subtitle-text {
        font-family: 'Inter', sans-serif;
        color: #A0AEC0;
        font-size: 1.2rem;
        margin-bottom: 2rem;
    }
    
    /* Style the tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 2rem;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: transparent;
        border-radius: 4px 4px 0px 0px;
        gap: 1px;
        padding-top: 10px;
        padding-bottom: 10px;
    }
    
    /* Metric Cards */
    [data-testid="stMetricValue"] {
        font-size: 2.5rem;
        font-weight: bold;
        color: #48BB78;
    }
    
    /* Box shadows for charts */
    canvas {
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    
    /* Uniform Image Sizes for Players */
    .player-img {
        height: 220px;
        object-fit: cover;
        object-position: top center;
        width: 100%;
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_assets():
    config = load_config()
    model = joblib.load(config['model']['save_path'])
    scaler = joblib.load(config['model']['features_scaler_path'])
    state = joblib.load("models/state.joblib")
    return model, scaler, state

st.markdown('<h1 class="title-text">🏆 World Cup 2026 AI Predictor</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle-text">Powered by XGBoost & Elo Rating System</p>', unsafe_allow_html=True)

try:
    model, scaler, state = load_assets()
except Exception as e:
    st.error("Could not load model assets. Please run `python main.py --train` first.")
    st.stop()

teams = sorted(WORLD_CUP_TEAMS)

st.markdown("### ⭐ Tournament Stars")
cols1 = st.columns(5)
player_images = {
    "Lionel Messi": "https://upload.wikimedia.org/wikipedia/commons/b/b4/Lionel-Messi-Argentina-2022-FIFA-World-Cup_%28cropped%29.jpg",
    "Cristiano Ronaldo": "https://upload.wikimedia.org/wikipedia/commons/d/d7/Cristiano_Ronaldo_playing_for_Al_Nassr_FC_against_Persepolis%2C_September_2023_%28cropped%29.jpg",
    "Kylian Mbappe": "https://upload.wikimedia.org/wikipedia/commons/b/b3/2022_FIFA_World_Cup_France_4%E2%80%931_Australia_-_%287%29_%28cropped%29.jpg",
    "Neymar Jr": "https://upload.wikimedia.org/wikipedia/commons/b/bb/Neymar_Jr._with_Al_Hilal%2C_3_October_2023_-_03_%28cropped%29.jpg",
    "Kevin De Bruyne": "https://upload.wikimedia.org/wikipedia/commons/4/40/Kevin_De_Bruyne_201807091.jpg"
}

for col, (player, img_url) in zip(cols1, player_images.items()):
    with col:
        st.markdown(f'''
            <div style="text-align: center;">
                <img class="player-img" src="{img_url}" alt="{player}">
                <p style="color: #A0AEC0; margin-top: 8px; font-size: 0.9rem;">{player}</p>
            </div>
        ''', unsafe_allow_html=True)

st.markdown("### 🚀 Best Young Talents")
cols2 = st.columns(5)
young_talents = {
    "Lamine Yamal": "https://upload.wikimedia.org/wikipedia/commons/thumb/e/e3/Lamine_Yamal_in_2025.jpg/500px-Lamine_Yamal_in_2025.jpg",
    "Jude Bellingham": "https://upload.wikimedia.org/wikipedia/commons/thumb/f/f9/25th_Laureus_World_Sports_Awards_-_Red_Carpet_-_Jude_Bellingham_-_240422_190551-2_%28cropped%29.jpg/500px-25th_Laureus_World_Sports_Awards_-_Red_Carpet_-_Jude_Bellingham_-_240422_190551-2_%28cropped%29.jpg",
    "Jamal Musiala": "https://upload.wikimedia.org/wikipedia/commons/4/44/Jamal_Musiala_2022_%28cropped%29.jpg",
    "Pedri": "https://upload.wikimedia.org/wikipedia/commons/thumb/1/13/Pedri.jpg/500px-Pedri.jpg",
    "Florian Wirtz": "https://upload.wikimedia.org/wikipedia/commons/thumb/1/1d/Florian_Wirtz_04012026_%283%29_%28extracted%29.jpg/500px-Florian_Wirtz_04012026_%283%29_%28extracted%29.jpg"
}

for col, (player, img_url) in zip(cols2, young_talents.items()):
    with col:
        st.markdown(f'''
            <div style="text-align: center;">
                <img class="player-img" src="{img_url}" alt="{player}">
                <p style="color: #A0AEC0; margin-top: 8px; font-size: 0.9rem;">{player}</p>
            </div>
        ''', unsafe_allow_html=True)

st.markdown("---")
st.header("Predictions & Analysis")
tab1, tab2, tab3, tab4 = st.tabs(["Single Match", "Tournament Simulation", "Top Teams Heatmap", "Knockout Bracket"])

with tab1:
    st.subheader("Match Predictor")
    
    col1, col2 = st.columns(2)
    with col1:
        home_team = st.selectbox("Select Home Team", teams, index=teams.index("Argentina") if "Argentina" in teams else 0)
    with col2:
        away_team = st.selectbox("Select Away Team", teams, index=teams.index("France") if "France" in teams else 1)
        
    is_neutral = st.checkbox("Neutral Venue (World Cup match)", value=True)
    
    if home_team == away_team:
        st.warning("Please select two different teams.")
    else:
        if st.button("Predict Match", type="primary"):
            prob_a, prob_d, prob_h = predict_match(home_team, away_team, model, scaler, state, is_neutral=is_neutral)
            
            st.subheader("Prediction Probabilities")
            
            fig, ax = plt.subplots(figsize=(8, 4))
            bars = ax.barh(['Away Win', 'Draw', 'Home Win'], [prob_a, prob_d, prob_h], color=['#FF9F43', '#A0AEC0', '#48BB78'])
            
            for bar in bars:
                width = bar.get_width()
                label_x_pos = width if width > 0.05 else 0.05
                ax.text(label_x_pos, bar.get_y() + bar.get_height()/2, f'{width:.1%}', 
                        ha='left', va='center', fontweight='bold')
                
            ax.set_xlim(0, 1.1)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['bottom'].set_visible(False)
            ax.spines['left'].set_visible(False)
            ax.get_xaxis().set_ticks([])
            
            fig.tight_layout()
            st.pyplot(fig)

with tab2:
    st.subheader("Full 48-Team Simulation")
    
    from src.simulator import simulate_world_cup
    if st.button("Run Simulation", type="primary"):
        with st.spinner("Simulating group stages and knockouts..."):
            results = simulate_world_cup(model, scaler, state)
            st.session_state['sim_results'] = results
            
            st.success(f"🏆 Simulated Champion: **{results['champion'].upper()}**")
            
            c1, c2, c3 = st.columns(3)
            with c1:
                st.info(f"🥈 Runner-up: **{results['runner_up']}**")
            with c2:
                st.info(f"🥉 3rd Place: **{results['third_place']}**")
            with c3:
                st.warning(f"⭐ Golden Ball: **{results['golden_ball']}**\n\n⚽ Golden Boot: **{results['golden_boot']}**")
            
            with st.expander("Show Group Stage Winners"):
                st.write("**1st Place Teams:**", ", ".join(results['group_winners']))
                st.write("**2nd Place Teams:**", ", ".join(results['group_runners_up']))
                
            st.text_area("Simulation Logs", results['logs'], height=400)

with tab3:
    st.subheader("Head-to-Head Win Probability Heatmap")
    st.markdown("Shows the probability of the team on the **Y-axis (Home)** beating the team on the **X-axis (Away)**.")
    
    if st.button("Generate Heatmap", type="primary"):
        with st.spinner("Calculating pairwise probabilities..."):
            import numpy as np
            import seaborn as sns
            top_teams = ["Argentina", "France", "Brazil", "England", "Spain", "Germany", "Portugal", "Netherlands", "Italy", "Belgium"]
            heatmap_data = np.zeros((len(top_teams), len(top_teams)))
            
            for i, t1 in enumerate(top_teams):
                for j, t2 in enumerate(top_teams):
                    if i == j:
                        heatmap_data[i, j] = 0.5
                    else:
                        prob_a, prob_d, prob_h = predict_match(t1, t2, model, scaler, state, is_neutral=True)
                        heatmap_data[i, j] = prob_h
                        
            fig, ax = plt.subplots(figsize=(10, 8))
            sns.heatmap(heatmap_data, xticklabels=top_teams, yticklabels=top_teams, annot=True, fmt=".2f", cmap="RdYlGn", center=0.5, ax=ax)
            plt.xticks(rotation=45)
            st.pyplot(fig)

with tab4:
    st.subheader("Knockout Stage Visual Bracket")
    
    if 'sim_results' not in st.session_state:
        st.info("👈 Please run a simulation in the 'Tournament Simulation' tab first!")
    else:
        st.markdown("Matches proceed from left to right. Top teams advance to the next round.")
        bracket = st.session_state['sim_results']['bracket']
        
        c1, c2, c3, c4, c5 = st.columns(5)
        
        with c1:
            st.markdown("#### Round of 32")
            for m in bracket['Round of 32']:
                st.info(f"{m['t1']}\n**vs**\n{m['t2']}\n\n**Winner: {m['winner']}**")
                
        with c2:
            st.markdown("#### Round of 16")
            for m in bracket['Round of 16']:
                st.success(f"{m['t1']}\n**vs**\n{m['t2']}\n\n**Winner: {m['winner']}**")
                
        with c3:
            st.markdown("#### Quarter-finals")
            for m in bracket['Quarter-finals']:
                st.warning(f"{m['t1']}\n**vs**\n{m['t2']}\n\n**Winner: {m['winner']}**")
                
        with c4:
            st.markdown("#### Semi-finals")
            for m in bracket['Semi-finals']:
                st.error(f"{m['t1']}\n**vs**\n{m['t2']}\n\n**Winner: {m['winner']}**")
                
        with c5:
            st.markdown("#### The Final")
            for m in bracket['Final']:
                st.info(f"👑 **{m['t1']}**\n**vs**\n👑 **{m['t2']}**\n\n🏆 **CHAMPION: {m['winner']}**")

st.markdown("---")
st.header("About the Model")
st.write("This model uses historical international match data to engineer features like:")
st.markdown("""
- **Recent Form**: Points obtained and goal difference in the last 5 matches.
- **Historical Strength**: Overall win percentage over the last few decades.
- **Head-to-Head**: Win probability based on past encounters between the specific teams.
- **Venue Context**: Adjusts for home-field advantage or neutral venues.
""")
