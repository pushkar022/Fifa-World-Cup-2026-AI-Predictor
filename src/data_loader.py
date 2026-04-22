import os
import requests
import pandas as pd
from datetime import datetime
from src.config import load_config

def download_data(url, local_path):
    if not os.path.exists(local_path):
        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        print(f"Downloading data from {url}...")
        response = requests.get(url)
        response.raise_for_status()
        with open(local_path, "wb") as f:
            f.write(response.content)
        print("Download complete.")
    else:
        print(f"Data already exists at {local_path}.")

def load_and_clean_data(local_path, start_year=2000):
    print("Loading and cleaning data...")
    df = pd.read_csv(local_path)
    df['date'] = pd.to_datetime(df['date'])
    
    # Filter by start year to ensure relevance
    df = df[df['date'].dt.year >= start_year].copy()
    
    # Drop rows with missing scores
    df = df.dropna(subset=['home_score', 'away_score'])
    
    # Create target variable: 0 = Away win, 1 = Draw, 2 = Home win
    def get_result(row):
        if row['home_score'] > row['away_score']:
            return 2
        elif row['home_score'] == row['away_score']:
            return 1
        else:
            return 0
            
    df['result'] = df.apply(get_result, axis=1)
    
    # Sort by date ascending to prevent data leakage in rolling calculations
    df = df.sort_values('date').reset_index(drop=True)
    
    # Standardize team names somewhat if necessary, but this dataset is usually clean
    return df

if __name__ == "__main__":
    config = load_config()
    download_data(config['data']['url'], config['data']['local_path'])
    df = load_and_clean_data(config['data']['local_path'], config['data']['start_year'])
    print(f"Data shape: {df.shape}")
    print(df.head())
