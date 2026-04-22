import argparse
from src.config import load_config
from src.data_loader import download_data, load_and_clean_data
from src.features import create_features
from src.model import train_and_evaluate, load_model
from src.simulator import simulate_world_cup
import joblib
import os

def main():
    parser = argparse.ArgumentParser(description="FIFA World Cup 2026 Prediction System")
    parser.add_argument("--train", action="store_true", help="Download data, create features, and train the model")
    parser.add_argument("--simulate", action="store_true", help="Simulate the World Cup 2026 using the trained model")
    args = parser.parse_args()
    
    config = load_config()
    
    if not args.train and not args.simulate:
        parser.print_help()
        return
    
    if args.train:
        download_data(config['data']['url'], config['data']['local_path'])
        df = load_and_clean_data(config['data']['local_path'], config['data']['start_year'])
        df_features, state = create_features(df)
        
        os.makedirs("models", exist_ok=True)
        joblib.dump(state, "models/state.joblib")
        
        model, scaler = train_and_evaluate(
            df_features, 
            config['model']['save_path'], 
            config['model']['features_scaler_path'],
            n_estimators=config['model']['n_estimators'],
            random_state=config['model']['random_state']
        )
        print("Training completed successfully.")
        
    if args.simulate:
        try:
            model, scaler = load_model(config['model']['save_path'], config['model']['features_scaler_path'])
            state = joblib.load("models/state.joblib")
        except FileNotFoundError:
            print("Error: Required model or stats files not found. Please run with --train first.")
            return
            
        simulate_world_cup(model, scaler, state)

if __name__ == "__main__":
    main()
