import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler, LabelEncoder

def train_and_evaluate(df, save_path, scaler_path, n_estimators=100, random_state=42):
    print("Training XGBoost model...")
    features = [
        'home_form', 'away_form', 
        'home_goal_diff', 'away_goal_diff', 
        'home_elo', 'away_elo', 
        'h2h_home_win_rate', 'neutral', 'tournament_weight'
    ]
    
    df['neutral'] = df['neutral'].astype(int)
    df = df.dropna(subset=features + ['result'])
    
    X = df[features]
    y = df['result']
    
    split_idx = int(len(X) * 0.9)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # XGBoost requires labels to be 0, 1, 2. They already are! (0=Away, 1=Draw, 2=Home)
    model = XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=random_state,
        eval_metric='mlogloss',
        use_label_encoder=False
    )
    model.fit(X_train_scaled, y_train)
    
    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nModel Accuracy on Test Set (Chronological): {acc:.4f}")
    
    cm = confusion_matrix(y_test, y_pred)
    print("\nConfusion Matrix:")
    print(cm)
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Away Win", "Draw", "Home Win"], zero_division=0))
    
    print("\nFeature Importances:")
    importances = model.feature_importances_
    for name, imp in sorted(zip(features, importances), key=lambda x: x[1], reverse=True):
        print(f"  {name}: {imp:.4f}")
        
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    joblib.dump(model, save_path)
    joblib.dump(scaler, scaler_path)
    print(f"\nModel saved to {save_path}")
    print(f"Scaler saved to {scaler_path}")
    
    return model, scaler

def load_model(model_path, scaler_path):
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    return model, scaler
