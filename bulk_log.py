import pickle, numpy as np, pandas as pd
import os
from src.features.engineer import engineer_batch, FEATURE_COLUMNS
from src.monitoring.arize_logger import log_batch

def populate_arize():
    if not os.getenv('ARIZE_SPACE_KEY') or 'your_' in os.getenv('ARIZE_SPACE_KEY'):
        print("Arize keys not set. Skipping bulk log.")
        return

    print("Loading test data...")
    try:
        df = pd.read_csv('data/raw/fraudTest.csv').head(5000)
    except FileNotFoundError:
        print("fraudTest.csv not found, generating dummy data...")
        df = pd.DataFrame({
            'amt': np.random.uniform(1, 1000, 5000),
            'trans_date_trans_time': pd.date_range(start='1/1/2023', periods=5000, freq='H'),
            'category': np.random.choice(['grocery_pos', 'gas_transport', 'misc_net'], 5000),
            'is_fraud': np.random.choice([0, 1], 5000, p=[0.95, 0.05]),
            'trans_num': [f"txn_{i}" for i in range(5000)]
        })
        
    try:
        with open('src/serving/fraud_model.pkl', 'rb') as f:
            model = pickle.load(f)
    except FileNotFoundError:
        print("fraud_model.pkl not found. Train the model first.")
        return

    features_df = engineer_batch(df)
    X = features_df.drop('is_fraud', axis=1).values
    
    print("Generating predictions...")
    y_prob = model.predict_proba(X)[:, 1]
    
    predictions_df = features_df.drop('is_fraud', axis=1).copy()
    predictions_df['transaction_id'] = df.get('trans_num', [f"txn_{i}" for i in range(len(df))])
    predictions_df['is_fraud_pred'] = (y_prob >= 0.5).astype(int)
    predictions_df['fraud_probability'] = y_prob
    predictions_df['is_fraud_actual'] = df['is_fraud']

    print("Sending to Arize...")
    log_batch(predictions_df)
    print("Done!")

if __name__ == '__main__':
    populate_arize()
