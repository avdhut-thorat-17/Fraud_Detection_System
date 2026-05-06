# ── Install in Colab ─────────────────────────────────────
# !pip install wandb xgboost lightgbm imbalanced-learn -q

import wandb, pickle, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score
from imblearn.over_sampling import SMOTE
import lightgbm as lgb
from src.features.engineer import engineer_batch
from dotenv import load_dotenv
load_dotenv()

# ── W&B Init ─────────────────────────────────────────────
# wandb.login()  # paste your API key when prompted

def train_model():
    # ── Load & Engineer Features ──────────────────────────────
    print("Loading data...")
    # Using a dummy or real dataset depending on what's available
    try:
        df = pd.read_csv('data/raw/fraudTrain.csv')  # locally we expect it here
    except FileNotFoundError:
        print("fraudTrain.csv not found, generating dummy data for testing...")
        # Create dummy data for testing the pipeline if CSV doesn't exist
        df = pd.DataFrame({
            'amt': np.random.uniform(1, 1000, 1000),
            'trans_date_trans_time': pd.date_range(start='1/1/2023', periods=1000, freq='H'),
            'category': np.random.choice(['grocery_pos', 'gas_transport', 'misc_net'], 1000),
            'is_fraud': np.random.choice([0, 1], 1000, p=[0.95, 0.05])
        })

    features_df = engineer_batch(df)
    FEATURE_COLS = [c for c in features_df.columns if c != 'is_fraud']
    X = features_df[FEATURE_COLS].values
    y = features_df['is_fraud'].values

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # ── SMOTE for class imbalance ─────────────────────────────
    smote = SMOTE(random_state=42)
    
    # Check if we have enough samples in minority class for SMOTE, otherwise just use data as is
    if sum(y_train) > 6:
        X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    else:
        X_train_res, y_train_res = X_train, y_train

    # ── Train with W&B tracking ───────────────────────────────
    config = {
        'model': 'lightgbm',
        'n_estimators': 100, # Reduced for quick local testing
        'max_depth': 8,
        'learning_rate': 0.05,
        'num_leaves': 63,
        'smote': True,
        'fraud_threshold': 0.5,
    }

    try:
        run = wandb.init(
            project='fraud-detection',
            name='lightgbm-smote-v1',
            config=config,
            mode='online' # Enabled for W&B tracking
        )
    except Exception as e:
        print(f"W&B init failed: {e}. Continuing without W&B.")
        run = None

    model = lgb.LGBMClassifier(
        n_estimators=config['n_estimators'],
        max_depth=config['max_depth'],
        learning_rate=config['learning_rate'],
        num_leaves=config['num_leaves'],
        random_state=42, verbose=-1
    )

    print("Training model...")
    model.fit(
        X_train_res, y_train_res,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(50, verbose=False)]
    )

    # ── Evaluate & Log to W&B ─────────────────────────────────
    y_prob = model.predict_proba(X_val)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    metrics = {
        'auc_roc':   roc_auc_score(y_val, y_prob),
        'f1':        f1_score(y_val, y_pred),
        'precision': precision_score(y_val, y_pred, zero_division=0),
        'recall':    recall_score(y_val, y_pred, zero_division=0),
    }
    
    if run:
        wandb.log(metrics)
    
    print(f'AUC-ROC: {metrics["auc_roc"]:.4f} | F1: {metrics["f1"]:.4f}')

    # ── Save model as W&B Artifact ────────────────────────────
    model_path = 'src/serving/fraud_model.pkl'
    import os
    os.makedirs('src/serving', exist_ok=True)
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
        
    print(f'Model saved to {model_path}')

    if run:
        artifact = wandb.Artifact('fraud-model', type='model')
        artifact.add_file(model_path)
        run.log_artifact(artifact)
        wandb.finish()

if __name__ == '__main__':
    train_model()
