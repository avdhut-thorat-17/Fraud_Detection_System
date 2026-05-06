from prefect import flow, task
from prefect.logging import get_run_logger
import wandb, pickle, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()

MODEL_PATH = Path('src/serving/fraud_model.pkl')
DATA_PATH  = Path('data/raw/fraudTrain.csv')
THRESHOLD  = 0.90  # min AUC to promote new model

@task(name='check-data-drift', retries=2)
def check_drift() -> bool:
    logger = get_run_logger()
    # Simple check: compare recent data stats vs training stats
    # In prod: use statistical tests (PSI, KS-test)
    # For demo: always return True to trigger retraining
    logger.info('Checking for data drift...')
    drift_detected = True
    logger.info(f'Drift detected: {drift_detected}')
    return drift_detected

@task(name='retrain-model', retries=1)
def retrain_model() -> tuple:
    logger = get_run_logger()
    logger.info('Starting model retraining...')

    import lightgbm as lgb
    from sklearn.model_selection import train_test_split
    from imblearn.over_sampling import SMOTE
    from src.features.engineer import engineer_batch

    try:
        df = pd.read_csv(DATA_PATH)
    except FileNotFoundError:
        logger.warning(f"Data not found at {DATA_PATH}, using dummy data")
        df = pd.DataFrame({
            'amt': np.random.uniform(1, 1000, 1000),
            'trans_date_trans_time': pd.date_range(start='1/1/2023', periods=1000, freq='H'),
            'category': np.random.choice(['grocery_pos', 'gas_transport', 'misc_net'], 1000),
            'is_fraud': np.random.choice([0, 1], 1000, p=[0.95, 0.05])
        })
        
    features = engineer_batch(df)
    COLS = [c for c in features.columns if c != 'is_fraud']
    X, y = features[COLS].values, features['is_fraud'].values
    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, stratify=y)
    
    if sum(y_tr) > 6:
        X_tr, y_tr = SMOTE(random_state=42).fit_resample(X_tr, y_tr)

    # Log retraining run to W&B
    try:
        run = wandb.init(project='fraud-detection', name='prefect-retrain', mode='online')
    except:
        run = None
        
    model = lgb.LGBMClassifier(n_estimators=100, random_state=42, verbose=-1)
    model.fit(X_tr, y_tr)
    auc = roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])
    
    if run:
        wandb.log({'auc_roc': auc, 'trigger': 'prefect_scheduled'})
        
    logger.info(f'New model AUC-ROC: {auc:.4f}')

    return auc, model

@task(name='promote-model')
def promote_model(auc: float, model) -> bool:
    logger = get_run_logger()
    if auc >= THRESHOLD:
        with open(MODEL_PATH, 'wb') as f:
            pickle.dump(model, f)
        logger.info(f'Model promoted (AUC {auc:.4f} >= {THRESHOLD})')
        return True
    logger.warning(f'Model NOT promoted (AUC {auc:.4f} < {THRESHOLD})')
    return False

@flow(name='fraud-retraining-pipeline')
def retraining_pipeline():
    logger = get_run_logger()
    logger.info('=== Fraud Retraining Pipeline Started ===')

    should_retrain = check_drift()

    if should_retrain:
        auc, model = retrain_model()
        promoted = promote_model(auc, model)
        logger.info(f'Pipeline complete. Promoted: {promoted}')
    else:
        logger.info('No drift detected. Skipping retraining.')

# Run once immediately
if __name__ == '__main__':
    # You can serve this if you want it to run on a schedule
    # retraining_pipeline.serve(
    #     name='weekly-fraud-retrain',
    #     cron='0 2 * * 0',  # Every Sunday at 2AM
    # )
    # Running it immediately for demonstration purposes
    retraining_pipeline()
