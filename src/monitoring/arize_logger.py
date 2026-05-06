import os, pandas as pd
from loguru import logger

try:
    from arize.pandas.logger import Client
    from arize.utils.types import ModelTypes, Environments, Schema
    HAS_ARIZE = True
except ImportError:
    HAS_ARIZE = False

SPACE_KEY = os.getenv('ARIZE_SPACE_KEY')
API_KEY   = os.getenv('ARIZE_API_KEY')

if HAS_ARIZE and SPACE_KEY and API_KEY and 'your_' not in SPACE_KEY:
    client = Client(space_id=SPACE_KEY, api_key=API_KEY)
else:
    client = None
    logger.warning("Arize API keys not found, invalid, or SDK version mismatch. Monitoring disabled.")

if HAS_ARIZE:
    SCHEMA = Schema(
        prediction_id_column_name   = 'transaction_id',
        prediction_label_column_name = 'is_fraud_pred',
        prediction_score_column_name = 'fraud_probability',
        actual_label_column_name    = 'is_fraud_actual',
        feature_column_names        = [
            'amount', 'amount_log', 'hour_of_day', 'day_of_week',
            'is_weekend', 'is_night', 'category_encoded',
            'amount_zscore', 'velocity_1hr', 'velocity_24hr',
        ],
    )
else:
    SCHEMA = None

def log_prediction(txn_id: str, features: list, score: float, actual: int):
    """Log a single prediction to Arize for monitoring."""
    if not client:
        return
        
    from src.features.engineer import FEATURE_COLUMNS
    df = pd.DataFrame([features], columns=FEATURE_COLUMNS)
    df['transaction_id']  = txn_id
    df['is_fraud_pred']   = int(score >= 0.5)
    df['fraud_probability'] = score
    df['is_fraud_actual'] = actual

    try:
        response = client.log(
            dataframe        = df,
            schema           = SCHEMA,
            model_id         = 'fraud-detection',
            model_version    = '1.0',
            model_type       = ModelTypes.BINARY_CLASSIFICATION,
            environment      = Environments.PRODUCTION,
        )
        if response.status_code == 200:
            logger.debug(f'Arize logged: {txn_id}')
        else:
            logger.warning(f'Arize log failed: {response.text}')
    except Exception as e:
        logger.error(f'Arize logging error: {e}')

def log_batch(predictions_df: pd.DataFrame):
    """Log a batch of predictions — used for bulk evaluation logging."""
    if not client:
        return
        
    try:
        response = client.log(
            dataframe     = predictions_df,
            schema        = SCHEMA,
            model_id      = 'fraud-detection',
            model_version = '1.0',
            model_type    = ModelTypes.BINARY_CLASSIFICATION,
            environment   = Environments.PRODUCTION,
        )
        logger.info(f'Arize batch log status: {response.status_code}')
    except Exception as e:
        logger.error(f'Arize logging error: {e}')
