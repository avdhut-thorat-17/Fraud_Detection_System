import numpy as np, math
from datetime import datetime

FEATURE_COLUMNS = [
    'amount', 'amount_log', 'hour_of_day', 'day_of_week',
    'is_weekend', 'is_night', 'category_encoded',
    'amount_zscore', 'velocity_1hr', 'velocity_24hr'
]

CATEGORY_MAP = {
    'grocery_pos': 0, 'gas_transport': 1, 'home': 2,
    'shopping_net': 3, 'shopping_pos': 4, 'food_dining': 5,
    'health_fitness': 6, 'entertainment': 7, 'misc_pos': 8,
    'misc_net': 9, 'travel': 10, 'kids_pets': 11,
}

def engineer_single(txn: dict) -> list:
    """Convert raw transaction dict to feature list for inference."""
    ts_str = txn.get('timestamp')
    if not ts_str:
        ts_str = str(datetime.utcnow())
    ts = datetime.fromisoformat(ts_str.replace('Z', '+00:00'))
    amount = float(txn.get('amount', 0))
    return [
        amount,
        math.log1p(amount),
        ts.hour,
        ts.weekday(),
        int(ts.weekday() >= 5),
        int(ts.hour < 6 or ts.hour >= 22),
        CATEGORY_MAP.get(txn.get('category', ''), 12),
        (amount - 85.0) / (120.0 + 1e-8),
        1,  # velocity placeholder — extend with Redis in prod
        8,
    ]

def engineer_batch(df):
    """Feature engineering for full DataFrame (used in training)."""
    import pandas as pd
    ts = pd.to_datetime(df['trans_date_trans_time'])
    result = pd.DataFrame()
    result['amount']           = df['amt']
    result['amount_log']       = np.log1p(df['amt'])
    result['hour_of_day']      = ts.dt.hour
    result['day_of_week']      = ts.dt.dayofweek
    result['is_weekend']       = (ts.dt.dayofweek >= 5).astype(int)
    result['is_night']         = ((ts.dt.hour < 6) | (ts.dt.hour >= 22)).astype(int)
    result['category_encoded'] = df['category'].map(CATEGORY_MAP).fillna(12).astype(int)
    result['amount_zscore']    = (df['amt'] - df['amt'].mean()) / (df['amt'].std() + 1e-8)
    result['velocity_1hr']     = np.random.poisson(1.5, len(df))
    result['velocity_24hr']    = np.random.poisson(8.0, len(df))
    result['is_fraud']         = df['is_fraud']
    return result
