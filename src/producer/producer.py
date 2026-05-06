import json, time, pandas as pd
from kafka import KafkaProducer
from loguru import logger

def create_producer():
    return KafkaProducer(
        bootstrap_servers='localhost:9092',
        value_serializer=lambda v: json.dumps(v).encode('utf-8')
    )

def stream_transactions(csv_path: str, tps: int = 10):
    producer = create_producer()
    df = pd.read_csv(csv_path)
    logger.info(f'Loaded {len(df):,} transactions')

    for i, row in df.iterrows():
        event = {
            'transaction_id': str(row.get('trans_num', i)),
            'user_id':        str(row.get('cc_num', 'unknown')),
            'amount':         float(row.get('amt', 0)),
            'merchant':       str(row.get('merchant', 'unknown')),
            'category':       str(row.get('category', 'misc')),
            'city':           str(row.get('city', 'unknown')),
            'state':          str(row.get('state', 'XX')),
            'timestamp':      str(row.get('trans_date_trans_time', '')),
            'is_fraud':       int(row.get('is_fraud', 0)),
        }
        producer.send('raw-transactions', value=event)
        if i % 100 == 0:
            logger.info(f'Sent {i:,} transactions')
        time.sleep(1.0 / tps)

if __name__ == '__main__':
    stream_transactions('data/raw/fraudTrain.csv', tps=10)
