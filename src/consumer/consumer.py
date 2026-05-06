import json, os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from kafka import KafkaConsumer
import httpx
from loguru import logger
from src.monitoring.arize_logger import log_prediction
from src.features.engineer import engineer_single

BENTO_URL = os.getenv('BENTO_URL', 'http://localhost:3000')

def create_consumer():
    return KafkaConsumer(
        'raw-transactions',
        bootstrap_servers=os.getenv('KAFKA_BOOTSTRAP_SERVERS', 'localhost:9092'),
        group_id='fraud-consumer-group',
        value_deserializer=lambda v: json.loads(v.decode('utf-8')),
        auto_offset_reset='latest',
    )

def score_transaction(event: dict) -> dict | None:
    """Call BentoML inference service."""
    try:
        resp = httpx.post(f'{BENTO_URL}/predict', json={
            'txn': {
                'transaction_id': event['transaction_id'],
                'amount':         event['amount'],
                'category':       event['category'],
                'city':           event.get('city', 'unknown'),
                'timestamp':      event.get('timestamp', ''),
            }
        }, timeout=5.0)
        return resp.json()
    except Exception as e:
        logger.error(f'BentoML call failed: {e}')
        return None

def run():
    try:
        consumer = create_consumer()
        logger.info('Consumer started — waiting for transactions...')

        for message in consumer:
            event = message.value
            result = score_transaction(event)

            if result is None:
                continue

            # Log to Arize for monitoring
            features = engineer_single(event)
            log_prediction(
                txn_id   = event['transaction_id'],
                features = features,
                score    = result['fraud_probability'],
                actual   = event.get('is_fraud', -1),
            )

            # Print result
            if result['is_fraud']:
                logger.warning(
                    f"FRAUD | {event['transaction_id']} | "
                    f"${event['amount']:.2f} | score={result['fraud_probability']:.3f}"
                )
            else:
                logger.info(
                    f"OK | {event['transaction_id']} | "
                    f"${event['amount']:.2f} | score={result['fraud_probability']:.3f}"
                )
    except Exception as e:
        logger.error(f'Consumer error: {e}')

if __name__ == '__main__':
    run()
