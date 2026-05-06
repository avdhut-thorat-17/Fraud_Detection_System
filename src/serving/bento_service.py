import bentoml, numpy as np, redis, json, os
from pydantic import BaseModel
from src.features.engineer import engineer_single, FEATURE_COLUMNS

# Redis cache client
cache = redis.Redis(
    host=os.getenv('REDIS_HOST', 'localhost'),
    port=int(os.getenv('REDIS_PORT', 6379)),
    decode_responses=True
)
REDIS_TTL = int(os.getenv('REDIS_TTL', 60))
THRESHOLD = float(os.getenv('FRAUD_THRESHOLD', 0.5))

# Input/Output schemas
class Transaction(BaseModel):
    transaction_id: str
    amount: float
    category: str
    city: str = 'unknown'
    timestamp: str = ''

class Prediction(BaseModel):
    transaction_id: str
    fraud_probability: float
    is_fraud: bool
    risk_level: str
    cached: bool

# BentoML service definition using 1.4.x API
@bentoml.service(name="fraud_detection")
class FraudDetectionService:
    def __init__(self):
        # Load the model directly
        self.model = bentoml.picklable_model.get('fraud_classifier:latest').load_model()

    @bentoml.api
    async def predict(self, txn: Transaction) -> Prediction:
        # 1. Check Redis cache
        try:
            cached_val = cache.get(f'pred:{txn.transaction_id}')
            if cached_val:
                data = json.loads(cached_val)
                data['cached'] = True
                return Prediction(**data)
        except Exception as e:
            print(f"Redis cache error: {e}")
            pass

        # 2. Feature engineering
        features = engineer_single(txn.dict())
        X = np.array([features])

        # 3. Model inference
        prob = self.model.predict_proba(X)
        score = float(prob[0][1])

        # 4. Build result
        risk = 'CRITICAL' if score > 0.8 else 'HIGH' if score > 0.5 else 'LOW'
        result = Prediction(
            transaction_id=txn.transaction_id,
            fraud_probability=score,
            is_fraud=score >= THRESHOLD,
            risk_level=risk,
            cached=False
        )

        # 5. Cache in Redis
        try:
            cache.setex(f'pred:{txn.transaction_id}', REDIS_TTL, result.json())
        except Exception as e:
            print(f"Redis cache set error: {e}")
            pass

        return result

# Expose 'svc' for backwards compatibility with 'bentoml serve src.serving.bento_service:svc'
svc = FraudDetectionService
