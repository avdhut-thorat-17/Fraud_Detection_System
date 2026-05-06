from src.serving.bento_service import FraudDetectionService, Transaction
import asyncio
svc = FraudDetectionService()
try:
    res = asyncio.run(svc.predict(Transaction(transaction_id='123', amount=100.0, category='misc_net')))
    print("SUCCESS", res)
except Exception as e:
    import traceback
    traceback.print_exc()
