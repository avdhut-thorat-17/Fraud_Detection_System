import bentoml, pickle
import os

model_path = 'src/serving/fraud_model.pkl'

if not os.path.exists(model_path):
    print(f"Model not found at {model_path}. Please run src/models/train.py first.")
    exit(1)

with open(model_path, 'rb') as f:
    model = pickle.load(f)

# Saves to BentoML local model store
saved = bentoml.picklable_model.save_model('fraud_classifier', model)
print(f'Saved: {saved}')  # fraud_classifier:abc123def456
