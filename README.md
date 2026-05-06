# 🛡️ Real-Time Fraud Detection System

A complete, end-to-end Machine Learning pipeline for detecting fraudulent transactions in real-time. This project handles streaming data ingestion, machine learning model training (with class imbalance handling), real-time serving, and full MLOps monitoring.

## 🌟 Key Features
- **Real-Time Streaming**: Uses **Kafka** for simulating real-time transaction streams and processing.
- **Machine Learning**: Uses **LightGBM** paired with **SMOTE** to handle extreme class imbalances typical in fraud data.
- **Model Serving**: High-performance model serving via **BentoML**.
- **Monitoring & Observability**: Real-time drift and performance monitoring using **Arize AI**, metrics scraping with **Prometheus**, and experiment tracking with **Weights & Biases (W&B)**.
- **Continuous Retraining**: Automated pipeline orchestrated by **Prefect** to detect data drift and retrain the model dynamically.
- **CI/CD & MLOps**: Automated testing via **GitHub Actions**, infrastructure deployment via **Docker Compose**, and data versioning via **DVC**.

---

## 🛠️ Tech Stack
- **Language**: Python 3.11+
- **ML Frameworks**: LightGBM, scikit-learn, imbalanced-learn
- **Data Engineering**: Apache Kafka, Redis, Pandas
- **MLOps**: BentoML, Prefect, DVC, W&B, Arize AI
- **Infrastructure**: Docker, GitHub Actions, Prometheus

---

## 📋 Prerequisites
Before you begin, ensure you have the following installed:
1. [Python 3.11+](https://www.python.org/downloads/)
2. [Docker & Docker Compose](https://docs.docker.com/get-docker/)
3. Account on [Arize AI](https://arize.com/) (for model monitoring)
4. Account on [Weights & Biases](https://wandb.ai/) (for experiment tracking)
5. Dataset link : https://www.kaggle.com/datasets/kartik2112/fraud-detection
 
---

## 🚀 Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/your-username/fraud-detection.git
cd fraud-detection
```

### 2. Create a Virtual Environment and Install Dependencies
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Environment Variables
Copy the example environment file and fill in your API keys:
```bash
cp .env.example .env
```
Edit `.env` and add your:
- `WANDB_API_KEY`
- `ARIZE_API_KEY`
- `ARIZE_SPACE_KEY`

### 4. Pull Data (DVC)
Pull the versioned dataset used for model training (requires DVC remote configuration):
```bash
dvc pull
```

### 5. Start Infrastructure (Docker Compose)
Start Kafka, Zookeeper, Redis, and Prometheus in the background:
```bash
docker compose up -d
```

---

## 💻 Running the System

To run the complete pipeline locally, you will need to start several services. Open separate terminal windows/tabs for the following:

**1. Start the Model Server (BentoML)**
```bash
bentoml serve src.serving.bento_service:svc --reload --port 3000
```

**2. Start the Streaming Producer**
*Simulates incoming live transactions.*
```bash
python src/producer/producer.py
```

**3. Start the Streaming Consumer**
*Reads transactions from Kafka, queries the BentoML model, and logs predictions to Arize.*
```bash
python src/consumer/consumer.py
```

**4. Start the Prefect Orchestration Server (Optional, for Retraining)**
```bash
prefect server start
```
*(You can then run `python -m src.retraining.retrain_flow` to trigger a retraining cycle).*

---

## 📊 CI/CD Pipeline
This repository uses **GitHub Actions** for CI/CD. 
Whenever a push or Pull Request is made to the `main` branch, the pipeline automatically:
1. Sets up the Python environment.
2. Installs all dependencies.
3. Runs the test suite via `pytest`.
4. Builds the infrastructure Docker images to verify configuration integrity.

---

## 🤝 Contributing
1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request
