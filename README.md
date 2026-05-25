# Smart Network Intrusion Detector

A practical beginner-to-intermediate cybersecurity machine learning project that detects suspicious network traffic using the NSL-KDD intrusion detection dataset.

The project is designed to feel like a simplified intelligent security monitoring system: it loads connection-level traffic records, cleans and encodes network features, trains multiple classifiers, compares model performance, saves a deployable model, generates security analytics, and supports custom traffic prediction.

## Cybersecurity Problem Statement

Modern networks generate large volumes of traffic. Security teams need ways to identify suspicious behavior quickly, especially when attack patterns appear across connection duration, service type, protocol, byte counts, failed login attempts, and host traffic statistics.

This project uses machine learning to classify each connection as:

- **Normal Traffic**
- **Potential Intrusion / Attack**

It also includes an Isolation Forest anomaly detector trained on normal traffic to provide an additional suspicious-pattern signal.

## Dataset Information

Dataset: **NSL-KDD Dataset**  
Reference: https://www.unb.ca/cic/datasets/nsl.html

Files used:

- `KDDTrain+_20Percent.txt`
- `KDDTest+.txt`

The dataset includes features such as:

- Protocol type
- Service type
- Connection duration
- Source and destination bytes
- Failed login attempts
- Connection status flag
- Same-service and different-service traffic rates
- Destination host statistics
- Attack label

## Folder Structure

```text
smart-network-intrusion-detector/
├── app/
│   └── streamlit_app.py
├── dataset/
│   ├── KDDTrain_20Percent.txt
│   ├── KDDTest.txt
│   ├── processed_nsl_kdd.csv
│   └── README.md
├── models/
│   ├── anomaly_detector.joblib
│   ├── best_intrusion_model.joblib
│   ├── model_metadata.json
│   └── model_metrics.csv
├── notebooks/
│   └── network_intrusion_workflow.ipynb
├── src/
│   ├── __init__.py
│   └── intrusion_pipeline.py
├── visuals/
├── predict.py
├── train_model.py
├── README.md
└── requirements.txt
```

## Preprocessing Pipeline

- Loads raw NSL-KDD CSV-style text files.
- Assigns official feature names.
- Cleans missing values and duplicated rows.
- Converts numeric fields safely.
- Encodes `protocol_type`, `service`, and `flag`.
- Converts detailed attack labels into binary intrusion labels.
- Engineers additional features:
  - `bytes_total`
  - `bytes_ratio`
  - `login_risk`
  - `error_rate_total`
- Scales numeric features for distance-based and linear models.

## Algorithms Used

- Logistic Regression
- Decision Tree
- Random Forest
- K-Nearest Neighbors
- Isolation Forest for anomaly detection baseline

## Evaluation Metrics

The project compares models using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

## How To Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Train models and generate visualizations:

```bash
python train_model.py
```

Run a custom traffic prediction:

```bash
python predict.py --protocol-type tcp --service http --flag SF --src-bytes 300 --dst-bytes 900 --failed-logins 0 --logged-in 1
```

Try a suspicious example:

```bash
python predict.py --protocol-type tcp --service private --flag S0 --src-bytes 0 --dst-bytes 0 --failed-logins 4 --logged-in 0 --count 220 --srv-count 8 --same-srv-rate 0.05 --diff-srv-rate 0.8
```

Open the optional dashboard:

```bash
streamlit run app/streamlit_app.py
```

## Generated Results

Training creates:

- `models/best_intrusion_model.joblib`
- `models/anomaly_detector.joblib`
- `models/model_metrics.csv`
- `visuals/attack_distribution.png`
- `visuals/normal_vs_malicious.png`
- `visuals/feature_importance.png`
- `visuals/prediction_comparison.png`
- `visuals/confusion_matrix.png`

## Future Improvements

- Real-time traffic monitoring
- Deep learning integration
- Live packet capture with tools such as Scapy or Zeek
- Cloud-based intrusion detection
- AI-powered automated alerts
- Distributed network monitoring
- Model drift monitoring for changing attack patterns
- Integration with SIEM dashboards

