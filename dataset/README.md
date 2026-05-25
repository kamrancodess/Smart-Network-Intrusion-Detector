# Dataset

This project uses the **NSL-KDD** intrusion detection dataset.

Public source used by the project:

- `KDDTrain+_20Percent.txt`
- `KDDTest+.txt`

Reference page: https://www.unb.ca/cic/datasets/nsl.html

The dataset contains network connection records with protocol, service, connection flag, bytes transferred, failed login counts, host-based traffic statistics, and attack labels.

The training pipeline converts the original multi-class labels into a beginner-friendly binary target:

- `0`: Normal Traffic
- `1`: Potential Intrusion / Attack

Expected local files:

```text
dataset/KDDTrain_20Percent.txt
dataset/KDDTest.txt
```

If the dataset is missing, `python train_model.py` attempts to download it automatically. If download fails, a small fallback sample is generated so the code can still be tested.

