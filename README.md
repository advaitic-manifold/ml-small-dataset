# Reproducible ML Pipeline for Small Datasets

## Setup
```bash
pip install -r requirements.txt
```

## Generate Dataset
```bash
python -c "from sklearn.datasets import load_iris; import pandas as pd; d=load_iris(); df=pd.DataFrame(d.data,columns=d.feature_names); df['target']=d.target; df.to_csv('data/dataset.csv',index=False)"
```

## Train
```bash
cd src
python train.py --data ../data/dataset.csv --model rf
python train.py --data ../data/dataset.csv --model svm
python train.py --data ../data/dataset.csv --model lr
```

## Predict
```bash
cd src
python predict.py --model rf --input "5.1,3.5,1.4,0.2"
python predict.py --model svm --input "6.7,3.0,5.2,2.3"
```

## Outputs
- `models/model_rf.pkl` — Saved model
- `models/scaler_rf.pkl` — Saved scaler
- `models/confusion_matrix_rf.png` — Confusion matrix plot