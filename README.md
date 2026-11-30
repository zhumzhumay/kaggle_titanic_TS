<div align="center">

# Titanic Survival Prediction

*Predict which passengers survived the Titanic from age, sex, class, family, and ticket group.*

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![pandas](https://img.shields.io/badge/pandas-2.1.0-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3.0-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-1.7.6-337AB7?style=for-the-badge&logo=xgboost&logoColor=white)](https://xgboost.readthedocs.io/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](https://jupyter.org/)
[![License](https://img.shields.io/badge/License-not%20specified-lightgrey?style=for-the-badge)](#-license)
[![Last commit](https://img.shields.io/github/last-commit/zhumzhumay/kaggle_titanic_TS?style=for-the-badge)](https://github.com/zhumzhumay/kaggle_titanic_TS/commits/main)

</div>

## 📖 About

This repository is a solution to Kaggle's [Titanic: Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic) competition. It predicts whether a passenger survived, using the official training table of 891 passengers and the test table of 418 passengers. Preprocessing version 14 keeps 18 features — age, sex, cabin class, fare, family, deck, and a leave-one-out ticket-group survival rate — then compares several classifiers and writes a submission file. The best public score saved in the repo is **0.80143**, on the submission noted “убрала шум. порты” in [`screenshots/Image_of_kaagle.png`](screenshots/Image_of_kaagle.png).

## ✨ Features

- End-to-end pipeline: `preprocess.py` builds the feature tables, `train.py` compares models and saves the winner, `predict.py` writes `submission.csv` in the project root.
- Eighteen model features, listed in `data/feature_columns.json`. Four earlier features (`IsChild`, `IsQueenstown`, `Q_ThirdClass`, `IsCherbourg`) were removed as low-importance noise.
- Missing values filled from the data itself: age by the median within title and cabin class, fare by the class median, deck by the class median, and the two missing embarkation ports as Southampton (`S`).
- `GroupSurvival` is the mean survival of the *other* passengers who share a ticket, taken only from training labels (leave-one-out). Solo tickets stay at `0.5`.
- Six classifiers on the same split: logistic regression, random forest, gradient boosting, a soft vote of those three, XGBoost, and a more regularized `XGBoost_careful` (`max_depth=3`, `min_child_weight=5`, `reg_alpha=0.1`, `reg_lambda=2.0`, `learning_rate=0.01`, `n_estimators=1000`).
- The winner is the model with the highest accuracy on a stratified 20% hold-out. `GridSearchCV` (5-fold `StratifiedKFold`) tunes that winner; the voting ensemble keeps its base estimators. The chosen model is then refit on the full training set.
- `predict.py` refuses to write a file unless the submission has 418 rows, the columns `PassengerId` and `Survived`, integer labels `0` or `1`, and no missing values.
- `EDA2.ipynb` explores missingness, titles, survival by sex, class, deck, and family size, and plots the recorded model comparison.

| Feature | Meaning |
|---|---|
| `Pclass` | Cabin class: 1, 2, or 3 |
| `Sex` | `female=0`, `male=1` |
| `Age` | Age, median-filled by title and class |
| `SibSp` | Siblings and spouses aboard |
| `Parch` | Parents and children aboard |
| `Fare` | Ticket fare, median-filled by class |
| `LogFare` | `log(1 + Fare)` |
| `Embarked` | Port of embarkation: `C=0`, `Q=1`, `S=2` |
| `Title` | Title from the name: Master / Miss / Mr / Mrs / Rare |
| `FamilySize` | `SibSp + Parch + 1` |
| `Deck` | Deck from the cabin letter: `A=7` … `G=1` |
| `HasCabin` | Whether a cabin number is present |
| `C_FirstClass` | Embarked at Cherbourg and traveled first class |
| `IsWoman` | Passenger is female |
| `IsWomanOrChild` | Female, or age 12 or under |
| `IsAloneMale` | Male traveling alone |
| `WCG_Pclass` | `IsWomanOrChild × (4 − Pclass)` |
| `GroupSurvival` | Leave-one-out survival rate of the ticket group |

On the training set, survival is 74.2% for women and 18.9% for men, 63.0% in first class and 24.2% in third class, and 57.9% for families of 2–4 against 30.4% for passengers traveling alone.

`EDA2.ipynb` records one local comparison (5-fold CV and a 20% validation split). In that run random forest ranked first on validation accuracy:

| Model | CV | Val | Gap | F1 |
|---|---:|---:|---:|---:|
| Random Forest | 0.8496 | 0.8156 | +0.0340 | 0.7442 |
| Voting (RF+GB+LR) | 0.8462 | 0.8045 | +0.0418 | 0.7368 |
| XGBoost_careful | 0.8496 | 0.8045 | +0.0451 | 0.7328 |
| Logistic Regression | 0.8451 | 0.7989 | +0.0462 | 0.7231 |
| Gradient Boosting | 0.8485 | 0.7933 | +0.0552 | 0.7218 |
| XGBoost | 0.8507 | 0.7933 | +0.0574 | 0.7259 |

The same notebook records the tuned random forest as `n_estimators=500`, `max_depth=6`, `min_samples_leaf=3`, `max_features='sqrt'`, with `WCG_Pclass`, `IsWomanOrChild`, and `Sex` as the strongest features. `train.py` still chooses the winner from the run you start, so a new training run can pick a different model.

The submissions screenshot also shows **0.79425** for a run labeled `v5+скабин` and **0.79665** for a random-forest submission.

## 🛠 Tech Stack

| | |
|---|---|
| Language | Python 3.9+ |
| Data | pandas 2.1.0, NumPy 1.24.3 |
| Modeling | scikit-learn 1.3.0, XGBoost 1.7.6 |
| Model files | joblib |
| Exploration | Matplotlib 3.7.2, Seaborn 0.12.2, Jupyter |
| Also listed in `requirements.txt` | LightGBM, CatBoost, openpyxl, Kaggle client |

The scripts and notebook import pandas, NumPy, scikit-learn, XGBoost, joblib, Matplotlib, and Seaborn.

## 📁 Project Structure

```
kaggle_titanic_TS/
├── data/
│   ├── train.csv               # Kaggle train set, 891 passengers
│   ├── test.csv                # Kaggle test set, 418 passengers
│   ├── gender_submission.csv   # Kaggle's example submission
│   ├── train_processed.csv     # output of preprocess.py
│   ├── test_processed.csv      # output of preprocess.py
│   └── feature_columns.json    # 18 features, in training order
├── scripts/
│   ├── preprocess.py           # feature engineering, v14
│   ├── train.py                # compare, tune, and save the winner
│   └── predict.py              # write a validated submission.csv
├── screenshots/
│   └── Image_of_kaagle.png     # Kaggle submissions page
├── EDA2.ipynb                  # exploratory analysis
├── requirements.txt
├── .gitignore
└── README.md
```

`models/` (`best_model.pkl`, `model_metadata.json`) and `submission.csv` are created by the scripts and are listed in `.gitignore`.

## 🚀 Getting Started

### Prerequisites

- Python 3.9 or newer
- `pip`

The CSV files under `data/` are already in the repository, so setup is a virtual environment and `pip install`.

### Installation

```bash
git clone https://github.com/zhumzhumay/kaggle_titanic_TS.git
cd kaggle_titanic_TS
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 💡 Usage

Run the three scripts in order. Each one reads the files written by the previous step.

```bash
python scripts/preprocess.py   # data/train_processed.csv, data/test_processed.csv, data/feature_columns.json
python scripts/train.py        # models/best_model.pkl, models/model_metadata.json
python scripts/predict.py      # submission.csv
```

`train.py` prints cross-validation accuracy, hold-out accuracy, F1, the CV–validation gap, and a confusion matrix, then tunes the winner and saves it. `predict.py` checks that every required file exists, prints how many passengers are predicted to survive, and validates `submission.csv` before saving it.

Open the exploratory notebook with:

```bash
jupyter notebook EDA2.ipynb
```

Upload `submission.csv` on the competition page: [Titanic → Submit Predictions](https://www.kaggle.com/competitions/titanic/submit).

## 🤝 Contributing

1. Fork the repository.
2. Create a branch for your change.
3. Commit with a clear message.
4. Open a pull request.

Issues and suggestions are welcome.

## 📄 License

No license has been chosen yet, so all rights are reserved by default. A `LICENSE` file may be added later.

## 👤 Author

**Aiman Zhumabayeva** — [github.com/zhumzhumay](https://github.com/zhumzhumay)
