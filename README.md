# Titanic — Kaggle

Решение [Titanic: Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic): предсказать, выжил ли пассажир, по возрасту, полу, классу каюты, составу семьи и другим признакам.

**Публичный лидерборд:** 80% accuracy  
**Подход:** feature engineering (18 признаков) + сравнение ансамблей + LOO `GroupSurvival`

---

## Задача

15 апреля 1912 года RMS Titanic столкнулся с айсбергом. Из 2224 человек на борту погибло больше 1500. В выживании была случайность, но шансы сильно зависели от группы пассажира.

Модель отвечает на вопрос: какие пассажиры с большей вероятностью выжили — и даёт предсказания для тестовой выборки Kaggle (418 человек).

---

## Структура

```
kaggle-titanic/
├── data/
│   ├── train.csv                 # исходный train, 891 пассажир
│   ├── test.csv                  # исходный test, 418 пассажиров
│   ├── gender_submission.csv     # пример submission от Kaggle
│   ├── train_processed.csv       # после preprocess.py
│   ├── test_processed.csv        # после preprocess.py
│   └── feature_columns.json      # 18 признаков в порядке обучения
├── scripts/
│   ├── preprocess.py             # подготовка признаков (v14)
│   ├── train.py                  # сравнение моделей, тюнинг, сохранение
│   └── predict.py                # submission.csv в корень проекта
├── models/                       # создаётся при обучении (в .gitignore)
│   ├── best_model.pkl
│   └── model_metadata.json
├── EDA2.ipynb                    # разведочный анализ
├── requirements.txt
└── README.md
```

`models/` и `submission.csv` генерируются скриптами и не хранятся в репозитории.

---

## Запуск

Нужен Python 3.9+.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Пайплайн по шагам:

```bash
python scripts/preprocess.py       # train/test_processed.csv + feature_columns.json
python scripts/train.py            # models/best_model.pkl + model_metadata.json
python scripts/predict.py          # submission.csv
```

`predict.py` проверяет наличие файлов, валидирует формат (418 строк, колонки `PassengerId` и `Survived`, значения 0/1) и кладёт `submission.csv` в корень проекта.

Загрузить файл: [Titanic → Submit Predictions](https://www.kaggle.com/competitions/titanic/submit).

EDA:

```bash
jupyter notebook EDA2.ipynb
```

---

## Признаки (`preprocess.py` v14)

18 признаков — отбор из 22. Возраст заполняется медианой по `Title` + `Pclass`, цена билета — медианой по классу, палуба — медианой по классу. `GroupSurvival` считается leave-one-out по номеру билета, без утечки целевой переменной.

| Признак | Что значит |
|---|---|
| `Pclass` | Класс каюты: 1 / 2 / 3 |
| `Sex` | `female=0`, `male=1` |
| `Age` | Возраст |
| `SibSp` | Братья, сёстры, супруг(а) на борту |
| `Parch` | Родители и дети на борту |
| `Fare` | Цена билета |
| `LogFare` | `log(1 + Fare)` |
| `Embarked` | Порт посадки: `C=0`, `Q=1`, `S=2` |
| `Title` | Титул из имени: Master / Miss / Mr / Mrs / Rare |
| `FamilySize` | `SibSp + Parch + 1` |
| `Deck` | Палуба из `Cabin`: A=7 … G=1 |
| `HasCabin` | Есть ли номер каюты |
| `C_FirstClass` | Шербур и 1-й класс |
| `IsWoman` | Женщина |
| `IsWomanOrChild` | Женщина или ребёнок ≤ 12 лет |
| `IsAloneMale` | Мужчина-одиночка |
| `WCG_Pclass` | `IsWomanOrChild × (4 − Pclass)` |
| `GroupSurvival` | Доля выживших в группе по билету (LOO) |

Убраны как шум (важность < 0.5%): `IsChild`, `IsQueenstown`, `Q_ThirdClass`, `IsCherbourg`. Они дублировали `IsWomanOrChild` и `Embarked` или почти не влияли на модель.

---

## Модели (`train.py`)

Сравнение через 5-fold `StratifiedKFold` и отложенную валидацию (20%). Победитель по val accuracy тюнится `GridSearchCV`, затем обучается на всём train.

| Модель | CV | Val | Gap |
|---|---|---|---|
| Logistic Regression | ~0.800 | ~0.795 | низкий |
| Random Forest | ~0.838 | ~0.810 | средний |
| Gradient Boosting | ~0.843 | ~0.815 | средний |
| Voting (RF + GB + LR) | ~0.840 | ~0.816 | средний |
| XGBoost | ~0.853 | ~0.799 | высокий, переобучение |
| XGBoost_careful | ~0.835 | ~0.816 | низкий |

`XGBoost_careful` — тот же бустинг, но с регуляризацией: `max_depth=3`, `min_child_weight=5`, `reg_alpha=0.1`, `reg_lambda=2.0`, `learning_rate=0.01`, `n_estimators=1000`. Цель — уменьшить разрыв CV−Val (у обычного XGBoost он около 0.054).

---

## Что видно в данных

| Фактор | Выживаемость |
|---|---|
| Женщины | ~74% |
| Мужчины | ~19% |
| 1-й класс | ~63% |
| 3-й класс | ~24% |
| Семья из 2–4 человек | выше среднего |
| Одиночки и большие семьи | ниже среднего |

---

## Результаты на Kaggle

| Версия | Публичный score |
|---|---|
| v5, 22 признака | 79.66% |
| v14, 18 признаков | **80%** |

---

## Стек

- Python 3.x
- pandas, numpy
- scikit-learn
- XGBoost
- joblib
- matplotlib, seaborn (EDA)
- Jupyter
