"""
Предобработка данных Титаника — v14.

База: v5 — лучший результат 79.66% на Kaggle.
Изменение: убраны 4 признака с важностью < 0.5%.

Убираем:
  IsChild       0.3%  — дублирует IsWomanOrChild
  IsQueenstown  0.2%  — дублирует Embarked и Q_ThirdClass
  Q_ThirdClass  0.3%  — слабый сигнал, порты не работают
  IsCherbourg   0.5%  — дублирует Embarked и C_FirstClass

Оставляем:
  C_FirstClass  0.5%  — логически обоснован, оставляем
  Embarked            — базовый признак, несёт информацию о порте

Гипотеза: убрав шум модель сосредоточится на сильных признаках
и Gap CV-Val уменьшится ещё больше.

Было: 22 признака
Стало: 18 признаков

Урок: меньше признаков ≠ хуже. Шум мешает модели.
"""

import pandas as pd
import numpy as np
import os
import json

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')


def print_survival_stats(train_df):
    """Статистика выживаемости — проверяем гипотезы перед кодированием."""
    print("\n=== ПРОВЕРКА ГИПОТЕЗ ===")

    print("\nВыживаемость и класс по порту:")
    port_stats = train_df.groupby('Embarked').agg(
        survived=('Survived', 'mean'),
        count=('Survived', 'count'),
        pclass_mean=('Pclass', 'mean')
    ).round(3)
    print(port_stats.to_string())

    print("\nCabin заполнен по классу:")
    for cls in [1, 2, 3]:
        sub    = train_df[train_df['Pclass'] == cls]
        filled = sub['Cabin'].notna().mean()
        surv   = sub['Survived'].mean()
        print(f"  Класс {cls}: Cabin заполнен у {filled:.0%}, выжило {surv:.1%}")

    train_df = train_df.copy()
    train_df['Deck_raw'] = train_df['Cabin'].str[0]
    print("\nВыживаемость по палубе (у кого есть Cabin):")
    deck_surv = train_df.groupby('Deck_raw')['Survived'].agg(['mean', 'count'])
    deck_surv = deck_surv.sort_values('mean', ascending=False)
    print(deck_surv.to_string())

    print("=" * 42)


def extract_titles(combine):
    """Title из Name. Master=0, Miss=1, Mr=2, Mrs=3, Rare=4"""
    combine['Title'] = combine['Name'].str.extract(' ([A-Za-z]+)\\.', expand=False)
    combine['Title'] = combine['Title'].replace(['Mlle', 'Ms'], 'Miss')
    combine['Title'] = combine['Title'].replace('Mme', 'Mrs')
    rare = ['Lady','Countess','Capt','Col','Don','Dr','Major','Rev','Sir','Jonkheer','Dona']
    combine['Title'] = combine['Title'].replace(rare, 'Rare')
    mapping = {"Master": 0, "Miss": 1, "Mr": 2, "Mrs": 3, "Rare": 4}
    combine['Title'] = combine['Title'].map(mapping).fillna(4).astype(int)
    return combine


def fill_age(combine):
    """Age медианой по (Title, Pclass)."""
    combine['Age'] = (
        combine.groupby(['Title', 'Pclass'])['Age']
        .transform(lambda x: x.fillna(x.median()))
    )
    combine['Age'] = combine['Age'].fillna(combine['Age'].median())
    return combine


def add_deck(combine):
    """
    Палуба из первой буквы Cabin. Заполняем медианой по Pclass.
    Кодирование: A=7 (верхняя) ... G=1 (нижняя).
    """
    mapping = {'A': 7, 'B': 6, 'C': 5, 'D': 4, 'E': 3, 'F': 2, 'G': 1}
    combine['Deck']     = combine['Cabin'].str[0].map(mapping)
    combine['HasCabin'] = combine['Cabin'].notna().astype(int)
    combine['Deck']     = (
        combine.groupby('Pclass')['Deck']
        .transform(lambda x: x.fillna(x.median()))
    )
    combine['Deck'] = combine['Deck'].fillna(0).astype(int)
    return combine


def add_port_features(combine):
    """
    Порты — только C_FirstClass оставлен из взаимодействий.

    Убраны как шум (важность < 0.5%):
      IsCherbourg   — дублировал Embarked
      IsQueenstown  — дублировал Embarked
      Q_ThirdClass  — слабый сигнал

    Оставлен:
      C_FirstClass  — Шербур + 1й класс, логически обоснован

    Embarked уже закодирован: C=0, Q=1, S=2
    """
    combine['C_FirstClass'] = (
        (combine['Embarked'] == 0) & (combine['Pclass'] == 1)
    ).astype(int)
    return combine


def add_family_features(combine):
    """FamilySize = SibSp + Parch + 1."""
    combine['FamilySize'] = combine['SibSp'] + combine['Parch'] + 1
    return combine


def add_wcg_features(combine):
    """
    WCG признаки. ПОСЛЕ кодирования Sex.

    Убран IsChild (0.3% важности) — информация уже есть в IsWomanOrChild.
    Оставлены: IsWoman, IsWomanOrChild, IsAloneMale, WCG_Pclass.
    """
    combine['IsWoman']        = (combine['Sex'] == 0).astype(int)
    combine['IsWomanOrChild'] = (
        (combine['Sex'] == 0) | (combine['Age'] <= 12)
    ).astype(int)
    combine['IsAloneMale']    = (
        (combine['FamilySize'] == 1) & (combine['Sex'] == 1)
    ).astype(int)
    combine['WCG_Pclass']     = (
        combine['IsWomanOrChild'] * (4 - combine['Pclass'])
    ).astype(int)
    return combine


def group_survival_loo(combine, train_len):
    """LOO GroupSurvival — без leakage."""
    combine['GroupSurvival'] = 0.5
    train_survived = (
        combine[combine['PassengerId'] <= train_len]
        .set_index('PassengerId')['Survived']
        .to_dict()
    )
    for ticket, group in combine.groupby('Ticket'):
        if len(group) <= 1:
            continue
        for idx in group.index:
            current_id = combine.loc[idx, 'PassengerId']
            others_ids = [
                pid for pid in group['PassengerId']
                if pid != current_id and pid in train_survived
            ]
            if not others_ids:
                continue
            vals = [train_survived[pid] for pid in others_ids]
            combine.loc[idx, 'GroupSurvival'] = np.mean(vals)
    return combine


def preprocess_data():
    print("-" * 50)
    print("ПРЕДОБРАБОТКА v14 — v5 минус шум")
    print("-" * 50)

    train_df  = pd.read_csv(os.path.join(DATA_DIR, 'train.csv'))
    test_df   = pd.read_csv(os.path.join(DATA_DIR, 'test.csv'))
    train_len = len(train_df)

    print(f"Train: {train_df.shape}, Test: {test_df.shape}")
    print_survival_stats(train_df)

    combine = pd.concat([train_df, test_df], axis=0, ignore_index=True)

    combine = extract_titles(combine)
    print("✓ Title")

    combine = fill_age(combine)
    print("✓ Age")

    combine = add_deck(combine)
    print("✓ Deck, HasCabin")
    for cls in [1, 2, 3]:
        median_deck = combine[combine['Pclass'] == cls]['Deck'].median()
        print(f"   Pclass {cls} → медианная палуба = {median_deck:.0f}")

    combine['Sex'] = combine['Sex'].map({'female': 0, 'male': 1})
    print("✓ Sex (female=0, male=1)")

    combine['Fare'] = (
        combine.groupby('Pclass')['Fare']
        .transform(lambda x: x.fillna(x.median()))
    )
    combine['LogFare'] = np.log1p(combine['Fare'])
    print("✓ Fare, LogFare")

    combine['Embarked'] = combine['Embarked'].fillna('S')
    combine['Embarked'] = combine['Embarked'].map({'C': 0, 'Q': 1, 'S': 2})
    print("✓ Embarked (C=0, Q=1, S=2)")

    combine = add_port_features(combine)
    print("✓ Port: C_FirstClass (IsCherbourg/IsQueenstown/Q_ThirdClass убраны)")

    combine = add_family_features(combine)
    print("✓ FamilySize")

    combine = add_wcg_features(combine)
    print("✓ WCG: IsWoman, IsWomanOrChild, IsAloneMale, WCG_Pclass (IsChild убран)")

    combine = group_survival_loo(combine, train_len)
    print("✓ GroupSurvival (LOO)")

    feature_columns = [
        # Базовые
        'Pclass', 'Sex', 'Age', 'SibSp', 'Parch',
        'Fare', 'LogFare', 'Embarked',
        # Инженерные
        'Title', 'FamilySize',
        # Кабина
        'Deck', 'HasCabin',
        # Порты — только одно взаимодействие
        'C_FirstClass',
        # WCG — без IsChild
        'IsWoman', 'IsWomanOrChild',
        'IsAloneMale', 'WCG_Pclass',
        # Групповой
        'GroupSurvival',
    ]

    train_processed = combine[:train_len].copy()
    test_processed  = combine[train_len:].copy()

    nan_check = train_processed[feature_columns].isnull().sum()
    nan_cols  = nan_check[nan_check > 0]
    if len(nan_cols) > 0:
        print(f"\n⚠ NaN:\n{nan_cols}")
    else:
        print("\n✓ NaN нет")

    print(f"\nПризнаков: {len(feature_columns)}")
    print(f"  Было в v5:  22")
    print(f"  Убрали:      IsChild, IsQueenstown, Q_ThirdClass, IsCherbourg")
    print(f"  Стало:      {len(feature_columns)}")

    train_processed.to_csv(os.path.join(DATA_DIR, 'train_processed.csv'), index=False)
    test_processed.to_csv(os.path.join(DATA_DIR, 'test_processed.csv'), index=False)

    with open(os.path.join(DATA_DIR, 'feature_columns.json'), 'w') as f:
        json.dump(feature_columns, f, indent=2)

    print(f"\n✓ Готово. Train: {train_processed.shape}, Test: {test_processed.shape}")


if __name__ == "__main__":
    preprocess_data()