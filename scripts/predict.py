"""
Скрипт для предсказания выживаемости пассажиров Титаника.

Порядок запуска:
  1. python scripts/preprocess.py  → создаёт train_processed.csv, test_processed.csv
  2. python scripts/train.py       → создаёт best_model.pkl, model_metadata.json
  3. python scripts/predict.py     → создаёт submission.csv  ← этот файл

Улучшения по сравнению с оригиналом:
  - Явная проверка наличия всех нужных файлов до начала работы
  - Убран мёртвый код в make_predictions()
  - Валидация submission перед сохранением (418 строк, только 0/1)
  - submission.csv сохраняется в корень проекта, а не в data/
  - Подробный вывод для отладки
"""

import pandas as pd
import numpy as np
import joblib
import json
import os
import warnings

warnings.filterwarnings('ignore')

# Настройка путей
# os.path.abspath(__file__)  → абсолютный путь к этому файлу
# .dirname × 2               → поднимаемся из scripts/ в корень проекта
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR  = os.path.join(BASE_DIR, 'data')
MODEL_DIR = os.path.join(BASE_DIR, 'models')


def check_files():
    """
    Проверяет наличие всех нужных файлов до начала работы.

    Зачем: лучше сразу сказать что именно отсутствует,
    чем получить непонятную ошибку в середине выполнения.
    """
    required = {
        'Модель':      os.path.join(MODEL_DIR, 'best_model.pkl'),
        'Метаданные':  os.path.join(MODEL_DIR, 'model_metadata.json'),
        'Test данные': os.path.join(DATA_DIR, 'test_processed.csv'),
        'Test оригинал': os.path.join(DATA_DIR, 'test.csv'),
    }

    all_ok = True
    for name, path in required.items():
        if os.path.exists(path):
            size = os.path.getsize(path)
            print(f"  ✓ {name:<15} {path} ({size:,} байт)")
        else:
            print(f"  ✗ {name:<15} НЕ НАЙДЕН: {path}")
            all_ok = False

    if not all_ok:
        print("\nЧего не хватает:")
        if not os.path.exists(os.path.join(DATA_DIR, 'test_processed.csv')):
            print("  → Запустите: python scripts/preprocess.py")
        if not os.path.exists(os.path.join(MODEL_DIR, 'best_model.pkl')):
            print("  → Запустите: python scripts/train.py")
        raise FileNotFoundError("Не все файлы найдены. Смотри сообщения выше.")


def load_model():
    """
    Загружает модель из .pkl и метаданные из .json.

    joblib.load() — десериализует объект Python из файла.
    Модель сохранялась через joblib.dump() в train.py.

    Метаданные содержат:
      - feature_columns: список признаков в правильном порядке
      - model_type: имя модели (для информации)
      - cv_score: accuracy на кросс-валидации
      - best_params: параметры модели
    """
    print("\nЗагрузка модели...")

    model = joblib.load(os.path.join(MODEL_DIR, 'best_model.pkl'))

    with open(os.path.join(MODEL_DIR, 'model_metadata.json'), 'r', encoding='utf-8') as f:
        metadata = json.load(f)

    print(f"  Модель:     {metadata.get('model_type', 'Unknown')}")
    print(f"  CV score:   {metadata.get('cv_score', 'N/A'):.4f}" if isinstance(metadata.get('cv_score'), float) else f"  CV score: N/A")
    print(f"  Параметры:  {metadata.get('best_params', {})}")

    return model, metadata


def load_test_data(feature_columns):
    """
    Загружает тестовые данные.

    test_processed.csv — результат preprocess.py, содержит готовые признаки.
    test.csv (оригинал) — нужен только для PassengerId.

    Почему PassengerId из оригинала, а не из processed?
    Потому что processed мог изменить порядок строк.
    Берём ID из оригинала — гарантируем правильное соответствие.
    """
    print("\nЗагрузка тестовых данных...")

    test_processed = pd.read_csv(os.path.join(DATA_DIR, 'test_processed.csv'))
    test_original  = pd.read_csv(os.path.join(DATA_DIR, 'test.csv'))

    # Берём только нужные признаки в правильном порядке
    # Порядок важен: модель обучалась на колонках в определённом порядке
    X_test = test_processed[feature_columns]

    print(f"  Признаков:  {len(feature_columns)}")
    print(f"  Пассажиров: {len(X_test)}")
    print(f"  Признаки:   {feature_columns}")

    # Проверка на NaN
    nan_counts = X_test.isnull().sum()
    nan_cols = nan_counts[nan_counts > 0]
    if len(nan_cols) > 0:
        print(f"\n  ⚠ NaN найдены в колонках:")
        for col, count in nan_cols.items():
            print(f"    {col}: {count} пропусков → заполняем медианой")
        X_test = X_test.fillna(X_test.median())
    else:
        print("  ✓ NaN не найдены")

    return X_test, test_original


def make_predictions(model, X_test):
    """
    Делает предсказания на тестовом наборе.

    model.predict(X_test) → возвращает numpy array из 0 и 1.
    0 = погиб, 1 = выжил.

    Дополнительно смотрим на predict_proba — вероятности.
    Это помогает понять насколько уверена модель в каждом предсказании.
    Например: [0.45, 0.55] — неуверенное предсказание "выжил".
              [0.02, 0.98] — уверенное предсказание "выжил".
    """
    print("\nПредсказание...")

    predictions = model.predict(X_test)

    # Статистика предсказаний
    n_survived = int(predictions.sum())
    n_died     = int((predictions == 0).sum())
    pct        = n_survived / len(predictions) * 100

    print(f"  Выживших:   {n_survived} ({pct:.1f}%)")
    print(f"  Погибших:   {n_died} ({100-pct:.1f}%)")
    print(f"  Ожидаемо:   ~36-38% выживших (исторически)")

    # Уверенность модели (если поддерживается)
    if hasattr(model, 'predict_proba'):
        proba = model.predict_proba(X_test)
        # proba[:, 1] — вероятность класса 1 (выжил)
        confidence = proba[:, 1]
        uncertain  = ((confidence > 0.4) & (confidence < 0.6)).sum()
        print(f"  Неуверенных предсказаний (40-60%): {uncertain} из {len(predictions)}")

    return predictions


def validate_submission(submission):
    """
    Проверяет submission перед сохранением.

    Kaggle требует строго:
      - Ровно 2 колонки: PassengerId и Survived
      - Ровно 418 строк
      - Survived содержит только 0 и 1 (целые числа)
      - Нет пропусков

    Лучше поймать ошибку здесь, чем получить rejection на Kaggle.
    """
    print("\nВалидация submission...")
    errors = []

    # Проверка колонок
    expected_cols = {'PassengerId', 'Survived'}
    actual_cols   = set(submission.columns)
    if actual_cols != expected_cols:
        errors.append(f"Неверные колонки: {actual_cols}, нужно {expected_cols}")

    # Проверка количества строк
    if len(submission) != 418:
        errors.append(f"Неверное количество строк: {len(submission)}, нужно 418")

    # Проверка значений Survived
    unique_vals = set(submission['Survived'].unique())
    if not unique_vals.issubset({0, 1}):
        errors.append(f"Неверные значения Survived: {unique_vals}, нужны только 0 и 1")

    # Проверка типа данных
    if submission['Survived'].dtype not in ['int32', 'int64']:
        errors.append(f"Survived должен быть int, сейчас {submission['Survived'].dtype}")

    # Проверка на NaN
    if submission.isnull().any().any():
        errors.append("Найдены NaN в submission")

    if errors:
        for e in errors:
            print(f"  ✗ {e}")
        raise ValueError("Submission не прошёл валидацию!")

    print(f"  ✓ Колонки корректны: {list(submission.columns)}")
    print(f"  ✓ Строк: {len(submission)} (нужно 418)")
    print(f"  ✓ Значения Survived: {sorted(unique_vals)}")
    print(f"  ✓ Тип данных: {submission['Survived'].dtype}")
    print(f"  ✓ NaN: нет")


def create_submission(test_original, predictions):
    """
    Собирает и сохраняет submission.csv.

    Сохраняем в корень проекта, а не в data/ —
    чтобы не путать с исходными данными.

    index=False — не добавлять индекс pandas как колонку.
    Без этого в файле появится лишняя колонка 0,1,2,3...
    которую Kaggle не примет.
    """
    print("\nСоздание submission.csv...")

    submission = pd.DataFrame({
        'PassengerId': test_original['PassengerId'],
        'Survived':    predictions.astype(int)
    })

    # Валидация перед сохранением
    validate_submission(submission)

    # Сохраняем в корень проекта
    submission_path = os.path.join(BASE_DIR, 'submission.csv')
    submission.to_csv(submission_path, index=False)

    print(f"\n  Сохранено: {submission_path}")
    print("\nПервые 10 строк:")
    print(submission.head(10).to_string(index=False))

    return submission


def main():
    print("=" * 50)
    print("ПРЕДСКАЗАНИЕ НА ТЕСТОВОМ НАБОРЕ")
    print("=" * 50)

    # 1. Проверяем все файлы сразу
    print("\nПроверка файлов:")
    check_files()

    # 2. Загружаем модель
    model, metadata = load_model()

    # 3. Загружаем тестовые данные
    # feature_columns берём из metadata — тот же порядок что при обучении
    X_test, test_original = load_test_data(metadata['feature_columns'])

    # 4. Предсказание
    predictions = make_predictions(model, X_test)

    # 5. Создаём и валидируем submission
    submission = create_submission(test_original, predictions)

    print("\n" + "=" * 50)
    print("ГОТОВО!")
    print("Загрузи submission.csv на Kaggle:")
    print("  kaggle.com → Titanic → Submit Predictions")
    print("=" * 50)


if __name__ == "__main__":
    main()