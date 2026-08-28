"""
Обучение модели — Titanic.

Изменение по сравнению с предыдущей версией:
Добавлен XGBoost_careful — XGBoost с сильной регуляризацией.

Проблема оригинального XGBoost:
  CV=0.8529  Val=0.7989  gap=0.054 ← переобучение

XGBoost_careful борется с этим через:
  max_depth=3         — мелкие деревья, меньше запоминания
  min_child_weight=5  — лист требует минимум 5 примеров
  reg_alpha=0.1       — L1 регуляризация (обнуляет слабые веса)
  reg_lambda=2.0      — L2 регуляризация (штрафует большие веса)
  subsample=0.8       — случайная выборка строк
  colsample_bytree=0.8 — случайная выборка признаков
  learning_rate=0.01  — маленький шаг → нужно больше деревьев
  n_estimators=1000   — много деревьев при малом lr

Цель: уменьшить gap CV-Val с 0.054 до <0.03.
"""

import pandas as pd
import numpy as np
import json
import os
import sys
import time
import joblib
import warnings
import io

warnings.filterwarnings('ignore')
os.environ['PYTHONWARNINGS']       = 'ignore'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

_stderr = sys.stderr

def _suppress():
    sys.stderr = io.StringIO()

def _restore():
    sys.stderr = _stderr

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    VotingClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    cross_val_score, StratifiedKFold,
    GridSearchCV, train_test_split
)
from sklearn.metrics import (
    accuracy_score, f1_score,
    precision_score, recall_score,
    confusion_matrix
)

BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR  = os.path.join(BASE_DIR, 'data')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
os.makedirs(MODEL_DIR, exist_ok=True)


def load_data():
    print("Загрузка данных...")
    df = pd.read_csv(os.path.join(DATA_DIR, 'train_processed.csv'))

    with open(os.path.join(DATA_DIR, 'feature_columns.json'), 'r') as f:
        feature_columns = json.load(f)

    X = df[feature_columns]
    y = df['Survived']

    if X.isnull().sum().sum() > 0:
        X = X.fillna(X.median())

    print(f"  X: {X.shape}, выживших: {y.mean():.1%}")
    return X, y, feature_columns


def evaluate_all_models(X, y):
    print("\n" + "=" * 65)
    print("СРАВНЕНИЕ МОДЕЛЕЙ")
    print("=" * 65)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    rf = RandomForestClassifier(
        n_estimators=300, max_depth=6,
        min_samples_leaf=4, max_features='sqrt',
        random_state=42, n_jobs=-1
    )
    gb = GradientBoostingClassifier(
        n_estimators=200, max_depth=3,
        learning_rate=0.05, subsample=1.0,
        random_state=42
    )
    lr = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    voting = VotingClassifier(
        estimators=[('rf', rf), ('gb', gb), ('lr', lr)],
        voting='soft'
    )

    models = {
        "Logistic Regression": lr,
        "Random Forest":       rf,
        "Gradient Boosting":   gb,
        "Voting (RF+GB+LR)":   voting,
    }

    # Загружаем XGBoost — два варианта
    try:
        _suppress()
        from xgboost import XGBClassifier
        _restore()

        # Оригинальный — для сравнения
        models["XGBoost"] = XGBClassifier(
            n_estimators=200, max_depth=4,
            learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, eval_metric='logloss',
            random_state=42, verbosity=0,
            use_label_encoder=False
        )

        # Careful — с сильной регуляризацией
        # max_depth=3: мелкие деревья не запоминают шум
        # min_child_weight=5: лист нужно подтвердить 5 примерами
        # reg_alpha=0.1: L1 — обнуляет веса слабых признаков
        # reg_lambda=2.0: L2 — штрафует большие веса (дефолт=1)
        # learning_rate=0.01 + n_estimators=1000: медленно но точно
        models["XGBoost_careful"] = XGBClassifier(
            n_estimators=1000, max_depth=3,
            learning_rate=0.01, subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,
            reg_alpha=0.1, reg_lambda=2.0,
            eval_metric='logloss',
            random_state=42, verbosity=0,
            use_label_encoder=False
        )
        print("  XGBoost: найден (обычный + careful)")
    except Exception:
        _restore()
        print("  XGBoost: не установлен")

    print(f"\n  {'Модель':<22} {'CV':>7} {'±Std':>6} {'Val':>7} {'F1':>7} {'Gap':>7} {'t':>6}")
    print("  " + "─" * 65)

    results = {}
    best_val = 0

    for name, model in models.items():
        _suppress()
        t0    = time.time()
        cv_sc = cross_val_score(model, X, y, cv=cv, scoring='accuracy')
        model.fit(X_tr, y_tr)
        _restore()

        y_pred  = model.predict(X_val)
        elapsed = time.time() - t0

        val_acc  = accuracy_score(y_val, y_pred)
        f1_val   = f1_score(y_val, y_pred)
        rec_val  = recall_score(y_val, y_pred)
        prec_val = precision_score(y_val, y_pred)
        cm       = confusion_matrix(y_val, y_pred)
        gap      = cv_sc.mean() - val_acc

        results[name] = {
            'cv_mean':   float(cv_sc.mean()),
            'cv_std':    float(cv_sc.std()),
            'val_acc':   float(val_acc),
            'f1':        float(f1_val),
            'precision': float(prec_val),
            'recall':    float(rec_val),
            'gap':       float(gap),
            'cm':        cm,
            'model':     model,
        }

        marker = ' ←' if val_acc > best_val else ''
        if val_acc > best_val:
            best_val = val_acc

        # Gap подсвечиваем если > 0.05
        gap_str = f"{gap:+.4f}"
        print("  {:<22} {:>7.4f} {:>6.4f} {:>7.4f} {:>7.4f} {:>7} {:>5.1f}s{}".format(
            name, cv_sc.mean(), cv_sc.std(),
            val_acc, f1_val, gap_str, elapsed, marker
        ))

    # Победитель по Val accuracy
    best_name = max(results, key=lambda k: results[k]['val_acc'])

    # Итоговый рейтинг
    print(f"\n  {'Место':<6} {'Модель':<22} {'CV':>8} {'Val':>8} {'Gap':>8} {'F1':>8}")
    print("  " + "─" * 65)

    for i, (name, res) in enumerate(
        sorted(results.items(), key=lambda x: -x[1]['val_acc']), 1
    ):
        marker   = ' ← победитель' if name == best_name else ''
        overfit  = ' ⚠' if res['gap'] > 0.05 else ''
        gap_str  = f"{res['gap']:+.4f}"
        print("  {:<6} {:<22} {:>8.4f} {:>8.4f} {:>8} {:>8.4f}{}{}".format(
            f"#{i}", name,
            res['cv_mean'], res['val_acc'],
            gap_str, res['f1'], marker, overfit
        ))

    # Подробный разбор победителя
    res = results[best_name]
    tn, fp, fn, tp = res['cm'].ravel()

    print(f"\n{'─'*65}")
    print(f"  ПОБЕДИТЕЛЬ: {best_name}")
    print(f"{'─'*65}")
    print(f"  CV:        {res['cv_mean']:.4f} ± {res['cv_std']:.4f}")
    print(f"  Val acc:   {res['val_acc']:.4f}")
    print(f"  Gap:       {res['gap']:+.4f}  ({'переобучение!' if res['gap'] > 0.05 else 'OK'})")
    print(f"  F1:        {res['f1']:.4f}")
    print(f"  Precision: {res['precision']:.4f}")
    print(f"  Recall:    {res['recall']:.4f}")
    print(f"\n  Confusion Matrix:")
    print(f"                 Погиб  Выжил")
    print(f"  Реально погиб:  {tn:>5}  {fp:>5}   FP={fp}")
    print(f"  Реально выжил:  {fn:>5}  {tp:>5}   FN={fn}")
    if fn > fp * 1.5:
        print(f"\n  ⚠ FN({fn}) >> FP({fp}): пропускаем выживших")
    elif fp > fn * 1.5:
        print(f"\n  ⚠ FP({fp}) >> FN({fn}): завышаем выживших")
    else:
        print(f"\n  ✓ FN≈FP: ошибки сбалансированы")

    # Сравнение XGBoost вариантов если оба есть
    if 'XGBoost' in results and 'XGBoost_careful' in results:
        print(f"\n{'─'*65}")
        print(f"  СРАВНЕНИЕ XGBoost вариантов:")
        print(f"{'─'*65}")
        xgb  = results['XGBoost']
        xgbc = results['XGBoost_careful']
        print(f"  {'':22} {'CV':>8} {'Val':>8} {'Gap':>8}")
        print(f"  {'XGBoost (обычный)':<22} {xgb['cv_mean']:>8.4f} {xgb['val_acc']:>8.4f} {xgb['gap']:>+8.4f}")
        print(f"  {'XGBoost_careful':<22} {xgbc['cv_mean']:>8.4f} {xgbc['val_acc']:>8.4f} {xgbc['gap']:>+8.4f}")
        delta_gap = xgb['gap'] - xgbc['gap']
        delta_val = xgbc['val_acc'] - xgb['val_acc']
        print(f"\n  Gap уменьшился на:  {delta_gap:+.4f}")
        print(f"  Val изменился на:   {delta_val:+.4f}")
        if delta_val > 0:
            print(f"  ✓ Careful лучше на Val")
        else:
            print(f"  ✗ Careful не помог на Val")

    return best_name, results


def tune_winner(best_name, X, y):
    print(f"\n{'─'*65}")
    print(f"  ТЮНИНГ: {best_name}")
    print(f"{'─'*65}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    if "Voting" in best_name:
        print("  Voting — тюнинг не применяется")
        return None, {}, None

    if best_name == "Random Forest":
        model = RandomForestClassifier(random_state=42, n_jobs=-1)
        param_grid = {
            'n_estimators':     [200, 300, 500],
            'max_depth':        [5, 6, 7],
            'min_samples_leaf': [3, 4, 5],
            'max_features':     ['sqrt', 'log2'],
        }
    elif best_name == "Gradient Boosting":
        model = GradientBoostingClassifier(random_state=42)
        param_grid = {
            'n_estimators':  [100, 200, 300],
            'max_depth':     [3, 4, 5],
            'learning_rate': [0.01, 0.05, 0.1],
            'subsample':     [0.8, 1.0],
        }
    elif "XGBoost" in best_name:
        try:
            _suppress()
            from xgboost import XGBClassifier
            _restore()

            if best_name == "XGBoost_careful":
                # Тюним вокруг параметров careful
                model = XGBClassifier(
                    eval_metric='logloss', random_state=42,
                    verbosity=0, use_label_encoder=False
                )
                param_grid = {
                    'n_estimators':     [500, 1000, 1500],
                    'max_depth':        [2, 3, 4],
                    'learning_rate':    [0.005, 0.01, 0.02],
                    'min_child_weight': [3, 5, 7],
                    'reg_alpha':        [0.0, 0.1, 0.5],
                    'reg_lambda':       [1.0, 2.0, 3.0],
                }
            else:
                model = XGBClassifier(
                    eval_metric='logloss', random_state=42,
                    verbosity=0, use_label_encoder=False
                )
                param_grid = {
                    'n_estimators':     [100, 200, 300],
                    'max_depth':        [3, 4, 5],
                    'learning_rate':    [0.01, 0.05, 0.1],
                    'subsample':        [0.8, 1.0],
                    'colsample_bytree': [0.8, 1.0],
                }
        except Exception:
            _restore()
            return None, {}, None
    else:
        model = LogisticRegression(max_iter=1000, random_state=42)
        param_grid = {
            'C':      [0.01, 0.1, 1.0, 10.0],
            'solver': ['lbfgs', 'liblinear'],
        }

    from itertools import product as iproduct
    n_comb = len(list(iproduct(*param_grid.values())))
    print(f"  Перебираем {n_comb} комбинаций × 5 фолдов...")

    _suppress()
    t0 = time.time()
    gs = GridSearchCV(
        model, param_grid,
        cv=cv, scoring='accuracy',
        n_jobs=-1, verbose=0
    )
    gs.fit(X, y)
    _restore()
    elapsed = time.time() - t0

    print(f"  Лучшие параметры: {gs.best_params_}")
    print(f"  CV после тюнинга: {gs.best_score_:.4f}")
    print(f"  Время:            {elapsed:.1f}s")

    return gs.best_estimator_, gs.best_params_, gs.best_score_


def train_final(best_model, X, y, feature_columns):
    print(f"\n{'─'*65}")
    print("  ФИНАЛЬНОЕ ОБУЧЕНИЕ")
    print(f"{'─'*65}")

    _suppress()
    t0 = time.time()
    best_model.fit(X, y)
    _restore()
    elapsed = time.time() - t0

    print(f"  Обучено за:     {elapsed:.2f}s на {len(X)} примерах")
    print(f"  Train accuracy: {best_model.score(X, y):.4f}")

    if hasattr(best_model, 'feature_importances_'):
        imp = pd.Series(
            best_model.feature_importances_,
            index=feature_columns
        ).sort_values(ascending=False)

        wcg   = ['IsWoman','IsChild','IsWomanOrChild','IsAloneMale','WCG_Pclass']
        ports = ['IsCherbourg','IsQueenstown','Q_ThirdClass','C_FirstClass']
        cabin = ['Deck','HasCabin']

        print(f"\n  Важность признаков:")
        print(f"  {'Признак':<20} {'%':>6}  Группа")
        print("  " + "─" * 45)
        for feat, val in imp.items():
            bar   = '█' * int(val * 50)
            group = 'WCG' if feat in wcg else 'Порт' if feat in ports else 'Кабина' if feat in cabin else ''
            print(f"  {feat:<20} {val*100:>5.1f}%  {bar} {group}")

    return best_model


def main():
    print("=" * 65)
    print("  ОБУЧЕНИЕ МОДЕЛИ — TITANIC")
    print("=" * 65)

    X, y, feature_columns = load_data()

    best_name, cv_results = evaluate_all_models(X, y)

    tuned_model, best_params, tuned_score = tune_winner(best_name, X, y)

    if tuned_model is None:
        final_model_to_train = cv_results[best_name]['model']
        best_params          = {}
        tuned_score          = cv_results[best_name]['cv_mean']
    else:
        final_model_to_train = tuned_model

    final_model = train_final(final_model_to_train, X, y, feature_columns)

    _suppress()
    joblib.dump(final_model, os.path.join(MODEL_DIR, 'best_model.pkl'))
    _restore()

    metadata = {
        "model_type":      best_name,
        "best_params":     best_params,
        "best_threshold":  0.5,
        "feature_columns": feature_columns,
        "cv_score":        cv_results[best_name]['cv_mean'],
        "cv_score_tuned":  tuned_score,
        "val_acc":         cv_results[best_name]['val_acc'],
        "val_f1":          cv_results[best_name]['f1'],
        "val_recall":      cv_results[best_name]['recall'],
        "val_precision":   cv_results[best_name]['precision'],
        "all_cv_results": {
            k: {
                'cv_mean': v['cv_mean'],
                'val_acc': v['val_acc'],
                'gap':     v['gap'],
                'f1':      v['f1'],
            }
            for k, v in cv_results.items()
        }
    }

    with open(os.path.join(MODEL_DIR, 'model_metadata.json'), 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"\n{'=' * 65}")
    print("  ИТОГ")
    print(f"{'=' * 65}")
    print(f"  Модель:        {best_name}")
    print(f"  CV:            {cv_results[best_name]['cv_mean']:.4f}")
    print(f"  Val accuracy:  {cv_results[best_name]['val_acc']:.4f}")
    gap = cv_results[best_name]['gap']
    print(f"  Gap CV-Val:    {gap:+.4f}  ({'переобучение!' if gap > 0.05 else 'OK'})")
    print(f"  После тюнинга: {tuned_score:.4f}")
    print(f"\n  Gap по всем моделям:")
    for name, res in sorted(cv_results.items(), key=lambda x: x[1]['gap']):
        flag = ' ← переобучение' if res['gap'] > 0.05 else ''
        print(f"    {name:<25} gap={res['gap']:+.4f}{flag}")
    print(f"{'=' * 65}")
    print("\n  Следующий шаг: python scripts/predict.py")


if __name__ == "__main__":
    main()