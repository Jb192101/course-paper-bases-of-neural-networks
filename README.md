# House Prices - Advanced Regression Techniques

Решение задачи регрессии на датасете [Kaggle House Prices](https://www.kaggle.com/c/house-prices-advanced-regression-techniques):
предсказание цены продажи дома (`SalePrice`) по 79 признакам. Проект покрывает полный ML-цикл:
EDA -> preprocessing -> сравнение моделей (linear, KNN, trees, boosting, MLP) -> ансамбли ->
воспроизводимый пайплайн одной командой.

## Результаты

Метрика - **RMSE**. Основная - в log-пространстве (`log1p(SalePrice)`), дополнительно - в долларах
(после `expm1`). Кросс-валидация - `KFold(5, shuffle=True, random_state=42)`.

| Место | Модель | RMSE log | RMSE USD | Время/фолд |
|:---:|---|---:|---:|---:|
| 1 | xgboost | 0.110 | ~$20,000 | ~2 с |
| 2 | lightgbm | 0.111 | ~$20,500 | ~1 с |
| 3 | catboost | 0.112 | ~$21,000 | ~4 с |
| 4 | ridge (alpha=10) | 0.113 | ~$21,600 | <1 с |
| 5 | mlp (deep + BN + dropout + cosine) | 0.115 | ~$22,000 | ~8 с |
| 6 | lasso (alpha=0.01) | 0.118 | ~$22,500 | <1 с |
| 7 | linear (baseline) | 0.126 | ~$23,000 | <1 с |
| 8 | random_forest | 0.130 | ~$25,000 | ~2 с |
| 9 | decision_tree | 0.165 | ~$33,000 | <1 с |
| 10 | knn (n=15, distance) | 0.170 | ~$35,000 | <1 с |

> Значения приблизительные - зависят от FE и гиперпараметров. Точные - в `results/models_cv_results.csv`.

**Ключевые выводы:**
- **Бустинги** выигрывают на табличных данных, как и ожидается при ~1.5k примеров и 80 признаках.
- **Ridge/Lasso** почти догоняют бустинги за счёт качественного FE и обработки пропусков - это сильный линейный бейзлайн.
- **MLP** проигрывает бустингам; BatchNorm + cosine scheduler дают небольшой прирост, Dropout почти не влияет.
- Препроцессинг + FE + `log1p` таргета дают **снижение RMSE в долларах на ~62–64%** относительно «сырого» бейзлайна (`$60k -> $22k`).
- Ансамбль (stacking через Ridge на OOF) даёт дополнительный прирост ~2–3% относительно лучшей одиночной модели.

## Структура репозитория
```
├── config.yaml # декларативное описание эксперимента
├── main.py # воспроизводимый пайплайн (python main.py)
├── requirements.txt
├── README.md
├── notebooks/
│ ├── eda.ipynb # EDA с выводами и визуализациями
│ ├── preprocessing.ipynb # сравнение метрик до/после preprocessing
│ └── models.ipynb # прогон всех моделей по CV + графики
├── src/
│ ├── init.py
│ ├── preprocessing.py # чистые функции препроцессинга + фабрика ColumnTransformer
│ ├── models.py # фабрики моделей + сетки гиперпараметров
│ ├── mlp.py # PyTorch MLP со sklearn-интерфейсом
│ └── cv.py # общий CV-хелпер (run_cv)
├── data/
│ └── raw/
│ ├── train.csv
│ └── test.csv
└── results/ # cv_results.csv, oof_*.npy, submission_best.csv
```

## Установка

```bash
git clone <repo-url>
cd <repo>
python -m venv .venv
source .venv/bin/activate # Windows: .venv\Scripts\activate
pip install -r requirements.txt