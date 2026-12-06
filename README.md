# House Prices - Advanced Regression Techniques

Решение задачи регрессии на датасете [Kaggle House Prices](https://www.kaggle.com/c/house-prices-advanced-regression-techniques):
предсказание цены продажи дома (`SalePrice`) по 79 признакам. Проект покрывает полный ML-цикл:
EDA -> preprocessing → сравнение моделей (linear, KNN, trees, boosting, MLP) -> ансамбли ->
воспроизводимый пайплайн одной командой.

## Результаты

Метрика - **RMSE**. Основная - в log-пространстве (`log1p(SalePrice)`), дополнительно - в долларах
(после `expm1`). Кросс-валидация - `KFold(5, shuffle=True, random_state=42)`.

| Место | Модель | RMSE log | RMSE USD |
|:---:|---|---:|---:|
| 1 | **stacking_top5** (Ансамбль) | **0.1109** | **~$21,054** |
| 2 | ridge_alpha10 | 0.1130 | ~$21,599 |
| 3 | mean_top5 (Ансамбль) | 0.1116 | ~$21,648 |
| 4 | xgboost | 0.1196 | ~$23,040 |
| 5 | lightgbm | 0.1253 | ~$23,938 |
| 6 | random_forest | 0.1299 | ~$25,060 |
| 7 | mlp_simple | 0.1698 | ~$30,127 |

**Ключевые выводы:**
- **Ансамблирование (Stacking)** дало лучший результат, объединив сильные стороны Ridge и бустингов.
- **Ridge-регрессия** показала себя лучше бустингов (XGBoost, LightGBM) благодаря качественному Feature Engineering и обработке мультиколлинеарности.
- **Нейросеть (MLP)** на 1460 объектах склонна к переобучению. Усложнение архитектуры (BatchNorm, Dropout) не помогло, что подтверждает гипотезу о преимуществе деревьев и линейных моделей на малых табличных данных.
- Препроцессинг (обработка семантических пропусков, FE, `log1p`) снизил RMSE в долларах **с ~$60k (сырой бейзлайн) до ~$21k** (лучшая модель).

## Графики

**Сравнение метрик до и после препроцессинга:**
![Preprocessing](images/preprocessing_compare.png)

**Сравнение всех архитектур по CV:**
![Models](images/rmse_models.png)

**Эксперименты с нейросетью (влияние BatchNorm / Dropout):**
![MLP](images/mlp_experiments.png)

## Структура репозитория

```text
.
├── config.yaml
├── main.py
├── requirements.txt
├── README.md
├── notebooks/
│   ├── eda.ipynb
│   ├── preprocessing.ipynb
│   └── models.ipynb
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── models.py
│   ├── mlp.py
│   ├── ensembles.py
│   └── cv.py
├── data/
│   └── raw/
└── results/
```

## Установка и запуск

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Прогон без MLP
python main.py --skip-mlp

# Полный прогон
python main.py
```

Все гиперпараметры и список моделей вынесены в config.yaml. Чтобы попробовать новую конфигурацию, не нужно менять код - достаточно отредактировать конфиг и запустить python main.py снова.

## Ключевые решения

### EDA

- SalePrice имеет правостороннюю асимметрию -> log1p таргета.

- NA в категориальных признаках (PoolQC, Alley, Garage*) означает «объекта нет» → заполняем "None" / 0.

- Удалены известные выбросы (GrLivArea > 4000 с ценой < $300k).

### Preprocessing

- Порядковые признаки (ExterQual, KitchenQual) кодируются ordinal (Ex=5 ... None=0).

- Скошенные числовые признаки -> log1p.

- Feature engineering: TotalSF, TotalBath, AgeAtSale, QualArea и бинарные флаги.

- Imputer/scaler/OneHot находятся внутри Pipeline для защиты от утечки данных.

### Модели и ансамбли

- Бейзлайн: LinearRegression.

- Регуляризация: Ridge, Lasso, ElasticNet.

- Бустинги: LightGBM, XGBoost (CatBoost пропущен из-за проблем со сборкой под Python 3.15).

- MLP: реализован на PyTorch как sklearn-совместимый класс.

- Ансамбли: Mean, Weighted, Stacking (через Ridge на OOF-предсказаниях).