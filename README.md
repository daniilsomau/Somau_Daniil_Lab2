# Предсказание стоимости аренды квартиры (Лабораторная работа №2, вариант 25)

Модель предсказывает месячную стоимость аренды квартиры (`rent_rub`) по характеристикам объявления на платформе «Квартал».

## Запуск

- Python: 3.14 (менеджер пакетов `uv` или `pip`)
- Установка зависимостей:
  ```bash
  uv sync
  ```
  или через `pip`:
  ```bash
  python -m venv .venv
  source .venv/bin/activate # Linux
  pip install -r requirements.txt
  ```
- Запуск Jupyter (из корня репозитория):
  ```bash
  uv run jupyter lab
  ```
- Запуск inference.py
  ```bash
  python inference.py --test_path data/interim/test.csv
  ```

## Порядок запуска ноутбуков

1. `notebooks/01_preprocessing.ipynb`
2. `notebooks/02_feature_engineering.ipynb`
3. `notebooks/03_modeling.ipynb`

## Описание

1. Папка models
- best_model.joblib — лучшая обученная модель 
- preprocessor_base.joblib — базовый пайплайн предобработки
- preprocessor_fe.joblib — пайплайн с фиче-инженирингом

2. modules
- config.py — пути к данным/моделям, имя таргета, списки колонок, словари маппингов и DTYPES
- transformers.py — вспомогательные функции и трансформеры
- plots.py — функции для графиков

3. notebooks
- 01_preprocessor.ipynb — загрузка сырых данных, первичная очистка, разбиение на выборки и базовый препроцессор (preprocessor_base.joblib)
- 02_feature_engineering.ipynb — генерация и проверка новых признаков, сборка/сохранение (preprocessor_fe.joblib) и датасетов
- 03_modeling.ipynb — обучение и сравнение моделей, оценка метрик и сохранение лучшей модели (best_model.joblib)

## Выбор модели 

Выбрана модель FE: Ridge Spline (за м², log)	 (best_model.joblib)
R2=0.8896|MAE=3763.10|RMSE=5449.92

## Использование ИИ

Я использовал ИИ для проверки гипотез, рефакторинга и оформления текста
