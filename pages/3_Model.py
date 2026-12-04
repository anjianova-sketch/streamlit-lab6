import pandas as pd
import plotly.express as px
import streamlit as st
import pickle

from auth import check_password
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


st.set_page_config(
    page_title="ML в Streamlit",
    layout="wide"
)
if not check_password():
    st.stop()

# Наборы данных
DATASETS = {
    "Ирисы": load_iris,
    "Вино": load_wine,
    "Рак молочной железы": load_breast_cancer
}


# Модели машинного обучения
MODELS = [
    "Логистическая регрессия",
    "k ближайших соседей",
    "Случайный лес"
]


# Загрузка данных
@st.cache_data
def load_data(name):
    ds = DATASETS[name]()

    X = pd.DataFrame(ds.data, columns=ds.feature_names)
    y = pd.Series(ds.target, name="target")

    return X, y, list(ds.target_names)

# Разделение данных
def split(X, y, test_size, random_state):
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )


# Создание модели
def build_model(name, params, random_state):

    if name == "Логистическая регрессия":
        clf = LogisticRegression(
            C=params["C"],
            max_iter=1000,
            random_state=random_state
        )

    elif name == "k ближайших соседей":
        clf = KNeighborsClassifier(
            n_neighbors=params["k"]
        )

    else:
        clf = RandomForestClassifier(
            n_estimators=params["n"],
            max_depth=params["depth"],
            random_state=random_state
        )

    return make_pipeline(StandardScaler(), clf)


# Обучение модели
@st.cache_resource
def train_model(dataset, model_name, params, test_size, random_state):

    X, y, _ = load_data(dataset)

    X_train, _, y_train, _ = split(
        X, y, test_size, random_state
    )

    model = build_model(
        model_name, params, random_state
    )

    model.fit(X_train, y_train)

    return model

st.title("Классификация: обучение и предсказание")


# Боковая панель
with st.sidebar:
    st.header("Настройки")

    dataset = st.selectbox(
        "Набор данных",
        list(DATASETS)
    )

    model_name = st.selectbox(
        "Модель",
        MODELS
    )

    test_size = st.slider(
        "Доля тестовой выборки",
        0.1, 0.5, 0.25, 0.05
    )
    random_state = st.number_input(
        "Random state",
        min_value=0,
        max_value=10000,
        value=42,
        step=1
    )
    params = {}

    if model_name == "Логистическая регрессия":

        params["C"] = st.slider(
            "C (обратная сила регуляризации)",
            0.01, 10.0, 1.0
        )

    elif model_name == "k ближайших соседей":

        params["k"] = st.slider(
            "Число соседей k",
            1, 25, 5
        )

    else:

        params["n"] = st.slider(
            "Число деревьев",
            10, 300, 100, 10
        )

        params["depth"] = st.slider(
            "Максимальная глубина",
            1, 20, 5
        )


X, y, class_names = load_data(dataset)
# Разделение данных
X_train, X_test, y_train, y_test = split(
    X, y, test_size, random_state
)

# Обучение
model = train_model(
    dataset, model_name, params, test_size, random_state
)

# Предсказание
y_pred = model.predict(X_test)

# Создание вкладок
tab_data, tab_quality, tab_predict, tab_compare, tab_cv, tab_csv, tab_save = st.tabs(
    [
        "Данные",
        "Качество модели",
        "Предсказание",
        "Сравнение",
        "Кросс-валидация",
        "Свой CSV",
        "Сохранение модели"
    ]
)


# Вкладка 1. Данные
with tab_data:

    c1, c2, c3 = st.columns(3)

    c1.metric("Объектов", len(X))
    c2.metric("Признаков", X.shape[1])
    c3.metric("Классов", len(class_names))

    st.dataframe(
        X.assign(класс=[class_names[i] for i in y]),
        hide_index=True
    )




# Вкладка 2. Качество модели
with tab_quality:

    # Точность модели
    accuracy = accuracy_score(y_test, y_pred)

    st.metric(
        "Accuracy на тесте",
        f"{accuracy:.3f}"
    )

    # Матрица ошибок
    cm = confusion_matrix(y_test, y_pred)

    fig = px.imshow(
        cm,
        text_auto=True,
        x=class_names,
        y=class_names,

        labels={
            "x": "Предсказанный класс",
            "y": "Истинный класс",
            "color": "Количество"
        },

        title="Матрица ошибок",
        color_continuous_scale="Blues"
    )

    st.plotly_chart(fig)

    # Отчёт по классификации
    st.subheader("Отчёт по классификации")

    rep = classification_report(
        y_test,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    st.dataframe(
        pd.DataFrame(rep).T.round(3)
    )
    # Важность признаков
    st.subheader("Важность признаков")

    clf = model[-1]

    if model_name == "Случайный лес":

        importance = clf.feature_importances_

    elif model_name == "Логистическая регрессия":

        importance = abs(clf.coef_).mean(axis=0)

    else:

        importance = None

    if importance is not None:

        importance_df = pd.DataFrame({
            "Признак": X.columns,
            "Важность": importance
        })

        importance_df = importance_df.sort_values(
            "Важность"
        )

        fig = px.bar(
            importance_df,
            x="Важность",
            y="Признак",
            orientation="h",
            title="Важность признаков модели",
            color="Важность",
            color_continuous_scale="Blues"
        )

        st.plotly_chart(fig)

        best = importance_df.iloc[-1]

        st.caption(
            f"Наиболее значимый признак: "
            f"{best['Признак']}. "
            f"Значение: {best['Важность']:.3f}."
        )

    else:
        st.info(
            "Для метода k ближайших соседей "
            "встроенная важность признаков недоступна."
        )


# Создание истории предсказаний
if "history" not in st.session_state:
    st.session_state.history = []
# Вкладка 3. Предсказание
with tab_predict:

    st.header("Предсказание класса")

    st.write(
        "Задайте значения признаков и получите предсказание."
    )

    values = {}

    cols = st.columns(2)

    for i, feature in enumerate(X.columns):

        values[feature] = cols[i % 2].slider(
            feature,
            float(X[feature].min()),
            float(X[feature].max()),
            float(X[feature].mean()),
            key=f"{dataset}_{feature}"
        )

    if st.button("Предсказать"):

        new_data = pd.DataFrame([values])

        prediction = model.predict(new_data)[0]

        proba = model.predict_proba(new_data)[0]

        predicted_class = class_names[prediction]

        probability = max(proba) * 100

        st.success(
            f"Предсказанный класс: {predicted_class}"
        )

        st.metric(
            "Вероятность предсказанного класса",
            f"{probability:.2f}%"
        )

        st.subheader("Вероятности классов")

        st.bar_chart(
            pd.Series(
                proba,
                index=class_names,
                name="Вероятность"
            )
        )

        # Сохранение предсказания в историю
        record = {
            "Набор данных": dataset,
            "Модель": model_name,
            "Класс": predicted_class,
            "Вероятность, %": round(probability, 2)
        }

        record.update(values)

        st.session_state.history.append(record)

    # Вывод истории
    st.divider()

    st.subheader("История предсказаний")

    if st.session_state.history:

        st.metric(
            "Количество предсказаний",
            len(st.session_state.history)
        )

        history_df = pd.DataFrame(
            st.session_state.history
        )

        st.dataframe(
            history_df,
            hide_index=True
        )

        if st.button("Очистить историю"):

            st.session_state.history.clear()

            st.rerun()

    else:
        st.info("История предсказаний пуста.")

# Вкладка 4. Сравнение моделей
with tab_compare:

    st.header("Сравнение моделей машинного обучения")

    default_params = {
        "Логистическая регрессия": {"C": 1.0},
        "k ближайших соседей": {"k": 5},
        "Случайный лес": {"n": 100, "depth": 5}
    }

    results = []

    for name in MODELS:

        compare_model = train_model(
            dataset,
            name,
            default_params[name],
            test_size,
            random_state
        )

        pred = compare_model.predict(X_test)

        results.append({
            "Модель": name,
            "Accuracy": accuracy_score(y_test, pred),
            "F1": f1_score(
                y_test,
                pred,
                average="macro",
                zero_division=0
            )
        })

    results_df = pd.DataFrame(results)

    # Таблица сравнения
    st.dataframe(
        results_df.round(3),
        hide_index=True
    )

    # Диаграмма сравнения
    fig = px.bar(
        results_df,
        x="Модель",
        y=["Accuracy", "F1"],
        barmode="group",
        title="Сравнение качества моделей",
        labels={
            "value": "Значение метрики",
            "variable": "Метрика"
        },
        text_auto=".3f"
    )

    fig.update_yaxes(range=[0, 1.1])

    st.plotly_chart(fig)

    # Определение лучшей модели
    best = results_df.loc[
        results_df["Accuracy"].idxmax()
    ]

    st.success(
        f"Лучшая модель по Accuracy: {best['Модель']}. "
        f"Точность: {best['Accuracy']:.3f}"
    )

        # Анализ влияния гиперпараметров
    st.divider()

    st.subheader("Влияние гиперпараметров на точность")

    if model_name == "Логистическая регрессия":

        param_name = "C"
        param_values = [0.01, 0.1, 1.0, 5.0, 10.0]

    elif model_name == "k ближайших соседей":

        param_name = "k"
        param_values = [1, 3, 5, 7, 10, 15, 25]

    else:

        param_name = "depth"
        param_values = [1, 3, 5, 10, 15, 20]

    analysis = []

    for value in param_values:

        experiment_params = params.copy()

        experiment_params[param_name] = value

        experiment_model = train_model(
            dataset,
            model_name,
            experiment_params,
            test_size,
            random_state
        )

        experiment_pred = experiment_model.predict(X_test)

        analysis.append({
            "Гиперпараметр": value,
            "Accuracy": accuracy_score(
                y_test,
                experiment_pred
            )
        })

    analysis_df = pd.DataFrame(analysis)

    st.dataframe(
        analysis_df.round(3),
        hide_index=True
    )

    fig = px.line(
        analysis_df,
        x="Гиперпараметр",
        y="Accuracy",
        markers=True,
        title=f"Влияние параметра {param_name} на Accuracy"
    )

    st.plotly_chart(fig)

    best_param = analysis_df.loc[
        analysis_df["Accuracy"].idxmax()
    ]

    st.caption(
        f"На наборе данных «{dataset}» модель "
        f"«{model_name}» среди проверенных значений "
        f"показала максимальную точность "
        f"{best_param['Accuracy']:.3f} "
        f"при {param_name} = "
        f"{best_param['Гиперпараметр']:g}."
    )

    # Вкладка 5. Кросс-валидация
with tab_cv:

    st.header("Кросс-валидация")

    st.write(
        "Оценка качества модели на пяти блоках данных."
    )

    cv_model = build_model(
        model_name,
        params,
        random_state
    )

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=random_state
    )

    scores = cross_val_score(
        cv_model,
        X,
        y,
        cv=cv,
        scoring="accuracy"
    )

    # Основные показатели
    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Средняя Accuracy",
        f"{scores.mean():.3f}"
    )

    c2.metric(
        "Стандартное отклонение",
        f"{scores.std():.3f}"
    )

    c3.metric(
        "Accuracy на тесте",
        f"{accuracy_score(y_test, y_pred):.3f}"
    )

    # Таблица результатов
    cv_df = pd.DataFrame({
        "Блок": [1, 2, 3, 4, 5],
        "Accuracy": scores
    })

    st.dataframe(
        cv_df.round(3),
        hide_index=True
    )

    # Диаграмма
    fig = px.bar(
        cv_df,
        x="Блок",
        y="Accuracy",
        title="Результаты кросс-валидации",
        text_auto=".3f",
        color="Accuracy",
        color_continuous_scale="Blues"
    )

    fig.update_yaxes(range=[0, 1.1])

    fig.add_hline(
        y=scores.mean(),
        line_dash="dash",
        annotation_text="Средняя Accuracy"
    )

    st.plotly_chart(fig)

    # Вывод
    st.caption(
        f"Средняя точность модели "
        f"«{model_name}» составляет "
        f"{scores.mean():.3f}. "
        f"Стандартное отклонение — "
        f"{scores.std():.3f}. "
        f"Точность на отдельной тестовой выборке — "
        f"{accuracy_score(y_test, y_pred):.3f}."
    )
    # Вкладка 6. Собственный CSV
with tab_csv:

    st.header("Обучение модели на собственных данных")

    # Демонстрационный файл
    demo = px.data.iris()

    st.download_button(
        "Скачать пример CSV",
        data=demo.to_csv(index=False),
        file_name="iris.csv",
        mime="text/csv"
    )

    uploaded = st.file_uploader(
        "Загрузите CSV-файл",
        type=["csv"]
    )

    if uploaded is not None:

        try:
            custom_df = pd.read_csv(uploaded)

            if custom_df.empty:
                st.warning("Файл не содержит данных.")

            elif len(custom_df.columns) < 2:
                st.warning("Необходимо минимум два столбца.")

            else:

                st.subheader("Загруженные данные")

                st.dataframe(custom_df, hide_index=True)

                c1, c2, c3 = st.columns(3)

                c1.metric("Строк", len(custom_df))
                c2.metric("Столбцов", len(custom_df.columns))
                c3.metric(
                    "Пропусков",
                    int(custom_df.isna().sum().sum())
                )

                # Выбор целевого столбца
                target = st.selectbox(
                    "Целевой столбец",
                    custom_df.columns,
                    key="csv_target"
                )

                available_features = [
                    col for col in custom_df.columns
                    if col != target
                ]

                # Выбор признаков
                features = st.multiselect(
                    "Выберите признаки",
                    available_features,
                    default=available_features,
                    key="csv_features"
                )

                if st.button("Обучить модель на CSV"):

                    if not features:
                        st.warning("Выберите хотя бы один признак.")

                    else:

                        # Удаление строк без целевого класса
                        clean_df = custom_df.dropna(
                            subset=[target]
                        )

                        X_custom = clean_df[features]
                        y_custom = clean_df[target].astype(str)

                        if y_custom.nunique() < 2:
                            st.error(
                                "Необходимо минимум два класса."
                            )

                        elif y_custom.value_counts().min() < 2:
                            st.error(
                                "Каждый класс должен содержать "
                                "минимум два объекта."
                            )

                        else:

                            # Числовые признаки
                            numeric = X_custom.select_dtypes(
                                include="number"
                            ).columns.tolist()

                            # Нечисловые признаки
                            categorical = [
                                col for col in features
                                if col not in numeric
                            ]

                            # Обработка числовых признаков
                            numeric_pipeline = make_pipeline(
                                SimpleImputer(strategy="median"),
                                StandardScaler()
                            )

                            # Обработка текстовых признаков
                            categorical_pipeline = make_pipeline(
                                SimpleImputer(
                                    strategy="most_frequent"
                                ),
                                OneHotEncoder(
                                    handle_unknown="ignore"
                                )
                            )

                            # Объединение обработчиков
                            preprocessor = ColumnTransformer([
                                (
                                    "numeric",
                                    numeric_pipeline,
                                    numeric
                                ),
                                (
                                    "categorical",
                                    categorical_pipeline,
                                    categorical
                                )
                            ])

                            # Создание классификатора
                            classifier = build_model(
                                model_name,
                                params,
                                random_state
                            )[-1]

                            custom_model = make_pipeline(
                                preprocessor,
                                classifier
                            )

                            # Разделение данных
                            X_tr, X_te, y_tr, y_te = split(
                                X_custom,
                                y_custom,
                                test_size,
                                random_state
                            )

                            if (
                                model_name == "k ближайших соседей"
                                and params["k"] > len(X_tr)
                            ):
                                st.error(
                                    "Количество соседей превышает "
                                    "размер обучающей выборки."
                                )

                            else:

                                # Обучение
                                custom_model.fit(X_tr, y_tr)

                                # Предсказание
                                custom_pred = custom_model.predict(
                                    X_te
                                )

                                st.success(
                                    "Модель успешно обучена!"
                                )

                                c1, c2 = st.columns(2)

                                c1.metric(
                                    "Accuracy",
                                    f"{accuracy_score(y_te, custom_pred):.3f}"
                                )

                                c2.metric(
                                    "F1-score",
                                    f"{f1_score(y_te, custom_pred, average='macro', zero_division=0):.3f}"
                                )

                                # Матрица ошибок
                                labels = custom_model.classes_

                                cm_custom = confusion_matrix(
                                    y_te,
                                    custom_pred,
                                    labels=labels
                                )

                                fig = px.imshow(
                                    cm_custom,
                                    text_auto=True,
                                    x=labels,
                                    y=labels,
                                    title="Матрица ошибок",
                                    color_continuous_scale="Blues",
                                    labels={
                                        "x": "Предсказанный класс",
                                        "y": "Истинный класс"
                                    }
                                )

                                st.plotly_chart(fig)

                                # Отчёт по классификации
                                custom_report = classification_report(
                                    y_te,
                                    custom_pred,
                                    output_dict=True,
                                    zero_division=0
                                )

                                st.dataframe(
                                    pd.DataFrame(
                                        custom_report
                                    ).T.round(3)
                                )

        except Exception as e:
            st.error(f"Ошибка обработки данных: {e}")

    else:
        st.info("Загрузите CSV-файл для начала работы.")

        # Вкладка 7. Сохранение модели
with tab_save:

    st.header("Сохранение обученной модели")

    st.write("Набор данных:", dataset)
    st.write("Модель:", model_name)
    st.write("Гиперпараметры:", params)
    st.write("Random state:", random_state)

    st.metric(
        "Accuracy",
        f"{accuracy_score(y_test, y_pred):.3f}"
    )

    # Сериализация модели
    model_bytes = pickle.dumps(model)

    st.download_button(
        label="Скачать обученную модель",
        data=model_bytes,
        file_name="trained_model.pkl",
        mime="application/octet-stream"
    )

    st.warning(
        "Не загружайте pickle-файлы из недоверенных "
        "источников. Они могут содержать вредоносный код."
    )