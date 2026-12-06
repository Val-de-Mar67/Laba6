# -*- coding: utf-8 -*-
import streamlit as st

st.set_page_config(page_title="Классификация товаров (KNN)", page_icon="📦", layout="wide")

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

NUM_FEATURES = ['quantity', 'arrived', 'availability', 'consumpt',
                'price', 'sum', 'total', 'sum1']
CAT_FEATURES = ['unit', 'supplier', 'place']   # Name убран намеренно (см. п.2 выше)
OPTIONAL_CAT = ['Name']                        # можно вернуть чекбоксом
TARGET       = 'Group'
ID_COLS      = ['N', 'article', 'Invoice', 'Unnamed: 0']


def _normalize_columns(df):
    df.columns = [str(c).replace('\n', ' ').strip() for c in df.columns]
    return df


def _build_pipeline(n_neighbors: int, use_name: bool) -> Pipeline:
    cat = CAT_FEATURES + (OPTIONAL_CAT if use_name else [])
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), NUM_FEATURES),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat),
    ])
    return Pipeline([
        ('prep', preprocessor),
        # weights='distance' — аналог class_weight для KNN
        ('clf', KNeighborsClassifier(n_neighbors=n_neighbors, weights='distance')),
    ])


@st.cache_data(show_spinner=False)
def load_data():
    df = pd.read_excel('Tovar_1.xlsx')
    df = _normalize_columns(df)

    df = df.drop(columns=[c for c in ID_COLS if c in df.columns])

    if TARGET not in df.columns:
        for c in df.columns:
            if str(c).lower() == TARGET.lower():
                df = df.rename(columns={c: TARGET})
                break

    required = NUM_FEATURES + CAT_FEATURES + OPTIONAL_CAT + [TARGET]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(
            f"В файле не найдены колонки: {missing}.\n"
            f"Найденные колонки: {list(df.columns)}"
        )

    for c in NUM_FEATURES:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    for c in CAT_FEATURES + OPTIONAL_CAT:
        df[c] = df[c].fillna('unknown').astype(str)

    df = df.dropna(subset=NUM_FEATURES + [TARGET]).drop_duplicates()
    return df


@st.cache_resource(show_spinner="Обучаем KNN…")
def train_knn(n_neighbors: int, use_name: bool):
    df = load_data()

    X = df[NUM_FEATURES + CAT_FEATURES + (OPTIONAL_CAT if use_name else [])]
    y = df[TARGET]

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y)
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42)

    pipe = _build_pipeline(n_neighbors, use_name)
    pipe.fit(X_train, y_train)

    acc = accuracy_score(y_test, pipe.predict(X_test))
    options = {c: sorted(df[c].astype(str).unique().tolist())
               for c in CAT_FEATURES + OPTIONAL_CAT}
    class_dist = y.value_counts().to_dict()
    return pipe, options, acc, class_dist, list(df.columns)


# ---------- UI ----------
st.title("📦 Классификация товаров по группе (KNN)")

with st.sidebar:
    st.header("⚙️ Параметры KNN")
    n_neighbors = st.slider("n_neighbors — число соседей", 1, 25, 5, 1)
    use_name    = st.checkbox("Использовать `Name` как признак",
                              value=False,
                              help="Много уникальных наименований — снижает качество KNN")
    st.caption("Модель переобучается при изменении параметров.")

try:
    model, options, accuracy, class_dist, detected_cols = train_knn(n_neighbors, use_name)
except Exception as e:
    st.error(f"❌ Не удалось обучить модель: {e}")
    st.stop()

st.caption(f"KNN (n_neighbors={n_neighbors}, weights='distance') · "
           f"Точность на тестовой выборке: **{accuracy:.1%}**")

with st.expander("🔧 Диагностика"):
    st.write("**Колонки:**", detected_cols)
    st.write("**Распределение классов:**", class_dist)
    st.write("**Используемые признаки:**",
             NUM_FEATURES + CAT_FEATURES + (OPTIONAL_CAT if use_name else []))

with st.form("predict_form"):
    st.subheader("Числовые признаки")
    c1, c2 = st.columns(2)
    with c1:
        quantity     = st.number_input("quantity — количество", value=10.0, min_value=0.0, step=1.0)
        arrived      = st.number_input("arrived — приход",      value=20.0, min_value=0.0, step=1.0)
        availability = st.number_input("availability — наличие", value=30.0, min_value=0.0, step=1.0)
    with c2:
        consumpt = st.number_input("consumpt — расход",       value=5.0,   min_value=0.0, step=1.0)
        price    = st.number_input("price — цена",            value=100.0, min_value=0.0, step=0.01)
        total    = st.number_input("total — итоговое кол-во", value=10.0,  min_value=0.0, step=1.0)

    st.subheader("Категориальные признаки")
    c3, c4 = st.columns(2)
    with c3:
        unit     = st.selectbox("unit — единица измерения", options["unit"])
        supplier = st.selectbox("supplier — поставщик",     options["supplier"])
    with c4:
        place = st.selectbox("place — место хранения", options["place"])
        name  = st.selectbox("Name — наименование", options["Name"]) if use_name else "unknown"

    submitted = st.form_submit_button("🔮 Предсказать группу")


if submitted:
    sum_val  = availability * price
    sum1_val = total * price

    row = {
        'quantity': quantity, 'arrived': arrived, 'availability': availability,
        'consumpt': consumpt, 'price': price,
        'sum': sum_val, 'total': total, 'sum1': sum1_val,
        'unit': unit, 'supplier': supplier, 'place': place,
    }
    if use_name:
        row['Name'] = name
    X_new = pd.DataFrame([row])

    pred    = model.predict(X_new)[0]
    proba   = model.predict_proba(X_new)[0]
    classes = model.classes_

    st.success(f"### Предсказанная группа: **{pred}**")
    st.caption(f"sum = availability × price = {sum_val:.2f} · "
               f"sum1 = total × price = {sum1_val:.2f}")

    proba_df = (pd.DataFrame({'Группа': classes, 'Вероятность': proba})
                .sort_values('Вероятность', ascending=False)
                .reset_index(drop=True))
    proba_df['Вероятность, %'] = (proba_df['Вероятность'] * 100).round(1)

    st.subheader("Вероятности классов")
    st.dataframe(proba_df[['Группа', 'Вероятность, %']],
                 hide_index=True, use_container_width=True)
    st.bar_chart(proba_df.set_index('Группа')['Вероятность'])