# -*- coding: utf-8 -*-
import streamlit as st

st.set_page_config(page_title="Классификация товаров", layout="wide")

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.neighbors import KNeighborsClassifier

NUM_FEATURES = ['quantity', 'arrived', 'availability', 'consumpt',
                'price', 'sum', 'total', 'sum1']
CAT_FEATURES = ['unit', 'supplier', 'place']
TARGET       = 'Group'
ID_COLS      = ['N', 'article', 'Invoice', 'Unnamed: 0']

# Фиксированные параметры KNN (были в сайдбаре)
N_NEIGHBORS = 5
USE_NAME    = False


def _normalize_columns(df):
    df.columns = [str(c).replace('\n', ' ').strip() for c in df.columns]
    return df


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

    required = NUM_FEATURES + CAT_FEATURES + [TARGET]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(
            f"В файле не найдены колонки: {missing}.\n"
            f"Найденные колонки: {list(df.columns)}"
        )

    for c in NUM_FEATURES:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    for c in CAT_FEATURES:
        df[c] = df[c].fillna('unknown').astype(str)

    df = df.dropna(subset=NUM_FEATURES + [TARGET]).drop_duplicates()
    return df


@st.cache_resource(show_spinner="Обучаем модель…")
def train_knn():
    df = load_data()

    X = df[NUM_FEATURES + CAT_FEATURES]
    y = df[TARGET]

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y)
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42)

    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), NUM_FEATURES),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CAT_FEATURES),
    ])
    pipe = Pipeline([
        ('prep', preprocessor),
        ('clf', KNeighborsClassifier(n_neighbors=N_NEIGHBORS, weights='distance')),
    ])
    pipe.fit(X_train, y_train)

    options = {c: sorted(df[c].astype(str).unique().tolist()) for c in CAT_FEATURES}
    return pipe, options


st.title("Классификация товаров по группе")

try:
    model, options = train_knn()
except Exception as e:
    st.error(f"Не удалось обучить модель: {e}")
    st.stop()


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

    submitted = st.form_submit_button("Предсказать группу")


if submitted:
    sum_val  = availability * price
    sum1_val = total * price

    X_new = pd.DataFrame([{
        'quantity': quantity, 'arrived': arrived, 'availability': availability,
        'consumpt': consumpt, 'price': price,
        'sum': sum_val, 'total': total, 'sum1': sum1_val,
        'unit': unit, 'supplier': supplier, 'place': place,
    }])

    pred    = model.predict(X_new)[0]
    proba   = model.predict_proba(X_new)[0]
    classes = model.classes_

    st.success(f"Предсказанная группа: {pred}")

    proba_df = (pd.DataFrame({'Группа': classes, 'Вероятность, %': (proba * 100).round(1)})
                .sort_values('Вероятность, %', ascending=False)
                .reset_index(drop=True))

    st.subheader("Вероятности классов")
    st.dataframe(proba_df, hide_index=True, use_container_width=True)