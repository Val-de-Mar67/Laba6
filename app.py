# -*- coding: utf-8 -*-
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

NUM_FEATURES = ['quantity', 'arrived', 'availability', 'consumpt',
                'price', 'sum', 'total', 'sum1']
CAT_FEATURES = ['Name', 'unit', 'supplier', 'place']
TARGET       = 'Group'

# ---------- 1. Обучение (один раз, кешируется) ----------
@st.cache_resource(show_spinner="Обучаем модель…")
def train_model():
    df = pd.read_excel('Tovar_1.xlsx')

    # Убираем идентификаторы и служебные колонки
    df = df.drop(columns=['N', 'article', 'Invoice'])

    # Заполняем пропуски в категориальных, чтобы не терять строки
    df['supplier'] = df['supplier'].fillna('unknown')
    df['Name']     = df['Name'].fillna('unknown')

    # Убираем строки с оставшимися NaN и дубликаты
    df = df.dropna().drop_duplicates()

    # Убираем константные признаки
    for c in list(df.columns):
        if df[c].nunique() <= 1:
            df = df.drop(columns=[c])

    X = df[NUM_FEATURES + CAT_FEATURES]
    y = df[TARGET]

    # Stratified split (fallback, если в каком-то классе слишком мало объектов)
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y)
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42)

    preprocessor = ColumnTransformer([
        ('num', StandardScaler(),                          NUM_FEATURES),
        ('cat', OneHotEncoder(handle_unknown='ignore'),    CAT_FEATURES),
    ])

    model = Pipeline([
        ('prep', preprocessor),
        ('clf',  KNeighborsClassifier(
            n_neighbors=5,
                    )),
    ])
    model.fit(X_train, y_train)

    acc = accuracy_score(y_test, model.predict(X_test))

    # Сохраняем списки допустимых значений для формы
    options = {c: sorted(df[c].dropna().unique().tolist()) for c in CAT_FEATURES}
    class_dist = y.value_counts().to_dict()

    return model, options, acc, class_dist


# ---------- 2. UI ----------
model, options, accuracy, class_dist = train_model()

st.set_page_config(page_title="Классификация товаров", page_icon="📦")
st.title("📦 Классификация товаров по группе")
st.caption(f"Модель: RandomForest · Точность на тестовой выборке: **{accuracy:.1%}**")

with st.expander("ℹ️ Распределение классов в обучающей выборке"):
    st.json(class_dist)

with st.form("predict_form"):
    st.subheader("Числовые признаки")
    c1, c2 = st.columns(2)
    with c1:
        quantity     = st.number_input("quantity — количество", value=10.0, min_value=0.0, step=1.0)
        arrived      = st.number_input("arrived — приход",       value=20.0, min_value=0.0, step=1.0)
        availability = st.number_input("availability — наличие", value=30.0, min_value=0.0, step=1.0)
    with c2:
        consumpt     = st.number_input("consumpt — расход",      value=5.0,  min_value=0.0, step=1.0)
        price        = st.number_input("price — цена",           value=100.0, min_value=0.0, step=0.01)
        total        = st.number_input("total — итоговое кол-во", value=10.0, min_value=0.0, step=1.0)

    st.subheader("Категориальные признаки")
    c3, c4 = st.columns(2)
    with c3:
        name     = st.selectbox("Name — наименование", options["Name"])
        supplier = st.selectbox("supplier — поставщик", options["supplier"])
    with c4:
        unit  = st.selectbox("unit — единица измерения", options["unit"])
        place = st.selectbox("place — место хранения",   options["place"])

    submitted = st.form_submit_button("🔮 Предсказать группу")


# ---------- 3. Предсказание ----------
if submitted:
    # Производные признаки считаем сами — так они всегда согласованы
    sum_val  = availability * price
    sum1_val = total * price

    X_new = pd.DataFrame([{
        'quantity': quantity, 'arrived': arrived, 'availability': availability,
        'consumpt': consumpt, 'price': price,
        'sum': sum_val, 'total': total, 'sum1': sum1_val,
        'Name': name, 'unit': unit, 'supplier': supplier, 'place': place,
    }])

    pred  = model.predict(X_new)[0]
    proba = model.predict_proba(X_new)[0]
    classes = model.classes_

    st.success(f"### Предсказанная группа: **{pred}**")
    st.caption(f"sum = availability × price = {sum_val:.2f} · "
               f"sum1 = total × price = {sum1_val:.2f}")

    proba_df = (pd.DataFrame({'Группа': classes, 'Вероятность': proba})
                .sort_values('Вероятность', ascending=False)
                .reset_index(drop=True))
    proba_df['Вероятность, %'] = (proba_df['Вероятность'] * 100).round(1)

    st.subheader("Вероятности классов")
    st.dataframe(proba_df[['Группа', 'Вероятность, %']], hide_index=True, use_container_width=True)
    st.bar_chart(proba_df.set_index('Группа')['Вероятность'])