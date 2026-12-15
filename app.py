import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Car Price Predictor", layout="wide")
st.title("Car Price Predictor")

@st.cache_resource
def load_model():
    return joblib.load("model.pkl")

@st.cache_data
def load_data():
    return pd.read_csv("sample.csv")

model = load_model()
df = load_data()

num_cols = ['year', 'km_driven', 'mileage', 'engine', 'max_power', 'seats']

tab1, tab2, tab3 = st.tabs(["EDA", "Prediction", "Model weights"])

with tab1:
    col1, col2 = st.columns(2)

    with col1:
        fig, ax = plt.subplots()
        sns.histplot(df['selling_price'], kde=True, ax=ax)
        st.pyplot(fig)

    with col2:
        fig, ax = plt.subplots()
        sns.scatterplot(data=df, x='max_power', y='selling_price',
                        hue='year', palette='viridis', alpha=0.5, ax=ax)
        st.pyplot(fig)

    corr = df[num_cols + ['selling_price']].corr()
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0, ax=ax)
    st.pyplot(fig)

    col3, col4 = st.columns(2)
    with col3:
        fig, ax = plt.subplots()
        sns.boxplot(data=df, x='fuel', y='selling_price', ax=ax)
        st.pyplot(fig)
    with col4:
        fig, ax = plt.subplots()
        sns.boxplot(data=df, x='transmission', y='selling_price', ax=ax)
        st.pyplot(fig)

with tab2:
    mode = st.radio("Input method:", ["Manual", "Upload CSV"])

    if mode == "Manual":
        col1, col2 = st.columns(2)
        with col1:
            year = st.number_input("Year", 1980, 2024, 2015)
            km_driven = st.number_input("Km driven", 0, 1_000_000, 60_000, step=1000)
            mileage = st.number_input("Mileage, kmpl", 0.0, 50.0, 19.0, step=0.1)
        with col2:
            engine = st.number_input("Engine, CC", 500, 5000, 1200, step=50)
            max_power = st.number_input("Max power, bhp", 30.0, 500.0, 85.0, step=1.0)
            seats = st.selectbox("Seats", [2, 4, 5, 6, 7, 8, 9, 10, 14], index=2)

        if st.button("Predict"):
            X = pd.DataFrame([{
                'year': year, 'km_driven': km_driven, 'mileage': mileage,
                'engine': engine, 'max_power': max_power, 'seats': seats
            }])
            st.metric("Estimated price", f"{model.predict(X)[0]:,.0f}")

    else:
        uploaded = st.file_uploader("CSV file", type=['csv'])
        if uploaded is not None:
            X_new = pd.read_csv(uploaded)
            missing = [c for c in num_cols if c not in X_new.columns]
            if missing:
                st.error(f"Missing columns: {missing}")
            else:
                X_new['predicted_price'] = model.predict(X_new[num_cols])
                st.dataframe(X_new)
                st.download_button("Download predictions",
                                   X_new.to_csv(index=False).encode('utf-8'),
                                   "predictions.csv", "text/csv")

with tab3:
    est = model.named_steps['model']
    coefs = pd.Series(est.coef_, index=num_cols).sort_values(key=abs, ascending=False)

    fig, ax = plt.subplots(figsize=(8, 4))
    coefs.plot(kind='barh', ax=ax,
               color=['#2a9d8f' if c > 0 else '#e76f51' for c in coefs])
    ax.set_title('Model coefficients')
    st.pyplot(fig)

    st.dataframe(coefs.to_frame('coefficient'))
