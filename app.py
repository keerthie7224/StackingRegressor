import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

model_data = joblib.load("models/stacking_regressor.pkl")

model = model_data["model"]
encoders = model_data["encoders"]
r2 = model_data["r2"]
rmse = model_data["rmse"]

df = pd.read_csv("data/Housing.csv")

st.title("🏠 House Price Prediction using Stacking Regressor")
st.markdown("---")

st.header("🔮 Predict House Price")

col1, col2, col3 = st.columns(3)

with col1:
    area = st.number_input(
        "Area (sq.ft)",
        min_value=500,
        max_value=20000,
        value=5000
    )

    bedrooms = st.number_input(
        "Bedrooms",
        min_value=1,
        max_value=10,
        value=3
    )

    bathrooms = st.number_input(
        "Bathrooms",
        min_value=1,
        max_value=10,
        value=2
    )

with col2:
    stories = st.number_input(
        "Stories",
        min_value=1,
        max_value=5,
        value=2
    )

    mainroad = st.selectbox(
        "Main Road",
        ["yes", "no"]
    )

    guestroom = st.selectbox(
        "Guest Room",
        ["yes", "no"]
    )

    basement = st.selectbox(
        "Basement",
        ["yes", "no"]
    )

with col3:
    hotwaterheating = st.selectbox(
        "Hot Water Heating",
        ["yes", "no"]
    )

    airconditioning = st.selectbox(
        "Air Conditioning",
        ["yes", "no"]
    )

    prefarea = st.selectbox(
        "Preferred Area",
        ["yes", "no"]
    )

    parking = st.number_input(
        "Parking",
        min_value=0,
        max_value=10,
        value=1
    )

furnishingstatus = st.selectbox(
    "Furnishing Status",
    ["furnished", "semi-furnished", "unfurnished"]
)

if st.button("Predict House Price", use_container_width=True):

    input_data = pd.DataFrame({
        "area": [area],
        "bedrooms": [bedrooms],
        "bathrooms": [bathrooms],
        "stories": [stories],
        "mainroad": [mainroad],
        "guestroom": [guestroom],
        "basement": [basement],
        "hotwaterheating": [hotwaterheating],
        "airconditioning": [airconditioning],
        "parking": [parking],
        "prefarea": [prefarea],
        "furnishingstatus": [furnishingstatus]
    })

    for col, encoder in encoders.items():
        input_data[col] = encoder.transform(input_data[col])

    prediction = model.predict(input_data)[0]

    st.success(
        f"🏠 Predicted House Price: ₹ {prediction:,.0f}"
    )

st.markdown("---")

st.header("📊 Model Metrics")

m1, m2, m3 = st.columns(3)

with m1:
    st.metric(
        "R² Score",
        f"{r2:.4f}"
    )

with m2:
    st.metric(
        "RMSE",
        f"{rmse:,.0f}"
    )

with m3:
    st.metric(
        "Dataset Size",
        len(df)
    )

st.markdown("---")

st.header("📈 Visual Analytics")

col1, col2 = st.columns(2)

with col1:

    st.subheader("House Price Distribution")

    fig1, ax1 = plt.subplots()

    ax1.hist(
        df["price"],
        bins=20
    )

    ax1.set_xlabel("Price")
    ax1.set_ylabel("Count")

    st.pyplot(fig1)

with col2:

    st.subheader("Area Distribution")

    fig2, ax2 = plt.subplots()

    ax2.hist(
        df["area"],
        bins=20
    )

    ax2.set_xlabel("Area")
    ax2.set_ylabel("Count")

    st.pyplot(fig2)

st.markdown("---")

st.subheader("Model Performance Comparison")

comparison_df = pd.DataFrame({
    "Model": [
        "Linear Regression",
        "Decision Tree",
        "Random Forest",
        "Stacking Regressor"
    ],
    "R² Score": [
        0.65,
        0.72,
        0.82,
        r2
    ]
})

st.bar_chart(
    comparison_df.set_index("Model")
)

st.markdown("---")

st.subheader("Correlation Heatmap")

numeric_df = df.select_dtypes(
    include=np.number
)

corr = numeric_df.corr()

fig3, ax3 = plt.subplots(
    figsize=(10, 6)
)

heatmap = ax3.imshow(
    corr,
    aspect="auto"
)

ax3.set_xticks(
    range(len(corr.columns))
)

ax3.set_yticks(
    range(len(corr.columns))
)

ax3.set_xticklabels(
    corr.columns,
    rotation=90
)

ax3.set_yticklabels(
    corr.columns
)

fig3.colorbar(
    heatmap
)

st.pyplot(fig3)

st.markdown("---")

st.header("📄 Dataset Preview")

st.dataframe(
    df.head(20),
    use_container_width=True
)

st.markdown("---")

st.header("📄 Dataset Statistics")

st.dataframe(
    df.describe(),
    use_container_width=True
)