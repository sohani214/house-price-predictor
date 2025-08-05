import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.impute import SimpleImputer

# Set page configuration
st.set_page_config(page_title="Housing Price Predictor", layout="centered")

# ✅ Custom CSS: background image, floating form, no autofill bar, no Streamlit header
st.markdown(
    """
    <style>
    .stApp {
        background-image: url("https://www.shutterstock.com/image-photo/house-on-stack-coin-growth-260nw-2478703439.jpg");
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
    }

    .main-card {
        background-color: rgba(255, 255, 255, 0.88);
        padding: 3rem;
        border-radius: 1rem;
        max-width: 700px;
        margin: 3rem auto;
        box-shadow: 0 4px 20px rgba(0,0,0,0.2);
    }

    h1, h2, h3, h4 {
        color: #111;
        text-align: center;
    }

    label, .stNumberInput label {
        font-weight: 600;
        font-size: 1.05rem;
        color: black;
    }

    .stNumberInput input {
        background-color: white !important;
        color: black !important;
        border-radius: 5px !important;
        border: 1px solid #ccc !important;
    }

    /* ✅ Remove autofill background (white rectangle) */
    input {
        autocomplete: off !important;
        -webkit-autofill: off !important;
    }
    input::-webkit-autofill {
        box-shadow: 0 0 0 1000px white inset !important;
        -webkit-text-fill-color: black !important;
        transition: background-color 9999s ease-in-out 0s;
    }

    .stButton>button {
        background-color: #FFD700;
        color: black;
        border-radius: 10px;
        font-weight: bold;
        height: 3em;
        width: 100%;
        font-size: 1.1rem;
    }

    /* ✅ Hide Streamlit system UI */
    header, footer, [data-testid="stToolbar"] {
        visibility: hidden;
        height: 0;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# 🏠 Floating form
with st.container():
    st.markdown('<div class="main-card">', unsafe_allow_html=True)

    st.title("🏠 Housing Price Predictor")
    st.subheader("Enter House Details")

    # Load dataset
    @st.cache_data
    def load_data():
        return pd.read_csv("Housingdata.csv")

    housing = load_data()

    # Prepare features and target
    X = housing.drop("MEDV", axis=1)
    y = housing["MEDV"]

    # Handle missing values
    imputer = SimpleImputer(strategy="median")
    X_imputed = imputer.fit_transform(X)
    X = pd.DataFrame(X_imputed, columns=X.columns)

    # Train model
    model = LinearRegression()
    model.fit(X, y)

    # User input fields
    user_input = []
    for col in X.columns:
        val = st.number_input(f"{col}", value=float(X[col].mean()), step=1.0)
        user_input.append(val)

    # Prediction button
    if st.button("Predict Price"):
        input_df = pd.DataFrame([user_input], columns=X.columns)
        prediction = model.predict(input_df)[0]
        st.success(f"🏷️ Predicted House Price: **${prediction:.2f}**")

    st.markdown('</div>', unsafe_allow_html=True)
