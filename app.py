import streamlit as st
import pandas as pd
import pickle
import numpy as np

# ----------------------
# 1. Load Saved Model
# ----------------------
@st.cache_resource
def load_model():
    try:
        with open('model.pkl', 'rb') as file:
            model = pickle.load(file)
        return model
    except FileNotFoundError:
        st.error("Model file 'model.pkl' not found. Please place it in the same directory.")
        return None
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

model = load_model()

# ----------------------
# 2. Page Config
# ----------------------
st.set_page_config(
    page_title="🚢 Titanic Survival Prediction",
    page_icon="🚢",
    layout="centered"
)

# Header Styling
st.markdown(
    """
    <h1 style='text-align:center; margin-bottom:0;'>🚢 Titanic Survival Prediction</h1>
    <p style='text-align:center; font-size:18px; opacity:0.8;'>
        Enter passenger details to estimate survival probability using your trained XGBoost model.
    </p>
    """,
    unsafe_allow_html=True
)

st.write("")  # space

# ----------------------
# 3. UI Card Container
# ----------------------
st.markdown(
    """
    <div style="padding: 1.5rem; border-radius: 20px; 
                background-color: #ffffff10; 
                backdrop-filter: blur(6px);
                border: 1px solid #ffffff30;">
    """,
    unsafe_allow_html=True
)

# ----------------------
# 4. Input Form
# ----------------------
if model:
    with st.form("prediction_form"):
        st.markdown(
            "<h3 style='text-align:center;'>Passenger Information</h3>",
            unsafe_allow_html=True,
        )

        col1, col2 = st.columns(2)

        with col1:
            pclass = st.selectbox(
                "Passenger Class", 
                options=[1, 2, 3], 
                format_func=lambda x: f"{x}st Class" if x == 1 else (f"{x}nd Class" if x==2 else f"{x}rd Class")
            )
            sex = st.selectbox("Sex", options=['male', 'female'])
            age = st.slider("Age", 0, 100, 30, 1)
            sibsp = st.number_input("Siblings/Spouses Aboard", 0, 10, 0)

        with col2:
            parch = st.number_input("Parents/Children Aboard", 0, 10, 0)
            fare = st.number_input("Fare Paid ($)", 0.0, 600.0, 50.0, step=1.0)
            embarked = st.selectbox(
                "Port of Embarkation",
                options=['S', 'C', 'Q'],
                format_func=lambda x: {'S':'Southampton', 'C':'Cherbourg', 'Q':'Queenstown'}[x]
            )

        st.write("")
        submitted = st.form_submit_button(
            "🚀 Predict Survival",
            use_container_width=True
        )

    # ----------------------
    # 5. Prediction Logic
    # ----------------------
    if submitted:
        input_data = pd.DataFrame({
            'pclass': [pclass],
            'sex': [sex],
            'age': [age],
            'sibsp': [sibsp],
            'parch': [parch],
            'fare': [fare],
            'embarked': [embarked]
        })

        st.markdown("<h3 style='text-align:center;'>Prediction Result</h3>", unsafe_allow_html=True)

        with st.spinner("Analyzing..."):
            try:
                prediction = model.predict(input_data)
                prediction_proba = model.predict_proba(input_data)

                prob_survived = prediction_proba[0][1]
                prob_not_survived = prediction_proba[0][0]

                # Result Card
                if prediction[0] == 1:
                    st.success(
                        f"### 🟢 SURVIVED\n**Probability: {prob_survived:.1%}**",
                        icon="🌟"
                    )
                    st.balloons()
                else:
                    st.error(
                        f"### 🔴 DID NOT SURVIVE\n**Probability: {prob_not_survived:.1%}**",
                        icon="⚠️"
                    )

                st.write("---")
                st.info(
                    f"**Survived:** {prob_survived:.1%}  \n"
                    f"**Did Not Survive:** {prob_not_survived:.1%}"
                )

            except Exception as e:
                st.error(f"An error occurred during prediction: {e}")

else:
    st.warning("Model could not be loaded. Please ensure 'model.pkl' is present.")

# Close UI card container
st.markdown("</div>", unsafe_allow_html=True)
