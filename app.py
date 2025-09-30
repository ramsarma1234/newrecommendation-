import streamlit as st
import pandas as pd
import joblib

# Load the trained model
model = joblib.load('best_crop_recommendation_model.pkl')

st.title("Crop Recommendation App")

st.write("Enter the following parameters to get a crop recommendation:")

# Create input fields for the features
N = st.number_input("Nitrogen (N)", min_value=0.0, max_value=140.0, value=90.0)
P = st.number_input("Phosphorus (P)", min_value=0.0, max_value=145.0, value=42.0)
K = st.number_input("Potassium (K)", min_value=0.0, max_value=205.0, value=43.0)
temperature = st.number_input("Temperature (°C)", min_value=0.0, max_value=45.0, value=25.0)
humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=60.0)
ph = st.number_input("pH", min_value=0.0, max_value=14.0, value=6.0)
rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=300.0, value=100.0)


if st.button("Get Recommendation"):
    # Create a DataFrame from the input values
    new_data = pd.DataFrame({
        'N': [N],
        'P': [P],
        'K': [K],
        'temperature': [temperature],
        'humidity': [humidity],
        'ph': [ph],
        'rainfall': [rainfall]
    })

    # Make a prediction
    predicted_label = model.predict(new_data)

    st.success(f"The recommended crop is: {predicted_label[0]}")
