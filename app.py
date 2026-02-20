import streamlit as st
import pickle
import numpy as np

# Load both the model AND the scaler
model = pickle.load(open('model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb')) # Load the new scaler.pkl

st.title("Student Placement Predictor")

cgpa = st.number_input("CGPA", min_value=0.0, max_value=10.0, value=7.0)
iq = st.number_input("IQ Score", min_value=0, max_value=250, value=100)

if st.button("Predict"):
    # 1. Arrange input in a 2D array [cgpa, iq]
    query = np.array([[cgpa, iq]])
    
    # 2. TRANSFORM the input using the loaded scaler
    query_transformed = scaler.transform(query)
    
    # 3. Predict using the scaled data
    prediction = model.predict(query_transformed)
    
    if prediction[0] == 1:
        st.success("Placed!")
    else:
        st.error("Not Placed")