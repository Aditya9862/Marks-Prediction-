import streamlit as st
import pickle

with open ("marks_model.pkl","rb") as file:
    model = pickle.load(file)

st.title("Student Marks Prediction")
st.write("Predict marks based on studey hours")

hours = st.number_input("Enter study hours:", min_value=0.0, max_value=24.0, step=0.5)

if st.button("Predict Marks"):
    prediction = model.predict([[hours]])
    st.success(f"Predictred Marks for {hours} hours = {prediction[0]: .2f}")