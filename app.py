# order of Index(['Age', 'Gender', 'MonthlyCharges', 'Tenure'], dtype='object')
# model is exported as model.pkl

import streamlit as st
import joblib
import numpy as np

model=joblib.load("model.pkl")
scaler=joblib.load("sacle.pkl")

st.title("Churn Prediction app")

st.divider()
st.write("Please enter the values and hit the predict button for getting the predictons.")

st.divider()

age=st.number_input("Enter the age",min_value=10,max_value=100,value=30)

tenure=st.number_input("Enter the Tenure",min_value=0,max_value=130,value=30)

monthlycharge=st.number_input("Enter the monthly charge",min_value=30,max_value=150)


gender=st.selectbox("Select your Gender",['Male','Female'])

predictbutton=st.button("Predict")

st.divider()
if predictbutton:

    gender_selected=1 if gender =="Male" else 0

    x=[age,gender_selected,tenure,monthlycharge]

    x1=np.array(x)
    x_array=scaler.transform([x1])

    prediction=model.predict(x_array)[0]

    predicted="Yes" if prediction==1 else "No"

    st.balloons()

    st.success(f'Predicted:{predicted}')


else:
    st.write("Please Enter the values to predict")
