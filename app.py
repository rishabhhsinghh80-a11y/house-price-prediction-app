import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression

st.title("🏠 House Price Prediction App")

# Load data
data = pd.read_csv("data.csv")

# Convert city into numbers (ML trick)
data = pd.get_dummies(data, columns=["city"])

X = data.drop("price", axis=1)
y = data["price"]

model = LinearRegression()
model.fit(X, y)

st.header("Enter house details")

user_input = []

for col in X.columns:
    val = st.number_input(col, value=0.0)
    user_input.append(val)

if st.button("Predict Price"):
    prediction = model.predict([user_input])
    st.success(f"Estimated House Price: ₹ {prediction[0]:,.0f}")
