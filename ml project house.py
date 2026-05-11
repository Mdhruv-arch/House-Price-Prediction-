import pandas as pd
import numpy as np
import matplotlib.pyplot as plt 
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

df = pd.read_csv("C:\\Users\\manda\\Downloads\\house\\house_prices_practice.csv") 
print(df.head(3))

print(df.isnull().sum())

df = df.dropna()

x = df[["GrLivArea", "BedroomAbvGr", "FullBath", "GarageCars"]]
y = df["SalePrice"]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2,random_state=50)
model = LinearRegression()

model.fit(x_train, y_train)\

prediction = model.predict(x_test)
print(model.score(x_test, y_test))

new_house = [[2000, 3, 2, 2]]

price = model.predict(new_house)

print(price)

plt.scatter(df["GrLivArea"], df["SalePrice"])
plt.xlabel("Living Area")
plt.ylabel("Price")
plt.title("House Price vs Living Area")
plt.show()

import pickle

pickle.dump(model, open("house_model.pkl", "wb"))

model = pickle.load(open("house_model.pkl", "rb"))

import streamlit as st
import pickle
import numpy as np

model = pickle.load(open("house_model.pkl", "rb"))

st.title("House Price Prediction")

area = st.number_input("GrLivArea")
bedrooms = st.number_input("BedroomAbvGr")
full_bath = st.number_input("FullBath")
garage = st.number_input("GarageCars")

if st.button("Predict"):

    prediction = model.predict(
        [[area, bedrooms, full_bath , garage]]
    )

    st.write(f"Price: ₹ {prediction[0]}")