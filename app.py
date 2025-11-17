import streamlit as st
import pandas as pd
from pickle import load

st.title('Logistic Regression Model')
st.write('Passenger survived or not..?')

def get_input():
    fare = st.number_input('Fare')
    sex = st.sidebar.radio('Gender', ['Female', 'Male'])
    pclass = st.sidebar.selectbox('Pclass', [0 ,1, 2])
    age = st.sidebar.slider('Age', min_value=18, max_value=100)
    sibsp = st.selectbox('SibSp', [0, 1, 2, 3, 4, 5, 8])
    parch = st.selectbox('Parch', [0, 1, 2, 3, 4, 5, 6])

    # Convert sex to numerical value
    sex_num = 1 if sex == 'Male' else 0

    # Create a DataFrame with the input
    data = pd.DataFrame({
        'Pclass': [pclass],
        'Sex': [sex_num],
        'Age': [age],
        'SibSp': [sibsp],
        'Parch': [parch],
        'Fare': [fare]
    })

    return data, fare, sex, pclass, age, sibsp, parch

# Load your trained model
loaded_model = load(open('clf.pkl', 'rb'))

# Get user input
features, fare, sex, pclass, age, sibsp, parch = get_input()

# Make prediction when Submit button is pressed
if st.sidebar.button('Submit'):
    st.write("Inputs:")
    st.write(f"Fare: {fare}, Sex: {sex}, Pclass: {pclass}, Age: {age}, SibSp: {sibsp}, Parch: {parch}")

    # Predict using the model
    res = loaded_model.predict(features)

    if res[0] == 1:
        st.success('✅ Yes, this passenger survived.')
    else:
        st.error('❌ No, this passenger did not survive.')
