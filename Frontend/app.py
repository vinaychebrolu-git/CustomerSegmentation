import streamlit as st
import requests
import matplotlib.pyplot as plt
import pandas as pd

st.title("KFC Customer Clustering")

if st.button("Run Clustering"):
    st.write("Clustering algorithm is running...")

    response = requests.get("http://localhost:5000/predict")
    result = response.json()

    fig, ax = plt.subplots()
    labels = result['labels']
    count = result['count']
    ax.pie(count, labels=labels, autopct='%1.1f%%')
    st.pyplot(fig)

    st.write("Clustering completed!")
    # st.write("Loyal Customers:")
    # st.json(result['loyal_customers'])
    # st.write("Occasional Customers:")
    # st.json(result['occasional_customers'])

    loyal = pd.DataFrame(result['loyal_customers'])
    occasional = pd.DataFrame(result['occasional_customers'])
    st.write("Loyal Customers Data:")
    st.table(loyal)
    st.write("Occasional Customers Data:")
    st.table(occasional)
