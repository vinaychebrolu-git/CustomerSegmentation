from flask import Flask, request, jsonify
from sklearn.cluster import KMeans
import pandas as pd
import joblib as jl

app = Flask(__name__)

data = pd.read_csv('customer_orders.csv')

x = data[["orders_per_month", "avg_spend_on_order", "couple_orders"]]

model = KMeans(n_clusters = 2)

jl.dump(model, "kfc_model.pkl")


@app.route('/predict', methods=['GET'])
def predict():
    jl.load("kfc_model.pkl")
    data['cluster'] = model.fit_predict(x)
    loyal = data[data['cluster'] == 0]
    occasional = data[data['cluster'] == 1]
    count = data['cluster'].value_counts()

    return jsonify({
        "msg": "List of loyal and occasioanl customers",
        "count": list(count),
        "labels": ["Loyal", "Occasional"],
        "loyal_customers": loyal.to_dict(orient='records'),
        "occasional_customers": occasional.to_dict(orient='records')
    })

app.run(debug=True, host="localhost", port=5000)