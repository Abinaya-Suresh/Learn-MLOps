import pickle
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, url_for, render_template

app = Flask(__name__)
app.secret_key = "your_secret_key"

# Load model
model = pickle.load(open('ml_model.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/predict_api', methods=['POST'])
def predict_api():
    data = request.json['data']
    print("Received data:", data)

    input_data = np.array(list(data.values())).reshape(1, -1)
    prediction = model.predict(input_data)
    
    output = prediction[0]
    print("Prediction:", output)

    return jsonify({"prediction": str(output)})

if __name__ == "__main__":
    app.run(debug=True)
