from flask import Flask, render_template, request
import pickle
import numpy as np
from waitress import serve

app = Flask(__name__)

# Load trained model
model = pickle.load(open('health_model.pkl', 'rb'))

@app.route("/", methods=["GET", "POST"])
def index():

    prediction = ""

    if request.method == "POST":

        fever = int(request.form["fever"])
        cough = int(request.form["cough"])
        headache = int(request.form["headache"])
        fatigue = int(request.form["fatigue"])

        features = np.array([[fever, cough, headache, fatigue]])

        prediction = model.predict(features)[0]

    return render_template(
        "index.html",
        prediction=prediction
    )

if __name__ == "__main__":

    print("Server running at: http://127.0.0.1:5000")

    serve(app, host="127.0.0.1", port=5000)