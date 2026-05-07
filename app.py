from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load model
with open("logistic_regression_model.pkl", "rb") as file:
    model = pickle.load(file)


@app.route("/", methods=["GET", "POST"])
def index():
    prediction_text = None

    if request.method == "POST":
        try:
            pregnancies = float(request.form["Pregnancies"])
            glucose = float(request.form["Glucose"])
            blood_pressure = float(request.form["BloodPressure"])
            skin_thickness = float(request.form["SkinThickness"])
            insulin = float(request.form["Insulin"])
            bmi = float(request.form["BMI"])
            dpf = float(request.form["DiabetesPedigreeFunction"])
            age = float(request.form["Age"])

            input_data = np.array([[pregnancies, glucose, blood_pressure,
                                    skin_thickness, insulin, bmi, dpf, age]])

            prediction = model.predict(input_data)[0]

            if prediction == 1:
                prediction_text = "Diabetic"
            else:
                prediction_text = "Non-Diabetic"

        except Exception as e:
            prediction_text = f"Error: {str(e)}"

    return render_template("index.html", prediction_text=prediction_text)


if __name__ == "__main__":
    app.run(host = "0.0.0.0",port  = 5050,debug=True)