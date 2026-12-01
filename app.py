
from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load the trained machine learning pipeline
model = joblib.load("model.pkl")

# Features must match the training columns and their order
features = [
    'age',
    'attendance_rate',
    'study_hours_per_week',
    'previous_gpa',
    'assignment_score',
    'sleep_hours_per_night'
]


@app.route('/', methods=['GET', 'POST'])
def home():

    prediction = None
    error = None

    if request.method == 'POST':

        try:
            # Get values submitted through the HTML form
            age = float(request.form['age'])
            attendance = float(request.form['attendance_rate'])
            study_hours = float(request.form['study_hours_per_week'])
            previous_gpa = float(request.form['previous_gpa'])
            assignment = float(request.form['assignment_score'])
            sleep = float(request.form['sleep_hours_per_night'])

            # Basic input validation
            if not (1 <= age <= 120):
                raise ValueError("Age must be between 1 and 120.")

            if not (0 <= attendance <= 100):
                raise ValueError("Attendance must be between 0 and 100.")

            if not (0 <= study_hours <= 168):
                raise ValueError("Study hours must be between 0 and 168.")

            if not (0 <= previous_gpa <= 10):
                raise ValueError("Previous GPA must be between 0 and 10.")

            if not (0 <= assignment <= 100):
                raise ValueError("Assignment score must be between 0 and 100.")

            if not (0 <= sleep <= 24):
                raise ValueError("Sleep hours must be between 0 and 24.")

            # Create a DataFrame for the ML model
            input_data = pd.DataFrame(
                [[
                    age,
                    attendance,
                    study_hours,
                    previous_gpa,
                    assignment,
                    sleep
                ]],
                columns=features
            )

            # Predict the exam score
            prediction = round(float(model.predict(input_data)[0]), 2)

        except (ValueError, TypeError) as e:
            error = str(e)

        except Exception:
            error = "Something went wrong while making the prediction."

    return render_template(
        'index.html',
        prediction=prediction,
        error=error
    )


if __name__ == '__main__':
    app.run(debug=True)
