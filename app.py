
from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

model = joblib.load("model/job_model.pkl")

analysis_history = []


def check_scam_signs(text):
    suspicious_words = {
        "registration fee": ("Requests a registration fee", 25),
        "security deposit": ("Requests a security deposit", 25),
        "pay upfront": ("Asks for upfront payment", 25),
        "training fee": ("Requests a training fee", 20),
        "guaranteed job": ("Promises a guaranteed job", 15),
        "bank details": ("Requests bank details", 20),
        "urgent hiring": ("Uses urgent hiring language", 10)
    }

    found_signs = []
    risk_score = 0
    text = text.lower()

    for phrase, details in suspicious_words.items():
        if phrase in text:
            explanation, points = details
            found_signs.append(explanation)
            risk_score += points

    risk_score = min(risk_score, 100)

    return found_signs, risk_score


@app.route("/")
def home():
    total = len(analysis_history)

    fake = sum(
        1 for item in analysis_history
        if item["prediction"] == "Potentially Fake Job"
    )

    genuine = total - fake

    return render_template(
        "index.html",
        total=total,
        fake=fake,
        genuine=genuine
    )


@app.route("/predict", methods=["POST"])
def predict():
    job_text = request.form.get(
        "job_description", ""
    ).strip()

    if not job_text:
        return render_template(
            "index.html",
            error="Please enter a job description."
        )

    prediction_value = model.predict([job_text])[0]

    suspicious_signs, risk_score = check_scam_signs(job_text)

    if prediction_value == 1:
        result = "Potentially Fake Job"
    else:
        result = "Potentially Genuine Job"

    if risk_score <= 30:
        risk_level = "Low Risk"
    elif risk_score <= 60:
        risk_level = "Medium Risk"
    else:
        risk_level = "High Risk"

    analysis_history.append({
        "prediction": result,
        "risk_score": risk_score
    })

    return render_template(
        "result.html",
        prediction=result,
        suspicious_signs=suspicious_signs,
        risk_score=risk_score,
        risk_level=risk_level
    )


if __name__ == "__main__":
    app.run(debug=True)
