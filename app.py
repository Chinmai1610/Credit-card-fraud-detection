from flask import Flask, render_template, request
from src.predict import predict_fraud

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    result = None

    if request.method == "POST":
        time = float(request.form["time"])
        amount = float(request.form["amount"])

        prediction = predict_fraud(time, amount)
        result = "🚨 FRAUD TRANSACTION" if prediction == 1 else "✅ LEGIT TRANSACTION"

    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
