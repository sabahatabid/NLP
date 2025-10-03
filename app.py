from flask import Flask, request, jsonify
import joblib

# Load trained model
model = joblib.load("sentiment_model.pkl")

app = Flask(__name__)

@app.route("/")
def home():
    return "Welcome to the Sentiment Analysis API!"

@app.route("/predict", methods=["GET"])
def predict():
    text = request.args.get("text")
    if not text:
        return jsonify({"error": "No text provided"})
    
    prediction = model.predict([text])[0]
    return jsonify({"text": text, "sentiment": prediction})

if __name__ == "__main__":
    app.run(debug=True)
