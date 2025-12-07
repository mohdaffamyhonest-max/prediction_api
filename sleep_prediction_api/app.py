from flask import Flask, request, jsonify
import pickle
import numpy as np
from flask_cors import CORS

app = Flask(__name__)
CORS(app)  # agar bisa diakses dari PHP (localhost beda port)

# === Load model dan scaler ===
scaler = pickle.load(open('models/scaler.pkl', 'rb'))
model_durasi = pickle.load(open('models/model_durasi_tidur.pkl', 'rb'))
model_kualitas = pickle.load(open('models/model_kualitas_tidur.pkl', 'rb'))

@app.route('/')
def home():
    return jsonify({"message": "Sleep Prediction API is running!"})

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Ambil JSON dari request
        data = request.get_json()

        # Ambil nilai input dari JSON body
        age = float(data['age'])
        bmi = float(data['bmi'])
        heart_rate = float(data['heart_rate'])
        physical_activity_hours = float(data['physical_activity_hours'])
        stress_level = float(data['stress_level'])
        coffee_intake = float(data['coffee_intake'])

        # Masukkan ke array dan lakukan scaling
        fitur = np.array([[physical_activity_hours, stress_level, coffee_intake, heart_rate, bmi, age]])
        fitur_scaled = scaler.transform(fitur)
        

        # Prediksi durasi dan kualitas tidur
        durasi_pred = float(model_durasi.predict(fitur_scaled)[0])
        kualitas_pred = int(model_kualitas.predict(fitur_scaled)[0])

        # --- Mapping label numerik ke teks ---
        label_map = {
            0: "Baik",
            1: "Cukup Baik",
            2: "Sangat Baik",
            3: "Buruk"
        }
        kualitas_pred_label = label_map.get(kualitas_pred, "Tidak Diketahui")

        return jsonify({
            "predicted_hours": round(durasi_pred, 2),
            "predicted_quality": kualitas_pred_label
        })

    except Exception as e:
        import traceback
        print("=== ERROR DETAIL ===")
        print(traceback.format_exc())
        return jsonify({"error": str(e)}), 500



def handler(event, context):
    return app(event, context)