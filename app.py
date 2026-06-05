"""
🛺 MUMBAI AUTO RICKSHAW UNION — FLASK WEB APP
"""

from flask import Flask, render_template, request, redirect, url_for, session, jsonify
import joblib, json, os
import pandas as pd
import numpy as np

app = Flask(__name__)
app.secret_key = "mumbai_auto_rickshaw_2024"

# ── PATHS ──────────────────────────────────────
BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR    = os.path.join(BASE_DIR, "model_outputs")
MODEL_PATH    = os.path.join(OUTPUT_DIR, "ride_model.pkl")
SCALER_PATH   = os.path.join(OUTPUT_DIR, "scaler.pkl")
ENCODERS_PATH = os.path.join(OUTPUT_DIR, "label_encoders.pkl")
RESULTS_PATH  = os.path.join(OUTPUT_DIR, "model_results.json")

# ── LOAD MODEL ─────────────────────────────────
model    = joblib.load(MODEL_PATH)
scaler   = joblib.load(SCALER_PATH)
encoders = joblib.load(ENCODERS_PATH)

with open(RESULTS_PATH) as f:
    model_results = json.load(f)

# ── MUMBAI LOCATIONS ───────────────────────────
LOCATIONS = {
    "Andheri West"  : (19.1364, 72.8296),
    "Andheri East"  : (19.1136, 72.8697),
    "Bandra West"   : (19.0596, 72.8295),
    "Bandra East"   : (19.0544, 72.8406),
    "Dadar"         : (19.0178, 72.8478),
    "Kurla"         : (19.0728, 72.8826),
    "Thane"         : (19.2183, 72.9781),
    "Borivali"      : (19.2307, 72.8567),
    "Malad"         : (19.1871, 72.8487),
    "Goregaon"      : (19.1663, 72.8526),
    "Kandivali"     : (19.2094, 72.8526),
    "Santacruz"     : (19.0815, 72.8397),
    "Vile Parle"    : (19.1024, 72.8494),
    "Jogeshwari"    : (19.1425, 72.8492),
    "Ghatkopar"     : (19.0863, 72.9078),
    "Vikhroli"      : (19.1057, 72.9252),
    "Powai"         : (19.1197, 72.9057),
    "Chembur"       : (19.0522, 72.8993),
    "Mulund"        : (19.1727, 72.9561),
    "Bhandup"       : (19.1450, 72.9400),
    "Colaba"        : (18.9067, 72.8147),
    "Fort"          : (18.9344, 72.8355),
    "Churchgate"    : (18.9322, 72.8264),
    "Marine Lines"  : (18.9438, 72.8234),
    "Worli"         : (19.0098, 72.8182),
    "Lower Parel"   : (18.9945, 72.8258),
    "Parel"         : (19.0024, 72.8421),
    "Matunga"       : (19.0271, 72.8619),
    "Sion"          : (19.0392, 72.8620),
    "Dharavi"       : (19.0416, 72.8567),
    "Khar"          : (19.0715, 72.8355),
    "Juhu"          : (19.1037, 72.8267),
    "Versova"       : (19.1330, 72.8155),
    "Oshiwara"      : (19.1430, 72.8340),
    "Mira Road"     : (19.2813, 72.8671),
}

FEATURES = [
    "distance_km","duration_min","fare_amount_inr","fare_per_km","speed_kmph",
    "hour","day_of_week","month","is_weekend","is_night","is_peak",
    "pickup_lat","pickup_lng","dropoff_lat","dropoff_lng",
    "pickup_location_enc","dropoff_location_enc","payment_method_enc","dist_bucket_enc"
]

# ── ADMIN CREDENTIALS ──────────────────────────
ADMIN_USERS = {
    "admin"  : {"password": "admin123",  "role": "admin"},
    "union"  : {"password": "union123",  "role": "union"},
    "driver" : {"password": "driver123", "role": "driver"},
}

# ── HELPER FUNCTIONS ───────────────────────────
def calculate_fare(distance_km):
    if distance_km <= 1.5:
        return 21.0
    return round(21 + (distance_km - 1.5) * 15, 2)

def encode_safe(encoder, value):
    if value in list(encoder.classes_):
        return encoder.transform([value])[0]
    return 0

def get_dist_bucket(distance_km):
    if distance_km <= 2:    return "very_short"
    elif distance_km <= 5:  return "short"
    elif distance_km <= 10: return "medium"
    elif distance_km <= 20: return "long"
    else:                   return "very_long"

def predict_ride_status(pickup, dropoff, distance_km, payment, hour):
    duration_min = round(distance_km / 15 * 60, 0)
    fare         = calculate_fare(distance_km)
    fare_per_km  = round(fare / distance_km, 2)
    speed_kmph   = round(distance_km / (duration_min / 60), 2)
    is_night     = 1 if (hour >= 22 or hour <= 5) else 0
    is_peak      = 1 if hour in [8,9,10,17,18,19,20] else 0

    p_lat, p_lng = LOCATIONS.get(pickup,  (19.0760, 72.8777))
    d_lat, d_lng = LOCATIONS.get(dropoff, (19.0500, 72.8500))

    row = {
        "distance_km"         : distance_km,
        "duration_min"        : duration_min,
        "fare_amount_inr"     : fare,
        "fare_per_km"         : fare_per_km,
        "speed_kmph"          : speed_kmph,
        "hour"                : hour,
        "day_of_week"         : 1,
        "month"               : 6,
        "is_weekend"          : 0,
        "is_night"            : is_night,
        "is_peak"             : is_peak,
        "pickup_lat"          : p_lat,
        "pickup_lng"          : p_lng,
        "dropoff_lat"         : d_lat,
        "dropoff_lng"         : d_lng,
        "pickup_location_enc" : encode_safe(encoders["pickup_location"],  pickup),
        "dropoff_location_enc": encode_safe(encoders["dropoff_location"], dropoff),
        "payment_method_enc"  : encode_safe(encoders["payment_method"],   payment),
        "dist_bucket_enc"     : encode_safe(encoders["dist_bucket"],      get_dist_bucket(distance_km)),
    }

    X     = pd.DataFrame([row])[FEATURES]
    X_sc  = scaler.transform(X)
    pred  = model.predict(X_sc)[0]
    proba = model.predict_proba(X_sc)[0]
    label = encoders["ride_status"].inverse_transform([pred])[0]

    classes     = list(encoders["ride_status"].classes_)
    confidence  = {cls: round(float(prob)*100, 1) for cls, prob in zip(classes, proba)}

    return {
        "status"        : label,
        "confidence"    : confidence,
        "fare"          : fare,
        "driver_earn"   : round(fare * 0.80, 2),
        "admin_earn"    : round(fare * 0.10, 2),
        "union_earn"    : round(fare * 0.10, 2),
        "duration_min"  : int(duration_min),
        "pickup_lat"    : p_lat,
        "pickup_lng"    : p_lng,
        "dropoff_lat"   : d_lat,
        "dropoff_lng"   : d_lng,
    }

# ── ROUTES ─────────────────────────────────────

@app.route("/")
def index():
    return redirect(url_for("login"))

@app.route("/login", methods=["GET","POST"])
def login():
    error = None
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")
        if username in ADMIN_USERS and ADMIN_USERS[username]["password"] == password:
            session["user"]  = username
            session["role"]  = ADMIN_USERS[username]["role"]
            return redirect(url_for("dashboard"))
        else:
            error = "❌ Invalid username or password!"
    return render_template("login.html", error=error)

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))

@app.route("/dashboard")
def dashboard():
    if "user" not in session:
        return redirect(url_for("login"))
    return render_template("dashboard.html",
        user=session["user"],
        role=session["role"],
        results=model_results
    )

@app.route("/booking")
def booking():
    if "user" not in session:
        return redirect(url_for("login"))
    return render_template("booking.html",
        user=session["user"],
        role=session["role"],
        locations=list(LOCATIONS.keys()),
        locations_gps=LOCATIONS
    )

@app.route("/predict", methods=["POST"])
def predict():
    if "user" not in session:
        return jsonify({"error": "Not logged in"}), 401

    data        = request.json
    pickup      = data.get("pickup")
    dropoff     = data.get("dropoff")
    distance_km = float(data.get("distance_km", 5))
    payment     = data.get("payment", "Cash")
    hour        = int(data.get("hour", 9))

    result = predict_ride_status(pickup, dropoff, distance_km, payment, hour)
    return jsonify(result)

@app.route("/driver")
def driver():
    if "user" not in session:
        return redirect(url_for("login"))
    return render_template("driver.html",
        user=session["user"],
        role=session["role"]
    )

# ── RUN ────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 50)
    print("  🛺 Mumbai Auto Rickshaw App Starting...")
    print("  🌐 Open: http://127.0.0.1:5000")
    print("  👤 Admin  : admin  / admin123")
    print("  👤 Union  : union  / union123")
    print("  👤 Driver : driver / driver123")
    print("=" * 50)
    app.run(debug=True)