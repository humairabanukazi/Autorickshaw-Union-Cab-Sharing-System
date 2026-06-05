"""
🛺 MUMBAI AUTO RICKSHAW — RIDE PREDICTOR
No retraining needed — loads saved model directly
Run anytime from desktop!
"""

import os, json, joblib
import pandas as pd
import numpy as np

# ── PATHS ──────────────────────────────────────
BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR    = os.path.join(BASE_DIR, "model_outputs")
MODEL_PATH    = os.path.join(OUTPUT_DIR, "ride_model.pkl")
SCALER_PATH   = os.path.join(OUTPUT_DIR, "scaler.pkl")
ENCODERS_PATH = os.path.join(OUTPUT_DIR, "label_encoders.pkl")
RESULTS_PATH  = os.path.join(OUTPUT_DIR, "model_results.json")

FEATURES = [
    "distance_km","duration_min","fare_amount_inr","fare_per_km","speed_kmph",
    "hour","day_of_week","month","is_weekend","is_night","is_peak",
    "pickup_lat","pickup_lng","dropoff_lat","dropoff_lng",
    "pickup_location_enc","dropoff_location_enc","payment_method_enc","dist_bucket_enc"
]

# Mumbai locations with GPS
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

# ── LOAD SAVED MODEL ───────────────────────────
print("=" * 55)
print("  🛺 MUMBAI AUTO RICKSHAW — RIDE PREDICTOR")
print("=" * 55)
print("\n  Loading saved model...")

model    = joblib.load(MODEL_PATH)
scaler   = joblib.load(SCALER_PATH)
encoders = joblib.load(ENCODERS_PATH)

with open(RESULTS_PATH) as f:
    results = json.load(f)

print(f"  ✅ Model loaded!")
print(f"  📅 Trained on  : {results['trained_on']}")
print(f"  🎯 Accuracy    : {results['test_accuracy']}%")
print(f"  📊 F1 Score    : {results['f1_score']}%")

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
    if distance_km <= 2:   return "very_short"
    elif distance_km <= 5:  return "short"
    elif distance_km <= 10: return "medium"
    elif distance_km <= 20: return "long"
    else:                   return "very_long"

def predict_ride(pickup, dropoff, distance_km, payment, hour):
    duration_min = round(distance_km / 15 * 60, 0)
    fare         = calculate_fare(distance_km)
    fare_per_km  = round(fare / distance_km, 2)
    speed_kmph   = round(distance_km / (duration_min / 60), 2)
    day_of_week  = 1
    month        = 6
    is_weekend   = 0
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
        "day_of_week"         : day_of_week,
        "month"               : month,
        "is_weekend"          : is_weekend,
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

    X    = pd.DataFrame([row])[FEATURES]
    X_sc = scaler.transform(X)
    pred = model.predict(X_sc)[0]
    proba= model.predict_proba(X_sc)[0]
    label= encoders["ride_status"].inverse_transform([pred])[0]

    driver_earn = round(fare * 0.80, 2)
    admin_earn  = round(fare * 0.10, 2)
    union_earn  = round(fare * 0.10, 2)

    print(f"\n  ┌─────────────────────────────────────────┐")
    print(f"  │  🛺 RIDE PREDICTION RESULT              │")
    print(f"  ├─────────────────────────────────────────┤")
    print(f"  │  Pickup    : {pickup:<28} │")
    print(f"  │  Dropoff   : {dropoff:<28} │")
    print(f"  │  Distance  : {distance_km} km                        │")
    print(f"  │  Hour      : {hour}:00                          │")
    print(f"  │  Payment   : {payment:<28} │")
    print(f"  ├─────────────────────────────────────────┤")
    print(f"  │  💰 FARE & PROFIT SHARING               │")
    print(f"  │  Total Fare    : ₹{fare:<22} │")
    print(f"  │  Driver  (80%) : ₹{driver_earn:<22} │")
    print(f"  │  Admin   (10%) : ₹{admin_earn:<22} │")
    print(f"  │  Union   (10%) : ₹{union_earn:<22} │")
    print(f"  ├─────────────────────────────────────────┤")
    print(f"  │  🎯 Predicted Status : {label.upper():<18} │")
    print(f"  ├─────────────────────────────────────────┤")
    print(f"  │  📊 Confidence Scores                   │")
    classes = encoders["ride_status"].classes_
    for cls, prob in zip(classes, proba):
        bar = "█" * int(prob * 20)
        print(f"  │  {cls:<12}: {prob*100:5.1f}%  {bar:<20} │")
    print(f"  └─────────────────────────────────────────┘")

# ── DEMO PREDICTIONS ───────────────────────────
print("\n\n  📋 SAMPLE RIDE PREDICTIONS")
print("  " + "─" * 43)

predict_ride("Andheri West", "Bandra West",  4.2,  "UPI",     9)
predict_ride("Dadar",        "Ghatkopar",    7.5,  "Cash",   18)
predict_ride("Colaba",       "Thane",        28.0, "Paytm",  23)
predict_ride("Borivali",     "Powai",        15.0, "Cash",    8)
predict_ride("Juhu",         "Santacruz",    3.0,  "GPay",   14)

print("\n" + "=" * 55)
print("  ✅ Done! Run this file anytime — no retraining needed.")
print("=" * 55)