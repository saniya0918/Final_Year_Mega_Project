from typing import Any, Dict


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def compute_risk_score(responses: Dict[str, Any]) -> float:
    score = 0.0

    age = _as_int(responses.get("Age"))
    if age >= 65:
        score += 14
    elif age >= 55:
        score += 11
    elif age >= 45:
        score += 7
    elif age >= 35:
        score += 3

    smoker = responses.get("Smoker")
    if smoker == "Yes":
        score += 14
    elif smoker == "Occasionally":
        score += 7

    activity = responses.get("ActivityLevel")
    if activity == "Sedentary":
        score += 11
    elif activity == "Light":
        score += 6
    elif activity == "Moderate":
        score += 2

    diet = responses.get("Diet")
    if diet == "Unhealthy":
        score += 10
    elif diet == "Average":
        score += 5

    alcohol = responses.get("Alcohol")
    if alcohol == "Daily":
        score += 6
    elif alcohol == "Regularly":
        score += 4
    elif alcohol == "Occasionally":
        score += 1

    sleep_hours = _as_float(responses.get("SleepHours"))
    if sleep_hours and sleep_hours < 5:
        score += 8
    elif sleep_hours and sleep_hours < 6:
        score += 5
    elif sleep_hours and sleep_hours > 9:
        score += 2

    if responses.get("FamilyHistory") == "Yes":
        score += 10
    elif responses.get("FamilyHistory") == "Don't know":
        score += 2

    if responses.get("HighBP") == "Yes":
        score += 12
    if responses.get("Diabetes") == "Yes":
        score += 12
    if responses.get("HeartDisease") == "Yes":
        score += 16

    raw_stress = responses.get("StressLevel")
    stress_numeric = _as_float(raw_stress, default=-1)
    stress_value = str(raw_stress or "").strip().lower()
    if stress_numeric >= 7:
        score += 9
    elif stress_numeric >= 4:
        score += 4
    elif stress_value == "high":
        score += 9
    elif stress_value == "moderate":
        score += 4

    bmi = _as_float(responses.get("BMI"))
    if bmi >= 35:
        score += 12
    elif bmi >= 30:
        score += 9
    elif bmi >= 25:
        score += 4
    elif bmi and bmi < 18.5:
        score += 2

    blood_sugar = _as_float(responses.get("BloodSugar"))
    if blood_sugar >= 200:
        score += 12
    elif blood_sugar >= 180:
        score += 10
    elif blood_sugar >= 140:
        score += 5

    heart_rate = _as_int(responses.get("HeartRate"))
    if heart_rate >= 120:
        score += 10
    elif heart_rate >= 100:
        score += 7
    elif heart_rate and heart_rate <= 45:
        score += 8
    elif heart_rate and heart_rate <= 55:
        score += 4

    oxygen = _as_float(responses.get("OxygenLevel"))
    if oxygen and oxygen < 88:
        score += 14
    elif oxygen and oxygen < 92:
        score += 10
    elif oxygen and oxygen < 95:
        score += 6

    ecg_ra = _as_float(responses.get("ECG_RA"))
    ecg_la = _as_float(responses.get("ECG_LA"))
    ecg_rl = _as_float(responses.get("ECG_RL"))
    ecg_values = [value for value in (ecg_ra, ecg_la, ecg_rl) if value]
    if ecg_values:
        ecg_spread = max(ecg_values) - min(ecg_values)
        if ecg_spread >= 40:
            score += 10
        elif ecg_spread >= 20:
            score += 6
        elif ecg_spread >= 10:
            score += 3

    return max(0.0, min(100.0, round(score, 1)))


def compute_risk_level(responses: Dict[str, Any]) -> str:
    score = compute_risk_score(responses)

    if score >= 70:
        return "High"
    if score >= 35:
        return "Medium"
    return "Low"
