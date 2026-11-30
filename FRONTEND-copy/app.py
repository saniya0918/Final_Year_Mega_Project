import os
import re
import uuid
import json
from datetime import datetime, timezone
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import urlopen, Request
from zoneinfo import ZoneInfo

import certifi
import requests
from requests import RequestException
from flask import Flask, render_template, request, redirect, url_for, session, flash, send_file, jsonify
from dotenv import load_dotenv
from pymongo import MongoClient

from utils.mailer import send_otp_email, send_report_email
from utils.otp import generate_otp
from utils.pdf import generate_report_pdf
from utils.risk import compute_risk_level, compute_risk_score

# Try to import ML prediction functions, fallback if not available
try:
    from prediction.Predict import predict, preprocess_single
    ML_AVAILABLE = True
except ImportError as e:
    ML_AVAILABLE = False
    print(f"ML Model not available: {e}")


load_dotenv()


def create_app():
    app = Flask(__name__, static_folder="static", template_folder="templates")
    app.secret_key = os.getenv("SECRET_KEY", "dev_secret_key_change_me")

    mongo_uri = os.getenv(
        "MONGODB_URI",
        "mongodb://127.0.0.1:27017/"
    )

    client = MongoClient(
        mongo_uri,
        serverSelectionTimeoutMS=5000
    )
    db_name = os.getenv("MONGODB_DB", "cardioclue")
    db = client[db_name]

    users = db.users
    tests = db.tests

    default_admin_name = os.getenv("DEFAULT_ADMIN_NAME", "CardioAdmin")
    default_admin_phone = os.getenv("DEFAULT_ADMIN_PHONE", "9998887776")
    sensor_device_url = os.getenv("SENSOR_DEVICE_URL", "").strip()
    india_tz = ZoneInfo("Asia/Kolkata")

    def ensure_admin_account():
        existing_admin = users.find_one({"role": "admin"})
        if existing_admin:
            return
        admin_doc = {
            "userId": str(uuid.uuid4()),
            "name": default_admin_name,
            "phone": default_admin_phone,
            "role": "admin",
            "age": 32,
            "gender": "Prefer not to say",
        }
        users.insert_one(admin_doc)
        app.logger.info("Default admin account provisioned.")

    ensure_admin_account()

    # -----------------------------
    # Helpers
    # -----------------------------
    def require_login():
        if "userId" not in session:
            return False
        return True

    def is_admin():
        return session.get("role") == "admin"

    def is_valid_phone(phone: str):
        return phone.isdigit() and len(phone) == 10

    def is_valid_email(email: str):
        return bool(re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email))

    def normalize_sensor_url(raw_url: str):
        value = (raw_url or "").strip()
        if not value:
            return ""
        if not re.match(r"^https?://", value, re.IGNORECASE):
            value = f"http://{value}"
        parsed = urlparse(value)
        if not parsed.scheme or not parsed.netloc:
            return ""
        path = parsed.path or ""
        if not path or path == "/":
            path = "/data"
        elif not path.endswith("/data") and path != "/data":
            path = path.rstrip("/") + "/data"
        return f"{parsed.scheme}://{parsed.netloc}{path}"

    def fetch_sensor_snapshot(device_url: str):
        normalized_url = normalize_sensor_url(device_url or sensor_device_url)
        print("SENSOR_DEVICE_URL from env:", repr(sensor_device_url))
        print("fetching sensor URL:", normalized_url)
        if not normalized_url:
            raise ValueError("Sensor device URL is not configured.")

        session_no_proxy = requests.Session()
        session_no_proxy.trust_env = False
        response = session_no_proxy.get(
            normalized_url,
            headers={
                "User-Agent": "Mozilla/5.0",
                "Accept": "application/json,text/plain,*/*",
                "Connection": "close",
                "Cache-Control": "no-cache",
            },
            timeout=20,
        )
        response.raise_for_status()
        data = response.json()

        oxygen = float(data.get("spo2", 0) or 0)
        heart_rate = int(float(data.get("pulse_rate", 0) or 0))
        ecg_ra = float(data.get("mean_RA", 0) or 0)
        ecg_la = float(data.get("mean_LA", 0) or 0)
        ecg_rl = float(data.get("mean_RL", 0) or 0)
        ecg_text = f"RA: {ecg_ra:.3f}, LA: {ecg_la:.3f}, RL: {ecg_rl:.3f}"

        return {
            "deviceUrl": normalized_url,
            "oxygen": oxygen,
            "heartRate": heart_rate,
            "ecg": ecg_text,
            "ecg_ra": ecg_ra,
            "ecg_la": ecg_la,
            "ecg_rl": ecg_rl,
        }

    def india_now():
        return datetime.now(india_tz)

    def format_india_time(value):
        if not value:
            return "-"
        if isinstance(value, datetime):
            if value.tzinfo is None:
                value = value.replace(tzinfo=timezone.utc)
            else:
                value = value.astimezone(india_tz)
            value = value.astimezone(india_tz)
            return value.strftime("%d %b %Y, %I:%M %p IST")
        return str(value)

    def resolve_report_time_display(test_doc):
        report_meta = test_doc.get("report", {}) or {}
        return (
            test_doc.get("submittedAtDisplay")
            or report_meta.get("submittedAtDisplay")
            or format_india_time(test_doc.get("submittedAt"))
            or format_india_time(test_doc.get("timestamp"))
            or report_meta.get("generatedAt")
        )

    def convert_to_model_input(responses, user):
        """Convert form responses to model input format"""
        # Parse ECG if provided (simple conversion)
        ecg_text = responses.get("ECG", "").lower()
        ecg_ra = 0.0
        ecg_la = 0.0
        ecg_rl = 0.0
        
        if ecg_text:
            # Try to extract numeric values from ECG text
            numbers = re.findall(r'\d+\.?\d*', ecg_text)
            if len(numbers) >= 3:
                ecg_ra = float(numbers[0])
                ecg_la = float(numbers[1])
                ecg_rl = float(numbers[2])
        
        # Map smoking value
        smoker = responses.get("Smoker", "No")
        if smoker == "Yes":
            smoker_mapped = "Yes"
        elif smoker == "Occasionally":
            smoker_mapped = "Occasionally"
        else:
            smoker_mapped = "No"
        
        stress_map = {
            "Low": 3,
            "Moderate": 6,
            "High": 9,
        }

        # Build model input dict
        model_input = {
            "Age": int(user.get("age", 0)),
            "Gender": user.get("gender", "Male"),
            "Smoker": smoker_mapped,
            "ActivityLevel": responses.get("ActivityLevel", "Moderate"),
            "Diet": responses.get("Diet", "Average"),
            "Alcohol": responses.get("Alcohol", "Never"),
            "SleepHours": float(responses.get("SleepHours", 0) or 0),
            "FamilyHistory": responses.get("FamilyHistory", "No"),
            "HighBP": responses.get("HighBP", "No"),
            "Diabetes": responses.get("Diabetes", "No"),
            "HeartDisease": responses.get("HeartDisease", "No"),
            "StressLevel": stress_map.get(responses.get("StressLevel", "Low"), 0),
            "Weight": float(responses.get("Weight", 0) or 0),
            "Height": float(responses.get("Height", 0) or 0),
            "BMI": float(responses.get("BMI", 0) or 0),
            "BloodSugar": float(responses.get("BloodSugar", 0) or 0),
            "HeartRate": int(responses.get("HeartRate", 0) or 0),
            "ECG_RA": ecg_ra,
            "ECG_LA": ecg_la,
            "ECG_RL": ecg_rl,
        }
        
        # Calculate BMI if not provided
        if not model_input["BMI"] and model_input["Height"] and model_input["Weight"]:
            h_m = model_input["Height"] / 100.0
            if h_m > 0:
                model_input["BMI"] = round(model_input["Weight"] / (h_m * h_m), 2)
        
        return model_input

    # -----------------------------
    # Routes
    # -----------------------------
    @app.route("/", methods=["GET", "POST"])
    def index():
        # Redirect logged-in users to their dashboard (home)
        if "userId" in session and request.method == "GET":
            if session.get("role") == "admin":
                return redirect(url_for("admin"))
            return redirect(url_for("user_dashboard", userId=session["userId"]))

        if request.method == "POST":
            # Check if it's admin login
            admin_name = request.form.get("admin_name", "").strip()
            admin_phone = request.form.get("admin_phone", "").strip()
            
            if admin_name and admin_phone:
                if not is_valid_phone(admin_phone):
                    flash("Admin phone must be exactly 10 digits.", "danger")
                    return render_template("login.html")
                # Admin login flow
                admin_user = users.find_one({"name": admin_name, "phone": admin_phone, "role": "admin"})
                if admin_user:
                    session["userId"] = admin_user["userId"]
                    session["name"] = admin_user.get("name")
                    session["role"] = "admin"
                    session["age"] = admin_user.get("age")
                    session["gender"] = admin_user.get("gender")
                    flash("Admin login successful!", "success")
                    return redirect(url_for("admin"))
                else:
                    flash("Invalid admin credentials.", "danger")
                    return render_template("login.html")
            
            # Regular user login flow
            name = request.form.get("name", "").strip()
            email = request.form.get("email", "").strip().lower()
            if not name or not email:
                flash("Please provide both name and email address.", "danger")
                return render_template("login.html")
            if not is_valid_email(email):
                flash("Please enter a valid email address.", "danger")
                return render_template("login.html")

            code = generate_otp()
            session["pending_name"] = name
            session["pending_email"] = email
            session["otp_code"] = code
            try:
                send_otp_email(email, code)
            except Exception as exc:
                app.logger.error(f"Failed to send OTP email to {email}: {exc}")
                flash(str(exc), "danger")
                return render_template("login.html")
            return redirect(url_for("verify"))

        return render_template("login.html")

    @app.route("/verify", methods=["GET", "POST"])
    def verify():
        pending_name = session.get("pending_name")
        pending_email = session.get("pending_email")
        code = session.get("otp_code")
        if not (pending_name and pending_email and code):
            return redirect(url_for("index"))

        if request.method == "POST":
            otp_entered = request.form.get("otp", "").strip()
            if otp_entered != str(code):
                flash("Invalid OTP. Please try again.", "danger")
                return render_template("verify.html", name=pending_name, email=pending_email)

            # OTP verified
            existing = users.find_one({"email": pending_email})
            if existing:
                session["userId"] = existing["userId"]
                session["name"] = existing.get("name") or pending_name
                session["role"] = existing.get("role", "user")
                session["age"] = existing.get("age")
                session["gender"] = existing.get("gender")
                flash("Welcome back!", "success")
                if existing.get("role") == "admin":
                    return redirect(url_for("admin"))
                return redirect(url_for("user_dashboard", userId=existing["userId"]))

            # Create new user (collect basic info next)
            new_user_id = str(uuid.uuid4())
            session["userId"] = new_user_id
            session["name"] = pending_name
            session["email"] = pending_email
            session["role"] = "user"
            flash("OTP verified. Please provide your basic details.", "info")
            return redirect(url_for("onboarding"))

        return render_template("verify.html", name=pending_name, email=pending_email)

    @app.route("/admin")
    def admin():
        if not require_login():
            return redirect(url_for("index"))
        if not is_admin():
            flash("Access denied.", "danger")
            return redirect(url_for("user_dashboard", userId=session.get("userId")))

        all_users = list(users.find({}, {"_id": 0}))
        # Attach latest test risk
        for u in all_users:
            latest = tests.find_one({"userId": u["userId"]}, sort=[("timestamp", -1)], projection={"_id": 0, "riskResult": 1})
            u["latestRisk"] = latest.get("riskResult") if latest else None

        return render_template("admin.html", users=all_users)

    @app.route("/onboarding", methods=["GET", "POST"])
    def onboarding():
        if not require_login():
            return redirect(url_for("index"))

        user_id = session.get("userId")
        # If user already exists with age/gender, skip onboarding
        existing = users.find_one({"userId": user_id}, {"_id": 0})
        if existing and (existing.get("age") and existing.get("gender")):
            return redirect(url_for("user_dashboard", userId=user_id))

        if request.method == "POST":
            name = request.form.get("name", "").strip() or session.get("name")
            email = request.form.get("email", "").strip().lower() or session.get("pending_email")
            age = request.form.get("age")
            gender = request.form.get("gender")

            if not name or not email or not age or not gender:
                flash("Please fill all fields.", "danger")
            elif not is_valid_email(email):
                flash("Please enter a valid email address.", "danger")
            else:
                users.update_one(
                    {"userId": user_id},
                    {"$set": {"userId": user_id, "name": name, "email": email, "age": age, "gender": gender, "role": "user"}},
                    upsert=True,
                )
                session["name"] = name
                session["email"] = email
                session["age"] = age
                session["gender"] = gender
                # Clear pending values once saved
                session.pop("pending_name", None)
                session.pop("pending_email", None)
                flash("Profile saved. Let's start your first test.", "success")
                return redirect(url_for("test", userId=user_id))

        # Pre-fill with whatever we know
        prefill = {
            "name": session.get("name"),
            "email": session.get("pending_email") or session.get("email"),
            "age": None,
            "gender": None,
        }
        if existing:
            prefill.update({
                "name": existing.get("name") or prefill["name"],
                "email": existing.get("email") or prefill["email"],
                "age": existing.get("age") or prefill["age"],
                "gender": existing.get("gender") or prefill["gender"],
            })

        return render_template("onboarding.html", user=prefill)

    @app.route("/about")
    def about():
        return render_template("about.html")

    @app.route("/services")
    def services():
        return render_template("services.html")

    @app.route("/contact")
    def contact():
        return render_template("contact.html")

    @app.route("/user/<userId>", methods=["GET", "POST"])
    def user_dashboard(userId):
        if not require_login():
            return redirect(url_for("index"))
        if session.get("userId") != userId and not is_admin():
            flash("Unauthorized access to another user's dashboard.", "danger")
            return redirect(url_for("user_dashboard", userId=session.get("userId")))

        user = users.find_one({"userId": userId}, {"_id": 0})
        if request.method == "POST":
            # Save or update basic info
            name = request.form.get("name", "").strip()
            email = request.form.get("email", "").strip().lower()
            age = request.form.get("age")
            gender = request.form.get("gender")
            role = user.get("role") if user else "user"
            if not name or not email:
                flash("Name and email are required.", "danger")
            elif not is_valid_email(email):
                flash("Please enter a valid email address.", "danger")
            else:
                users.update_one(
                    {"userId": userId},
                    {"$set": {"name": name, "email": email, "age": age, "gender": gender, "role": role}},
                    upsert=True,
                )
                session["name"] = name
                session["email"] = email
                session["age"] = age
                session["gender"] = gender
                flash("Profile updated.", "success")
            user = users.find_one({"userId": userId}, {"_id": 0})

        if not user:
            # New user flow: create user in database with basic info
            user_data = {
                "userId": userId, 
                "name": session.get("pending_name") or session.get("name"), 
                "email": session.get("pending_email") or session.get("email"), 
                "age": None, 
                "gender": None, 
                "role": "user"
            }
            users.insert_one(user_data)
            user = user_data

        user_tests = list(tests.find({"userId": userId}, {"_id": 0}).sort("timestamp", -1))
        for test_doc in user_tests:
            test_doc["displayTime"] = resolve_report_time_display(test_doc)

        return render_template("user_dashboard.html", user=user, tests=user_tests)

    @app.route("/test/<userId>", methods=["GET", "POST"])
    def test(userId):
        if not require_login():
            return redirect(url_for("index"))
        if session.get("userId") != userId and not is_admin():
            flash("Unauthorized.", "danger")
            return redirect(url_for("user_dashboard", userId=session.get("userId")))

        user = users.find_one({"userId": userId}, {"_id": 0})
        if not user:
            flash("User not found. Please try logging in again.", "danger")
            return redirect(url_for("index"))
        
        if request.method == "POST":
            form = request.form
            responses = {
                "Smoker": form.get("smoker"),
                "ActivityLevel": form.get("activity"),
                "Diet": form.get("diet"),
                "Alcohol": form.get("alcohol"),
                "SleepHours": float(form.get("sleep", 0) or 0),
                "FamilyHistory": form.get("family"),
                "HighBP": form.get("highbp"),
                "Diabetes": form.get("diabetes"),
                "HeartDisease": form.get("heartdisease"),
                "StressLevel": form.get("stress"),
                "Weight": float(form.get("weight", 0) or 0),
                "Height": float(form.get("height", 0) or 0),
                "BMI": float(form.get("bmi", 0) or 0),
                "OxygenLevel": float(form.get("oxygen", 0) or 0),
                "HeartRate": int(form.get("heartrate", 0) or 0),
                "ECG": form.get("ecg", "").strip(),
            }

            model_responses = {
                **responses,
                "Age": int(user.get("age", 0) or 0),
                "Gender": user.get("gender", ""),
                "BloodSugar": float(form.get("bloodsugar", 0) or 0),
            }

            # Auto-calc BMI if not provided
            if not model_responses["BMI"] and model_responses["Height"] and model_responses["Weight"]:
                h_m = model_responses["Height"] / 100.0
                if h_m > 0:
                    model_responses["BMI"] = round(model_responses["Weight"] / (h_m * h_m), 2)

            # Compute heuristic fallback score
            heuristic_score_pct = compute_risk_score(model_responses)
            heuristic_risk = compute_risk_level(model_responses)

            # Get ML model prediction
            ml_risk_result = heuristic_risk
            ml_confidence = 0.0
            ml_probabilities = {}
            ml_risk_score = float(heuristic_score_pct)
            if ML_AVAILABLE:
                try:
                    model_input = convert_to_model_input(model_responses, user)
                    ml_risk_result, ml_confidence, ml_probs, ml_risk_score = predict(model_input)
                    # Store probabilities as dict
                    if isinstance(ml_probs, (list, tuple)) and len(ml_probs) == 3:
                        ml_probabilities = {
                            "Low": float(ml_probs[0]),
                            "Medium": float(ml_probs[1]),
                            "High": float(ml_probs[2])
                        }
                except Exception as e:
                    app.logger.error(f"ML prediction failed: {e}")
                    # Fall back to simple risk calculation

            test_id = str(uuid.uuid4())
            created_at = datetime.now(timezone.utc)
            created_at_ist = created_at.astimezone(india_tz)
            report_meta = {
                "userName": user.get("name") if user else session.get("name"),
                "userId": userId,
                "generatedAt": created_at_ist.strftime("%d %b %Y, %I:%M %p IST"),
                "submittedAtDisplay": created_at_ist.strftime("%d %b %Y, %I:%M %p IST"),
            }
            test_doc = {
                "userId": userId,
                "testId": test_id,
                "responses": responses,
                "riskResult": ml_risk_result,
                "riskScore": ml_risk_score,
                "mlPredictedLabel": ml_risk_result,
                "simpleRiskResult": heuristic_risk,
                "simpleRiskScore": heuristic_score_pct,
                "mlConfidence": ml_confidence,
                "mlProbabilities": ml_probabilities,
                "report": report_meta,
                "submittedAt": created_at,
                "submittedAtDisplay": created_at_ist.strftime("%d %b %Y, %I:%M %p IST"),
                "timestamp": created_at,
            }
            tests.insert_one(test_doc)

            return redirect(url_for("report", testId=test_id))

        return render_template("test.html", user=user, sensor_device_url=sensor_device_url)

    @app.route("/sensor/live")
    def sensor_live():
        if not require_login():
            return jsonify({"ok": False, "message": "Login required."}), 401

        requested_url = request.args.get("device_url", "")
        try:
            snapshot = fetch_sensor_snapshot(requested_url)
        except ValueError as exc:
            return jsonify({"ok": False, "message": str(exc)}), 400
        except (URLError, HTTPError, TimeoutError) as exc:
            return jsonify({"ok": False, "message": f"Could not connect to the NodeMCU device: {exc}"}), 502
        except RequestException as exc:
            app.logger.exception("NodeMCU request failed")
            return jsonify({"ok": False, "message": f"Could not connect to the NodeMCU device: {exc}"}), 502
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            return jsonify({"ok": False, "message": f"Invalid sensor response received: {exc}"}), 500
        except Exception as exc:
            app.logger.exception("Unexpected error while reading NodeMCU sensor data")
            return jsonify({"ok": False, "message": f"Unexpected sensor error: {exc}"}), 500

        return jsonify({"ok": True, "data": snapshot})

    @app.route("/report/<testId>")
    def report(testId):
        if not require_login():
            return redirect(url_for("index"))
        test_doc = tests.find_one({"testId": testId}, {"_id": 0})
        if not test_doc:
            flash("Report not found.", "danger")
            return redirect(url_for("user_dashboard", userId=session.get("userId")))

        # Authorization: allow owner or admin
        if test_doc.get("userId") != session.get("userId") and not is_admin():
            flash("Unauthorized.", "danger")
            return redirect(url_for("user_dashboard", userId=session.get("userId")))

        user = users.find_one({"userId": test_doc["userId"]}, {"_id": 0})
        report_time_display = resolve_report_time_display(test_doc)
        return render_template("report.html", test=test_doc, user=user, report_time_display=report_time_display)

    @app.route("/report/<testId>/download")
    def download_report(testId):
        if not require_login():
            return redirect(url_for("index"))
        test_doc = tests.find_one({"testId": testId}, {"_id": 0})
        if not test_doc:
            flash("Report not found.", "danger")
            return redirect(url_for("user_dashboard", userId=session.get("userId")))
        if test_doc.get("userId") != session.get("userId") and not is_admin():
            flash("Unauthorized.", "danger")
            return redirect(url_for("user_dashboard", userId=session.get("userId")))

        user = users.find_one({"userId": test_doc["userId"]}, {"_id": 0})
        pdf_path = generate_report_pdf(test_doc, user)
        return send_file(pdf_path, as_attachment=True, download_name=f"CardioClue_Report_{test_doc['testId']}.pdf")

    @app.route("/report/<testId>/share", methods=["POST"])
    def share_report(testId):
        if not require_login():
            return redirect(url_for("index"))
        test_doc = tests.find_one({"testId": testId}, {"_id": 0})
        if not test_doc:
            return jsonify({"ok": False, "message": "Report not found"}), 404
        if test_doc.get("userId") != session.get("userId") and not is_admin():
            return jsonify({"ok": False, "message": "Unauthorized"}), 403

        user = users.find_one({"userId": test_doc["userId"]}, {"_id": 0})
        recipient_email = request.form.get("email", user.get("email") if user else None)
        if not recipient_email or not is_valid_email(recipient_email):
            return jsonify({"ok": False, "message": "A valid email address is required."}), 400

        pdf_path = generate_report_pdf(test_doc, user)
        try:
            send_report_email(recipient_email, user.get("name", "User"), pdf_path, test_doc["riskResult"])
        except Exception as exc:
            app.logger.error(f"Failed to send report email to {recipient_email}: {exc}")
            return jsonify({"ok": False, "message": "Failed to send email report."}), 500

        return jsonify({"ok": True, "message": f"Report shared to {recipient_email}."})

    @app.route("/logout")
    def logout():
        session.clear()
        flash("Logged out.", "info")
        return redirect(url_for("index"))

    return app


if __name__ == "__main__":
    app = create_app()
    port = int(os.getenv("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
