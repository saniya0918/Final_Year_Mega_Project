# CardioClue Project Analysis and Presentation Guide

## 1) Project Overview

CardioClue is a Flask-based cardiovascular risk assessment web application. It collects user details through an OTP-protected login flow, asks a structured health questionnaire, receives live sensor readings from a NodeMCU/ESP8266 device, predicts cardiovascular risk with a hybrid machine learning pipeline, stores records in MongoDB Atlas, and generates downloadable/shareable PDF reports.

The system does **not** classify diseases such as AFib or Arrhythmia. Instead, it predicts a **cardiovascular risk score from 0 to 100** and maps it into:
- Low
- Medium
- High

---

## 2) Full Technology Stack Used

### Frontend
- HTML5
- CSS3
- JavaScript
- Bootstrap 5.3.3
- Chart.js
- Canvas Confetti
- Custom CSS in `static/css/style.css`

### Backend
- Python 3.11/3.12
- Flask 3.0.3
- PyMongo 4.8.0
- python-dotenv 1.0.1
- Requests
- Certifi
- ReportLab 4.2.5

### Database
- MongoDB Atlas
- MongoDB collections used:
  - `users`
  - `tests`

### Machine Learning / Data Science
- TensorFlow 2.16.1
- scikit-learn 1.5.0
- NumPy 1.26.4
- Pandas 2.2.1
- Joblib 1.4.0
- OpenPyXL 3.1.5

### Hardware / IoT
- NodeMCU / ESP8266
- MAX30100 pulse oximeter sensor
- AD8232 ECG sensor
- Wi-Fi communication

### Email and Notification
- SMTP email sending through Gmail
- App password based email authentication

### Standard Library Modules Used
- `os`
- `re`
- `sys`
- `uuid`
- `json`
- `datetime`
- `zoneinfo`
- `urllib`
- `smtplib`
- `email.message`
- `dataclasses`
- `typing`
- `random`

---

## 3) Important Project Modules and Files

### Main Application
- `app.py`
  - Main Flask application
  - Login, OTP verification, onboarding, questionnaire, prediction, reports, PDF download, report sharing, admin dashboard, and sensor integration

### Prediction Module
- `prediction/Predict.py`
  - Standalone prediction script
  - Can run outside the web app
  - Uses the same ML pipeline and questionnaire-style inputs

### ML Pipeline and Training
- `model_building/pipeline.py`
  - Dataset cleaning
  - Feature engineering
  - Input preparation
  - Scoring helpers
- `model_building/train_lstm_regressor.py`
  - Trains the final hybrid ensemble
  - Saves the sequence model, tree models, scaler, encoders, and metadata
- `model_building/generate_report_graphs.py`
  - Generates the report-ready graph images

### Utility Modules
- `utils/otp.py`
  - Generates 6-digit OTPs
- `utils/mailer.py`
  - Sends OTP emails and report emails
- `utils/pdf.py`
  - Creates the PDF report
- `utils/risk.py`
  - Heuristic risk scoring used as a reference and fallback

### Frontend Templates
- `templates/base.html`
- `templates/login.html`
- `templates/verify.html`
- `templates/onboarding.html`
- `templates/user_dashboard.html`
- `templates/test.html`
- `templates/report.html`
- `templates/admin.html`
- `templates/about.html`
- `templates/services.html`
- `templates/contact.html`

### Data and Artifacts
- `dataset/health_dataset_10k_with_risk_sample_with_ECG.xlsx`
- `dataset/health_dataset_cleaned.csv`
- `dataset/health_dataset_augmented.csv`
- `dataset/health_dataset_holdout.csv`
- `models/risk_sequence_model.keras`
- `models/risk_tree_ensemble.pkl`
- `artifacts/scaler.pkl`
- `artifacts/label_encoders.pkl`
- `artifacts/model_metadata.json`

### Report Assets
- `report_assets/training_loss_curve.svg`
- `report_assets/training_mae_curve.svg`
- `report_assets/model_performance_summary.svg`
- `report_assets/predicted_vs_actual_sample.svg`
- `report_assets/output_risk_score_graph.svg`

### Generated Outputs
- `exports/`
  - Stores generated PDF reports

---

## 4) What the Project Actually Does

### User Flow
1. User logs in with **name + email**
2. OTP is sent to the email address
3. OTP is verified
4. User completes onboarding with age and gender
5. User opens the dashboard
6. User starts the questionnaire
7. Live sensor values are auto-fetched from NodeMCU when available
8. The ML model predicts a risk score and risk band
9. The report page shows the result
10. The report can be downloaded as PDF or shared by email

### Data Stored in MongoDB
- User profile details
- OTP verified account details
- Questionnaire responses
- ML prediction result
- Risk score
- Report timestamp
- Generated report metadata

---

## 5) Methods and Techniques Used

### Authentication and User Management
- Email-based login
- OTP verification
- Session-based authentication
- Admin account support
- User profile onboarding

### Questionnaire and Input Handling
- Multi-step questionnaire UI
- Client-side validation
- BMI auto-calculation from weight and height
- Input limits for weight and height
- Stress level selection using:
  - Low
  - Moderate
  - High

### Sensor Integration
- NodeMCU exposes sensor data over HTTP as JSON
- Flask fetches live sensor readings through the `/sensor/live` route
- The questionnaire auto-fills:
  - SpO2
  - Heart rate
  - ECG values

### Report Generation
- PDF report generation with ReportLab
- Downloadable report
- Email sharing of the PDF report
- Time shown in India Standard Time

### Visualization
- Risk gauge / speedometer style output on the report page
- Risk band display
- Confetti animation for low-risk style feedback
- Sample report graphs in SVG format

### Database Operations
- Insert user records
- Insert test/report records
- Fetch latest reports for dashboard and admin views
- Fetch individual reports by test ID

---

## 6) Machine Learning Algorithm Used

### Final ML Approach
The final model is a **hybrid ensemble regression pipeline** built for cardiovascular risk scoring.

It combines:
- **Bidirectional LSTM**
- **Bidirectional GRU**
- **ExtraTreesRegressor**
- **HistGradientBoostingRegressor**

### Why This Algorithm Was Used
This approach was chosen because the project contains mixed data:
- numeric health values
- categorical lifestyle information
- derived medical features
- sensor readings

The hybrid approach is useful because:
- the sequence model learns nonlinear relationships across feature groups
- tree-based models perform very well on tabular health data
- combining multiple models reduces single-model bias
- the final output becomes a more stable risk score
- it is more suitable than using only one architecture for all feature types

### Final Output of the Model
- Continuous risk score from **0 to 100**
- Converted into:
  - Low
  - Medium
  - High

### Training Strategy
- Cleaned dataset preparation
- Feature engineering
- Train/validation/test split
- Separate holdout dataset
- Sample weighting to handle imbalance
- Early stopping
- Learning rate reduction on plateau
- Weighted ensemble based on validation RMSE

---

## 7) Dataset Used

### Actual Dataset Type
- **Custom dataset**
- Not MIT-BIH
- Not PhysioNet

### Files Used
- Raw dataset: `health_dataset_10k_with_risk_sample_with_ECG.xlsx`
- Cleaned dataset: `health_dataset_cleaned.csv`
- Augmented training dataset: `health_dataset_augmented.csv`
- Separate holdout dataset: `health_dataset_holdout.csv`

### Data Preparation Performed
- Category normalization
- Physiological clipping
- BMI recomputation
- Derived feature creation
- Balanced synthetic augmentation
- Holdout generation for more honest testing

---

## 8) Key Features in the App

- Email OTP login
- User onboarding
- Admin dashboard
- Real-time questionnaire flow
- Live NodeMCU sensor integration
- Auto-filled SpO2 / heart rate / ECG fields
- ML risk prediction
- Risk score display
- Report download
- Report sharing by email
- MongoDB Atlas storage
- PDF report generation
- Responsive Bootstrap UI

---

## 9) Main Routes Used in the Flask App

- `/`
  - Login page
- `/verify`
  - OTP verification page
- `/onboarding`
  - Collects age and gender
- `/user/<userId>`
  - User dashboard
- `/test/<userId>`
  - Questionnaire page
- `/sensor/live`
  - Reads NodeMCU sensor data and returns JSON
- `/report/<testId>`
  - Report page
- `/report/<testId>/download`
  - PDF download
- `/report/<testId>/share`
  - Email sharing of report
- `/admin`
  - Admin dashboard
- `/logout`
  - Clears the session

---

## 10) Model Performance

### Final Ensemble Metrics
- Validation:
  - MAE: 0.5067
  - RMSE: 0.6473
  - R2: 0.99898
- Test:
  - MAE: 0.4876
  - RMSE: 0.6249
  - R2: 0.99906
- Holdout:
  - MAE: 3.6793
  - RMSE: 4.6167
  - R2: 0.8907

### Sequence Model Metrics
- Validation R2: 0.9965
- Test R2: 0.9968
- Holdout R2: 0.8603

### Baseline Tree Model Cross-Validation
- Extra Trees:
  - MAE: 0.5301
  - RMSE: 0.6680
  - R2: 0.9989
- HistGradientBoosting:
  - MAE: 0.2909
  - RMSE: 0.3604
  - R2: 0.9997

### Important Note
This is a **risk score regression system**, so the most meaningful metrics are:
- MAE
- RMSE
- R2

It is not a direct disease-classification model, so a confusion matrix is not the main evaluation method here.

---

## 11) Frontend Libraries Used

- **Bootstrap 5.3.3**
  - Responsive layout
  - Navbar
  - Cards
  - Buttons
  - Forms

- **Chart.js**
  - Used on the report page for risk visualization

- **Canvas Confetti**
  - Used on the report page for celebratory visual feedback

---

## 12) Hardware / IoT Integration

### Board
- NodeMCU / ESP8266

### Sensors
- MAX30100 pulse oximeter sensor
- AD8232 ECG sensor

### Communication
- Wi-Fi based HTTP communication
- NodeMCU exposes a `/data` endpoint that returns JSON values

### Values Used by the Website
- SpO2 -> questionnaire question for oxygen level
- Pulse rate -> questionnaire question for heart rate
- ECG values -> questionnaire question for ECG

### Why This Is Important
This allows the website to use live sensor readings instead of manual entry for the final three hardware-backed questions.

---

## 13) Configuration Variables Used

The project uses environment variables in `.env`:
- `SECRET_KEY`
- `MONGODB_URI`
- `MONGODB_DB`
- `PORT`
- `SMTP_HOST`
- `SMTP_PORT`
- `SMTP_USERNAME`
- `SMTP_PASSWORD`
- `MAIL_FROM`
- `SMTP_USE_TLS`
- `SENSOR_DEVICE_URL`

---

## 14) Testing and Verification Done in the Project

- Flask app runs locally
- MongoDB Atlas connection is active
- User login and OTP flow works
- Questionnaire flow works
- PDF reports are generated successfully
- Report emails can be sent through SMTP
- Prediction pipeline loads the trained model artifacts
- Sensor fetch logic is integrated with the NodeMCU endpoint
- Standalone prediction script is available

---

## 15) Final Team Split for 4 Members

### Member 1: Frontend and UI
- Login page
- OTP page
- Onboarding page
- Questionnaire page
- Dashboard page
- Report page design
- Responsive Bootstrap styling

### Member 2: Backend and Database
- Flask routing
- MongoDB Atlas integration
- Session management
- User/admin flow
- OTP verification logic
- Report storage and retrieval

### Member 3: Machine Learning
- Dataset cleaning
- Feature engineering
- Model training
- Hybrid ensemble logic
- Risk score prediction
- Performance evaluation

### Member 4: Hardware and Reporting
- NodeMCU sensor integration
- MAX30100 and AD8232 data capture
- Sensor JSON endpoint
- PDF report generation
- Email sharing of reports
- Chart/gauge visualization

---

## 16) Short Viva Summary

CardioClue is a Flask and MongoDB-based cardiovascular risk assessment system. It uses email OTP login, a structured health questionnaire, live NodeMCU sensor readings, and a hybrid ensemble ML model based on BiLSTM, BiGRU, Extra Trees, and HistGradientBoosting to predict a 0-100 risk score. The final risk is shown as Low, Medium, or High, and the report can be downloaded or shared by email.

