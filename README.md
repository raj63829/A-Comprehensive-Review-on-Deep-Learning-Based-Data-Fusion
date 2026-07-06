# DataFusion AI — Deep Learning-Based Multisensor Data Fusion System
### B.Tech Final Year Project | Django + Scikit-Learn

---

## Project Title
**"Deep Learning-Based Multisensor Data Fusion System for Intelligent Decision Making Using Django Framework"**

---

## Overview
A complete college-level Django web application that trains and compares 5 machine learning classifiers on a 50,000-record multisensor dataset. Predicts fusion target class (Safe / Caution / Danger / Emergency) from 11 sensor features.

## Tech Stack
- **Backend**: Django 5.x, Python 3.10+
- **ML**: Scikit-learn, Pandas, NumPy, Matplotlib, Seaborn, Joblib
- **Frontend**: Bootstrap 5, Chart.js, Vanilla JS
- **Database**: SQLite

## Features
- 6 ML/DL models: Random Forest, KNN, SVM, Decision Tree, Logistic Regression, and Artificial Neural Network (Keras DL)
- Live AJAX training with real-time epoch log console terminal
- Confusion Matrix visualization per model
- Grouped Bar + Line chart comparison
- Pie/Doughnut/Bar Chart.js visualizations
- Sensor input prediction form with confidence score
- Dataset CSV upload, missing values preprocessing, and row table previews
- Django REST Framework (DRF) APIs for training runs, predictions, and datasets
- Admin dashboard

---

## Setup Instructions

### 1. Install Dependencies
```bash
pip install django scikit-learn pandas numpy matplotlib seaborn joblib
```

### 2. Run Migrations
```bash
cd datafusion_project
python manage.py migrate
```

### 3. Create Admin User
```bash
python manage.py createsuperuser
```
Or use defaults: **admin / admin123**

### 4. Start Server
```bash
python manage.py runserver
```

### 5. Open Browser
```
http://127.0.0.1:8000/
```

---

## Default Credentials
| Username | Password |
|----------|----------|
| admin    | admin123 |

---

## Dataset
- **File**: `fusion/DL_Data_Fusion_Dataset_50000.csv`
- **Records**: 50,000
- **Features**: camera_confidence, lidar_distance_m, radar_velocity_ms, gps_latitude, gps_longitude, temperature_c, humidity_percent, accelerometer_x, accelerometer_y, accelerometer_z, sensor_status
- **Target**: fusion_target (safe, caution, danger, emergency)

---

## Project Structure
```
datafusion_project/
├── datafusion_project/   # Django settings, urls
├── fusion/               # Main app
│   ├── ml_engine.py      # ML training, prediction, charts
│   ├── models.py         # TrainingRun, Prediction
│   ├── views.py          # All views
│   ├── forms.py          # PredictionForm
│   ├── templatetags/     # Custom filters
│   └── templates/        # HTML pages
├── media/models/         # Saved .pkl files
└── README.md
```

---

## Pages
| URL | Description |
|-----|-------------|
| `/` | Login |
| `/dashboard/` | Stats + Model Overview |
| `/train/` | Train 6 Models with live logs console |
| `/compare/` | Side-by-side Comparison |
| `/predict/` | Sensor Input → Prediction |
| `/visualize/` | Charts & Visualizations |
| `/datasets/` | Dataset Upload, Row Preview, & Selection |
| `/admin/` | Django Admin Panel |

---

## Django REST Framework API Endpoints
All API endpoints are fully serializable and accessible under the `/api/` path:

| Endpoint | HTTP Methods | Description |
|----------|--------------|-------------|
| `/api/datasets/` | GET, POST, PUT, DELETE | Retrieve, upload, or manage datasets. |
| `/api/training-runs/` | GET, POST, PUT, DELETE | Retrieve details of ML/DL training runs. |
| `/api/predictions/` | GET, POST | Retrieve prediction history or save new predictions. |

