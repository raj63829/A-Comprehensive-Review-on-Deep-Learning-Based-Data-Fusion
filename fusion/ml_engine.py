import os, io, base64, time, joblib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)
from django.conf import settings

DATASET_PATH = os.path.join(os.path.dirname(__file__), 'DL_Data_Fusion_Dataset_50000.csv')

MODELS = {
    'rf':  ('Random Forest',           RandomForestClassifier(n_estimators=100, random_state=42)),
    'knn': ('K-Nearest Neighbors',     KNeighborsClassifier(n_neighbors=7)),
    'svm': ('Support Vector Machine',  CalibratedClassifierCV(LinearSVC(max_iter=2000, random_state=42))),
    'dt':  ('Decision Tree',           DecisionTreeClassifier(max_depth=10, random_state=42)),
    'lr':  ('Logistic Regression',     LogisticRegression(max_iter=500, random_state=42)),
    'ann': ('Artificial Neural Network', None),
}

TARGET_CLASSES = ['caution', 'danger', 'emergency', 'safe']
SENSOR_STATUS_MAP = {'normal': 0, 'warning': 1, 'critical': 2}
TARGET_MAP = {'caution': 0, 'danger': 1, 'emergency': 2, 'safe': 3}
TARGET_DISPLAY = {0: 'Caution', 1: 'Danger', 2: 'Emergency', 3: 'Safe'}

BADGE_COLORS = {
    'safe': '#00d084', 'caution': '#fcb900',
    'danger': '#ff6900', 'emergency': '#cf2e2e'
}

def get_active_dataset_path():
    try:
        from .models import Dataset
        active = Dataset.objects.filter(is_active=True).first()
        if active and active.file and os.path.exists(active.file.path):
            return active.file.path
    except Exception:
        pass
    return DATASET_PATH

def load_and_preprocess():
    path = get_active_dataset_path()
    df = pd.read_csv(path)
    
    # Preprocessing: Handle missing values (NaNs)
    numeric_cols = df.select_dtypes(include='number').columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
    categorical_cols = df.select_dtypes(exclude='number').columns
    for col in categorical_cols:
        if not df[col].mode().empty:
            df[col] = df[col].fillna(df[col].mode()[0])
        else:
            df[col] = df[col].fillna('unknown')
            
    df['sensor_status_enc'] = df['sensor_status'].map(SENSOR_STATUS_MAP).fillna(0).astype(int)
    df['target_enc'] = df['fusion_target'].map(TARGET_MAP).fillna(0).astype(int)
    features = ['camera_confidence','lidar_distance_m','radar_velocity_ms',
                'gps_latitude','gps_longitude','temperature_c','humidity_percent',
                'accelerometer_x','accelerometer_y','accelerometer_z','sensor_status_enc']
    X = df[features].values
    y = df['target_enc'].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, y, scaler, df

def log_to_training_file(message):
    log_dir = os.path.join(settings.MEDIA_ROOT, 'models')
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, 'training.log')
    with open(log_path, 'a', encoding='utf-8') as f:
        f.write(message + '\n')

def clear_training_log():
    log_dir = os.path.join(settings.MEDIA_ROOT, 'models')
    log_path = os.path.join(log_dir, 'training.log')
    if os.path.exists(log_path):
        try:
            os.remove(log_path)
        except Exception:
            pass

def fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=100,
                facecolor='#0d1117', edgecolor='none')
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    return b64

def generate_confusion_matrix_img(y_test, y_pred, model_name):
    cm = confusion_matrix(y_test, y_pred, labels=[0,1,2,3])
    labels = ['Caution', 'Danger', 'Emergency', 'Safe']
    fig, ax = plt.subplots(figsize=(6, 5))
    fig.patch.set_facecolor('#0d1117')
    ax.set_facecolor('#161b22')
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels, ax=ax,
                linewidths=0.5, linecolor='#30363d',
                annot_kws={'size': 12, 'color': 'white'})
    ax.set_title(f'{model_name}\nConfusion Matrix', color='#e6edf3', fontsize=13, pad=12)
    ax.set_xlabel('Predicted', color='#8b949e', fontsize=10)
    ax.set_ylabel('Actual', color='#8b949e', fontsize=10)
    ax.tick_params(colors='#8b949e')
    for spine in ax.spines.values():
        spine.set_edgecolor('#30363d')
    plt.tight_layout()
    return fig_to_b64(fig)

def train_model(model_key):
    from .models import TrainingRun
    name, clf = MODELS[model_key]

    clear_training_log()
    log_to_training_file(f"=== Starting Training for {name} ===")
    log_to_training_file("Loading and preprocessing active dataset...")
    X, y, scaler, df = load_and_preprocess()
    
    log_to_training_file(f"Splitting data into 80% train and 20% test sets (Total samples: {len(df)})...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    model_dir = os.path.join(settings.MEDIA_ROOT, 'models')
    os.makedirs(model_dir, exist_ok=True)

    t0 = time.time()
    if model_key == 'ann':
        # Train Deep Learning Model (Keras ANN)
        log_to_training_file("Initializing TensorFlow Keras Sequential ANN...")
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import Dense, Input
        from tensorflow.keras.callbacks import Callback
        
        class EpochLoggingCallback(Callback):
            def on_epoch_end(self, epoch, logs=None):
                logs = logs or {}
                loss = logs.get('loss', 0)
                accuracy = logs.get('accuracy', 0) * 100
                log_to_training_file(f"Epoch {epoch+1}/50 - loss: {loss:.4f} - accuracy: {accuracy:.2f}%")
        
        clf = Sequential([
            Input(shape=(11,)),
            Dense(128, activation='relu'),
            Dense(64, activation='relu'),
            Dense(32, activation='relu'),
            Dense(4, activation='softmax')
        ])
        log_to_training_file("Compiling ANN model with Adam optimizer and sparse crossentropy loss...")
        clf.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        
        log_to_training_file("Training Artificial Neural Network for 50 epochs (batch size 32)...")
        clf.fit(X_train, y_train, epochs=50, batch_size=32, verbose=0, callbacks=[EpochLoggingCallback()])
        elapsed = round(time.time() - t0, 2)

        # predictions and metrics
        log_to_training_file("Evaluating ANN model on test set...")
        y_pred_probs = clf.predict(X_test)
        y_pred = np.argmax(y_pred_probs, axis=1)

        # save model
        log_to_training_file("Saving trained ANN model to disk in H5 format...")
        clf.save(os.path.join(model_dir, 'ann_model.h5'))
    else:
        from sklearn.base import clone
        clf = clone(clf)
        log_to_training_file(f"Fitting classifier model ({name}) on training data...")
        clf.fit(X_train, y_train)
        elapsed = round(time.time() - t0, 2)

        log_to_training_file("Evaluating model on test set...")
        y_pred = clf.predict(X_test)

        # save model
        log_to_training_file(f"Saving trained model to disk ({model_key}_model.pkl)...")
        joblib.dump(clf, os.path.join(model_dir, f'{model_key}_model.pkl'))

    # save scaler for both
    joblib.dump(scaler, os.path.join(model_dir, f'{model_key}_scaler.pkl'))

    acc   = round(accuracy_score(y_test, y_pred) * 100, 2)
    prec  = round(precision_score(y_test, y_pred, average='weighted', zero_division=0) * 100, 2)
    rec   = round(recall_score(y_test, y_pred, average='weighted', zero_division=0) * 100, 2)
    f1    = round(f1_score(y_test, y_pred, average='weighted', zero_division=0) * 100, 2)
    cm_b64 = generate_confusion_matrix_img(y_test, y_pred, name)

    log_to_training_file("Generating confusion matrix plot...")
    log_to_training_file(f"Results: Accuracy={acc}%, Precision={prec}%, Recall={rec}%, F1-Score={f1}%")
    log_to_training_file(f"Training completed in {elapsed} seconds.")

    # deactivate previous runs of same key
    TrainingRun.objects.filter(model_key=model_key).update(is_active=False)

    run = TrainingRun.objects.create(
        model_name=name, model_key=model_key,
        accuracy=acc, precision=prec, recall=rec, f1_score=f1,
        confusion_matrix_img=cm_b64,
        training_time_sec=elapsed,
    )
    return run

def predict_single(model_key, input_data):
    model_dir = os.path.join(settings.MEDIA_ROOT, 'models')
    scaler = joblib.load(os.path.join(model_dir, f'{model_key}_scaler.pkl'))
    X = np.array([[
        input_data['camera_confidence'],
        input_data['lidar_distance_m'],
        input_data['radar_velocity_ms'],
        input_data['gps_latitude'],
        input_data['gps_longitude'],
        input_data['temperature_c'],
        input_data['humidity_percent'],
        input_data['accelerometer_x'],
        input_data['accelerometer_y'],
        input_data['accelerometer_z'],
        SENSOR_STATUS_MAP.get(input_data['sensor_status'], 0),
    ]])
    X_scaled = scaler.transform(X)

    if model_key == 'ann':
        from tensorflow.keras.models import load_model
        clf = load_model(os.path.join(model_dir, 'ann_model.h5'))
        probs = clf.predict(X_scaled)[0]
        pred = np.argmax(probs)
        conf = round(probs[pred] * 100, 2)
    else:
        clf    = joblib.load(os.path.join(model_dir, f'{model_key}_model.pkl'))
        pred = clf.predict(X_scaled)[0]
        if hasattr(clf, 'predict_proba'):
            conf = round(clf.predict_proba(X_scaled)[0][pred] * 100, 2)
        else:
            conf = 100.0
    label = TARGET_DISPLAY[pred].lower()
    return label, conf

def get_dataset_stats():
    path = get_active_dataset_path()
    df = pd.read_csv(path)
    vc = df['fusion_target'].value_counts().to_dict()
    sc = df['sensor_status'].value_counts().to_dict()
    return {
        'total': len(df),
        'target_counts': vc,
        'sensor_counts': sc,
        'feature_means': df.select_dtypes(include='number').mean().round(3).to_dict(),
        'name': os.path.basename(path),
    }

def generate_comparison_charts(runs):
    """Returns base64 bar and radar chart for model comparison."""
    if not runs:
        return None, None

    names  = [r.model_name for r in runs]
    accs   = [r.accuracy   for r in runs]
    precs  = [r.precision  for r in runs]
    recs   = [r.recall     for r in runs]
    f1s    = [r.f1_score   for r in runs]

    x = np.arange(len(names))
    width = 0.2
    colors = ['#58a6ff','#3fb950','#f78166','#d2a8ff']

    # --- Grouped Bar Chart ---
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor('#0d1117')
    ax.set_facecolor('#161b22')
    ax.bar(x - 1.5*width, accs,  width, label='Accuracy',  color=colors[0], alpha=0.9)
    ax.bar(x - 0.5*width, precs, width, label='Precision', color=colors[1], alpha=0.9)
    ax.bar(x + 0.5*width, recs,  width, label='Recall',    color=colors[2], alpha=0.9)
    ax.bar(x + 1.5*width, f1s,   width, label='F1-Score',  color=colors[3], alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(names, color='#8b949e', fontsize=9)
    ax.set_ylim(0, 110)
    ax.set_ylabel('Score (%)', color='#8b949e')
    ax.set_title('Model Performance Comparison', color='#e6edf3', fontsize=13)
    ax.legend(facecolor='#161b22', edgecolor='#30363d', labelcolor='#8b949e')
    ax.tick_params(colors='#8b949e')
    ax.yaxis.grid(True, color='#21262d', linestyle='--', alpha=0.7)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_edgecolor('#30363d')
    plt.tight_layout()
    bar_b64 = fig_to_b64(fig)

    # --- Line Chart (metrics per model) ---
    fig2, ax2 = plt.subplots(figsize=(10, 4))
    fig2.patch.set_facecolor('#0d1117')
    ax2.set_facecolor('#161b22')
    ax2.plot(names, accs,  marker='o', color=colors[0], label='Accuracy',  linewidth=2)
    ax2.plot(names, precs, marker='s', color=colors[1], label='Precision', linewidth=2)
    ax2.plot(names, recs,  marker='^', color=colors[2], label='Recall',    linewidth=2)
    ax2.plot(names, f1s,   marker='D', color=colors[3], label='F1-Score',  linewidth=2)
    ax2.set_ylim(0, 110)
    ax2.set_ylabel('Score (%)', color='#8b949e')
    ax2.set_title('Metric Trends Across Models', color='#e6edf3', fontsize=13)
    ax2.legend(facecolor='#161b22', edgecolor='#30363d', labelcolor='#8b949e')
    ax2.tick_params(colors='#8b949e')
    ax2.yaxis.grid(True, color='#21262d', linestyle='--', alpha=0.7)
    ax2.set_axisbelow(True)
    for spine in ax2.spines.values():
        spine.set_edgecolor('#30363d')
    plt.tight_layout()
    line_b64 = fig_to_b64(fig2)

    return bar_b64, line_b64
