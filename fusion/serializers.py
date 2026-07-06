from rest_framework import serializers
from .models import Dataset, TrainingRun, Prediction

class DatasetSerializer(serializers.ModelSerializer):
    class Meta:
        model = Dataset
        fields = ['id', 'filename', 'file', 'uploaded_at', 'is_active', 'row_count']
        read_only_fields = ['uploaded_at', 'row_count']

class TrainingRunSerializer(serializers.ModelSerializer):
    class Meta:
        model = TrainingRun
        fields = [
            'id', 'model_name', 'model_key', 'accuracy', 'precision', 
            'recall', 'f1_score', 'confusion_matrix_img', 'trained_at', 
            'training_time_sec', 'is_active'
        ]
        read_only_fields = ['trained_at']

class PredictionSerializer(serializers.ModelSerializer):
    model_used_detail = TrainingRunSerializer(source='model_used', read_only=True)

    class Meta:
        model = Prediction
        fields = [
            'id', 'camera_confidence', 'lidar_distance_m', 'radar_velocity_ms',
            'gps_latitude', 'gps_longitude', 'temperature_c', 'humidity_percent',
            'accelerometer_x', 'accelerometer_y', 'accelerometer_z', 
            'sensor_status', 'predicted_label', 'confidence', 'model_used', 
            'model_used_detail', 'created_at'
        ]
        read_only_fields = ['predicted_label', 'confidence', 'created_at']
