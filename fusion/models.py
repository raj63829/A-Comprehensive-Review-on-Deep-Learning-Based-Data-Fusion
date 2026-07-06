from django.db import models

class TrainingRun(models.Model):
    MODEL_CHOICES = [
        ('rf', 'Random Forest'),
        ('knn', 'K-Nearest Neighbors'),
        ('svm', 'Support Vector Machine'),
        ('dt', 'Decision Tree'),
        ('lr', 'Logistic Regression'),
        ('ann', 'Artificial Neural Network'),
    ]
    model_name = models.CharField(max_length=100)
    model_key = models.CharField(max_length=10, choices=MODEL_CHOICES)
    accuracy = models.FloatField(default=0)
    precision = models.FloatField(default=0)
    recall = models.FloatField(default=0)
    f1_score = models.FloatField(default=0)
    confusion_matrix_img = models.CharField(max_length=500, blank=True)
    trained_at = models.DateTimeField(auto_now_add=True)
    training_time_sec = models.FloatField(default=0)
    is_active = models.BooleanField(default=True)

    class Meta:
        ordering = ['-trained_at']

    def __str__(self):
        return f"{self.model_name} ({self.accuracy:.2f}%)"


class Prediction(models.Model):
    camera_confidence = models.FloatField()
    lidar_distance_m = models.FloatField()
    radar_velocity_ms = models.FloatField()
    gps_latitude = models.FloatField()
    gps_longitude = models.FloatField()
    temperature_c = models.FloatField()
    humidity_percent = models.FloatField()
    accelerometer_x = models.FloatField()
    accelerometer_y = models.FloatField()
    accelerometer_z = models.FloatField()
    sensor_status = models.CharField(max_length=20)
    predicted_label = models.CharField(max_length=20)
    confidence = models.FloatField(default=0)
    model_used = models.ForeignKey(TrainingRun, on_delete=models.SET_NULL, null=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']


class Dataset(models.Model):
    filename = models.CharField(max_length=255)
    file = models.FileField(upload_to='datasets/')
    uploaded_at = models.DateTimeField(auto_now_add=True)
    is_active = models.BooleanField(default=False)
    row_count = models.IntegerField(default=0)

    class Meta:
        ordering = ['-uploaded_at']

    def __str__(self):
        return f"{self.filename} ({self.row_count} rows)"

