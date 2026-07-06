from django.contrib import admin
from .models import TrainingRun, Prediction, Dataset

@admin.register(TrainingRun)
class TrainingRunAdmin(admin.ModelAdmin):
    list_display = ['model_name','accuracy','precision','recall','f1_score','training_time_sec','trained_at','is_active']
    list_filter = ['model_key','is_active']

@admin.register(Prediction)
class PredictionAdmin(admin.ModelAdmin):
    list_display = ['predicted_label','confidence','sensor_status','model_used','created_at']

@admin.register(Dataset)
class DatasetAdmin(admin.ModelAdmin):
    list_display = ['filename', 'uploaded_at', 'is_active', 'row_count']
    list_filter = ['is_active']
