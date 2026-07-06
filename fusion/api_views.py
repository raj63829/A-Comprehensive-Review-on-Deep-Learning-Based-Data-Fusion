from rest_framework import viewsets, permissions
from .models import Dataset, TrainingRun, Prediction
from .serializers import DatasetSerializer, TrainingRunSerializer, PredictionSerializer

class DatasetViewSet(viewsets.ModelViewSet):
    queryset = Dataset.objects.all()
    serializer_class = DatasetSerializer
    permission_classes = [permissions.AllowAny]

class TrainingRunViewSet(viewsets.ModelViewSet):
    queryset = TrainingRun.objects.all()
    serializer_class = TrainingRunSerializer
    permission_classes = [permissions.AllowAny]

class PredictionViewSet(viewsets.ModelViewSet):
    queryset = Prediction.objects.all()
    serializer_class = PredictionSerializer
    permission_classes = [permissions.AllowAny]
