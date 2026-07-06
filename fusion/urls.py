from django.urls import path, include
from rest_framework.routers import DefaultRouter
from . import views, api_views

router = DefaultRouter()
router.register(r'datasets', api_views.DatasetViewSet)
router.register(r'training-runs', api_views.TrainingRunViewSet)
router.register(r'predictions', api_views.PredictionViewSet)

urlpatterns = [
    path('api/', include(router.urls)),

    path('',            views.login_view,      name='login'),
    path('login/',      views.login_view,      name='login'),
    path('logout/',     views.logout_view,     name='logout'),
    path('register/',   views.register_view,   name='register'),
    path('dashboard/',  views.dashboard,       name='dashboard'),
    path('train/',      views.train_view,      name='train'),
    path('train/run/',  views.train_model_ajax,name='train_model_ajax'),
    path('train/logs/', views.train_logs_view, name='train_logs'),
    path('model/<int:pk>/', views.model_detail,name='model_detail'),
    path('compare/',    views.compare_view,    name='compare'),
    path('predict/',    views.predict_view,    name='predict'),
    path('visualize/',  views.visualize_view,  name='visualize'),
    
    # Dataset Management
    path('datasets/',   views.dataset_upload_view, name='dataset_upload'),
    path('datasets/<int:pk>/active/', views.dataset_set_active, name='dataset_set_active'),
    path('datasets/<int:pk>/delete/', views.dataset_delete, name='dataset_delete'),
    path('datasets/<int:pk>/preview/', views.dataset_preview_view, name='dataset_preview'),
]
