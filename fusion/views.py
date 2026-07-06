import json
from django.shortcuts import render, redirect, get_object_or_404
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from django.http import JsonResponse
from django.views.decorators.http import require_POST

import os
from .models import TrainingRun, Prediction, Dataset
from .forms import PredictionForm
from . import ml_engine

# ── Auth ─────────────────────────────────────────────────────────────────────

def login_view(request):
    if request.user.is_authenticated:
        return redirect('dashboard')
    if request.method == 'POST':
        user = authenticate(request,
                            username=request.POST['username'],
                            password=request.POST['password'])
        if user:
            login(request, user)
            return redirect('dashboard')
        messages.error(request, 'Invalid credentials. Please try again.')
    return render(request, 'fusion/login.html')

def logout_view(request):
    logout(request)
    return redirect('login')

def register_view(request):
    if request.user.is_authenticated:
        return redirect('dashboard')
    if request.method == 'POST':
        u = request.POST.get('username')
        p = request.POST.get('password')
        e = request.POST.get('email', '')
        from django.contrib.auth.models import User
        if User.objects.filter(username=u).exists():
            messages.error(request, 'Username already taken.')
        else:
            user = User.objects.create_user(username=u, password=p, email=e)
            login(request, user)
            messages.success(request, f'Welcome, {u}! Your account has been created.')
            return redirect('dashboard')
    return render(request, 'fusion/register.html')

# ── Dashboard ─────────────────────────────────────────────────────────────────

@login_required
def dashboard(request):
    runs = TrainingRun.objects.filter(is_active=True)
    stats = ml_engine.get_dataset_stats()
    total_preds = Prediction.objects.count()
    # Chart.js data
    target_labels = list(stats['target_counts'].keys())
    target_values = list(stats['target_counts'].values())
    sensor_labels = list(stats['sensor_counts'].keys())
    sensor_values = list(stats['sensor_counts'].values())
    return render(request, 'fusion/dashboard.html', {
        'runs': runs,
        'stats': stats,
        'total_preds': total_preds,
        'target_labels': json.dumps(target_labels),
        'target_values': json.dumps(target_values),
        'sensor_labels': json.dumps(sensor_labels),
        'sensor_values': json.dumps(sensor_values),
    })

# ── Training ──────────────────────────────────────────────────────────────────

@login_required
def train_view(request):
    models_list = [(k, v[0]) for k, v in ml_engine.MODELS.items()]
    existing = {r.model_key: r for r in TrainingRun.objects.filter(is_active=True)}
    return render(request, 'fusion/train.html', {
        'models_list': models_list,
        'existing': existing,
    })

@login_required
@require_POST
def train_model_ajax(request):
    model_key = request.POST.get('model_key')
    if model_key not in ml_engine.MODELS:
        return JsonResponse({'error': 'Invalid model'}, status=400)
    try:
        run = ml_engine.train_model(model_key)
        return JsonResponse({
            'id': run.id,
            'model_name': run.model_name,
            'accuracy': run.accuracy,
            'precision': run.precision,
            'recall': run.recall,
            'f1_score': run.f1_score,
            'training_time': run.training_time_sec,
            'cm_img': run.confusion_matrix_img,
        })
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)

@login_required
def train_logs_view(request):
    log_path = os.path.join(settings.MEDIA_ROOT, 'models', 'training.log')
    logs = "Console ready. Waiting for training to start..."
    if os.path.exists(log_path):
        try:
            with open(log_path, 'r', encoding='utf-8') as f:
                logs = f.read()
        except Exception as e:
            logs = f"Error reading logs: {str(e)}"
    return JsonResponse({'logs': logs})

# ── Model Detail ──────────────────────────────────────────────────────────────

@login_required
def model_detail(request, pk):
    run = get_object_or_404(TrainingRun, pk=pk)
    return render(request, 'fusion/model_detail.html', {'run': run})

# ── Comparison ────────────────────────────────────────────────────────────────

@login_required
def compare_view(request):
    runs = list(TrainingRun.objects.filter(is_active=True))
    bar_chart, line_chart = ml_engine.generate_comparison_charts(runs)
    return render(request, 'fusion/compare.html', {
        'runs': runs,
        'bar_chart': bar_chart,
        'line_chart': line_chart,
    })

# ── Prediction ────────────────────────────────────────────────────────────────

@login_required
def predict_view(request):
    active_runs = TrainingRun.objects.filter(is_active=True)
    form = PredictionForm()
    result = None

    if request.method == 'POST':
        form = PredictionForm(request.POST)
        model_key = request.POST.get('model_key', 'rf')
        if form.is_valid():
            cd = form.cleaned_data
            try:
                label, conf = ml_engine.predict_single(model_key, cd)
                run = TrainingRun.objects.filter(model_key=model_key, is_active=True).first()
                Prediction.objects.create(
                    **{k: cd[k] for k in cd if k != 'sensor_status'},
                    sensor_status=cd['sensor_status'],
                    predicted_label=label,
                    confidence=conf,
                    model_used=run,
                )
                result = {'label': label, 'conf': conf, 'model': run.model_name if run else model_key}
            except Exception as e:
                messages.error(request, f'Prediction error: {e}')

    recent_preds = Prediction.objects.select_related('model_used')[:10]
    return render(request, 'fusion/predict.html', {
        'form': form,
        'active_runs': active_runs,
        'result': result,
        'recent_preds': recent_preds,
    })

# ── Visualizations ────────────────────────────────────────────────────────────

@login_required
def visualize_view(request):
    stats = ml_engine.get_dataset_stats()
    runs  = list(TrainingRun.objects.filter(is_active=True))
    bar_chart, line_chart = ml_engine.generate_comparison_charts(runs)

    target_labels = list(stats['target_counts'].keys())
    target_values = list(stats['target_counts'].values())
    sensor_labels = list(stats['sensor_counts'].keys())
    sensor_values = list(stats['sensor_counts'].values())

    return render(request, 'fusion/visualize.html', {
        'stats': stats,
        'bar_chart': bar_chart,
        'line_chart': line_chart,
        'target_labels': json.dumps(target_labels),
        'target_values': json.dumps(target_values),
        'sensor_labels': json.dumps(sensor_labels),
        'sensor_values': json.dumps(sensor_values),
    })

# ── Dataset Management ─────────────────────────────────────────────────────────

@login_required
def dataset_upload_view(request):
    import pandas as pd
    if request.method == 'POST':
        csv_file = request.FILES.get('csv_file')
        if not csv_file:
            messages.error(request, 'No file uploaded.')
        elif not csv_file.name.endswith('.csv'):
            messages.error(request, 'Only CSV files are allowed.')
        else:
            try:
                # read CSV to validate and count rows
                df = pd.read_csv(csv_file)
                required = [
                    'camera_confidence', 'lidar_distance_m', 'radar_velocity_ms',
                    'gps_latitude', 'gps_longitude', 'temperature_c', 'humidity_percent',
                    'accelerometer_x', 'accelerometer_y', 'accelerometer_z',
                    'sensor_status', 'fusion_target'
                ]
                missing = [col for col in required if col not in df.columns]
                if missing:
                    messages.error(request, f'Invalid columns. Missing: {", ".join(missing)}')
                else:
                    # Save model instance
                    ds = Dataset.objects.create(
                        filename=csv_file.name,
                        file=csv_file,
                        row_count=len(df),
                        is_active=False
                    )
                    messages.success(request, f'Dataset "{ds.filename}" uploaded successfully ({ds.row_count} rows).')
            except Exception as e:
                messages.error(request, f'Error reading CSV: {str(e)}')
        return redirect('dataset_upload')

    datasets = Dataset.objects.all()
    # active dataset check
    active_dataset = Dataset.objects.filter(is_active=True).first()
    return render(request, 'fusion/datasets.html', {
        'datasets': datasets,
        'active_dataset': active_dataset,
    })

@login_required
def dataset_set_active(request, pk):
    # Deactivate all
    Dataset.objects.all().update(is_active=False)
    if pk > 0:
        # Activate target
        ds = get_object_or_404(Dataset, pk=pk)
        ds.is_active = True
        ds.save()
        messages.success(request, f'Dataset "{ds.filename}" set as active training dataset.')
    else:
        messages.success(request, 'System Default dataset set as active training dataset.')
    return redirect('dataset_upload')

@login_required
def dataset_delete(request, pk):
    ds = get_object_or_404(Dataset, pk=pk)
    # Delete file
    if ds.file and os.path.exists(ds.file.path):
        try:
            os.remove(ds.file.path)
        except Exception:
            pass
    filename = ds.filename
    ds.delete()
    messages.success(request, f'Dataset "{filename}" deleted.')
    return redirect('dataset_upload')

@login_required
def dataset_preview_view(request, pk):
    import pandas as pd
    try:
        if pk == 0:
            path = ml_engine.DATASET_PATH
            filename = "System Default (DL_Data_Fusion_Dataset_50000.csv)"
        else:
            ds = get_object_or_404(Dataset, pk=pk)
            path = ds.file.path
            filename = ds.filename

        if not os.path.exists(path):
            return JsonResponse({'error': 'Dataset file does not exist.'}, status=404)
        
        df = pd.read_csv(path)
        columns = list(df.columns)
        preview_data = df.head(10).to_dict(orient='records')
        return JsonResponse({
            'filename': filename,
            'columns': columns,
            'data': preview_data,
            'total_rows': len(df)
        })
    except Exception as e:
        return JsonResponse({'error': f'Failed to parse dataset: {str(e)}'}, status=500)


