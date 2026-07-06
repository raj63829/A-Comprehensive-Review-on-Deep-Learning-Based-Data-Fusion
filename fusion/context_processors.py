from .models import Dataset

def active_dataset_processor(request):
    if request.user.is_authenticated:
        active = Dataset.objects.filter(is_active=True).first()
        if active:
            return {
                'active_dataset_name': active.filename,
                'active_dataset_rows': f"{active.row_count:,} records"
            }
    return {
        'active_dataset_name': 'DL_Data_Fusion_Dataset_50000.csv',
        'active_dataset_rows': '50,000 records'
    }
