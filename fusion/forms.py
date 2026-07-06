from django import forms

class PredictionForm(forms.Form):
    SENSOR_CHOICES = [('normal','Normal'),('warning','Warning'),('critical','Critical')]
    camera_confidence = forms.FloatField(label='Camera Confidence (0-1)', min_value=0, max_value=1,
                                         widget=forms.NumberInput(attrs={'step':'0.01','placeholder':'e.g. 0.85'}))
    lidar_distance_m  = forms.FloatField(label='LiDAR Distance (m)', min_value=0,
                                          widget=forms.NumberInput(attrs={'step':'0.1','placeholder':'e.g. 12.5'}))
    radar_velocity_ms = forms.FloatField(label='Radar Velocity (m/s)',
                                          widget=forms.NumberInput(attrs={'step':'0.1','placeholder':'e.g. 5.0'}))
    gps_latitude      = forms.FloatField(label='GPS Latitude',
                                          widget=forms.NumberInput(attrs={'step':'0.000001','placeholder':'e.g. 17.3850'}))
    gps_longitude     = forms.FloatField(label='GPS Longitude',
                                          widget=forms.NumberInput(attrs={'step':'0.000001','placeholder':'e.g. 78.4867'}))
    temperature_c     = forms.FloatField(label='Temperature (°C)',
                                          widget=forms.NumberInput(attrs={'step':'0.1','placeholder':'e.g. 28.5'}))
    humidity_percent  = forms.FloatField(label='Humidity (%)', min_value=0, max_value=100,
                                          widget=forms.NumberInput(attrs={'step':'0.1','placeholder':'e.g. 65.0'}))
    accelerometer_x   = forms.FloatField(label='Accelerometer X',
                                          widget=forms.NumberInput(attrs={'step':'0.01','placeholder':'e.g. 0.12'}))
    accelerometer_y   = forms.FloatField(label='Accelerometer Y',
                                          widget=forms.NumberInput(attrs={'step':'0.01','placeholder':'e.g. -0.05'}))
    accelerometer_z   = forms.FloatField(label='Accelerometer Z',
                                          widget=forms.NumberInput(attrs={'step':'0.01','placeholder':'e.g. 9.81'}))
    sensor_status     = forms.ChoiceField(label='Sensor Status', choices=SENSOR_CHOICES)
