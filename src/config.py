"""
Configuración de la aplicación
"""
import os
from dotenv import load_dotenv

# Cargar variables de entorno
load_dotenv()

class Config:
    """Configuración principal"""
    DATABASE_URL = os.getenv('DATABASE_URL')
    FLASK_ENV = os.getenv('FLASK_ENV', 'development')
    DEBUG = os.getenv('FLASK_DEBUG', 'true').lower() == 'true'
    PORT = int(os.getenv('API_PORT', 5000))
    
    # Configuración ML
    MODEL_PATH = os.getenv('MODEL_PATH', './modelos/Random_Forest_MEJORADO.pkl')
    SCALER_PATH = os.getenv('SCALER_PATH', './modelos/scaler_MEJORADO.pkl')
    METADATA_PATH = os.getenv('METADATA_PATH', './modelos/metadata_MEJORADO.json')
    MODEL_VERSION = os.getenv('MODEL_VERSION', 'Random_Forest_v1.0')
    THRESHOLD = float(os.getenv('THRESHOLD', 0.640))
    
    # Features esperadas (77 features del modelo)
    FEATURES_ESPERADAS = [
    'age',
    'left_accel_mean',
    'left_accel_std',
    'left_accel_max',
    'left_accel_rms',
    'left_accel_energy',
    'left_gyro_mean',
    'left_gyro_std',
    'left_gyro_max',
    'left_gyro_rms',
    'left_gyro_energy',
    'left_accel_x_mean',
    'left_accel_x_std',
    'left_accel_x_max',
    'left_accel_y_mean',
    'left_accel_y_std',
    'left_accel_y_max',
    'left_accel_z_mean',
    'left_accel_z_std',
    'left_accel_z_max',
    'left_gyro_x_mean',
    'left_gyro_x_std',
    'left_gyro_x_max',
    'left_gyro_y_mean',
    'left_gyro_y_std',
    'left_gyro_y_max',
    'left_gyro_z_mean',
    'left_gyro_z_std',
    'left_gyro_z_max',
    'left_freq_dominante',
    'left_potencia_tremor',
    'left_potencia_postural',
    'left_ratio_tremor_postural',
    'left_skewness',
    'left_kurtosis',
    'left_coef_variacion',
    'left_zero_crossing_rate',
    'left_autocorrelacion',
    'right_accel_mean',
    'right_accel_std',
    'right_accel_max',
    'right_accel_rms',
    'right_accel_energy',
    'right_gyro_mean',
    'right_gyro_std',
    'right_gyro_max',
    'right_gyro_rms',
    'right_gyro_energy',
    'right_accel_x_mean',
    'right_accel_x_std',
    'right_accel_x_max',
    'right_accel_y_mean',
    'right_accel_y_std',
    'right_accel_y_max',
    'right_accel_z_mean',
    'right_accel_z_std',
    'right_accel_z_max',
    'right_gyro_x_mean',
    'right_gyro_x_std',
    'right_gyro_x_max',
    'right_gyro_y_mean',
    'right_gyro_y_std',
    'right_gyro_y_max',
    'right_gyro_z_mean',
    'right_gyro_z_std',
    'right_gyro_z_max',
    'right_freq_dominante',
    'right_potencia_tremor',
    'right_potencia_postural',
    'right_ratio_tremor_postural',
    'right_skewness',
    'right_kurtosis',
    'right_coef_variacion',
    'right_zero_crossing_rate',
    'right_autocorrelacion',
    'asimetria_magnitud',
    'coordinacion_bilateral',
    'age.1',
]
