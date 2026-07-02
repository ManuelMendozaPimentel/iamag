"""
Módulo de Machine Learning - Carga y uso del modelo
"""
import joblib
import json
import numpy as np
import pandas as pd
from config import Config

class ParkinsonMLModel:
    """Encapsula el modelo ML de Parkinson"""
    
    def __init__(self):
        self.modelo = None
        self.scaler = None
        self.metadata = None
        self._cargar_modelo()
    
    def _cargar_modelo(self):
        """Carga el modelo, scaler y metadata"""
        print("📦 Cargando modelo ML...")
        
        try:
            self.modelo = joblib.load(Config.MODEL_PATH)
            self.scaler = joblib.load(Config.SCALER_PATH)
            
            with open(Config.METADATA_PATH, 'r') as f:
                self.metadata = json.load(f)
            
            print(f"✓ Modelo cargado: {Config.MODEL_VERSION}")
            print(f"✓ Threshold: {Config.THRESHOLD}")
            print(f"✓ Features esperadas: {len(Config.FEATURES_ESPERADAS)}")
        except Exception as e:
            raise Exception(f"Error al cargar modelo: {str(e)}")
    
    def predecir(self, features_dict):
        """
        Realizar predicción con nuevas features
        
        Args:
            features_dict: Diccionario con las 77 features
        
        Returns:
            Diccionario con resultado de la predicción
        """
        # Validar features
        features_faltantes = [f for f in Config.FEATURES_ESPERADAS if f not in features_dict]
        if features_faltantes:
            raise ValueError(f"Faltan features: {features_faltantes[:5]}...")
        
        # Crear DataFrame en orden correcto
        features_df = pd.DataFrame([{f: features_dict[f] for f in Config.FEATURES_ESPERADAS}])
        
        # Escalar
        features_scaled = self.scaler.transform(features_df)
        
        # Predecir probabilidad
        probabilidad = self.modelo.predict_proba(features_scaled)[0][1]  # Prob de Parkinson
        
        # Aplicar threshold
        prediccion = 1 if probabilidad >= Config.THRESHOLD else 0
        
        # Calcular confianza
        confianza = max(probabilidad, 1 - probabilidad) * 100
        
        return {
            'prediccion': int(prediccion),
            'prediccion_label': 'Parkinson' if prediccion == 1 else 'Sano',
            'probabilidad_parkinson': float(probabilidad * 100),
            'probabilidad_sano': float((1 - probabilidad) * 100),
            'confianza': float(confianza),
            'modelo_version': Config.MODEL_VERSION,
            'threshold_usado': Config.THRESHOLD,
            'recomendacion': self._generar_recomendacion(prediccion, probabilidad)
        }
    
    def _generar_recomendacion(self, prediccion, probabilidad):
        """Genera recomendación clínica basada en predicción"""
        if probabilidad >= 0.80:
            return 'Alta probabilidad de Parkinson. Se recomienda evaluación neurológica urgente.'
        elif probabilidad >= 0.64:
            return 'Probabilidad moderada-alta de Parkinson. Se recomienda evaluación médica.'
        elif probabilidad >= 0.50:
            return 'Probabilidad moderada. Se sugiere seguimiento y evaluación médica.'
        else:
            return 'Baja probabilidad de Parkinson. Continuar monitoreo rutinario.'
    
    def obtener_info(self):
        """Retorna información del modelo"""
        return {
            'version': Config.MODEL_VERSION,
            'algoritmo': 'Random Forest con SMOTE',
            'threshold': Config.THRESHOLD,
            'features_count': len(Config.FEATURES_ESPERADAS),
            'metricas': self.metadata.get('metricas_finales', {}) if self.metadata else {}
        }