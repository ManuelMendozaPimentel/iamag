"""
Identificar las features exactas que usó el modelo entrenado
"""
import pandas as pd
import joblib
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
from config import Config

print("="*70)
print("IDENTIFICACIÓN DE FEATURES DEL MODELO")
print("="*70)

# Cargar scaler para ver cuántas features espera
scaler = joblib.load(Config.SCALER_PATH)
print(f"\n✓ Scaler espera: {scaler.n_features_in_} features")

# Cargar el dataset original que se usó para entrenar
# El modelo se entrenó con datos_comparativa.csv
dataset_path = '../../fase1_evaluacion/resultados/datos_comparativa.csv'

try:
    df = pd.read_csv(dataset_path)
    print(f"✓ Dataset cargado: {len(df)} muestras")
    
    # Columnas a excluir (metadata)
    exclude_cols = ['patient_id', 'task', 'condition', 'gender', 'label']
    
    # Obtener solo columnas numéricas (features reales)
    feature_cols = [c for c in df.columns if c not in exclude_cols and df[c].dtype in ['float64', 'int64']]
    
    print(f"✓ Features reales usadas en entrenamiento: {len(feature_cols)}")
    
    # Comparar con config.py
    from config import Config
    features_config = Config.FEATURES_ESPERADAS
    
    print(f"✓ Features en config.py: {len(features_config)}")
    
    # Encontrar diferencias
    set_reales = set(feature_cols)
    set_config = set(features_config)
    
    faltantes_en_config = set_reales - set_config
    sobrantes_en_config = set_config - set_reales
    
    print("\n" + "="*70)
    print("RESULTADO DE COMPARACIÓN")
    print("="*70)
    
    if faltantes_en_config:
        print(f"\n❌ FALTAN en config.py ({len(faltantes_en_config)}):")
        for f in sorted(faltantes_en_config):
            print(f"  - {f}")
    
    if sobrantes_en_config:
        print(f"\n⚠️  SOBRAN en config.py ({len(sobrantes_en_config)}):")
        for f in sorted(sobrantes_en_config):
            print(f"  - {f}")
    
    if not faltantes_en_config and not sobrantes_en_config:
        print("\n✅ Las features coinciden perfectamente")
    
    # Generar lista actualizada para config.py
    print("\n" + "="*70)
    print("LISTA ACTUALIZADA PARA config.py")
    print("="*70)
    print("\nFEATURES_ESPERADAS = [")
    for i, f in enumerate(feature_cols, 1):
        print(f"    '{f}',")
    print("]")
    
    # Guardar en archivo para copiar fácilmente
    with open('../features_actualizadas.txt', 'w') as file:
        file.write("FEATURES_ESPERADAS = [\n")
        for f in feature_cols:
            file.write(f"    '{f}',\n")
        file.write("]\n")
    
    print(f"\n✓ Lista guardada en: ../features_actualizadas.txt")
    
except FileNotFoundError:
    print(f"❌ No se encontró el dataset en: {dataset_path}")
    print("\nIntentando con dataset_features.csv...")
    
    dataset_path = '../../fase1_evaluacion/resultados/dataset_features.csv'
    df = pd.read_csv(dataset_path)
    print(f"✓ Dataset cargado: {len(df)} muestras")
    
    exclude_cols = ['patient_id', 'task', 'condition', 'age', 'gender', 'label']
    feature_cols = [c for c in df.columns if c not in exclude_cols and df[c].dtype in ['float64', 'int64']]
    
    print(f"✓ Features reales: {len(feature_cols)}")
    
    # Guardar lista
    with open('../features_actualizadas.txt', 'w') as file:
        file.write("FEATURES_ESPERADAS = [\n")
        for f in feature_cols:
            file.write(f"    '{f}',\n")
        file.write("]\n")
    
    print(f"\n✓ Lista guardada en: ../features_actualizadas.txt")

print("\n" + "="*70)