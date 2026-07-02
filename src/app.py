"""
API REST para Detección de Parkinson con ML
Integración con PostgreSQL (Neon) y modelo Random Forest
"""
from flask import Flask, request, jsonify
from flask_cors import CORS
from datetime import datetime
import json

from config import Config
from database import Database
from ml_model import ParkinsonMLModel

# Inicializar Flask
app = Flask(__name__)
CORS(app)  # Permitir requests desde la app Angular

# Inicializar componentes
db = Database()
ml_model = ParkinsonMLModel()

print("\n" + "="*70)
print("🚀 API DE PARKINSON INICIADA")
print("="*70)
print(f"📍 URL: http://localhost:{Config.PORT}")
print(f"🤖 Modelo: {Config.MODEL_VERSION}")
print(f"🎯 Threshold: {Config.THRESHOLD}")
print("="*70 + "\n")

# ============================================
# ENDPOINTS
# ============================================

@app.route('/', methods=['GET'])
def home():
    """Información general de la API"""
    return jsonify({
        'message': 'API de Detección de Parkinson - Fase 2 Prototipo',
        'version': '2.0.0',
        'endpoints': {
            'health': 'GET /api/health',
            'predict': 'POST /api/predict',
            'history': 'GET /api/history/<paciente_id>',
            'analysis': 'GET /api/analysis/<paciente_id>',
            'model_info': 'GET /api/model-info'
        }
    })

@app.route('/api/health', methods=['GET'])
def health():
    """Health check de la API"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'model': Config.MODEL_VERSION,
        'database': 'connected'
    })

@app.route('/api/predict', methods=['POST'])
def predict():
    """
    Endpoint principal: Recibe features del smartwatch y retorna predicción
    
    Body esperado:
    {
        "paciente_id": 1,
        "doctor_id": 1,  // opcional
        "features": {
            "left_accel_mean": 0.5,
            "left_accel_std": 0.2,
            ... (77 features)
        }
    }
    """
    try:
        data = request.get_json()
        
        # Validar campos requeridos
        if not data or 'paciente_id' not in data or 'features' not in data:
            return jsonify({
                'success': False,
                'error': 'Faltan campos requeridos: paciente_id y features'
            }), 400
        
        paciente_id = data['paciente_id']
        doctor_id = data.get('doctor_id')
        features = data['features']
        
        # Verificar que el paciente existe
        if not db.verificar_paciente_existe(paciente_id):
            return jsonify({
                'success': False,
                'error': f'Paciente con ID {paciente_id} no existe'
            }), 404
        
        # Realizar predicción
        resultado_ml = ml_model.predecir(features)
        
        # Guardar en BD
        prediccion_id = db.guardar_prediccion(
            paciente_id=paciente_id,
            doctor_id=doctor_id,
            features_json=json.dumps(features),
            prediccion=resultado_ml['prediccion'],
            confianza=resultado_ml['confianza'],
            prob_sano=resultado_ml['probabilidad_sano'],
            prob_parkinson=resultado_ml['probabilidad_parkinson'],
            modelo_version=resultado_ml['modelo_version'],
            threshold=resultado_ml['threshold_usado']
        )
        
        # Actualizar análisis agregado
        db.actualizar_analisis(paciente_id, doctor_id)
        
        # Retornar resultado
        return jsonify({
            'success': True,
            'prediccion_id': prediccion_id,
            'data': resultado_ml,
            'timestamp': datetime.now().isoformat()
        })
        
    except ValueError as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Error interno: {str(e)}'
        }), 500

@app.route('/api/history/<int:paciente_id>', methods=['GET'])
def history(paciente_id):
    """Obtener historial de predicciones de un paciente"""
    try:
        limite = request.args.get('limite', 50, type=int)
        historial = db.obtener_historial(paciente_id, limite)
        
        return jsonify({
            'success': True,
            'paciente_id': paciente_id,
            'total': len(historial),
            'data': historial
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/analysis/<int:paciente_id>', methods=['GET'])
def analysis(paciente_id):
    """Obtener análisis agregado de un paciente"""
    try:
        analisis = db.obtener_analisis(paciente_id)
        
        if not analisis:
            return jsonify({
                'success': False,
                'error': 'No hay análisis disponible para este paciente'
            }), 404
        
        return jsonify({
            'success': True,
            'data': dict(analisis)
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/model-info', methods=['GET'])
def model_info():
    """Información del modelo ML"""
    return jsonify({
        'success': True,
        'data': ml_model.obtener_info()
    })

# ============================================
# INICIAR SERVIDOR
# ============================================
if __name__ == '__main__':
    # En producción, usar gunicorn
    # En desarrollo, usar Flask
    import os
    
    if os.getenv('FLASK_ENV') == 'production':
        # Para gunicorn (producción)
        app.run(host='0.0.0.0', port=int(os.getenv('PORT', 5000)))
    else:
        # Para desarrollo local
        app.run(
            host='0.0.0.0',
            port=Config.PORT,
            debug=Config.DEBUG
        )