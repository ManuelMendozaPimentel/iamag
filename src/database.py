"""
Conexión y operaciones con la base de datos PostgreSQL (Neon)
"""
import psycopg2
from psycopg2.extras import RealDictCursor
from contextlib import contextmanager
from config import Config

class Database:
    """Manejador de conexión a PostgreSQL"""
    
    def __init__(self):
        self.database_url = Config.DATABASE_URL
        if not self.database_url:
            raise ValueError("DATABASE_URL no configurada en .env")
    
    @contextmanager
    def get_connection(self):
        """Context manager para conexiones"""
        conn = None
        try:
            conn = psycopg2.connect(self.database_url)
            yield conn
            conn.commit()
        except Exception as e:
            if conn:
                conn.rollback()
            raise e
        finally:
            if conn:
                conn.close()
    
    def guardar_prediccion(self, paciente_id, doctor_id, features_json, 
                          prediccion, confianza, prob_sano, prob_parkinson,
                          modelo_version, threshold):
        """Guardar una predicción en la BD"""
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO predicciones_ml 
                    (paciente_id, doctor_id, features_json, prediccion, 
                     confianza, probabilidad_sano, probabilidad_parkinson,
                     modelo_version, threshold_usado)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    RETURNING id
                """, (paciente_id, doctor_id, features_json, prediccion,
                      confianza, prob_sano, prob_parkinson,
                      modelo_version, threshold))
                return cur.fetchone()[0]
    
    def actualizar_analisis(self, paciente_id, doctor_id):
        """Actualizar análisis agregado del paciente"""
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                # Obtener estadísticas
                cur.execute("""
                    SELECT 
                        COUNT(*) as total,
                        SUM(CASE WHEN prediccion = 1 THEN 1 ELSE 0 END) as parkinson,
                        SUM(CASE WHEN prediccion = 0 THEN 1 ELSE 0 END) as sano,
                        AVG(CASE WHEN prediccion = 1 THEN 1.0 ELSE 0.0 END) * 100 as pct_parkinson
                    FROM predicciones_ml
                    WHERE paciente_id = %s
                """, (paciente_id,))
                stats = cur.fetchone()
                
                # Obtener última predicción
                cur.execute("""
                    SELECT prediccion, confianza, fecha_prediccion
                    FROM predicciones_ml
                    WHERE paciente_id = %s
                    ORDER BY fecha_prediccion DESC
                    LIMIT 1
                """, (paciente_id,))
                ultima = cur.fetchone()
                
                # Determinar nivel de riesgo
                pct = stats[3] if stats[3] else 0
                if pct >= 70:
                    nivel_riesgo = 'ALTO'
                    recomendacion = 'Se recomienda evaluación neurológica urgente'
                elif pct >= 40:
                    nivel_riesgo = 'MEDIO'
                    recomendacion = 'Se recomienda seguimiento y evaluación médica'
                else:
                    nivel_riesgo = 'BAJO'
                    recomendacion = 'Sin indicadores significativos de riesgo'
                
                # Insertar o actualizar análisis
                cur.execute("""
                    INSERT INTO analisis_parkinson 
                    (paciente_id, doctor_id, total_predicciones, predicciones_parkinson,
                     predicciones_sano, porcentaje_parkinson, ultima_prediccion,
                     ultima_confianza, ultima_fecha, recomendacion, nivel_riesgo,
                     updated_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, NOW())
                    ON CONFLICT (paciente_id) DO UPDATE SET
                        doctor_id = EXCLUDED.doctor_id,
                        total_predicciones = EXCLUDED.total_predicciones,
                        predicciones_parkinson = EXCLUDED.predicciones_parkinson,
                        predicciones_sano = EXCLUDED.predicciones_sano,
                        porcentaje_parkinson = EXCLUDED.porcentaje_parkinson,
                        ultima_prediccion = EXCLUDED.ultima_prediccion,
                        ultima_confianza = EXCLUDED.ultima_confianza,
                        ultima_fecha = EXCLUDED.ultima_fecha,
                        recomendacion = EXCLUDED.recomendacion,
                        nivel_riesgo = EXCLUDED.nivel_riesgo,
                        updated_at = NOW()
                """, (paciente_id, doctor_id, stats[0], stats[1], stats[2],
                      pct, ultima[0] if ultima else None,
                      ultima[1] if ultima else None,
                      ultima[2] if ultima else None,
                      recomendacion, nivel_riesgo))
    
    def obtener_historial(self, paciente_id, limite=50):
        """Obtener historial de predicciones de un paciente"""
        with self.get_connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("""
                    SELECT id, paciente_id, prediccion, confianza,
                           probabilidad_sano, probabilidad_parkinson,
                           modelo_version, threshold_usado, fecha_prediccion
                    FROM predicciones_ml
                    WHERE paciente_id = %s
                    ORDER BY fecha_prediccion DESC
                    LIMIT %s
                """, (paciente_id, limite))
                return cur.fetchall()
    
    def obtener_analisis(self, paciente_id):
        """Obtener análisis agregado de un paciente"""
        with self.get_connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("""
                    SELECT * FROM analisis_parkinson
                    WHERE paciente_id = %s
                """, (paciente_id,))
                return cur.fetchone()
    
    def verificar_paciente_existe(self, paciente_id):
        """Verificar que el paciente existe en la BD"""
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT id FROM pacientes WHERE id = %s", (paciente_id,))
                return cur.fetchone() is not None