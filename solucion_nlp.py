import pandas as pd
import re
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn import metrics

# 1. CONFIGURACIÓN DE RUTAS (Mejora: Detección Automática)
directorio_actual = os.path.dirname(os.path.abspath(__file__))
ruta_db = os.path.join(directorio_actual, 'dataset_modavibe.csv')

if not os.path.exists(ruta_db):
    print(f"ERROR: No se encontró el archivo {ruta_db}")
    exit()

# 2. CARGA Y LIMPIEZA
df = pd.read_csv(ruta_db)

def limpiar_texto(texto):
    if not isinstance(texto, str): return ""
    texto = texto.lower()
    texto = re.sub(r'[^\w\s]', '', texto)
    return texto

df['texto_limpio'] = df['texto'].apply(limpiar_texto)

# 3. ENTRENAMIENTO DEL MODELO
X_train, X_test, y_train, y_test = train_test_split(df['texto_limpio'], df['intencion'], test_size=0.2, random_state=42)

# Usamos un pipeline para Vectorización + Clasificador
modelo = make_pipeline(TfidfVectorizer(), MultinomialNB())
modelo.fit(X_train, y_train)

# 4. EVALUACIÓN DE MÉTRICAS (Vital para Negocios)
predicciones = modelo.predict(X_test)
reporte = metrics.classification_report(y_test, predicciones)

# 5. FUNCIÓN DE PROCESAMIENTO CON UMBRAL DE CONFIANZA (Nivel Maestría)
def procesar_consulta(mensaje):
    limpio = limpiar_texto(mensaje)
    
    # Obtenemos la probabilidad de cada categoría
    probabilidades = modelo.predict_proba([limpio])[0]
    max_prob = max(probabilidades)
    intencion = modelo.predict([limpio])[0]
    
    # Si la confianza es baja (< 0.60), escalamos a humano
    umbral = 0.60
    if max_prob < umbral:
        intencion = "escalar_a_humano (Baja Confianza)"
    
    # Extracción de N° de Pedido con Regex
    pedido = re.search(r'\d{4,5}', mensaje)
    
    return {
        "intencion": intencion,
        "confianza": f"{max_prob:.2%}",
        "pedido": pedido.group(0) if pedido else "N/A"
    }

# --- DEMOSTRACIÓN FINAL ---
print("="*50)
print("SISTEMA DE NLP - MODAVIBE E-COMMERCE")
print("="*50)
print("\nREPORTE DE CALIDAD (Métricas del Modelo):")
print(reporte)

print("\n" + "-"*50)
mensaje_ejemplo = "Hola, mi pedido 44552 no llega todavia. ¿Donde esta?"
res = procesar_consulta(mensaje_ejemplo)

print(f"MENSAJE RECIBIDO: '{mensaje_ejemplo}'")
print(f"INTENCIÓN DETECTADA: {res['intencion']}")
print(f"CONFIANZA DE LA IA: {res['confianza']}")
print(f"DATO EXTRAÍDO (Pedido): {res['pedido']}")
print("-"*50)

# Ejemplo de mensaje ambiguo (Prueba de robustez)
ambiguo = "no se que pasa con esto"
res_amb = procesar_consulta(ambiguo)
print(f"\nMENSAJE AMBIGUO: '{ambiguo}'")
print(f"RESULTADO: {res_amb['intencion']} | Confianza: {res_amb['confianza']}")
print("="*50)
