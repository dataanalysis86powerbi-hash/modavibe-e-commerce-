# 🤖 ModaVibe NLP: Clasificación de Intenciones en E-commerce

Este proyecto presenta una solución de **Procesamiento de Lenguaje Natural (NLP)** diseñada para optimizar la atención al cliente de ModaVibe, una plataforma de e-commerce de moda. El sistema automatiza la clasificación de consultas y la extracción de datos críticos (como números de pedido) para reducir los tiempos de respuesta.

---

## 🚀 Descripción del Proyecto
El prototipo utiliza modelos clásicos de Machine Learning para identificar 4 intenciones principales:
- **Saludo**: Mensajes de cortesía inicial.
- **Rastreo**: Consultas sobre el estado de envíos.
- **Cambio de Talla**: Solicitudes de devolución o cambios.
- **Consulta de Precio**: Preguntas sobre el valor de productos.

### 💡 Innovación de Negocio
Se implementó un **Umbral de Confianza (Confidence Threshold)**. Si el modelo detecta que la probabilidad de acierto es inferior al **60%**, el sistema escala automáticamente el caso a un agente humano, garantizando la calidad en la atención y evitando respuestas erróneas.

---

## 🛠️ Stack Tecnológico
- **Lenguaje**: Python 3.x
- **Librerías**:
  - `Pandas`: Gestión de base de datos.
  - `Scikit-learn`: Implementación del pipeline de ML (TF-IDF + Naive Bayes).
  - `Regex (re)`: Extracción de patrones numéricos (N° de Pedido).
  - `OS`: Gestión de rutas de archivos.

---

## 📦 Instalación y Uso

1. **Clonar el repositorio**:
   ```bash
   git clone https://github.com/tu-usuario/modavibe-nlp.git
   cd modavibe-nlp
   ```

2. **Instalar dependencias**:
   ```bash
   pip install pandas scikit-learn
   ```

3. **Ejecutar el sistema**:
   ```bash
   python solucion_nlp.py
   ```

---

## 📊 Evaluación y Métricas
El modelo es evaluado mediante un reporte de clasificación que incluye:
- **Precision**: Exactitud de la clasificación por categoría.
- **Recall**: Capacidad del modelo para encontrar todos los casos reales.
- **F1-Score**: Equilibrio entre precisión y recall.

---

## 📂 Estructura de Archivos
- `solucion_nlp.py`: Script principal con el modelo y lógica de negocio.
- `dataset_modavibe.csv`: Base de datos de entrenamiento (100+ registros).
- `README.md`: Documentación del proyecto.

---

## 👨‍🏫 Autor
Proyecto desarrollado para la **Maestría en Inteligencia Artificial en los Negocios**. 
*ModaVibe E-commerce Prototype v1.0*
