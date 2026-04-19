# ⚽ Football Analytics & Match Predictor AI

## 👥 Integrantes del Equipo
- **[Tu Nombre Completo Aquí]** - Código: `[Tu Código Aquí]`
*(Nota: Añade el nombre y código de tus compañeros si tienes)*

---

## 🌐 Dashboard Desplegado
Puedes acceder al Dashboard interactivo funcionando en vivo aquí:
👉 **[PEGA EL LINK DE NETLIFY AQUÍ]**

---

## 🧠 Descripción del Approach (Metodología) y Features
Este proyecto aborda el análisis del fútbol mediante modelos de Inteligencia Artificial para pronosticar goles esperados (xG) y resultados de partidos extraídos de un riguroso Análisis Exploratorio de Datos (EDA).

### 📐 Feature Engineering (Transformación de Variables)
En lugar de depender exclusivamente de las coordenadas cartesianas abstractas (`x`, `y`), se reestructuró la geometría del campo:
1. **Derivación de la Distancia Euclidiana**: Evaluamos cuán lejos estaba el tiro del centro exacto del arco. Evitando así la fuerte multicolinealidad.
2. **Cálculo del Ángulo de Visión**: Mediante la ley de cosenos, creamos un factor sigmoidal con los dos postes. Detectamos que campos visuales superiores a 1.5 radianes se correlacionan con más del 40% de éxito.
3. **Mapeo Binario 'One-Hot' de Qualifiers**: Incorporamos la naturaleza cualitativa extrayendo atributos como *Big Chance*, *One-Touch* y *Pie vs Cabeza*, determinando que la eficiencia cognitiva superaba a la posicional (Ej: Un tiro de cabeza es inherentemente menos efectivo).

### 🤖 Modelos de Machine Learning Implementados
* **Regresión Logística y Multinomial**: Como métrica base/conservadora. Anuló la varianza pura y estructuró retornos (EV+) pre-partido frente a operadores fuertes como *Bet365*, demostrando la estocasticidad natural del deporte.
* **Random Forest Classifier**: Paralelización de árboles condicionales para capturar no-linealidades complejas con éxito superior al clásico modelo logístico.
* **XGBoost (Gradient Boosting)**: Ensamblado de penalización secuencial empleado para determinar los Expected Goals. Superó con gracia la barrera dorada de **0.90 AUC-ROC**.
* **Ridge Regression (GLM)**: Desplegado para calcular dinámicamente un valor métrico de *Total Goals* en base a la línea Odds pre-partido.

---

## 🚀 Instrucciones para ejecutar localmente

### 1. Requisitos Previos e Instalación
Asegúrate de tener instalado Python 3.9+ (o Anaconda).
Abre una terminal en esta carpeta y ejecuta:
```bash
pip install -r requirements.txt
```

### 2. Ejecutar Notebook Explícativo (.ipynb)
Si deseas auditar paso a paso la limpieza y el EDA:
```bash
jupyter notebook ML_taller.ipynb
```
Dentro del ambiente de Jupyter, ejecuta las celdas en orden de arriba hacia abajo para ver las gráficas estáticas originales.

### 3. Activar el Dashboard Local (Pipeline Pre-renderizado)
El tablero funciona bajo un ecosistema "Frontend" estático alimentado por nuestras fórmulas en tiempo real. Para visualizar la versión interactiva Premium:
```bash
cd public
python -m http.server 8000
```
Y abre `http://localhost:8000` en cualquier navegador web.

---
*Desarrollado para la entrega del Taller Especializado de Machine Learning.*
