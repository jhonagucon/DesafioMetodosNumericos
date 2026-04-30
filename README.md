# DesafioMetodosNumericos
# Simulación de Entrenamiento de IA con Métodos Numéricos

## 📌 Descripción
Este proyecto modela el entrenamiento de un sistema de inteligencia artificial mediante la resolución de sistemas de ecuaciones lineales.

Se implementan y comparan los siguientes métodos:
- Factorización LU
- Jacobi
- Gauss-Seidel
- SOR (Sobrerelajación)
- Gradiente Conjugado Precondicionado

## 🎯 Objetivo
Analizar la estabilidad, eficiencia y convergencia de los métodos bajo diferentes condiciones:
- Caso ideal
- Bajo estrés
- Mal condicionado

## 🧠 Interpretación
El sistema representa el ajuste de pesos de un modelo de IA.  
El mal condicionamiento simula datos redundantes o colineales.

## 🚀 Ejecución

```bash
pip install -r requirements.txt

python3 -m streamlit run app.py
