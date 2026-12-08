# whisper-eval
TP NLP — Pérdida por transcripción: MASSIVE es-ES vs. Whisper sobre Speech-MASSIVE

Este proyecto evalúa cuánto cambia el desempeño de dos sistemas de análisis de texto —un baseline clásico con TF-IDF y reglas/diccionario, y un modelo BERT en español— cuando en lugar del texto de referencia de Speech-MASSIVE reciben su transcripción automática con Whisper. Para eso entrena los modelos una sola vez con MASSIVE es-ES y los evalúa dos veces sobre las mismas frases: sobre el texto de referencia (condición A) y sobre la transcripción de Whisper (condición B), comparando intención, escenario y entidades, junto con el WER de la transcripción y una señal de baja confianza. Los resultados por frase se exploran desde un dashboard en Streamlit.

# Instalar dependencias para dashboard  
```bash
pip install -r requirements.txt
```  

# Inicial Dashboard 
```bash
streamlit run app.py
```

