---
title: Fraude ML API
emoji: 🛡️
sdk: docker
app_port: 7860
---

# Fraude ML API

API de demostración para priorizar transacciones financieras para revisión de auditoría. XGBoost estima el riesgo y SHAP muestra cuánto aportó cada variable al resultado de una transacción. El conjunto de datos es sintético e incluye 15.000 transacciones en pesos chilenos, con 375 casos etiquetados como fraude.

## Arquitectura

| Componente | Función |
| --- | --- |
| `src/generate_data.py` | Genera `data/transactions.csv` con una semilla fija. |
| `src/train.py` | Divide los datos de forma estratificada (80% entrenamiento y 20% prueba), pondera la clase minoritaria con `scale_pos_weight` y reporta Precision, Recall, F1-Score y PR-AUC. |
| `models/` | Almacena `fraud_model.joblib` y `shap_explainer.joblib`. |
| `src/api.py` | Carga el modelo y el explicador al arrancar. Valida las entradas, calcula el puntaje y devuelve las seis contribuciones SHAP. |

## Interpretación para auditoría

La API marca `es_fraude` como `true` cuando el puntaje alcanza el umbral `0,50`. El campo `probabilidad_fraude` contiene la salida de `predict_proba` para la clase positiva. El entrenamiento usa ponderación de clases y este puntaje carece de calibración con operaciones reales. La etiqueta indica una alerta para revisión.

Cada valor de `explicacion_auditoria` es una contribución al margen del modelo en escala log-odds. Un valor positivo eleva el riesgo estimado respecto del valor base de SHAP y uno negativo lo reduce. Sumar las seis contribuciones al valor base reconstruye el margen. La función logística convierte ese margen en el puntaje devuelto. Los aportes describen el comportamiento del modelo para esa operación.

Las métricas se calculan sobre el conjunto sintético de prueba. Con 2,5% de fraude, clasificar todas las operaciones como legítimas alcanzaría 97,5% de Accuracy y detectaría cero fraudes. Precision mide cuántas alertas son correctas, Recall mide cuántos fraudes se detectan, F1-Score combina ambas medidas y PR-AUC evalúa el desempeño a través de los umbrales.

## Probar en local

Con las dependencias instaladas y los dos archivos `.joblib` en `models/`, ejecuta desde la raíz del proyecto:

```powershell
python -m uvicorn src.api:app --host 127.0.0.1 --port 7860
```

Para preparar los datos y los modelos desde cero en el mismo entorno de Python:

```powershell
python -m pip install -r requirements.txt
python src/generate_data.py
python src/train.py
```

El endpoint `GET /` devuelve `{"status":"ok"}` cuando la API completó la carga. En [`/docs`](http://127.0.0.1:7860/docs) puedes probar ambos endpoints desde Swagger UI. También puedes enviar una transacción desde PowerShell:

```powershell
Invoke-RestMethod -Uri 'http://127.0.0.1:7860/'

$transaccion = @{
    monto_clp = 520000
    hora_transaccion = 2
    es_internacional = 1
    intentos_fallidos_previos = 3
    antiguedad_cuenta_dias = 35
    ratio_monto_vs_promedio_cliente = 4.2
} | ConvertTo-Json

Invoke-RestMethod -Uri 'http://127.0.0.1:7860/predict' `
    -Method Post -ContentType 'application/json' -Body $transaccion |
    ConvertTo-Json -Depth 4
```

`POST /predict` devuelve `es_fraude` como booleano, `probabilidad_fraude` entre 0 y 1 y `explicacion_auditoria` con un valor SHAP numérico por variable. Las solicitudes que incumplen el esquema reciben HTTP 422. Envía el monto en pesos enteros positivos, la hora entre 0 y 23, el indicador internacional como 0 o 1, los conteos de intentos y días como enteros no negativos y el ratio como número positivo.

## Docker y Hugging Face Spaces

```powershell
docker build -t fraude-ml-api .
docker run --rm -p 7860:7860 fraude-ml-api
```

Para desplegar, crea un Space con SDK Docker y coloca este README y el Dockerfile en la raíz, junto con `requirements.txt`, `src/` y `data/transactions.csv`. El contenedor usa Python 3.11 y Uvicorn en el puerto 7860. Durante la compilación vuelve a generar los dos artefactos con las versiones instaladas en la imagen, para que el entrenamiento y la inferencia compartan el mismo entorno. Una vez activo el Space, prueba `/`, `/docs` y `/predict` en su URL pública.
