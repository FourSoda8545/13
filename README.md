# Seguidor de rostro y mano con OpenCV2

Proyecto base para trabajar un **seguidor de rostro** con:

- Control de versión de Python con **pyenv**.
- Arquitectura por **secciones**.
- Trabajo en:
  - Profundidad y luz.
  - Manipulación de sesgos.
  - Flujo de movimientos.
  - Interpretación de mano por **punto y línea**.

## 1) Requisitos

- `pyenv` instalado.
- Webcam local.
- Linux/macOS (Windows funciona con ajustes menores).

## 2) Configuración con pyenv

```bash
pyenv install 3.11.9
pyenv local 3.11.9
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## 3) Ejecutar

```bash
python -m src.faceHandTracker --camera 0 --showMesh
```

Con voz y Raven:

```bash
python -m src.faceHandTracker --camera 0 --enableVoice --ravenUrl http://localhost:8000/raven
```

Opciones útiles:

- `--camera`: índice de cámara.
- `--minDetection`: confianza mínima de detección.
- `--minTracking`: confianza mínima de seguimiento.
- `--showMesh`: muestra malla facial simplificada.
- `--enableVoice`: habilita captura puntual de voz con tecla `v`.
- `--ravenUrl`: endpoint base para enviar acciones a Raven.

## 4) Arquitectura por secciones

- `src/visionCore.py`
  - Métricas (profundidad, luz).
  - Sesgo dinámico de detección.
  - Flujo y suavizado de movimiento.
- `src/gestureVoiceRaven.py`
  - Clasificación de gestos por mano (izquierda/derecha).
  - Motor de acciones con debounce.
  - Comandos de voz.
  - Cliente Raven por HTTP.
- `src/faceHandTracker.py`
  - Captura de video.
  - Detección de rostro.
  - Detección de 2 manos con puntos y líneas.
  - Overlay visual en tiempo real.

## 5) Mapeo de gestos y comandos

Gestos (2 manos):

- **openPalm + openPalm** -> `pauseFlow`
- **fist + fist** -> `resumeFlow`
- **Right point** -> `nextStep`
- **Left point** -> `previousStep`
- **pinch** en cualquier mano -> `confirmAction`

Comandos de voz (tecla `v`):

- "pausa" -> `pauseFlow`
- "continuar" -> `resumeFlow`
- "siguiente" -> `nextStep`
- "anterior" -> `previousStep`
- "confirmar" -> `confirmAction`
- "raven analiza" -> `ravenAnalyze`

## 6) Integración con Raven

La app envía acciones a:

```text
POST {ravenUrl}/command
```

Payload mínimo:

```json
{
  "source": "gestureVoice",
  "actionName": "nextStep"
}
```

Si Raven no responde, el sistema no se cae: mantiene estado local y muestra mensaje en pantalla.

## 7) Controles en ejecución

- `q`: salir.
- `v`: escuchar un comando de voz (si `--enableVoice`).

## 8) Nota técnica

La profundidad es una **estimación relativa** basada en el ancho del rostro detectado. No es profundidad métrica real, pero es útil para control de flujo y estado.

## 9) Mini cheatsheet de control de flujo en GitHub

```bash
# 1) Actualizar rama base

git checkout main
git pull origin main

# 2) Crear rama de trabajo

git checkout -b feature/faceHandFlow

# 3) Hacer cambios y validar

python -m compileall src tests
python -m pytest -q

# 4) Guardar cambios

git add .
git commit -m "feat: mejora de flujo de seguimiento"

# 5) Publicar rama

git push -u origin feature/faceHandFlow

# 6) Abrir PR en GitHub
# - Base: main
# - Compare: feature/faceHandFlow
# - Describe: motivación, cambios, pruebas

# 7) Atender revisión

git add .
git commit -m "fix: ajustes de review"
git push

# 8) Integrar y limpiar
# - Merge PR en GitHub
# - Actualizar local

git checkout main
git pull origin main
git branch -d feature/faceHandFlow
```