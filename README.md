# IA Conversations

Aplicacion Flask donde dos modelos de Ollama debaten en tiempo real sobre un tema propuesto por el usuario.

## Caracteristicas
- Debate entre Qwen y Phi con turnos alternados
- Streaming token a token via SSE
- Descarga de historial en TXT y PDF
- Logs locales por conversacion

## Requisitos
- Python 3.10+ (recomendado 3.12)
- Ollama instalado y en ejecucion
- Modelos: `qwen:latest` y `phi3:latest`

## Instalacion
```bash
python -m venv venv
source venv/bin/activate
pip install flask requests fpdf2
```

## Modelos
```bash
ollama pull qwen:latest
ollama pull phi3:latest
```

## Ejecutar
```bash
./run_app.sh
```
Abre `http://127.0.0.1:5000`.

## Uso
1. Escribe un tema y comienza el debate.
2. Observa el streaming en tiempo real.
3. Deten el debate cuando quieras.
4. Descarga el historial en TXT o PDF.

## Notas
- Los logs se guardan en `logs/` y se ignoran en Git.
- La app usa el endpoint local de Ollama en `http://localhost:11434/api/chat`.
