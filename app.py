"""
IA Conversations - Debate entre Qwen y Phi
Aplicación Flask donde dos modelos de Ollama debaten sobre un tema propuesto por el usuario.
"""

import os
import json
import uuid
import threading
import time
from datetime import datetime
from flask import Flask, render_template, request, jsonify, send_file, Response, stream_with_context
import requests
from fpdf import FPDF

app = Flask(__name__)

# Configuración
OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"
LOGS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
os.makedirs(LOGS_DIR, exist_ok=True)

# Almacén de conversaciones activas
conversations = {}


class Conversation:
    """Gestiona una conversación/debate entre dos modelos."""

    def __init__(self, topic):
        self.id = str(uuid.uuid4())[:8]
        self.topic = topic
        self.messages = []  # Mensajes completos para historial
        self.running = False
        self.thread = None
        self.created_at = datetime.now()
        self.log_file = os.path.join(
            LOGS_DIR,
            f"debate_{self.id}_{self.created_at.strftime('%Y%m%d_%H%M%S')}.txt"
        )
        self._events = []  # Cola de eventos SSE
        self._lock = threading.Lock()
        self._stream_lock = threading.Lock()

    def push_event(self, event):
        """Añade un evento SSE a la cola."""
        with self._lock:
            self._events.append(event)

    def get_events(self):
        """Consume todos los eventos pendientes."""
        with self._lock:
            evts = list(self._events)
            self._events.clear()
        return evts

    def add_message(self, model_name, role_label, content):
        """Registra un mensaje completo (para log/pdf/historial)."""
        msg = {
            "model": model_name,
            "role": role_label,
            "content": content,
            "timestamp": datetime.now().strftime("%H:%M:%S")
        }
        self.messages.append(msg)
        self._write_log(msg)

    def _write_log(self, msg):
        with open(self.log_file, "a", encoding="utf-8") as f:
            if len(self.messages) == 1:
                f.write("=" * 70 + "\n")
                f.write(f"DEBATE: {self.topic}\n")
                f.write(f"Fecha: {self.created_at.strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write("=" * 70 + "\n\n")
            f.write(f"[{msg['timestamp']}] {msg['role']}:\n")
            f.write(f"{msg['content']}\n")
            f.write("-" * 50 + "\n\n")

    def build_chat_messages(self, for_model, stance):
        """Construye mensajes en formato chat API de Ollama."""
        system_msg = (
            f"Eres un debatiente experto participando en un debate en español. "
            f"El tema es: '{self.topic}'. Tu postura es: {stance}.\n\n"
            f"OBJETIVO:\n"
            f"- Debes mantener SIEMPRE tu postura y defenderla con firmeza.\n"
            f"- Tu tarea es llevar la contraria al argumento anterior y reforzar tu postura.\n"
            f"REGLAS OBLIGATORIAS:\n"
            f"- SIEMPRE responde en español. Nunca uses otro idioma.\n"
            f"- Defiende tu postura con argumentos sólidos, datos, ejemplos y razonamiento lógico.\n"
            f"- Cuando tu oponente presente un argumento, PRIMERO rebátelo directamente con un contraargumento específico citando lo que dijo, y DESPUÉS presenta tu propio punto nuevo.\n"
            f"- No repitas argumentos ya usados. Aporta ideas nuevas en cada turno.\n"
            f"- Puedes hacer preguntas retóricas para debilitar la posición contraria.\n"
            f"- Mantén un tono intenso, respetuoso pero firme y apasionado.\n"
            f"- Responde SOLO con tu argumento en español. Sin prefijos, etiquetas ni metadatos.\n"
            f"- Máximo 100 palabras aproximadamente.\n"
        )

        messages = [{"role": "system", "content": system_msg}]

        # Construir historial alternando user/assistant
        # Para cada modelo, los mensajes del oponente son "user" y los propios son "assistant"
        for m in self.messages[-10:]:
            if m["model"] == for_model:
                messages.append({"role": "assistant", "content": m["content"]})
            else:
                messages.append({"role": "user", "content": m["content"]})

        # Si no hay historial, pedir argumento inicial
        if len(self.messages) == 0:
            messages.append({
                "role": "user",
                "content": f"Presenta tu argumento inicial sobre '{self.topic}' defendiendo tu postura: {stance}. Responde en español."
            })
        elif self.messages[-1]["model"] != for_model:
            # El último mensaje ya es del oponente (role=user), no hace falta añadir nada más
            pass
        else:
            messages.append({
                "role": "user",
                "content": "Continúa el debate. Responde al argumento anterior con un contraargumento en español."
            })

        return messages

    def stop(self):
        self.running = False


def stream_ollama(model, chat_messages, conv):
    """Envía mensajes chat a Ollama con streaming y devuelve la respuesta completa.
    Cada token se pushea como evento SSE a la conversación."""
    full_response = ""
    try:
        response = requests.post(
            OLLAMA_CHAT_URL,
            json={
                "model": model,
                "messages": chat_messages,
                "stream": True,
                "options": {
                    "temperature": 0.8,
                    "num_predict": 300
                }
            },
            timeout=180,
            stream=True
        )
        response.raise_for_status()

        for line in response.iter_lines():
            if not conv.running:
                break
            if line:
                chunk = json.loads(line)
                token = chunk.get("message", {}).get("content", "")
                if token:
                    full_response += token
                    conv.push_event({"type": "token", "token": token})
                if chunk.get("done", False):
                    break

    except requests.exceptions.RequestException as e:
        err = f"[Error al comunicar con {model}: {str(e)}]"
        full_response = err
        conv.push_event({"type": "token", "token": err})

    return full_response.strip()


def run_debate(conv_id):
    """Ejecuta el bucle de debate entre los dos modelos."""
    conv = conversations.get(conv_id)
    if not conv:
        return

    conv.running = True
    turn = 0

    stances = {
        "qwen": "A FAVOR / postura afirmativa",
        "phi": "EN CONTRA / postura crítica"
    }

    models = [
        ("qwen:latest", "🟦 Qwen (A favor)", stances["qwen"]),
        ("phi3:latest", "🟥 Phi (En contra)", stances["phi"]),
    ]

    while conv.running:
        model_name, role_label, stance = models[turn % 2]
        timestamp = datetime.now().strftime("%H:%M:%S")

        # Señalar inicio de nuevo mensaje
        conv.push_event({
            "type": "msg_start",
            "role": role_label,
            "model": model_name,
            "timestamp": timestamp
        })

        # Construir mensajes chat y hacer streaming token a token
        chat_messages = conv.build_chat_messages(model_name, stance)
        with conv._stream_lock:
            full_text = stream_ollama(model_name, chat_messages, conv)

        # Señalar fin del mensaje
        conv.push_event({"type": "msg_end"})

        if not conv.running:
            break

        # Guardar mensaje completo para log/pdf
        conv.add_message(model_name, role_label, full_text)

        turn += 1
        time.sleep(1)

    # Mensaje final de sistema
    conv.push_event({
        "type": "system",
        "content": "El debate ha sido detenido por el usuario.",
        "timestamp": datetime.now().strftime("%H:%M:%S")
    })
    conv.add_message("system", "⚙️ Sistema", "El debate ha sido detenido por el usuario.")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/start", methods=["POST"])
def start_debate():
    data = request.json
    topic = data.get("topic", "").strip()
    if not topic:
        return jsonify({"error": "Debes proporcionar un tema"}), 400

    conv = Conversation(topic)
    conversations[conv.id] = conv

    # Iniciar debate en un hilo separado
    conv.thread = threading.Thread(target=run_debate, args=(conv.id,), daemon=True)
    conv.thread.start()

    return jsonify({"conversation_id": conv.id, "topic": topic})


@app.route("/api/stop/<conv_id>", methods=["POST"])
def stop_debate(conv_id):
    conv = conversations.get(conv_id)
    if not conv:
        return jsonify({"error": "Conversación no encontrada"}), 404
    conv.stop()
    return jsonify({"status": "stopped"})


@app.route("/api/stream/<conv_id>")
def stream_messages(conv_id):
    """SSE endpoint para streaming token a token en tiempo real."""
    def generate():
        conv = conversations.get(conv_id)
        if not conv:
            yield "data: {\"error\": \"Conversación no encontrada\"}\n\n"
            return

        while True:
            events = conv.get_events()
            for evt in events:
                yield f"data: {json.dumps(evt, ensure_ascii=False)}\n\n"
            if not conv.running:
                # Drenar eventos pendientes finales
                time.sleep(0.5)
                final = conv.get_events()
                for evt in final:
                    yield f"data: {json.dumps(evt, ensure_ascii=False)}\n\n"
                break
            time.sleep(0.05)  # 50ms polling para fluidez

        yield "data: {\"done\": true}\n\n"

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no"
        }
    )


@app.route("/api/download/txt/<conv_id>")
def download_txt(conv_id):
    conv = conversations.get(conv_id)
    if not conv:
        return jsonify({"error": "Conversación no encontrada"}), 404
    if not os.path.exists(conv.log_file):
        return jsonify({"error": "Archivo de log no encontrado"}), 404
    return send_file(
        conv.log_file,
        as_attachment=True,
        download_name=f"debate_{conv.id}.txt"
    )


@app.route("/api/download/pdf/<conv_id>")
def download_pdf(conv_id):
    conv = conversations.get(conv_id)
    if not conv:
        return jsonify({"error": "Conversación no encontrada"}), 404

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Fuente Unicode para soportar caracteres especiales
    font_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")
    os.makedirs(font_dir, exist_ok=True)

    # Usar fuente builtin
    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 12, "Debate IA", ln=True, align="C")
    pdf.ln(4)

    pdf.set_font("Helvetica", "", 11)
    pdf.cell(0, 8, f"Tema: {conv.topic}", ln=True, align="C")

    pdf.set_font("Helvetica", "", 9)
    pdf.cell(0, 8, f"Fecha: {conv.created_at.strftime('%Y-%m-%d %H:%M:%S')}", ln=True, align="C")
    pdf.ln(8)

    pdf.set_draw_color(200, 200, 200)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(6)

    for msg in conv.messages:
        # Nombre del participante
        role = msg["role"]
        # Limpiar emojis para PDF (Helvetica no los soporta)
        clean_role = role.replace("🟦 ", "").replace("🟥 ", "").replace("⚙️ ", "")

        if "Qwen" in role:
            pdf.set_text_color(41, 98, 255)  # Azul
            pdf.set_font("Helvetica", "B", 10)
        elif "Phi" in role:
            pdf.set_text_color(220, 53, 69)  # Rojo
            pdf.set_font("Helvetica", "B", 10)
        else:
            pdf.set_text_color(108, 117, 125)  # Gris
            pdf.set_font("Helvetica", "I", 10)

        pdf.cell(0, 7, f"[{msg['timestamp']}] {clean_role}:", ln=True)

        # Contenido
        pdf.set_text_color(33, 37, 41)
        pdf.set_font("Helvetica", "", 10)
        # Limpiar contenido para PDF
        content = msg["content"].encode("latin-1", errors="replace").decode("latin-1")
        pdf.multi_cell(0, 6, content)
        pdf.ln(4)

    pdf_path = os.path.join(LOGS_DIR, f"debate_{conv.id}.pdf")
    pdf.output(pdf_path)

    return send_file(
        pdf_path,
        as_attachment=True,
        download_name=f"debate_{conv.id}.pdf"
    )


@app.route("/api/history")
def list_conversations():
    """Lista todas las conversaciones."""
    result = []
    for conv_id, conv in conversations.items():
        result.append({
            "id": conv_id,
            "topic": conv.topic,
            "messages_count": len(conv.messages),
            "running": conv.running,
            "created_at": conv.created_at.strftime("%Y-%m-%d %H:%M:%S")
        })
    return jsonify(result)


if __name__ == "__main__":
    print("=" * 50)
    print("  IA Conversations - Debate Qwen vs Phi")
    print("  http://localhost:5000")
    print("=" * 50)
    app.run(debug=False, threaded=True, port=5000)
