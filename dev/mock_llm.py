"""Servidor LLM falso (API estilo OpenAI, con streaming) para probar AutoForge SIN LM Studio.

Conoce un solo escenario: una función `slugify`. Está guionado para que el modelo "se equivoque"
a propósito y AutoForge tenga que diagnosticar y reparar:
  1) el desarrollador olvida `import re`            -> NameError
  2) el reparador responde con un parche que no coincide con el archivo -> "no aplicó"
  3) mismo error otra vez -> modo reescritura; el modelo reescribe sin soportar acentos -> AssertionError
  4) tercer reparador reescribe bien -> tests en verde
También responde al modo "por unidades" (mapa de funciones + una función por llamada) y puede simular
fallas del modelo: razonamiento interminable, generación lentísima y bucles de repetición.

Uso:  python dev/mock_llm.py      (escucha en http://127.0.0.1:1234/v1)
Idea sugerida para probarlo: "una función slugify(texto) que pasa a minúsculas, saca acentos y une con guiones".
"""
from __future__ import annotations

import json
import re
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PLAN = {
    "summary": "Convierte un texto en un slug apto para URLs.",
    "requirements": [],
    "files": [{"path": "slugify.py", "purpose": "función slugify",
               "api": ["def slugify(text: str) -> str  # minúsculas, sin acentos, palabras unidas por '-'"]}],
    "tests": [{"path": "test_slugify.py", "covers": "casos básicos, acentos y vacío"}],
    "stages": [{"name": "core", "files": ["slugify.py"], "tests": ["test_slugify.py"]}],
    "notes": "sin dependencias externas",
}
RULES = {"tester": "- Probá acentos y espacios múltiples.", "developer": "- Usá solo la stdlib (re, unicodedata).",
         "diagnostician": "- El archivo culpable casi siempre es slugify.py.", "repairer": "- Cambios mínimos."}
TESTS = '''import unittest

from slugify import slugify


class SlugifyTests(unittest.TestCase):
    def test_basic(self):
        self.assertEqual(slugify("Hola Mundo"), "hola-mundo")

    def test_accents(self):
        self.assertEqual(slugify("Árbol Ñandú!"), "arbol-nandu")

    def test_empty(self):
        self.assertEqual(slugify("   "), "")


if __name__ == "__main__":
    unittest.main()
'''
TESTS_BAD = TESTS.replace('slugify("Hola Mundo")', 'slugify("Hola Mundo", 3)')   # viola la firma del plan
DEV_V1 = '''def slugify(text):
    text = text.strip().lower()
    return re.sub(r"[^a-z0-9]+", "-", text).strip("-")
'''
DEV_V2 = '''import re


def slugify(text):
    return re.sub(r"[^a-z0-9]+", "-", text.strip().lower()).strip("-")
'''
DEV_V3 = '''import re
import unicodedata


def slugify(text):
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
'''

# modo "por unidades": slugify va PRIMERO en la lista pero depende de _strip_accents (el orden debe corregirse)
BLUEPRINT = {
    "imports": ["import re"],
    "units": [
        {"name": "slugify", "kind": "function", "signature": "def slugify(text: str) -> str",
         "does": "minúsculas, sin acentos, unido por '-'", "depends_on": ["_strip_accents"]},
        {"name": "_strip_accents", "kind": "function", "signature": "def _strip_accents(text: str) -> str",
         "does": "quita los acentos con unicodedata", "depends_on": []},
    ],
}
UNIT_CODE = {
    "_strip_accents": ('import unicodedata\n\n\ndef _strip_accents(text):\n'
                       '    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")\n'),
    "slugify": ('import re\n\n\ndef slugify(text):\n    text = _strip_accents(text).lower()\n'
                '    return re.sub(r"[^a-z0-9]+", "-", text).strip("-")\n'),
}


def _file(path: str, code: str) -> str:
    return f"### FILE: {path}\n```python\n{code}```\n"


def respond(role: str, user: str, counters: dict) -> str:
    counters[role] = counters.get(role, 0) + 1
    n = counters[role]
    if role == "architect":
        if "Descomponé el archivo" in user:
            return json.dumps(BLUEPRINT, ensure_ascii=False)
        if "ESPECÍFICAS" in user:
            return json.dumps(RULES, ensure_ascii=False)
        return "<think>Voy a armar el plan...</think>\n```json\n" + json.dumps(PLAN, ensure_ascii=False) + "\n```"
    if role == "tester":
        return _file("test_slugify.py", TESTS_BAD if n <= counters.get("bad_tests", 0) else TESTS)
    if role == "developer":
        m = re.search(r"^UNIDAD: (\w+)", user, re.M)
        if m:
            name = m.group(1)
            counters.setdefault("units", []).append(name)
            if name == "slugify" and counters["units"].count("slugify") == 1:   # primera vez: unidad equivocada
                return "```python\ndef otra_cosa():\n    return 1\n```"
            return "```python\n" + UNIT_CODE[name] + "```"
        return _file("slugify.py", DEV_V1)
    if role == "diagnostician":
        fragment = user.split("FRAGMENTO #", 1)[-1]
        if "NameError" in fragment:
            return json.dumps({"found": True, "error_type": "NameError", "file": "slugify.py", "line": 3,
                               "explanation": "Se usa re.sub pero falta 'import re'.",
                               "fix_hint": "agregar import re arriba"})
        if "AssertionError" in fragment:
            return json.dumps({"found": True, "error_type": "AssertionError", "file": "slugify.py", "line": 4,
                               "explanation": "Los caracteres acentuados se pierden en vez de normalizarse.",
                               "fix_hint": "normalizar con unicodedata NFKD antes del regex"})
        return json.dumps({"found": False})
    if role == "repairer":
        if n == 1:   # parche que NO coincide con el archivo
            return ("CAUSA: falta importar re\n### FILE: slugify.py\n<<<<<<< SEARCH\ndef slugify(texto):\n"
                    "=======\nimport re\n\n\ndef slugify(texto):\n>>>>>>> REPLACE\n")
        if n == 2:   # reescritura a medias (sin acentos)
            return "CAUSA: agrego el import que faltaba\n" + _file("slugify.py", DEV_V2)
        return "CAUSA: normalizo los acentos con unicodedata\n" + _file("slugify.py", DEV_V3)
    return "No sé qué rol soy."


def make_server(port: int = 0, thinking: str | None = None) -> ThreadingHTTPServer:
    """thinking: None normal | 'retry' razona sin parar salvo que el prompt traiga /no_think |
    'always' siempre razona | 'think_once' la primera llamada razona aunque se le pida que no | 'slow_once' la primera llamada va a cuentagotas |
    'loop_once' la primera llamada se queda repitiendo | 'bad_tests_once' / 'bad_tests' el tester viola la firma 1 / 3 veces."""
    counters: dict = {"calls": 0, "bad_tests": {"bad_tests": 3, "bad_tests_once": 1}.get(thinking, 0)}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # silencio
            pass

        def _send(self, obj):
            data = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _stream(self, content="", reasoning="", finish="stop", delay=0.0, step=8):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            def emit(delta, fr=None):
                chunk = {"choices": [{"delta": delta, "finish_reason": fr}]}
                self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())
                self.wfile.flush()
            try:
                for i in range(0, len(reasoning), step):
                    emit({"reasoning_content": reasoning[i:i + step]})
                    time.sleep(delay)
                for i in range(0, len(content), step):
                    emit({"content": content[i:i + step]})
                    time.sleep(delay)
                emit({}, finish)
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass                                  # el cliente cortó (el vigilante hizo su trabajo)

        def do_GET(self):
            self._send({"data": [{"id": "mock-model"}]})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            msgs = body["messages"]
            counters["calls"] += 1
            first_call = counters["calls"] == 1
            if thinking == "always" or (thinking == "retry" and "/no_think" not in msgs[-1]["content"]):
                self._stream(reasoning="pensando... " * 400, finish="length")
                return
            if thinking == "think_once" and first_call:      # razona aunque se le pida que no
                self._stream(reasoning="pensando... " * 400, finish="length")
                return
            role = (re.search(r"ROL: (\w+)", msgs[0]["content"]) or [None, "?"])[1]
            text = respond(role, msgs[-1]["content"], counters)
            if thinking == "slow_once" and first_call:
                self._stream(content=text * 20, delay=0.05, step=2)
                return
            if thinking == "loop_once" and first_call:
                self._stream(content="ya casi lo tengo, ya casi lo tengo, " * 200)
                return
            if body.get("stream"):
                self._stream(content=text)
            else:
                self._send({"choices": [{"message": {"role": "assistant", "content": text}}]})

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.counters = counters
    return server


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 1234
    server = make_server(port)
    print(f"LLM falso en http://127.0.0.1:{port}/v1  (Ctrl+C para detener)")
    server.serve_forever()
