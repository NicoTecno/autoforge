"""Cliente mínimo para LM Studio (API compatible con OpenAI). Solo usa la stdlib."""
from __future__ import annotations

import json
import queue
import re
import threading
import time
import urllib.error
import urllib.request


class LLMError(RuntimeError):
    pass


class LLMEmpty(LLMError):
    """El modelo no devolvió texto (típico: se le acabaron los tokens razonando)."""


def _request(url: str, payload, timeout: float, method: str = "POST"):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url, data=data, method=method,
        headers={"Content-Type": "application/json", "Authorization": "Bearer not-needed"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")[:500]
        raise LLMError(f"El servidor del modelo respondió HTTP {exc.code}: {body}") from exc
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
        raise LLMError(f"No pude hablar con el modelo en {url}: {exc}") from exc


def list_models(settings: dict) -> list[str]:
    out = _request(settings["base_url"].rstrip("/") + "/models", None, 10, "GET")
    return [m["id"] for m in out.get("data", [])]


_MODEL_CACHE: dict[str, str] = {}


def resolve_model(settings: dict) -> str:
    if settings.get("model"):
        return settings["model"]
    base = settings["base_url"]
    if base not in _MODEL_CACHE:
        ids = [m for m in list_models(settings) if "embed" not in m.lower()]
        if not ids:
            raise LLMError("LM Studio no tiene ningún modelo cargado.")
        _MODEL_CACHE[base] = ids[0]
    return _MODEL_CACHE[base]


_THINK = re.compile(r"<think>.*?</think>", re.S)


def strip_thinking(text: str) -> str:
    text = _THINK.sub("", text)
    if "<think>" in text:            # respuesta cortada en pleno razonamiento
        text = text.split("<think>")[0]
    if "</think>" in text:
        text = text.split("</think>")[-1]
    return text.strip()


class LLMStall(LLMError):
    """El modelo dejó de avanzar o va demasiado lento (tokens/s por debajo del mínimo)."""


class LLMLoop(LLMError):
    """El modelo se quedó repitiendo el mismo texto."""


class LLMAborted(LLMError):
    """El usuario detuvo el trabajo."""


class LLMBadRequest(LLMError):
    """El servidor rechazó la petición (típico: el prompt no entra en el contexto)."""


def _looping(text: str) -> bool:
    """¿El final del texto es una repetición de sí mismo?"""
    if len(text) < 1500:
        return False
    tail = text[-100:]
    if len(tail.strip()) < 20:
        return text[-600:].strip() == ""          # solo espacios/saltos de línea
    return text[-5000:].count(tail) >= 5


def _reader(resp, q) -> None:
    try:
        for raw in resp:
            q.put(("line", raw))
        q.put(("end", None))
    except Exception as exc:  # noqa: BLE001 - se informa al hilo principal
        q.put(("err", exc))


def chat(messages: list[dict], settings: dict, *, temperature=None, max_tokens=None,
         should_stop=None, extra=None) -> str:
    """Pide una respuesta en streaming y la vigila: velocidad mínima, repetición, razonamiento
    interminable y parada del usuario. Cortar la conexión hace que LM Studio cancele la generación."""
    msgs = [dict(m) for m in messages]
    if settings.get("no_think") and msgs and msgs[-1]["role"] == "user":
        msgs[-1]["content"] += "\n/no_think"
    payload = {
        "model": resolve_model(settings),
        "messages": msgs,
        "temperature": settings["temperature"] if temperature is None else temperature,
        "max_tokens": max_tokens or settings["max_tokens"],
        "stream": True,
    }
    if settings.get("no_think"):
        payload["chat_template_kwargs"] = {"enable_thinking": False}   # lo ignoran los servidores que no lo soportan
    payload.update(extra or {})
    url = settings["base_url"].rstrip("/") + "/chat/completions"
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), method="POST",
        headers={"Content-Type": "application/json", "Authorization": "Bearer not-needed"})
    idle = float(settings.get("idle_timeout", 300))
    window = float(settings.get("speed_window", 30))
    min_tps = float(settings.get("min_tps", 2.0))
    think_limit = int(settings.get("think_char_limit", 12000))
    hard_cap = float(settings.get("request_timeout", 900))
    try:
        resp = urllib.request.urlopen(req, timeout=idle)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")[:500]
        cls = LLMBadRequest if exc.code == 400 else LLMError
        raise cls(f"El servidor del modelo respondió HTTP {exc.code}: {body}") from exc
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
        raise LLMError(f"No pude hablar con el modelo en {url}: {exc}") from exc

    q: queue.Queue = queue.Queue()
    threading.Thread(target=_reader, args=(resp, q), daemon=True).start()
    content, reasoning, finish = [], [], None
    n = 0
    t0 = last = time.time()
    first = None            # instante del primer token
    win_t = win_n = 0
    checked = 0
    try:
        while True:
            try:
                kind, val = q.get(timeout=1.0)
            except queue.Empty:
                kind, val = "tick", None
            now = time.time()
            if should_stop and should_stop():
                raise LLMAborted("detenido por el usuario")
            if now - t0 > hard_cap:
                raise LLMStall(f"la llamada superó el máximo de {hard_cap:.0f} s")
            if first is None and now - t0 > idle:
                raise LLMStall(f"el modelo no empezó a responder en {idle:.0f} s")
            if first is not None and now - win_t >= window:
                rate = (n - win_n) / (now - win_t)
                if rate < min_tps:
                    raise LLMStall(f"el modelo bajó a {rate:.2f} tokens/s (mínimo {min_tps:g}); "
                                   "suele ser VRAM llena o demasiadas predicciones simultáneas")
                win_t, win_n = now, n
            if kind == "tick":
                continue
            if kind == "err":
                raise LLMError(f"Se cortó la conexión con el modelo: {val}") from val
            if kind == "end":
                break
            line = val.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                choice = json.loads(data)["choices"][0]
            except (ValueError, KeyError, IndexError, TypeError):
                continue
            delta = choice.get("delta") or choice.get("message") or {}
            piece = delta.get("content") or ""
            think = delta.get("reasoning_content") or delta.get("reasoning") or ""
            finish = choice.get("finish_reason") or finish
            if piece or think:
                n += 1
                last = now
                if first is None:
                    first, win_t, win_n = now, now, n
                if piece:
                    content.append(piece)
                if think:
                    reasoning.append(think)
            size = sum(len(c) for c in content)
            if size // 400 > checked:
                checked = size // 400
                if _looping("".join(content)):
                    raise LLMLoop("el modelo se quedó repitiendo el mismo texto")
            if think and not content and settings.get("no_think"):
                rsize = sum(len(c) for c in reasoning)
                if rsize > think_limit:
                    raise LLMEmpty(f"el modelo se puso a razonar ({rsize} caracteres) aunque se le pidió no hacerlo")
                if rsize // 400 > checked and _looping("".join(reasoning)):
                    raise LLMLoop("el modelo se quedó repitiendo su razonamiento")
    finally:
        try:
            resp.close()
        except Exception:  # noqa: BLE001
            pass
    text = strip_thinking("".join(content))
    if not text:
        rsize = sum(len(c) for c in reasoning)
        if finish == "length":
            raise LLMEmpty(f"el modelo gastó los {payload['max_tokens']} tokens razonando "
                           f"({rsize} caracteres de razonamiento) y no llegó a responder")
        raise LLMEmpty("el modelo devolvió una respuesta vacía")
    return text


def parse_json(text: str):
    """Extrae el primer objeto JSON de una respuesta (con o sin ```json)."""
    candidates = []
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        candidates.append(fence.group(1))
    candidates.append(text)
    for cand in candidates:
        start = cand.find("{")
        while start != -1:
            depth, in_str, esc = 0, False, False
            for i in range(start, len(cand)):
                ch = cand[i]
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                elif ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(cand[start:i + 1])
                        except ValueError:
                            break
            start = cand.find("{", start + 1)
    raise ValueError("no encontré un JSON válido en la respuesta")


def clip(text: str, limit: int) -> str:
    """Recorta conservando el principio y el final."""
    if len(text) <= limit:
        return text
    head = int(limit * 0.6)
    tail = limit - head
    return text[:head] + f"\n... [recortado {len(text) - limit} caracteres] ...\n" + text[-tail:]
