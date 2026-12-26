"""Análisis de logs por segmentos: corta el log, puntúa cada fragmento y consulta al modelo
fragmento por fragmento (de más a menos sospechoso) hasta dar con la causa raíz."""
from __future__ import annotations

import re
from dataclasses import dataclass

from llm import LLMError, parse_json


@dataclass
class Segment:
    idx: int
    text: str
    score: int


_MARKER = re.compile(r"^(={5,}|_{5,}|Traceback \(most recent call last\)|FAIL: |ERROR: |FAILED )")


def score_text(t: str) -> int:
    s = 0
    if "Traceback (most recent call last)" in t:
        s += 5
    s += 6 * len(re.findall(r"^(?:E\s+)?[A-Za-z_][\w.]*(?:Error|Exception|Failure)\b", t, re.M))
    s += 3 * len(re.findall(r"^(?:FAIL|ERROR): |^FAILED ", t, re.M))
    s += 2 * len(re.findall(r"AssertionError|\bassert ", t))
    if re.search(r"ModuleNotFound|ImportError|SyntaxError|IndentationError|NameError|"
                 r"AttributeError|TypeError|ValueError|KeyError|NO TESTS RAN|Ran 0 tests", t):
        s += 3
    return s


def segment_log(text: str, max_chars: int = 1800) -> list[Segment]:
    chunks, cur, size = [], [], 0
    for line in text.splitlines():
        marker = bool(_MARKER.match(line))
        if cur and (marker or size + len(line) > max_chars):
            chunks.append("\n".join(cur))
            cur, size = [], 0
        cur.append(line)
        size += len(line) + 1
    if cur:
        chunks.append("\n".join(cur))
    chunks = [c for c in chunks if c.strip()]
    return [Segment(i, c, score_text(c)) for i, c in enumerate(chunks)]


_FRAME = re.compile(r'File "([^"]+)", line (\d+), in (\S+)')
_EXC = re.compile(r"^(?:E\s+)?([A-Za-z_][\w.]*(?:Error|Exception|Failure))(?::\s*(.*))?$")


def rel_frame(path: str, workspace: str) -> str | None:
    p = path.replace("\\", "/")
    w = workspace.replace("\\", "/").rstrip("/") + "/"
    if p.startswith(w):
        return p[len(w):]
    if not re.match(r"^([A-Za-z]:|/)", p) and "site-packages" not in p:
        return p
    return None


def quick_signature(log: str, workspace: str) -> dict:
    """Firma determinista del error (sin LLM): tipo, mensaje y marcos del traceback del proyecto."""
    frames = []
    for path, line, func in _FRAME.findall(log):
        rel = rel_frame(path, workspace)
        if rel:
            frames.append({"file": rel, "line": int(line), "func": func})
    etype, msg = "Desconocido", ""
    for ln in reversed(log.splitlines()):
        m = _EXC.match(ln.strip())
        if m:
            etype, msg = m.group(1), (m.group(2) or "").strip()
            break
    last = frames[-1] if frames else {"file": "", "line": 0, "func": ""}
    files = list(dict.fromkeys(f["file"] for f in frames))
    return {"error_type": etype, "message": msg, "file": last["file"], "line": last["line"],
            "frames": files, "key": f"{etype}|{last['file']}:{last['line']}|{msg[:80]}"}


_TRIAGE = (
    "Analizá SOLO este fragmento de un log de ejecución de tests y decidí si contiene la CAUSA "
    "RAÍZ de la falla (no un síntoma secundario ni un resumen).\n"
    "PISTA automática: {hint}\n\nFRAGMENTO #{idx}:\n```\n{seg}\n```\n\n"
    'Respondé SOLO JSON: {"found": true|false, "error_type": "...", '
    '"file": "archivo del proyecto donde está el problema (o \'\')", "line": 0, '
    '"explanation": "qué falla y por qué, en 1-3 frases", "fix_hint": "qué habría que cambiar"}'
)


def analyze_log(log: str, ask, settings: dict, workspace: str, emit=None) -> dict:
    """ask(prompt) -> texto del modelo. Devuelve el diagnóstico (siempre trae 'signature')."""
    segs = segment_log(log, settings["segment_chars"])
    sig = quick_signature(log, workspace)
    hint = f"{sig['error_type']}: {sig['message']} en {sig['file']}:{sig['line']}"
    ranked = sorted((s for s in segs if s.score > 0), key=lambda s: (-s.score, s.idx))
    diag, tried = None, 0
    for seg in ranked[: settings["triage_max_segments"]]:
        tried += 1
        try:
            prompt = (_TRIAGE.replace("{hint}", hint).replace("{idx}", str(seg.idx))
                      .replace("{seg}", seg.text))   # no usar .format: el texto trae llaves de JSON
            res = parse_json(ask(prompt))
        except ValueError:
            res = {"found": False}
        if emit:
            emit(f"  fragmento #{seg.idx} (puntaje {seg.score}): "
                 f"{'causa raíz encontrada' if res.get('found') else 'no es la causa raíz'}")
        if res.get("found"):
            diag = dict(res, segment=seg.idx, segment_text=seg.text)
            break
    if diag is None:
        top = ranked[0] if ranked else (segs[0] if segs else Segment(0, log[-1500:], 0))
        diag = {"found": False, "error_type": sig["error_type"], "file": sig["file"],
                "line": sig["line"], "explanation": f"(heurística) {hint}", "fix_hint": "",
                "segment": top.idx, "segment_text": top.text}
    diag["signature"] = sig
    diag["segments_total"], diag["segments_tried"] = len(segs), tried
    return diag
