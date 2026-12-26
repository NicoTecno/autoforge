"""Parseo y aplicación de las ediciones que devuelve el modelo (archivos completos o parches)."""
from __future__ import annotations

import re

_FILE_HDR = re.compile(r"^###\s*FILE:\s*(.+?)\s*$", re.M)
_PATCH = re.compile(r"<<<<<<< SEARCH\n(.*?)\n=======\n(.*?)\n?>>>>>>> REPLACE", re.S)


def parse_edits(text: str) -> list[dict]:
    """Devuelve [{'path', 'kind': 'full'|'patch', 'content'|'patches'}]."""
    parts = _FILE_HDR.split(text)
    edits = []
    for i in range(1, len(parts), 2):
        path = parts[i].strip().strip("`'\"")
        body = parts[i + 1]
        patches = _PATCH.findall(body)
        if patches:
            edits.append({"path": path, "kind": "patch", "patches": patches})
            continue
        fence = re.search(r"```[\w+.-]*\n(.*)\n```", body, re.S)
        if fence:
            edits.append({"path": path, "kind": "full", "content": fence.group(1).rstrip("\n") + "\n"})
    return edits


def single_code_block(text: str):
    fence = re.search(r"```[\w+.-]*\n(.*?)\n```", text, re.S)
    return fence.group(1).rstrip("\n") + "\n" if fence else None


def extract_cause(text: str) -> str:
    m = re.search(r"^CAUSA:\s*(.+)$", text, re.M)
    return m.group(1).strip() if m else ""


def apply_patch(content: str, search: str, replace: str):
    """Aplica un parche. Devuelve (nuevo_contenido, error|None)."""
    if not search.strip():
        return content, "el bloque SEARCH está vacío"
    count = content.count(search)
    if count == 1:
        return content.replace(search, replace, 1), None
    if count > 1:
        return content, f"el bloque SEARCH aparece {count} veces (agregá líneas vecinas)"
    lines, slines = content.split("\n"), search.split("\n")
    norm = lambda seq: [ln.rstrip() for ln in seq]  # noqa: E731 - tolerar espacios al final
    hits = [i for i in range(len(lines) - len(slines) + 1)
            if norm(lines[i:i + len(slines)]) == norm(slines)]
    if len(hits) == 1:
        i = hits[0]
        lines[i:i + len(slines)] = replace.split("\n")
        return "\n".join(lines), None
    return content, "el bloque SEARCH no coincide con el archivo actual" if not hits \
        else "el bloque SEARCH es ambiguo"
