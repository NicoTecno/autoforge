# AutoForge

Web local que automatiza lo que hacíamos a mano con un chat: **idea → plan → agentes con prompts → tests → código → ejecutar → leer el error → corregir → repetir**, todo con un modelo local (LM Studio). Cada proyecto vive en su propia carpeta, independiente de los demás, con su historial completo.

## Instalación

```powershell
cd <carpeta-de-proyectos>\autoforge
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

Abrir `http://127.0.0.1:5001`. Solo escucha en tu máquina.

Antes de usarlo: LM Studio con el servidor local prendido y el modelo cargado. En **Ajustes** poné el mismo *Context Length* con el que cargaste el modelo, y tocá *Probar conexión*.

## Cómo se usa

1. **Nuevo proyecto** → pestaña **Idea**: escribí qué querés, con detalle (entradas, salidas, restricciones, casos borde).
2. **1. Procesar idea**. El modelo:
   - arma el **plan** (archivos, API exacta de cada uno, etapas, dependencias),
   - crea los **agentes** (prompt base + reglas específicas de tu proyecto),
   - escribe los **tests** primero (TDD).
3. Revisá y, si querés, editá el plan, los prompts de los agentes y los tests.
4. **2. Construir y corregir**. Por cada etapa: el desarrollador escribe cada archivo, se corren los tests y, si fallan, el sistema analiza el log, diagnostica, repara y vuelve a correr, hasta que pasen o se agoten los intentos. Si falla, ajustás algo y volvés a tocar el botón: continúa desde el estado actual.

## Cómo analiza los logs (para que no sea lento)

1. Corta el log en fragmentos (por tracebacks, bloques `FAIL:`/`ERROR:` y tamaño máximo).
2. Puntúa cada fragmento con reglas simples (sin IA).
3. Le pregunta al modelo, **un fragmento por vez**, del más al menos sospechoso, si ahí está la causa raíz. Se frena en cuanto la encuentra (normalmente una sola consulta).
4. Si ningún fragmento la confirma, usa la firma determinista del error (tipo, mensaje, archivo y línea).

Para no entrar en bucles: si el mismo error aparece dos veces seguidas, el reparador pasa a **reescribir el archivo entero** en lugar de parchear; recibe además un resumen de los intentos previos para no repetirse. Los tests no los puede tocar (salvo errores de sintaxis en ellos).

## Historial

Pestaña **Historial**: cada idea, plan, cambio de prompt (con diff), test, cambio de código (con diff), ejecución, diagnóstico, reparación y **cada llamada al modelo con su prompt y respuesta completos**. Lo que editás vos también queda registrado (actor: usuario).

## Estructura de un proyecto

```
projects/<nombre>/
├── project.json     idea, plan, agentes, estado
├── workspace/       el código y los tests generados (esto es lo que te llevás)
├── history.jsonl    historial
├── llm_calls/       prompt y respuesta de cada llamada al modelo
├── runs/            log completo de cada ejecución de tests
├── live.log         registro en vivo
└── .venv/           entorno virtual propio
```

## Probarlo sin modelo

`dev/mock_llm.py` es un servidor falso con guion fijo (una función `slugify`) que se equivoca a propósito para ejercitar diagnóstico y reparación:

```powershell
python dev/mock_llm.py 1299
```

En Ajustes: URL `http://127.0.0.1:1299/v1`. Idea: *"una función slugify(texto) que pasa a minúsculas, saca acentos y une con guiones"*.

Tests: `python -m unittest discover -s tests -v`

## Límites actuales (honestos)

- **Solo proyectos Python** con tests `unittest` en la raíz.
- **Un trabajo a la vez** (hay una sola GPU).
- **No lo probé con un modelo real**, solo con el servidor falso. La calidad del resultado depende del modelo; con cuantizaciones muy agresivas es esperable que falle más.
- Los **tests los escribe el modelo** y pueden estar mal. Si un test es incorrecto, el sistema va a intentar "arreglar" el código inútilmente: corregilo a mano en la pestaña Tests.
- Qwen con *thinking*: por defecto AutoForge pide que no razone (`/no_think` + `enable_thinking=false`) y usa 8192 tokens máximos por respuesta. Si el modelo igual gasta todos los tokens razonando y devuelve 0 caracteres, AutoForge reintenta solo con más margen; si persiste, subí "Tokens máximos" en Ajustes (con Context Length ≥ 16384 en LM Studio) o desactivá el razonamiento del modelo en LM Studio.

## Ideas para seguir

- Que las lecciones aprendidas (errores repetidos y su arreglo) se agreguen solas a los prompts de los agentes.
- Un agente revisor que critique los tests antes de construir.
- Soporte para otros lenguajes y para tests de la interfaz web generada.


## Cómo se protege de un modelo local que se cuelga

Los modelos chicos y muy cuantizados fallan de formas previsibles; AutoForge las vigila en vez de esperar.

- **Streaming con vigilante.** Lee la respuesta token a token y corta la conexión (LM Studio cancela la generación) si:
  la velocidad cae por debajo de *tokens/s mínimos* durante la ventana (VRAM llena, demasiadas predicciones a la vez),
  el texto se queda repitiendo, el modelo razona de más aunque se le pidió que no, o no empieza a responder.
  El botón **Detener** también corta en medio de una llamada.
- **Escalera de reintentos** (3 intentos): normal → sin *thinking* y con penalización por repetición → otra temperatura.
  Si el prompt no entra en el contexto lo recorta; si LM Studio no responde espera 5/10/20 s y reintenta.
- **Código función por función** (`Ajustes → Escribir el código función por función`). Antes de escribir un archivo,
  el arquitecto lo parte en unidades chicas con un **mapa de dependencias** (quedan en el Plan y en el Historial).
  El desarrollador escribe **una por llamada**, dependencias primero, viendo solo las firmas del mapa y el código de
  lo que usa. Cada unidad se valida (sintaxis, que defina lo pedido, que no pise otras) y los imports se juntan
  arriba sin duplicados. Lo ya escrito se guarda en `units.json`: si se corta, retoma donde quedó.
  Si algo falla, escribe ese archivo entero como antes.
- Lo que no puede evitar: si el modelo es incapaz de resolver una función, el bucle de diagnóstico y reparación
  (como siempre) lo intenta hasta agotar los intentos de la etapa, y te deja el log para ajustar plan o prompts.

## El plan es un contrato

La API del plan (nombres y parámetros de cada función) se verifica **sin usar el modelo**:
- Cuando el tester escribe un test, se revisa que cada llamada respete la firma del plan; si no, se lo devuelve con la lista exacta de llamadas mal hechas.
- Si un test que se coló contradice el plan, el error no se le atribuye al código: se corrige el test (con el tester) antes de gastar un intento de reparación.
- El reparador y el desarrollador no pueden cambiar los parámetros de una función del plan: esa edición se rechaza.
Si la firma del plan está mal, corregila en la pestaña Plan; los tests y el código se alinean con lo que ahí diga.
