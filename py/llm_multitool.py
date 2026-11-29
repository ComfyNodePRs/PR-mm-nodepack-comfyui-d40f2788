"""LLM Multitool MM (V3 node API, comfy_api.latest) and its HTTP route.

MMLLMMultitool ("LLM Multitool MM"): one node for vision and text LLM calls
against llama.cpp, Ollama, Unsloth Studio and OpenAI-compatible servers.
Ported 1:1 from the standalone LLM_Multitool custom node:

  Modes:
    auto    -- vision if an image is connected, otherwise text
    vision  -- image + text prompt -> text response
    text    -- text only -> text response

  local_model starts its own llama-server (env LLM_MULTITOOL_PORT, default
  8081) for a local GGUF (+ its mmproj for vision); 'server (api_url)' talks
  to whatever the server at api_url serves.

Route (answering {"ok": ...} JSON):
  /mm/llm/unload -- the node's "unload model" button: stops the own local
                    server and frees the VRAM of the model at api_url

Shared-server policy: when the server policy is active (py.access_policy,
same switch as the file policy), every LLM request -- queued node as well as
the unload route, which has no browser request to authenticate -- must match
an operator-owned profile from the JSON file named by env MM_NODEPACK_LLM_PROFILES
before any env credential is read, any discovery happens, any connection is
opened or any process (local llama-server) is started or stopped. Profiles
bind backend + allowed base URL + credential env-var name, grant lifecycle
permissions (remote unload, own-server stop, local model start/select) and
cap the response size. Unknown combinations are rejected with a redacted
error (no key, no env-var value, no URL with credentials).
"""
import atexit
import base64
import csv
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from urllib.parse import urlsplit

import requests
from io import BytesIO, StringIO

import numpy as np
from PIL import Image

from comfy_api.latest import io

from .common import CATEGORY, get_folder_paths, is_local_request, json_error, policy_active

# =============================================================================
#  HELP TEXTS
#  Edit these strings to update all tooltips of the node at once.
# =============================================================================

HELP = {
    # Connection
    "api_url":
        "URL of the LLM server to use (llama.cpp, Ollama, LM Studio, vLLM, OpenAI ...).\n"
        "On a shared server, only operator-approved URLs work.",

    "api_key_env":
        "Name of the environment variable that holds your API key (e.g. OPENAI_API_KEY).\n"
        "Leave empty for local servers that need no key.",

    "unload_after":
        "Unload the model after each run to free GPU memory.\n"
        "Works with llama.cpp and Ollama; ignored for cloud APIs.",

    # Mode
    "mode":
        "auto = vision if an image is connected, else text.\n"
        "vision = image + text prompt, text reply. text = text only.",

    # Prompts
    "system_prompt":
        "Sets the role and behaviour of the model.\n"
        "Sent before your prompt.",

    "user_prompt":
        "Your message to the model.\n"
        "In vision mode the image is attached automatically.",

    # Sampling
    "temperature":
        "Output randomness: 0 = deterministic, 1 = typical, 2 = very random.",

    "top_p":
        "Keep only tokens up to this cumulative probability. Typical: 0.95.",

    "top_k":
        "Limit sampling to the k most likely tokens. Typical: 20-64. -1 = off.",

    "min_p":
        "Drop tokens weaker than this fraction of the top token. 0 = off.",

    "repetition_penalty":
        "Reduce repeated words. 1.0 = off, 1.1 = mild, higher = stronger.",

    "presence_penalty":
        "Nudge the model toward new topics; positive values push harder.",

    # Output controls
    "max_tokens":
        "Maximum reply length in tokens (thinking counts too).\n"
        "Raise it if the reply comes back cut off.",

    "on_error":
        "stop = halt the queue with an error (safe).\n"
        "return text = continue; the response starts with 'ERROR:'.",

    "seed":
        "-1 = random: the node reruns on every queue (never cached).\n"
        "A fixed seed repeats the same reply for the same input.",

    "timeout_s":
        "Seconds to wait for the server before the request times out.\n"
        "Raise it for slow hardware or large models.",

    "max_retries":
        "Retries on timeout or a dropped connection, with growing waits.\n"
        "0 = fail immediately.",

    "enable_thinking":
        "Let the model reason step by step before it answers.\n"
        "The reasoning text appears on the 'thinking' output.",

    "reasoning_effort":
        "How deeply the model reasons: none, low, medium or high.\n"
        "Only used when enable_thinking is on.",

    "model_id_optional":
        "'auto' = use whatever model the server currently serves.\n"
        "Otherwise name the exact model ID.",

    "backend":
        "Which server API to speak: llama.cpp, Ollama, Unsloth or OpenAI.\n"
        "OpenAI servers ignore top_k, min_p and repetition_penalty.",

    "extra_body":
        "Extra JSON merged into the request, overriding the fields above.\n"
        "Model, limits, stream and auth fields cannot be overridden.",

    "local_model":
        "'server (api_url)' = use whatever the server at api_url serves.\n"
        "A GGUF name = run that model on your own local llama-server.",

    "keep_alive":
        "Ollama only: seconds the model stays loaded after the reply.\n"
        "0 = unload right away to free GPU memory.",

    "clean_output":
        "Strip think blocks, Markdown and quotes from the reply.\n"
        "Use it when the reply goes straight into a render prompt.",

    "image_mode":
        "single = send only the first image.\n"
        "batch = send up to 8 images in one request.",

    "image":
        "Optional image to send with the prompt.\n"
        "With mode 'auto', connecting an image switches to vision.",

    "text":
        "Optional extra text input (e.g. from another LLM).\n"
        "{text} in user_prompt is replaced by it, otherwise it is appended.",
}


# =============================================================================
#  SAMPLING DEFAULTS
# =============================================================================

_DEFAULT_TEMP       = 0.7
_DEFAULT_TOP_P      = 0.9
_DEFAULT_TOP_K      = 20
_DEFAULT_MIN_P      = 0.0
_DEFAULT_REP_PEN    = 1.05
_DEFAULT_PRES_PEN   = 0.0
_DEFAULT_MAX_TOKENS = 1024


# =============================================================================
#  SHARED HELPERS
# =============================================================================

def _clean_response(text: str, max_words: int = 0) -> str:
    """Remove think blocks, Markdown, surrounding quotes. Optional word limit."""
    if not text:
        return text
    # Remove think/reasoning blocks (also a leftover block whose opening tag is missing)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I)
    if re.search(r"</think>", text, flags=re.I):
        text = re.split(r"</think>", text, flags=re.I)[-1]
    # Remove Markdown formatting
    text = re.sub(r"[*_#`>]", "", text)
    # Remove surrounding quotes
    text = text.strip().strip('"').strip("'").strip()
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text)
    # Word limit
    if max_words > 0:
        words = text.split()
        if len(words) > max_words:
            text = " ".join(words[:max_words])
    return text


def _validate_api_key_env(name: str):
    """Return an error string if *name* is not a valid env-var name, else None.

    Rules:
    - must match ^[A-Za-z_][A-Za-z0-9_]*$
    - must NOT look like an actual key (sk-, AIza, > 64 chars)
    """
    if not name or not name.strip():
        return None  # empty = no key
    n = name.strip()
    # Key check first, and never echo the value: it may be a real key.
    if re.match(r"^(sk-|sk_|AIza|ghp_|hf_|xai-|gsk_)", n) or len(n) > 64:
        return ("api_key_env looks like an API key value, not a variable name. "
                "Put the key in an environment variable and enter only its NAME "
                "(e.g. OPENAI_API_KEY), not the key itself.")
    if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", n):
        return ("api_key_env is not a valid variable name. "
                "It must match [A-Za-z_][A-Za-z0-9_]* (letters, digits, underscores).")
    return None


def _resolve_api_key(api_key_env: str):
    """API key from the environment variable named in api_key_env -> (key, error_or_None)."""
    err = _validate_api_key_env(api_key_env)
    if err:
        return "", err
    if api_key_env and api_key_env.strip():
        key = os.environ.get(api_key_env.strip(), "")
        if not key:
            return "", (f"Environment variable '{api_key_env.strip()}' is not set. "
                        f"Set it in your ComfyUI start script before launching.")
        return key, None
    return "", None


def _normalize_url(url: str) -> str:
    """Forgive common api_url mistakes: missing http://, trailing slash or /v1."""
    u = (url or "").strip() or "http://127.0.0.1:8080"
    if not re.match(r"^https?://", u, flags=re.I):
        u = "http://" + u
    u = u.rstrip("/")
    if u.lower().endswith("/v1"):
        u = u[:-3].rstrip("/")
    return u

def _pick_router_model(models: list):
    """First model a llama.cpp router has in VRAM ('loaded' / 'sleeping').

    Plain llama-server entries have no 'status' -> first entry.
    Returns None if this is a router with no model loaded (asking for an
    unloaded one would make the router load it).
    """
    if not models:
        return None
    if not any(isinstance(m.get("status"), dict) for m in models):
        return models[0].get("id")
    for m in models:
        if (m.get("status") or {}).get("value") in ("loaded", "sleeping", "loading"):
            return m.get("id")
    return None


def _build_headers(api_key: str) -> dict:
    h = {"Content-Type": "application/json"}
    if api_key.strip():
        h["Authorization"] = f"Bearer {api_key.strip()}"
    return h


BACKENDS = ["llama.cpp", "ollama", "openai", "unsloth"]


def _get_active_model(base_url: str, api_key: str, backend: str, cap: int = None):
    """Ask the server which model it serves -> (model_id, extra_payload, error_or_None)

    unsloth  : GET /api/inference/status (also yields gguf_variant)
    ollama   : GET /api/tags (first model)
    otherwise: GET /v1/models, first entry

    `cap` = profile response-size limit: the body is read chunk-wise and
    bounded before JSON decoding. Credentialed requests never follow
    redirects (a key must not leak to a hop outside the approved URL).
    """
    if backend == "ollama":
        endpoint = "/api/tags"
    elif backend == "unsloth":
        endpoint = "/api/inference/status"
    else:
        endpoint = "/v1/models"
    try:
        r = requests.get(
            f"{base_url}{endpoint}",
            headers=_build_headers(api_key),
            timeout=15,
            stream=cap is not None,
            allow_redirects=not api_key,
        )
        r.raise_for_status()
        data = _json_capped(r, cap) if cap is not None else r.json()
        if backend == "ollama":
            models = data.get("models") or []
            if not models:
                return None, {}, "Ollama lists no model -- pull one first (ollama pull <name>)."
            try:   # prefer a model that is already in VRAM
                ps_r = requests.get(f"{base_url}/api/ps", headers=_build_headers(api_key),
                                    timeout=15, stream=cap is not None,
                                    allow_redirects=not api_key)
                ps_r.raise_for_status()
                ps = (_json_capped(ps_r, cap) if cap is not None else ps_r.json()).get("models") or []
                if ps:
                    return ps[0].get("name") or "unknown", {}, None
            except Exception:
                pass
            return models[0].get("name") or "unknown", {}, None
        if backend == "unsloth":
            if not data.get("loaded", True):
                return None, {}, "No model loaded in Unsloth Studio -- load one first."
            model_id = (data.get("model_path") or data.get("model")
                        or data.get("model_name") or "unknown")
            extra = {"gguf_variant": data["gguf_variant"]} if data.get("gguf_variant") else {}
            return model_id, extra, None
        models = data.get("data") or []
        if not models:
            return None, {}, "Server lists no model -- is it started with a model?"
        picked = _pick_router_model(models)    # router: the loaded model, else the first
        if not picked:
            return None, {}, ("Router has no model loaded -- load one, or enter its id "
                              "in model_id (the router then loads it).")
        extra = {}
        entry = next((m for m in models if isinstance(m, dict) and m.get("id") == picked), None)
        if entry and str(entry.get("owned_by", "")).lower() == "ninfer":
            extra["_ninfer"] = True
            extra["_ninfer_vision"] = bool((entry.get("modalities") or {}).get("vision", False))
        return picked, extra, None
    except requests.exceptions.ConnectionError:
        return None, {}, f"Cannot reach {base_url} -- is the {backend} server running?"
    except requests.exceptions.HTTPError as exc:
        code = exc.response.status_code if exc.response is not None else "?"
        if code == 401:
            return None, {}, "401 Unauthorized -- check your API key."
        if code == 503:
            return None, {}, "503 -- server is still loading the model, try again."
        if code == 404:
            return None, {}, (f"{base_url} has no {endpoint} -- wrong 'backend'? "
                              f"('{backend}' selected; llama.cpp / LM Studio / vLLM = llama.cpp or "
                              f"openai, Ollama = ollama, Unsloth Studio = unsloth)")
        return None, {}, f"HTTP {code} from {endpoint}"
    except Exception as exc:
        return None, {}, f"Model query failed: {exc}"


def _parse_extra_body(text: str):
    """JSON object string -> (dict, error_or_None). Empty string = no extras."""
    if not text or not text.strip():
        return {}, None
    try:
        extra = json.loads(text)
    except json.JSONDecodeError as exc:
        return None, f"extra_body is not valid JSON -- {exc}"
    if not isinstance(extra, dict):
        return None, "extra_body must be a JSON object, e.g. {\"top_k\": 20}"
    return extra, None


# =============================================================================
#  SHARED-SERVER LLM POLICY (profiles)
#  When the server policy is active (py.access_policy / common.policy_active),
#  workflow fields must be mapped to an operator-owned profile BEFORE any env
#  credential is read, any discovery, connection or process change happens.
#  Profiles live in a JSON file pointed to by env MM_NODEPACK_LLM_PROFILES:
#
#    {"profiles": [
#      {"id": "ninfer",
#       "backends": ["llama.cpp"],
#       "urls": ["http://127.0.0.1:8080"],
#       "api_key_env": "NINFER_API_KEY",
#       "allow_unload": true,          # remote unload (route + unload_after)
#       "allow_local_unload": false,   # stop the managed local llama-server
#       "allow_local_model": true,     # start a local llama-server
#       "local_models": ["Qwen3.8"],   # optional: only these labels
#       "max_response_bytes": 2097152}]}
#
#  On a private (policy-inactive) server none of this applies: workflows keep
#  the unrestricted behaviour.
# =============================================================================

DEFAULT_MAX_RESPONSE_BYTES = 8 * 1024 * 1024    # cap when a profile sets none
_PROFILE_ENV   = "MM_NODEPACK_LLM_PROFILES"
_profile_cache = {"path": None, "mtime": None, "profiles": None}   # mtime-keyed


class _ResponseTooLarge(Exception):
    """The response body exceeds the profile's max_response_bytes."""

    def __init__(self, max_bytes: int):
        super().__init__(f"response exceeds the {max_bytes} byte limit of the approved profile")
        self.max_bytes = max_bytes


def _json_capped(resp, max_bytes: int):
    """Read `resp` body chunk-wise, bounded at max_bytes bytes (checked while
    streaming, before any JSON decoding). Always closes the response."""
    chunks, total = [], 0
    try:
        for chunk in resp.iter_content(chunk_size=65536, decode_content=True):
            total += len(chunk)
            if total > max_bytes:
                raise _ResponseTooLarge(max_bytes)
            chunks.append(chunk)
    finally:
        resp.close()
    return json.loads(b"".join(chunks).decode("utf-8"))


def _bounded_text(resp, limit: int) -> str:
    """Up to `limit` bytes of the response body as text (error diagnostics on
    a shared server must not bypass the profile's size cap)."""
    try:
        chunks, total = [], 0
        for chunk in resp.iter_content(chunk_size=8192, decode_content=True):
            total += len(chunk)
            if total > limit:
                break
            chunks.append(chunk)
        return b"".join(chunks).decode("utf-8", errors="replace")
    except Exception:  # noqa: BLE001 -- closed/already-consumed body: nothing to show
        return ""


def _redacted_host(url: str) -> str:
    """Host:port of `url` without scheme or user:pass credentials (for errors)."""
    try:
        netloc = urlsplit(_normalize_url(url)).netloc or ""
        netloc = netloc.split("@")[-1]
        return netloc or "unknown host"
    except Exception:  # noqa: BLE001 -- never leak the raw url on a parse error
        return "unknown host"


def _validate_profile(doc) -> dict:
    """Coerce one raw profile entry into a validated dict (defaults applied)."""
    if not isinstance(doc, dict):
        raise ValueError("every profile must be a JSON object")
    p = {"id": str(doc.get("id") or "profile")}
    backends = doc.get("backends")
    urls = doc.get("urls")
    if not isinstance(backends, list) or not backends or not all(isinstance(b, str) for b in backends):
        raise ValueError(f"profile '{p['id']}': 'backends' must be a non-empty list of strings")
    if not isinstance(urls, list) or not urls or not all(isinstance(u, str) for u in urls):
        raise ValueError(f"profile '{p['id']}': 'urls' must be a non-empty list of strings")
    key_env = doc.get("api_key_env", "")
    if not isinstance(key_env, str):
        raise ValueError(f"profile '{p['id']}': 'api_key_env' must be a string ('' = no key)")
    lm = doc.get("local_models")
    if lm is not None and (not isinstance(lm, list) or not all(isinstance(m, str) for m in lm)):
        raise ValueError(f"profile '{p['id']}': 'local_models' must be a list of strings")
    cap = doc.get("max_response_bytes", DEFAULT_MAX_RESPONSE_BYTES)
    if not isinstance(cap, int) or cap <= 0:
        raise ValueError(f"profile '{p['id']}': 'max_response_bytes' must be a positive integer")
    p.update({
        "backends": list(backends),
        "urls": [_normalize_url(u) for u in urls],
        "api_key_env": key_env.strip(),
        "allow_unload": bool(doc.get("allow_unload", False)),
        "allow_local_unload": bool(doc.get("allow_local_unload", False)),
        "allow_local_model": bool(doc.get("allow_local_model", False)),
        "local_models": list(lm) if lm else None,
        "max_response_bytes": cap,
    })
    return p


def _load_profiles():
    """Profiles of the operator (env MM_NODEPACK_LLM_PROFILES -> JSON file),
    cached by file mtime -> (profiles_or_None, error_or_None)."""
    path = os.environ.get(_PROFILE_ENV, "").strip()
    if not path:
        return None, (f"this shared server has no LLM profiles configured -- "
                      f"the operator must set env {_PROFILE_ENV} to a JSON profile file")
    try:
        mtime = os.stat(path).st_mtime
    except OSError:
        return None, f"the LLM profile file configured by {_PROFILE_ENV} is missing or unreadable"
    if _profile_cache["path"] == path and _profile_cache["mtime"] == mtime and _profile_cache["profiles"] is not None:
        return _profile_cache["profiles"], None
    try:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
        raw = doc["profiles"] if isinstance(doc, dict) else doc
        if not isinstance(raw, list):
            raise ValueError("'profiles' must be a list")
        profiles = [_validate_profile(e) for e in raw]
    except Exception as exc:  # noqa: BLE001 -- redacted: no file path in the message
        return None, f"the LLM profile file is invalid ({type(exc).__name__}) -- contact the operator"
    _profile_cache.update(path=path, mtime=mtime, profiles=profiles)
    return profiles, None


def _match_remote(profile: dict, base_url: str, backend: str, api_key_env: str):
    """True when the workflow combination matches this remote profile exactly:
    backend dialect, normalized base URL and credential env-var name."""
    return (backend in profile["backends"]
            and base_url in profile["urls"]
            and api_key_env.strip() == profile["api_key_env"])


def _resolve_remote_profile(api_url: str, backend: str, api_key_env: str, forced: bool = False):
    """Map (api_url, backend, api_key_env) onto an approved profile.

    -> (profile_or_None, error_or_None). policy inactive (and not forced):
    (None, None) = no restriction. `forced` applies the profile gate to a
    non-local route request even on a private server. Never echoes
    credentials or a URL with credentials."""
    if not (policy_active() or forced):
        return None, None
    profiles, err = _load_profiles()
    if err:
        return None, err
    base = _normalize_url(api_url)
    for p in profiles:
        if _match_remote(p, base, backend, api_key_env):
            return p, None
    host = _redacted_host(api_url)
    return None, (f"no approved LLM profile matches {host} with backend '{backend}' and "
                 f"credential variable '{api_key_env.strip() or '<none>'}' -- only operator-approved "
                 f"profiles (env {_PROFILE_ENV}) may be used on this shared server")


def _resolve_local_profile(label: str):
    """Approve a local GGUF label -> (profile_or_None, error_or_None).

    A local run is bound to the first profile that allows starting the
    managed llama-server and does not exclude the label via its optional
    local_models list. A label missing on this machine still passes the
    profile gate: _ensure_local_server() reports the honest scan error."""
    if not policy_active():
        return None, None
    profiles, err = _load_profiles()
    if err:
        return None, err
    for p in profiles:
        if not p["allow_local_model"]:
            continue
        if p["local_models"] is not None and label not in p["local_models"]:
            continue
        return p, None
    return None, ("local model access is not approved on this shared server -- the operator must "
                 f"allow it in a profile (env {_PROFILE_ENV})")


def _check_extra_body(extra: dict):
    """Error when extra_body overrides reserved / operator-owned fields (model
    selection, response limits, streaming, url/auth-like keys) -- also inside
    nested backend options like Ollama's 'options' object."""
    reserved = {"model", "models", "stream", "messages", "max_tokens",
                "num_predict", "max_completion_tokens"}
    urlish = re.compile(r"(url|uri|endpoint|host|port|api[_-]?key|token|auth|header|secret|credential)", re.I)

    def walk(d: dict, where: str):
        for k, v in d.items():
            ks = str(k)
            if k in reserved or urlish.search(ks):
                return f"extra_body may not override the reserved field '{ks}' {where}"
            if isinstance(v, dict):
                e = walk(v, f"inside '{ks}'")
                if e:
                    return e
        return None

    return walk(extra, "of the payload")


# =============================================================================
#  LOCAL MODEL LOADER -- own llama-server for a local GGUF + mmproj
# =============================================================================

SERVER_CHOICE  = "server (api_url)"
# Overridable via environment, e.g. in the ComfyUI start script.
LOCAL_PORT     = int(os.environ.get("LLM_MULTITOOL_PORT", "8081"))
LOCAL_URL      = f"http://127.0.0.1:{LOCAL_PORT}"
LOCAL_CTX      = int(os.environ.get("LLM_MULTITOOL_CTX", "16384"))
LOCAL_LOAD_S   = int(os.environ.get("LLM_MULTITOOL_LOAD_S", "300"))   # max wait for loading
# Where the own server runs: auto (default) = ComfyUI frees just enough VRAM for the
# LLM's estimated need and llama.cpp fits as many layers as then fit, the rest on the
# CPU; gpu = force all layers on the GPU; cpu = CPU only.
_DEVICES       = ("auto", "gpu", "cpu")
LOCAL_DEVICE   = os.environ.get("LLM_MULTITOOL_DEVICE", "auto").strip().lower()
if LOCAL_DEVICE not in _DEVICES:
    LOCAL_DEVICE = "auto"
_COMPUTE_MARGIN = 768 * 1024 * 1024   # llama.cpp compute buffers + CUDA context
# llama.cpp (or a fork such as BeeLlama): env LLAMA_SERVER_BIN, old name BEELLAMA_BIN, then PATH
LLAMA_SERVER_BIN = (os.environ.get("LLAMA_SERVER_BIN") or os.environ.get("BEELLAMA_BIN")
                    or shutil.which("llama-server") or "")
_STATE_DIR     = os.path.join(tempfile.gettempdir(), "llm_multitool")
_PID_FILE      = os.path.join(_STATE_DIR, f"local_server_{LOCAL_PORT}.pid")
_LOG_FILE      = os.path.join(_STATE_DIR, f"local_server_{LOCAL_PORT}.log")
_MMPROJ_PREF   = ("f16", "bf16", "f32")
_SCAN_TTL_S    = 30       # define_schema runs on every queue -- don't walk the disk each time

_local_models  = {}       # label -> (model_path, mmproj_path)
_local_scan_t  = 0.0
_local_proc    = None     # Popen of the server started by this ComfyUI process
_local_label   = None     # label that _local_proc serves (or is still loading)
_local_lock    = threading.RLock()


def _model_dirs():
    """Where GGUFs live: the HF cache plus ComfyUI's model folders (including
    extra_model_paths.yaml). folder_paths is only available inside a ComfyUI
    runtime, so outside one only the HF cache is scanned."""
    hf_home = os.environ.get("HF_HOME") or os.path.join(
        os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"),
        "huggingface")
    dirs = [os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE")
            or os.path.join(hf_home, "hub")]
    try:
        fp = get_folder_paths()
        dirs.append(os.path.join(fp.models_dir, "LLM"))
        for kind in ("LLM", "text_encoders", "clip"):
            try:
                dirs += fp.get_folder_paths(kind)
            except Exception:
                pass
    except Exception:    # no ComfyUI runtime (unit tests): HF cache only
        pass
    seen, out = set(), []
    for d in dirs:
        key = os.path.normcase(os.path.abspath(d)) if d else ""
        if d and key not in seen and os.path.isdir(d):
            seen.add(key)
            out.append(d)
    return out


# GGUFs that cannot chat on their own: draft / MTP heads (speculative decoding),
# encoder-only text encoders (T5 ...).
_NOT_CHAT = re.compile(r"^mtp-|dflash|draft|encoder", re.I)


def _pick_mmproj(model_file, mmprojs):
    """Projector for `model_file`: longest shared name prefix, then F16 > BF16 > F32."""
    base = model_file.lower()

    def score(f):
        name = f.lower()[len("mmproj"):].lstrip("-_.")
        common = len(os.path.commonprefix([base, name]))
        tok = re.split(r"[-_.]", f.lower()[:-5])[-1]    # exact, "bf16" must not match "f16"
        pref = _MMPROJ_PREF.index(tok) if tok in _MMPROJ_PREF else 99
        return (-common, pref)

    return min(mmprojs, key=score)


def _scan_local_models():
    """Every GGUF -> {label: (model, mmproj or None)}.

    With an mmproj*.gguf in the same folder it can see images; without one it is
    listed as "<name> (text)" and runs text only.
    """
    found, mtimes = {}, {}
    for root_dir in _model_dirs():
        for dirpath, dirnames, filenames in os.walk(root_dir):
            dirnames[:] = [d for d in dirnames if d not in ("blobs", ".cache", ".locks")]
            ggufs  = [f for f in filenames if f.lower().endswith(".gguf")
                      and os.path.exists(os.path.join(dirpath, f))]   # skip dangling links
            mmproj = [f for f in ggufs if f.lower().startswith("mmproj")]
            for f in ggufs:
                part = re.search(r"-(\d{5})-of-\d{5}\.gguf$", f)
                if (f in mmproj or _NOT_CHAT.search(f) or (part and part.group(1) != "00001")):
                    continue    # skip projectors, draft heads, encoders, non-first split parts
                path  = os.path.join(dirpath, f)
                label = f[:-5] if mmproj else f"{f[:-5]} (text)"
                try:
                    mtime, size = os.path.getmtime(path), os.path.getsize(path)
                except OSError:
                    continue
                # Same file in several snapshots / folders: keep the newest.
                if label in found and mtimes[label][0] >= mtime:
                    continue
                found[label] = (path, os.path.join(dirpath, _pick_mmproj(f, mmproj))
                                if mmproj else None)
                mtimes[label] = (mtime, size)
    return dict(sorted(found.items(), key=lambda kv: mtimes[kv[0]][1]))


def _local_models_cached(force=False):
    global _local_models, _local_scan_t
    if force or time.time() - _local_scan_t > _SCAN_TTL_S:
        try:
            _local_models = _scan_local_models()
        except Exception as exc:    # never break node registration over a scan
            print(f"[MM Nodepack] model scan failed: {exc}")
        _local_scan_t = time.time()
    return _local_models


def _local_model_options():
    """Combo options for the local_model widget: the server choice first, then
    every GGUF the scan found. Outside a ComfyUI runtime (unit tests) the
    scan simply returns nothing, which is all the widget can list.

    On a shared server only models an operator profile allows
    (allow_local_model + optional local_models list) are listed; with no
    profile configured or a broken profile file the list fails closed to
    the server choice only (execution re-checks the same rules)."""
    found = _local_models_cached()
    if not policy_active():
        return [SERVER_CHOICE] + list(found)
    approved = set()
    profiles, _err = _load_profiles()
    if profiles:
        for p in profiles:
            if not p["allow_local_model"]:
                continue
            names = set(found) if p["local_models"] is None else set(found) & set(p["local_models"])
            approved |= names
    return [SERVER_CHOICE] + [m for m in found if m in approved]


def _local_alias(label: str) -> str:
    label = label.removesuffix(" (text)")
    return "local-" + "".join(c if c.isalnum() or c in "._-" else "_" for c in label)


def _local_served():
    """Alias served on LOCAL_PORT, None if nothing answers, "" while it is still loading."""
    try:
        r = requests.get(f"{LOCAL_URL}/v1/models", timeout=3)
        if r.status_code == 503:
            return ""
        r.raise_for_status()
        models = r.json().get("data") or []
        return models[0].get("id") if models else ""
    except Exception:
        return None


def _is_llama_server(pid: int) -> bool:
    """True if `pid` is still our server binary (PIDs get reused)."""
    if os.name == "nt":
        # the image name compared EXACTLY, case-insensitive: a substring scan of
        # the raw tasklist output would also match e.g. 'llama-server-old.exe'
        expected = {"llama-server.exe"}
        if LLAMA_SERVER_BIN:
            expected.add(os.path.basename(LLAMA_SERVER_BIN).lower())
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
                             capture_output=True).stdout
        if isinstance(out, bytes):
            out = out.decode("utf-8", errors="replace")
        rows = list(csv.reader(StringIO(out)))
        return any(r and r[0].strip().lower() in expected for r in rows)
    names = {b"llama-server"}
    if LLAMA_SERVER_BIN:
        names.add(os.path.splitext(os.path.basename(LLAMA_SERVER_BIN))[0].lower().encode())
    out = subprocess.run(["ps", "-p", str(pid), "-o", "comm="], capture_output=True).stdout
    return any(n in out.lower() for n in names)


def _log_tail(n=8) -> str:
    try:
        with open(_LOG_FILE, encoding="utf-8", errors="replace") as f:
            return "".join(f.readlines()[-n:]).strip()
    except OSError:
        return ""


def _stop_local_server():
    global _local_proc, _local_label
    proc = None
    with _local_lock:
        if _local_proc is not None and _local_proc.poll() is None:
            _local_proc.terminate()
        proc = _local_proc
        _local_proc, _local_label = None, None
        # Server left over from an earlier ComfyUI run: only kill it if it is ours.
        if os.path.exists(_PID_FILE):
            try:
                with open(_PID_FILE) as f:
                    pid = int(f.read().strip())
                if _is_llama_server(pid):
                    os.kill(pid, signal.SIGTERM)    # Windows: TerminateProcess
            except (ValueError, OSError):
                pass
            try:
                os.remove(_PID_FILE)
            except OSError:
                pass
    if proc is not None:
        # the up-to-10 s wait for the port to close runs OUTSIDE the lifecycle
        # lock: a queued run or the atexit hook must not be blocked by it
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()
    for _ in range(20):    # wait until the port is free (outside the lock)
        if _local_served() is None:
            return
        time.sleep(0.5)


def _atexit_stop_local_server():
    """atexit hook: stop the managed server, but never hang the interpreter
    shutdown: if another thread still holds the lifecycle lock, skip the stop."""
    if not _local_lock.acquire(timeout=2):
        logging.getLogger(__name__).warning(
            "[MM Nodepack] atexit: local llama-server stop skipped (lifecycle lock is busy)")
        return
    try:
        _stop_local_server()
    finally:
        _local_lock.release()


atexit.register(_atexit_stop_local_server)


def _post_quiet(url: str, payload: dict, h: dict, timeout: int, cap: int = None) -> bool:
    """POST without parsing the reply (bounded read when a cap applies).
    Credentialed requests never follow redirects."""
    r = requests.post(url, json=payload, headers=h, timeout=timeout,
                      stream=cap is not None, allow_redirects=not h.get("Authorization"))
    ok = r.ok
    if cap is not None:
        _json_capped(r, cap)    # drains (and closes) the body within the cap
    # unstreamed: requests already consumed the body, nothing left to close
    return ok


def _unload_remote(api_url: str, backend: str, api_key: str = "", cap: int = None):
    """Free the VRAM of the server at api_url -> (unloaded_names, note).

    llama.cpp router : POST /models/unload for every loaded / sleeping / loading model
    plain llama-server: no unload API -> note only
    ollama           : keep_alive 0 for every model in /api/ps
    openai / unsloth : nothing to unload

    `cap` = profile response-size limit (bounded reads, before JSON decoding).
    """
    base, h, done = _normalize_url(api_url), _build_headers(api_key), []
    try:
        if backend == "ollama":
            ps_r = requests.get(f"{base}/api/ps", headers=h, timeout=10,
                                stream=cap is not None, allow_redirects=not api_key)
            ps_r.raise_for_status()
            for m in (_json_capped(ps_r, cap) if cap is not None else ps_r.json()).get("models") or []:
                name = m.get("name") or m.get("model")
                _post_quiet(f"{base}/api/generate", {"model": name, "keep_alive": 0}, h, 30, cap)
                done.append(name)
            return done, "" if done else "Ollama has no model loaded."
        if backend == "llama.cpp":
            models_r = requests.get(f"{base}/v1/models", headers=h, timeout=10,
                                    stream=cap is not None, allow_redirects=not api_key)
            models_r.raise_for_status()
            models = (_json_capped(models_r, cap) if cap is not None else models_r.json()).get("data") or []
            if not any(isinstance(m.get("status"), dict) for m in models):
                return [], "plain llama-server has no unload API -- stop that server yourself."
            for m in models:
                if (m.get("status") or {}).get("value") in ("loaded", "sleeping", "loading"):
                    if _post_quiet(f"{base}/models/unload", {"model": m["id"]}, h, 30, cap):
                        done.append(m["id"])
            return done, "" if done else "router has no model loaded."
        return [], f"{backend}: nothing to unload (cloud / managed server)."
    except requests.exceptions.ConnectionError:
        return done, f"cannot reach {base}."
    except Exception as exc:
        return done, f"unload failed: {exc}"


def _unload_all(api_url="", backend="llama.cpp", api_key_env="",
               local_ok=True, remote_ok=True, cap=None):
    """'unload model' button: own local server + model at api_url -> (any_unloaded, message).

    `local_ok` / `remote_ok` = authorization for the process-control part
    (stopping the managed local llama-server) / the remote part. On a shared
    server the route handler passes the profile's allow_local_unload /
    allow_unload flags; callers without a policy (private, local request)
    keep the default True.
    """
    parts, any_done = [], False
    if local_ok and _local_served() is not None:
        _stop_local_server()
        parts.append(f"local server (port {LOCAL_PORT}) stopped")
        any_done = True
    if api_url:
        if not remote_ok:
            parts.append("remote unload not allowed on this server")
        else:
            key, err = _resolve_api_key(api_key_env)
            if err:
                parts.append(err)
            else:
                names, note = _unload_remote(api_url, backend, key, cap)
                if names:
                    parts.append("unloaded " + ", ".join(names))
                    any_done = True
                elif note and not any_done:
                    parts.append(note)
    return any_done, "; ".join(parts) or "nothing loaded."


def _wait_ready(proc, alias: str):
    """Wait (without holding the lock) for the server we started -> (base_url, model_id, error)"""
    deadline = time.time() + LOCAL_LOAD_S
    while time.time() < deadline:
        if _local_proc is not proc:
            return None, None, "local server was unloaded or replaced while loading."
        if proc.poll() is not None:
            return None, None, (f"local server exited (code {proc.returncode}) -- "
                                f"log {_LOG_FILE}:\n{_log_tail()}")
        try:
            if requests.get(f"{LOCAL_URL}/health", timeout=2).status_code == 200:
                return LOCAL_URL, alias, None
        except requests.exceptions.RequestException:
            pass
        time.sleep(0.5)
    return None, None, (f"local server still loading after {LOCAL_LOAD_S} s -- run again to keep "
                        f"waiting, or raise env LLM_MULTITOOL_LOAD_S. Log: {_LOG_FILE}")


def _ensure_local_server(label: str):
    """Start (or reuse) the llama-server for `label` -> (base_url, model_id, error_or_None)"""
    with _local_lock:
        paths = _local_models_cached().get(label) or _local_models_cached(force=True).get(label)
        if not paths:
            return None, None, f"local model '{label}' not found on this machine -- refresh ComfyUI (R)."
        alias = _local_alias(label)
        # Ours and still loading (e.g. after a timeout): keep waiting instead of restarting it.
        if _local_label == label and _local_proc is not None and _local_proc.poll() is None:
            proc = _local_proc
            if _local_served() == alias:
                return LOCAL_URL, alias, None
        else:
            proc = _start_local_server(label, paths, alias)
            if isinstance(proc, tuple):    # finished: ready or error
                return proc
    return _wait_ready(proc, alias)


def _device_args(device: str) -> list:
    """llama-server placement flags for LLM_MULTITOOL_DEVICE (unknown values -> auto)."""
    if device == "cpu":
        return ["--n-gpu-layers", "0", "--fit", "off"]
    if device == "gpu":
        return ["--n-gpu-layers", "99", "--fit", "off"]
    return ["--fit", "on"]   # llama.cpp sizes the GPU layers to the free VRAM


_GGUF_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f",
                 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def _gguf_meta(path: str, wanted: tuple) -> dict:
    """Read the wanted scalar keys (and int arrays, as their max) from a GGUF header."""
    import struct
    out = {}
    with open(path, "rb") as f:
        def rd(fmt):
            return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

        def rstr():
            return f.read(rd("<Q")).decode("utf-8", "replace")

        def value(t):
            if t in _GGUF_SCALARS:
                return rd(_GGUF_SCALARS[t])
            if t == 8:
                return rstr()
            if t == 9:
                et, n = rd("<I"), rd("<Q")
                if et in _GGUF_SCALARS:
                    size = struct.calcsize(_GGUF_SCALARS[et])
                    data = f.read(size * n)
                    vals = struct.unpack(f"<{n}{_GGUF_SCALARS[et][1]}", data) if n else ()
                    return max(vals) if vals else 0
                for _ in range(n):
                    value(et)
                return None
            raise ValueError(f"unknown GGUF type {t}")

        if f.read(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        rd("<I"); rd("<Q")
        for _ in range(rd("<Q")):
            key, t = rstr(), rd("<I")
            v = value(t)
            name = key.split(".", 1)[1] if "." in key else key   # drop the "<arch>." prefix
            if name in wanted and not key.startswith("general."):
                out[name] = v
                if len(out) == len(wanted):
                    break
    return out


def _llm_vram_need(model_path: str, mmproj_path: str = "", ctx: int = 0) -> int:
    """Estimated bytes the LLM needs on the GPU: weights + projector + f16 KV cache for
    ctx tokens + compute margin. The KV size comes from the GGUF header; without it,
    a conservative 25 % of the weights stands in."""
    weights = os.path.getsize(model_path)
    if mmproj_path and os.path.exists(mmproj_path):
        weights += os.path.getsize(mmproj_path)
    ctx = ctx or LOCAL_CTX
    try:
        m = _gguf_meta(model_path, ("block_count", "attention.head_count_kv", "attention.head_count",
                                    "attention.key_length", "attention.value_length", "embedding_length"))
        layers = int(m["block_count"])
        kv_heads = int(m.get("attention.head_count_kv") or m["attention.head_count"])
        k_dim = int(m.get("attention.key_length") or m["embedding_length"] // m["attention.head_count"])
        v_dim = int(m.get("attention.value_length") or k_dim)
        kv = ctx * layers * kv_heads * (k_dim + v_dim) * 2
    except Exception:   # unreadable header or an architecture without these keys
        kv = weights // 4
    return weights + kv + _COMPUTE_MARGIN


def _make_room(need: int) -> tuple:
    """Free ComfyUI VRAM until `need` bytes are free, unloading only as many of its
    models as necessary. Returns (free_before, free_after) in bytes, or None without
    a ComfyUI runtime or GPU."""
    try:
        import comfy.model_management as mm
        dev = mm.get_torch_device()
        if getattr(dev, "type", "") != "cuda":
            return None
        before = mm.get_free_memory(dev)
        if before < need:
            mm.free_memory(need, dev)
            mm.soft_empty_cache()
        return before, mm.get_free_memory(dev)
    except Exception:   # no ComfyUI runtime (tests) or an older API
        return None


def _start_local_server(label, paths, alias):
    """Caller holds _local_lock. -> Popen to wait for, or a final result tuple"""
    global _local_proc, _local_label
    served = _local_served()
    if served == alias:
        return LOCAL_URL, alias, None
    if served is not None and _local_proc is None and not os.path.exists(_PID_FILE):
        return None, None, (f"Port {LOCAL_PORT} is used by another server ('{served}') -- "
                            "stop it, set env LLM_MULTITOOL_PORT, or pick 'server (api_url)'.")
    if not LLAMA_SERVER_BIN or not os.path.exists(LLAMA_SERVER_BIN):
        return None, None, ("llama-server not found -- put it on PATH or set env "
                            "LLAMA_SERVER_BIN to its full path.")

    _stop_local_server()
    model_path, mmproj_path = paths
    cmd = [
        LLAMA_SERVER_BIN,
        "--model", model_path,
        *(["--mmproj", mmproj_path] if mmproj_path else []),
        "--alias", alias,
        "--host", "127.0.0.1", "--port", str(LOCAL_PORT),
        "--ctx-size", str(LOCAL_CTX), "--parallel", "1",
        *_device_args(LOCAL_DEVICE), "--flash-attn", "on",
        "--image-max-tokens", "1024",
        "--sleep-idle-seconds", "300",   # unload after 5 min idle, frees VRAM
    ]
    if LOCAL_DEVICE != "cpu":
        need = _llm_vram_need(model_path, mmproj_path or "")
        room = _make_room(need)
        if room:
            gib = 1024 ** 3
            print(f"[MM Nodepack] Local LLM needs ~{need / gib:.1f} GiB VRAM; free "
                  f"{room[0] / gib:.1f} -> {room[1] / gib:.1f} GiB"
                  + (" (llama.cpp keeps the layers that do not fit on the CPU)"
                     if room[1] < need and LOCAL_DEVICE == "auto" else ""))
    print(f"[MM Nodepack] Starting local server: {label} on port {LOCAL_PORT} (device {LOCAL_DEVICE})")
    os.makedirs(_STATE_DIR, exist_ok=True)
    with open(_LOG_FILE, "w", encoding="utf-8", errors="replace") as log:
        _local_proc = subprocess.Popen(
            cmd, stdout=log, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    _local_label = label
    with open(_PID_FILE, "w") as f:
        f.write(str(_local_proc.pid))
    return _local_proc


# =============================================================================
#  NODE -- MMLLMMultitool ("LLM Multitool MM")
# =============================================================================


class MMLLMMultitool(io.ComfyNode):
    """
    Vision / text LLM node for llama.cpp, Ollama, Unsloth Studio and OpenAI-compatible servers.

    Modes: 'auto' (vision if an image is connected, else text), 'vision'
    (image + text prompt -> text reply) and 'text' (text only). local_model
    starts its own llama-server for a local GGUF (+ its mmproj for vision);
    'server (api_url)' talks to whatever the server at api_url serves.

    Outputs
    -------
    response      Model reply text (or error message)
    thinking      Chain-of-thought (only when enable_thinking=True)
    active_model  Model ID that was actually used
    active_mode   Current mode string
    """

    @classmethod
    def define_schema(cls):
        ctrl_rand = getattr(getattr(io, "ControlAfterGenerate", None), "randomize", True)
        return io.Schema(
            node_id="MMLLMMultitool",
            display_name="LLM Multitool MM",
            category=CATEGORY,
            description=(
                "Ask a local or remote LLM for a text answer, or describe and analyse images "
                "with a vision model. Works with llama.cpp, Ollama, LM Studio, vLLM, Unsloth "
                "and OpenAI-compatible servers."),
            search_aliases=["mm", "metamountain", "mm nodepack", "llm mm", "vision mm", "vlm"],
            inputs=[
                # MODEL / CONNECTION
                io.Combo.Input("local_model", options=_local_model_options(),
                               default=SERVER_CHOICE, tooltip=HELP["local_model"]),
                io.String.Input("api_url", default="http://127.0.0.1:8080",
                                tooltip=HELP["api_url"]),
                io.Combo.Input("backend", options=list(BACKENDS), default="llama.cpp",
                               tooltip=HELP["backend"]),
                io.String.Input("model_id", default="auto",
                                tooltip=HELP["model_id_optional"]),
                io.String.Input("api_key_env", default="", tooltip=HELP["api_key_env"]),
                # PROMPT
                io.Combo.Input("mode", options=["auto", "vision", "text"], default="auto",
                               tooltip=HELP["mode"]),
                io.String.Input("system_prompt", default="You are a helpful assistant.",
                                multiline=True, dynamic_prompts=False,
                                tooltip=HELP["system_prompt"]),
                io.String.Input("user_prompt", default="Describe this image in detail.",
                                multiline=True, dynamic_prompts=False,
                                tooltip=HELP["user_prompt"]),

                # SAMPLING
                io.Float.Input("temperature", default=_DEFAULT_TEMP, min=0.0, max=2.0, step=0.01,
                               tooltip=HELP["temperature"]),
                io.Float.Input("top_p", default=_DEFAULT_TOP_P, min=0.0, max=1.0, step=0.01,
                               tooltip=HELP["top_p"]),
                io.Int.Input("top_k", default=_DEFAULT_TOP_K, min=-1, max=200,
                             tooltip=HELP["top_k"]),
                io.Float.Input("min_p", default=_DEFAULT_MIN_P, min=0.0, max=1.0, step=0.01,
                               tooltip=HELP["min_p"]),
                io.Float.Input("repetition_penalty", default=_DEFAULT_REP_PEN, min=0.0, max=2.0,
                               step=0.01, tooltip=HELP["repetition_penalty"]),
                io.Float.Input("presence_penalty", default=_DEFAULT_PRES_PEN, min=-2.0, max=2.0,
                               step=0.01, tooltip=HELP["presence_penalty"]),
                io.Int.Input("max_tokens", default=_DEFAULT_MAX_TOKENS, min=1, max=32768, step=64,
                             tooltip=HELP["max_tokens"]),
                io.Int.Input("seed", default=-1, min=-1, max=2 ** 32 - 1,
                             control_after_generate=ctrl_rand, tooltip=HELP["seed"]),
                # THINKING
                io.Boolean.Input("enable_thinking", default=False,
                                 tooltip=HELP["enable_thinking"]),
                io.Combo.Input("reasoning_effort", options=["none", "low", "medium", "high"],
                               default="none", tooltip=HELP["reasoning_effort"]),
                # OUTPUT / VRAM / SAFETY
                io.Boolean.Input("clean_output", default=False, tooltip=HELP["clean_output"]),
                io.Combo.Input("image_mode", options=["single", "batch"], default="single",
                               tooltip=HELP["image_mode"]),
                io.Boolean.Input("unload_after", default=False, tooltip=HELP["unload_after"]),
                io.Int.Input("keep_alive", default=0, min=0, max=86400, step=60,
                             tooltip=HELP["keep_alive"]),
                io.Combo.Input("on_error", options=["stop", "return text"], default="stop",
                               tooltip=HELP["on_error"]),
                io.Int.Input("timeout_s", default=120, min=30, max=600, step=10,
                             tooltip=HELP["timeout_s"]),
                io.Int.Input("max_retries", default=2, min=0, max=5,
                             tooltip=HELP["max_retries"]),
                io.String.Input("extra_body", default="", multiline=True, dynamic_prompts=False,
                                tooltip=HELP["extra_body"]),
                # OPTIONAL INPUTS
                io.Image.Input("image", optional=True, tooltip=HELP["image"]),
                io.String.Input("text", default="", optional=True, force_input=True,
                                tooltip=HELP["text"]),
            ],
            outputs=[
                io.String.Output("response", tooltip="The model's reply text."),
                io.String.Output("thinking",
                                 tooltip="Chain-of-thought reasoning, only when enable_thinking is on."),
                io.String.Output("active_model",
                                 tooltip="The model that actually answered."),
                io.String.Output("active_mode", tooltip="The mode used for this run (vision or text)."),
            ],
        )

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        # seed -1 = random -> NaN never equals itself, so ComfyUI never serves a cached reply
        return float("nan") if kwargs.get("seed", -1) == -1 else ""

    @classmethod
    def validate_inputs(cls, **kwargs):
        # Taking local_model here skips ComfyUI's "value not in list" check for it:
        # a workflow from another machine must not fail just because that GGUF is
        # missing here -- _chat() reports it only if this node actually runs.
        return True

    # -- Main execute ---------------------------------------------------------

    @classmethod
    def execute(cls, **kwargs):
        on_error = kwargs.pop("on_error", "stop")
        result = cls._chat(**kwargs)
        if on_error == "stop" and str(result[0]).startswith("ERROR:"):
            raise RuntimeError(f"LLM Multitool MM: {result[0][6:].strip()}")
        # Shown on the node itself (web/mm_llm_multitool.js), no wire needed.
        return io.NodeOutput(*result, ui={"model": [result[2]]})

    @classmethod
    def _chat(
        cls, local_model=SERVER_CHOICE, api_url="http://127.0.0.1:8080", backend="llama.cpp",
        model_id="auto", api_key_env="", mode="auto",
        system_prompt="", user_prompt="",
        temperature=_DEFAULT_TEMP, top_p=_DEFAULT_TOP_P, top_k=_DEFAULT_TOP_K,
        min_p=_DEFAULT_MIN_P, repetition_penalty=_DEFAULT_REP_PEN,
        presence_penalty=_DEFAULT_PRES_PEN, max_tokens=_DEFAULT_MAX_TOKENS, seed=-1,
        enable_thinking=False, reasoning_effort="none",
        clean_output=False, image_mode="single", unload_after=False, keep_alive=0,
        timeout_s=120, max_retries=2, extra_body="",
        image=None, text=None,
    ):
        is_local = bool(local_model and local_model != SERVER_CHOICE)
        if mode == "auto":
            mode = "vision" if image is not None else "text"
        is_vision  = mode == "vision"

        # 0 -- Shared-server policy: bind this run to an operator profile BEFORE
        #      reading any env credential, discovering, connecting or starting
        #      a local server (queued nodes have no browser request to check).
        #      Private server: profile stays None and nothing below is restricted.
        profile = None
        if policy_active():
            if is_local:
                profile, err = _resolve_local_profile(local_model)
            else:
                profile, err = _resolve_remote_profile(api_url, backend, api_key_env)
            if err:
                return (f"ERROR: {err}", "", "none", mode)
        cap = profile["max_response_bytes"] if profile else None

        # Local server runs take no credential (the key is dropped after
        # _ensure_local_server), so their env variable need not exist.
        # On a shared server the profile names the credential variable (it
        # matched the workflow's); private runs read the workflow's own.
        api_key = ""
        if not is_local:
            key_env = profile["api_key_env"] if profile else api_key_env
            api_key, key_err = _resolve_api_key(key_env)
            if key_err:
                return (f"ERROR: {key_err}", "", "none", mode)

        base_url = _normalize_url(api_url)

        if text and text.strip():
            if "{text}" in user_prompt:
                user_prompt = user_prompt.replace("{text}", text)
            else:
                user_prompt = f"{user_prompt}\n\n{text}" if user_prompt.strip() else text

        extra, err = _parse_extra_body(extra_body)
        if err:
            return (f"ERROR: {err}", "", "none", mode)
        if profile is not None:  # shared server only: private runs keep full extra_body control
            err = _check_extra_body(extra)
            if err:
                return (f"ERROR: {err}", "", "none", mode)

        # 1 -- Resolve model
        model_extra = {}
        if is_local:
            if is_vision and local_model.endswith(" (text)"):
                return (f"ERROR: '{local_model}' is text only (no mmproj next to it) -- "
                        "pick a model without '(text)' for images, or set mode to 'text'.",
                        "", "none", mode)
            base_url, model_id, err = _ensure_local_server(local_model)
            if err:
                return (f"ERROR: {err}", "", "none", mode)
            backend, api_key = "llama.cpp", ""
        elif not model_id or model_id.strip().lower() in ("auto", ""):
            resolved, model_extra, err = _get_active_model(base_url, api_key, backend, cap)
            if err:
                return (f"ERROR: {err}", "", "none", mode)
            model_id = resolved
        model_label = model_id
        is_ninfer = bool(model_extra.pop("_ninfer", False))
        ninfer_vision = model_extra.pop("_ninfer_vision", None)

        # 2 -- Vision guard
        if is_vision and image is None:
            return (
                f"ERROR: mode='{mode}' requires an IMAGE input -- "
                "connect an image node or switch to 'text' mode.",
                "", model_label, mode,
            )
        if is_vision and is_ninfer and ninfer_vision is False:
            return (
                f"ERROR: NInfer server at {base_url} has vision disabled (modalities.vision=false) -- "
                "enable the 'ninfer-qwen38-vision' profile (--vision) in Supervisor or switch to 'text' mode.",
                "", model_label, mode,
            )

        # 3 -- Build user content
        img_b64_list = []
        if is_vision:
            is_batch = image_mode in ("batch", "all")
            n_imgs = min(image.shape[0], 8) if is_batch else 1
            if is_batch and image.shape[0] > 8:
                print(f"[MM Nodepack] Batch has {image.shape[0]} images, only the first 8 are sent.")
            for i in range(n_imgs):
                arr = np.clip(255.0 * image[i].cpu().numpy(), 0, 255).astype(np.uint8)
                img = Image.fromarray(arr).convert("RGB")
                buf = BytesIO()
                img.save(buf, format="JPEG", quality=92)
                img_b64_list.append(base64.b64encode(buf.getvalue()).decode("utf-8"))
            img_b64 = img_b64_list[0] if img_b64_list else None
            if backend == "ollama":
                # Ollama: images as separate base64 array
                user_content = user_prompt
            else:
                user_content = [{"type": "text", "text": user_prompt}]
                for b64 in img_b64_list:
                    user_content.append({
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                    })
        else:
            user_content = user_prompt
            img_b64 = None

        # 4 -- Build payload
        if backend == "ollama":
            # Ollama native: POST /api/chat, images as base64 array, keep_alive
            user_msg = {"role": "user", "content": user_content}
            if is_vision and img_b64_list:
                user_msg["images"] = img_b64_list      # /api/chat: images belong to the message
            payload = {
                "model": model_id,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    user_msg,
                ],
                "stream": False,
                "options": {
                    "temperature": temperature,
                    "top_p": top_p,
                    "top_k": top_k,
                    "min_p": min_p,
                    "repeat_penalty": repetition_penalty,
                    "presence_penalty": presence_penalty,
                    "num_predict": max_tokens,
                },
            }
            if seed != -1:
                payload["options"]["seed"] = seed
            if enable_thinking:
                payload["think"] = reasoning_effort if reasoning_effort != "none" else True
            # keep_alive: 0 = unload immediately (frees VRAM)
            payload["keep_alive"] = keep_alive if not unload_after else 0
            payload.update(extra)

        else:
            payload = {
                "model": model_id,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user",   "content": user_content},
                ],
                "temperature":        temperature,
                "top_p":              top_p,
                "presence_penalty":   presence_penalty,
                "max_tokens":         max_tokens,
                "stream":             False,
            }

            # Backend-specific parameter names
            if backend == "llama.cpp":
                if is_ninfer:
                    if top_k >= 0:
                        payload["top_k"] = min(20, int(top_k))
                else:
                    payload["top_k"] = top_k
                payload["min_p"]          = min_p
                payload["repeat_penalty"] = repetition_penalty
                # llama.cpp hands this to the chat template (Qwen3 / Gemma thinking switch)
                payload["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
            elif backend == "unsloth":
                payload["top_k"]              = top_k
                payload["min_p"]              = min_p
                payload["repetition_penalty"] = repetition_penalty
                payload["enable_thinking"]    = enable_thinking
                payload.update(model_extra)

            if enable_thinking and reasoning_effort != "none":
                payload["reasoning_effort"] = reasoning_effort
            if seed != -1:               payload["seed"]             = seed

            # extra_body wins over everything above
            payload.update(extra)

        # 5 -- Send with exponential back-off retry
        last_err = ""
        endpoint = "/api/chat" if backend == "ollama" else "/v1/chat/completions"
        for attempt in range(max_retries + 1):
            try:
                # credentialed requests never follow redirects: the key must not
                # be handed to a hop outside the (profile-approved) base URL
                r = requests.post(
                    f"{base_url}{endpoint}",
                    json=payload,
                    headers=_build_headers(api_key),
                    timeout=timeout_s,
                    stream=cap is not None,
                    allow_redirects=not api_key,
                )
                r.raise_for_status()
                if backend == "ollama":
                    data     = _json_capped(r, cap) if cap is not None else r.json()
                    msg      = data.get("message") or {}
                    content  = msg.get("content") or ""
                    thinking = msg.get("thinking") or ""
                    finish   = data.get("done_reason") or ""
                else:
                    choice   = (_json_capped(r, cap) if cap is not None else r.json())["choices"][0]
                    msg      = choice["message"]
                    content  = msg.get("content") or ""
                    thinking = msg.get("reasoning_content") or msg.get("thinking") or ""
                    finish   = choice.get("finish_reason") or ""

                if not content.strip():
                    why = ("max_tokens was used up" + (" by thinking" if thinking else "")
                           + " -- raise max_tokens or turn enable_thinking off."
                           if finish == "length" else "the model returned no text.")
                    return (f"ERROR: Empty response -- {why}", thinking, model_label, mode)

                # Optional clean-up, e.g. when the reply goes straight into a render prompt
                if clean_output:
                    content = _clean_response(content)

                # Unload after run. On a shared server each part needs its own
                # profile permission (allow_local_unload / allow_unload).
                if unload_after and is_local:
                    # the managed server is shared by every queued run: on a shared
                    # server stopping it needs the profile's allow_local_unload
                    if profile is not None and not profile["allow_local_unload"]:
                        print("[MM Nodepack] unload_after skipped: the approved profile does not allow local unload")
                    else:
                        _stop_local_server()   # own server: no router API, just stop it
                elif unload_after and backend == "llama.cpp":
                    if profile is not None and not profile["allow_unload"]:
                        print("[MM Nodepack] unload_after skipped: the approved profile does not allow unload")
                    else:
                        try:
                            r = requests.post(
                                f"{base_url}/models/unload",
                                json={"model": model_id},
                                headers=_build_headers(api_key),
                                timeout=10,
                                stream=cap is not None,
                                allow_redirects=not api_key,
                            )
                            if cap is not None:
                                _json_capped(r, cap)
                            else:
                                r.close()
                            print(f"[MM Nodepack] Unloaded model '{model_id}' (unload_after=True)")
                        except Exception as ue:
                            print(f"[MM Nodepack] Unload failed (non-fatal): {ue}")

                return (content, thinking, model_label, mode)

            except (requests.exceptions.Timeout,
                    requests.exceptions.ConnectionError) as exc:
                last_err = str(exc)
                if attempt < max_retries:
                    wait = 2 ** attempt
                    print(f"[MM Nodepack] Retry {attempt+1}/{max_retries} in {wait}s ...")
                    time.sleep(wait)
                    continue
                return (
                    f"ERROR: Connection failed after {max_retries+1} attempts -- {last_err}",
                    "", model_label, mode,
                )

            except requests.exceptions.HTTPError:
                # error diagnostics are bounded: a streamed error body must not
                # bypass the profile's size cap
                text = _bounded_text(r, 4096) if cap is not None else r.text
                try:
                    r.close()    # streamed body never consumed: free the connection
                except Exception:  # noqa: BLE001
                    pass
                code   = r.status_code
                if code == 503 and attempt < max_retries:    # model still (re)loading
                    wait = 2 ** (attempt + 1)
                    print(f"[MM Nodepack] Server loading, retry {attempt+1}/{max_retries} in {wait}s ...")
                    time.sleep(wait)
                    continue
                detail = {
                    401: "401 Unauthorized -- check your API key.",
                    400: f"400 Bad request -- {text[:400]}",
                    503: "503 -- server is still loading the model, try again.",
                    422: f"422 Validation error -- {text[:400]}",
                    500: f"500 Server error -- {text[:200]}",
                }
                msg = detail.get(code, f'HTTP {code} -- {text[:200]}')
                if "vision_disabled" in text:
                    msg = (f"NInfer server at {base_url} has vision disabled -- "
                           "enable the 'ninfer-qwen38-vision' profile (--vision) in Supervisor or switch to 'text' mode.")
                elif "top_k must be in" in text:
                    msg += f" (NInfer requires top_k in [0, 20]; current value: {top_k}.)"
                elif is_vision and code in (400, 500):
                    msg += " (Sending an image? The model may have no vision projector / mmproj.)"
                return (f"ERROR: {msg}", "", model_label, mode)

            except KeyError:
                return (
                    f"ERROR: Unexpected response format -- {(_bounded_text(r, 4096) if cap is not None else r.text)[:200]}",
                    "", model_label, mode,
                )
            except Exception as exc:
                return (
                    f"ERROR: {exc}",
                    "", model_label, mode,
                )

        return (
            f"ERROR: All retries exhausted -- {last_err}",
            "", model_label, mode,
        )


NODE_LIST = [MMLLMMultitool]


# ---------------------------------------------------------------------------
# Route (pattern: upscale_crop.py register_routes – try/except, no server in unit tests)
# ---------------------------------------------------------------------------

def register_routes():
    try:
        import asyncio
        from aiohttp import web
        from server import PromptServer

        @PromptServer.instance.routes.post("/mm/llm/unload")
        async def _llm_unload(request):
            # the node's "unload model" button: own local server + the model at api_url.
            # A malformed body is rejected BEFORE anything is dispatched, and on a
            # shared server -- or for a non-local request on a private one (same
            # pattern as the image routes) -- the target must match an operator
            # profile that grants unload before the local server may be stopped
            # or the remote URL may be contacted.
            forced = not is_local_request(request.remote)
            try:
                body = await request.json(content_type=None)
            except Exception:  # noqa: BLE001
                return json_error("unload body must be a JSON object")
            if not isinstance(body, dict):
                return json_error("unload body must be a JSON object")
            api_url = str(body.get("api_url") or "")
            backend = str(body.get("backend") or "") or "llama.cpp"
            api_key_env = str(body.get("api_key_env") or "")
            if policy_active() or forced:
                profile, err = _resolve_remote_profile(api_url, backend, api_key_env, forced=forced)
                if err or profile is None:
                    return json_error(err or "no approved LLM profile for this unload target",
                                      status=403)
                local_ok = bool(profile["allow_local_unload"])
                remote_ok = bool(profile["allow_unload"])
                cap = profile["max_response_bytes"]
                if not (local_ok or remote_ok):
                    return json_error("the approved profile does not permit unload actions",
                                      status=403)
            else:
                local_ok = remote_ok = True
                cap = None
            try:
                done, msg = await asyncio.get_running_loop().run_in_executor(
                    None, lambda: _unload_all(api_url=api_url, backend=backend,
                                              api_key_env=api_key_env,
                                              local_ok=local_ok, remote_ok=remote_ok,
                                              cap=cap))
            except Exception as exc:  # noqa: BLE001
                return json_error(f"{type(exc).__name__}: {exc}")
            return web.json_response({"ok": True, "unloaded": done, "message": msg})
    except Exception as e:  # noqa: BLE001 - without a server (unit tests) no route
        logging.getLogger(__name__).warning("[MM Nodepack] routes not registered (%s): %s", type(e).__name__, e)
