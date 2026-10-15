# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 BOBI SAS, France
# Auteur : Cyril Mazouer, pour le compte de BOBI SAS
# Distribué sous licence GNU GPL v3 (ou ultérieure) ; voir le fichier LICENSE.

"""Service « Synthèse vocale » (TTS) — OPTIONNEL, installé à la demande sur le contrôleur.

Sert l'identification vocale de la console audio (générateur « Voix » : une tranche ou un bus annonce
son nom en boucle). Décidé le 2026-10-15 avec l'exploitant : le moteur ne doit pas alourdir une
installation qui n'en veut pas — rien dans les images des nœuds, rien d'installé par défaut.

  * MOTEUR — Kokoro-82M (poids Apache-2.0, entraîné sur des données libres), voix française
    `ff_siwis` (enregistrements SIWIS, CC-BY 4.0 : attribution dans THIRD-PARTY-NOTICES), voix anglaise
    `af_heart`. Les voix Piper françaises ont été écartées pour LICENCE (affinées depuis des données
    de recherche ou non commerciales) ou pour INTELLIGIBILITÉ (MLS : incompréhensible, vérifié par ASR).
  * INSTALLATION — Réglages → Synthèse vocale → « Installer » : un venv À PART (`tts_models/venv`,
    kokoro-onnx épinglé) et les fichiers du modèle, téléchargés et vérifiés par empreinte SHA-256.
    ~320 Mo, sur le contrôleur seulement. « Désinstaller » efface tout.
  * SYNTHÈSE — dans un SOUS-PROCESSUS du venv (`worker.py`), en priorité basse : l'orchestrateur ne
    charge jamais onnxruntime. Résultat en float32 48 kHz mono, normalisé à 1,0, mis en CACHE par
    (voix, texte) : réannoncer le même nom après un redémarrage de console ne recalcule rien.

⚠ HA : le contrôleur de secours n'a pas le modèle tant qu'on ne l'y installe pas aussi.
"""
import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request

log = logging.getLogger(__name__)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "tts_models")
VENV = os.path.join(DATA, "venv")
CACHE = os.path.join(DATA, "cache")
WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker.py")

PIP_PACKAGES = ["kokoro-onnx==0.6.1"]
_REL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
FILES = {
    "kokoro-v1.0.int8.onnx": (_REL + "kokoro-v1.0.int8.onnx",
                              "6e742170d309016e5891a994e1ce1559c702a2ccd0075e67ef7157974f6406cb"),
    "voices-v1.0.bin": (_REL + "voices-v1.0.bin",
                        "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d"),
}
VOICES = {"fr": ("ff_siwis", "fr-fr"), "en": ("af_heart", "en-us")}
SPEED = 0.95
SYNTH_TIMEOUT_S = 90
MAX_TEXT = 200

_lock = threading.Lock()                 # installation / désinstallation
_synth_lock = threading.Lock()           # une synthèse à la fois (CPU du contrôleur)
_job = {"state": None, "step": "", "error": None, "started": None}


def _py():
    return os.path.join(VENV, "bin", "python")


def installed():
    return os.path.isfile(os.path.join(DATA, "installed.json")) and os.path.isfile(_py()) and \
        all(os.path.isfile(os.path.join(DATA, f)) for f in FILES)


def status():
    """{state: absent|installing|ready|error, step, error, size_mb, voices}."""
    st = _job["state"] or ("ready" if installed() else "absent")
    size = 0
    if os.path.isdir(DATA):
        for d, _s, fs in os.walk(DATA):
            for f in fs:
                try:
                    size += os.path.getsize(os.path.join(d, f))
                except OSError:
                    pass
    return {"state": st if not (st == "ready" and not installed()) else "absent", "step": _job["step"],
            "error": _job["error"], "size_mb": round(size / 1e6), "voices": {k: v[0] for k, v in VOICES.items()},
            "cache_items": len(os.listdir(CACHE)) if os.path.isdir(CACHE) else 0}


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _install_run():
    try:
        os.makedirs(DATA, exist_ok=True)
        _job["step"] = "venv"
        if not os.path.isfile(_py()):
            subprocess.run([sys.executable, "-m", "venv", VENV], check=True, capture_output=True, timeout=300)
        _job["step"] = "pip"
        r = subprocess.run([_py(), "-m", "pip", "install", "--quiet", "--disable-pip-version-check"] + PIP_PACKAGES,
                           capture_output=True, text=True, timeout=1800)
        if r.returncode != 0:
            raise RuntimeError("pip: " + (r.stderr or r.stdout)[-400:])
        for name, (url, sha) in FILES.items():
            dest = os.path.join(DATA, name)
            if os.path.isfile(dest) and _sha256(dest) == sha:
                continue
            _job["step"] = "download:" + name
            tmp = dest + ".part"
            with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, "wb") as out:
                shutil.copyfileobj(resp, out, 1 << 20)
            got = _sha256(tmp)
            if got != sha:
                os.unlink(tmp)
                raise RuntimeError("checksum mismatch for %s (%s)" % (name, got[:12]))
            os.replace(tmp, dest)
        _job["step"] = "selftest"
        _synthesize_raw("Test.", "fr")                     # le modèle charge et parle vraiment
        with open(os.path.join(DATA, "installed.json"), "w") as f:
            json.dump({"at": time.time(), "packages": PIP_PACKAGES, "files": {k: v[1] for k, v in FILES.items()}}, f)
        _job.update(state=None, step="", error=None)
        log.info("tts: installed in %s", DATA)
    except Exception as e:
        _job.update(state="error", error="%s: %s" % (type(e).__name__, e))
        log.error("tts: install failed: %s", e)


def install():
    """Lance l'installation en arrière-plan. Idempotent (reprend un téléchargement interrompu)."""
    with _lock:
        if _job["state"] == "installing":
            return status()
        _job.update(state="installing", step="", error=None, started=time.time())
        threading.Thread(target=_install_run, daemon=True, name="tts-install").start()
    return status()


def uninstall():
    with _lock:
        if _job["state"] == "installing":
            raise RuntimeError("busy")
        shutil.rmtree(DATA, ignore_errors=True)
        _job.update(state=None, step="", error=None)
        log.info("tts: uninstalled")
    return status()


def _synthesize_raw(text, lang):
    voice, code = VOICES.get(lang) or VOICES["fr"]
    with _synth_lock:
        r = subprocess.run([_py(), WORKER, os.path.join(DATA, "kokoro-v1.0.int8.onnx"),
                            os.path.join(DATA, "voices-v1.0.bin"), voice, code, str(SPEED)],
                           input=text.encode("utf-8"), capture_output=True, timeout=SYNTH_TIMEOUT_S,
                           preexec_fn=lambda: os.nice(10))
    if r.returncode != 0 or not r.stdout:
        raise RuntimeError("synthesis failed: " + r.stderr.decode("utf-8", "replace")[-300:])
    return r.stdout


def cache_key(text, lang):
    voice = (VOICES.get(lang) or VOICES["fr"])[0]
    return hashlib.sha256(("%s|%s|%s|%s" % (voice, lang, SPEED, text)).encode("utf-8")).hexdigest()[:20]


def synthesize(text, lang="fr"):
    """float32 LE, 48 kHz, mono, crête 1,0 — depuis le cache si déjà dit. Lève si non installé."""
    text = " ".join(str(text or "").split())[:MAX_TEXT]
    if not text:
        raise ValueError("empty text")
    if not installed():
        raise RuntimeError("not installed")
    key = cache_key(text, lang)
    path = os.path.join(CACHE, key + ".f32")
    if os.path.isfile(path):
        with open(path, "rb") as f:
            return key, f.read()
    pcm = _synthesize_raw(text, lang)
    os.makedirs(CACHE, exist_ok=True)
    with open(path + ".part", "wb") as f:
        f.write(pcm)
    os.replace(path + ".part", path)
    return key, pcm


def wav_bytes(pcm_f32):
    """WAV 16 bits 48 kHz mono (écoute d'essai dans le navigateur)."""
    import struct
    import array
    a = array.array("f")
    a.frombytes(pcm_f32)
    s = array.array("h", (max(-32767, min(32767, int(v * 32767 * 0.7))) for v in a))
    data = s.tobytes()
    return b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, 48000, 96000, 2, 16) + \
        b"data" + struct.pack("<I", len(data)) + data


def register_routes(bp):
    from flask import Response, jsonify, request
    from app.auth import require_login, require_perm

    @bp.route("/api/tts/status", methods=["GET"])
    @require_login
    def tts_status():
        return jsonify(status())

    @bp.route("/api/tts/install", methods=["POST"])
    @require_perm("settings.edit")
    def tts_install():
        return jsonify(install())

    @bp.route("/api/tts/uninstall", methods=["POST"])
    @require_perm("settings.edit")
    def tts_uninstall():
        try:
            return jsonify(uninstall())
        except RuntimeError as e:
            return jsonify({"error": str(e)}), 409

    @bp.route("/api/tts/say.wav", methods=["POST"])
    @require_login
    def tts_say():
        d = request.json or {}
        try:
            _key, pcm = synthesize(d.get("text"), d.get("lang") or "fr")
        except ValueError:
            return jsonify({"error": "empty_text"}), 400
        except RuntimeError as e:
            return jsonify({"error": "not_installed" if "not installed" in str(e) else "synthesis_failed",
                            "detail": str(e)}), 409 if "not installed" in str(e) else 500
        return Response(wav_bytes(pcm), mimetype="audio/wav")
