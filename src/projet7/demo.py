"""Démonstration interactive : Gradio (dans le notebook) et interface React + FastAPI (dossier demo/)."""
import os
import socket
import subprocess
import sys
import time

import torch
from PIL import Image, ImageOps

from . import config as C
from . import metrics as M
from .vlm import caption_images, free_gpu, judge_pairs, load_vlm, peak_gb, reset_peak, sync


def prepare_demo_image(image):
    """Orientation EXIF (photos de téléphone), fond blanc pour la transparence, 16 bits → 8 bits,
    réduction à 448 px et petit côté ≥ 56 px (Qwen2-VL refuse un côté < 28 px)."""
    img = ImageOps.exif_transpose(image)
    if img.mode in ("I;16", "I;16B", "I;16L", "I"):
        img = img.point(lambda v: v / 257).convert("L")
    if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.getchannel("A"))
        img = bg
    img = img.convert("RGB")
    img.thumbnail((C.CFG["image_size"], C.CFG["image_size"]), Image.BICUBIC)
    w, h = img.size
    tw, th = max(w, 56, -(-h // 4)), max(h, 56, -(-w // 4))
    if (tw, th) != (w, h):
        canvas = Image.new("RGB", (tw, th), (255, 255, 255))
        canvas.paste(img, ((tw - w) // 2, (th - h) // 2))
        img = canvas
    return img


def trained_models():
    """Adaptateurs LoRA présents dans models/lora_<modèle>/ (extension du notebook 03)."""
    found = {}
    for base in C.CFG["models"]:
        d = C.MODELS_DIR / f"lora_{base}"
        if (d / "adapter_config.json").exists():
            found[f"{base}-LoRA"] = (base, d)
    return found


def demo_choices():
    tm = trained_models()
    default = next(iter(tm)) if tm else "SmolVLM-500M"
    return list(tm) + list(C.CFG["models"]), default


_cache = {"label": None, "model": None, "proc": None}


def release():
    _cache.update(model=None, proc=None, label=None)
    free_gpu()


def get_model(key, prec):
    tm = trained_models()
    base = tm[key][0] if key in tm else key
    label = f"{key}|{prec}"
    if _cache["label"] != label:
        release()
        model, proc, _ = load_vlm(base, prec)
        if key in tm:                                   # modèle adapté : adaptateur LoRA sur le modèle de base
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, tm[key][1])
            if prec == "fp16":
                model = model.merge_and_unload()
            model.eval()
        _cache.update(model=model, proc=proc, label=label)
    return _cache["model"], _cache["proc"], C.CFG["models"][base]


def demo_fn(image, key, prec, task, caption):
    if image is None:
        return "Chargez une image.", ""
    model, proc, spec = get_model(key, prec)
    img = prepare_demo_image(image)
    reset_peak(); sync(); t0 = time.perf_counter()
    if task == "Légender":
        out = caption_images(model, proc, spec, [img], 1, C.CFG["max_new_tokens"])[0][0]
    else:
        if not caption or not caption.strip():
            return "Saisissez une légende à juger.", ""
        s, mass, dist = judge_pairs(model, proc, spec, [img], [caption.strip()], 1)
        cs = M.clip_score([img], [caption.strip()])[0]
        out = (f"Score VLM : {s[0]:.2f} / 4\nDistribution p(1..4) : " + ", ".join(f"{x:.2f}" for x in dist[0]) +
               f"\nMasse sur les chiffres : {mass[0]:.2f}\nCLIPScore (référence) : {cs:.3f}")
    sync()
    return out, f"{key} · {prec.upper()} — {time.perf_counter() - t0:.2f} s — pic VRAM {peak_gb():.2f} Go"


def build_gradio(example_paths=()):
    import gradio as gr
    choices, default = demo_choices()
    adapted = default.endswith("-LoRA")
    prec0 = "fp16" if adapted else "nf4"
    return gr.Interface(
        fn=demo_fn,
        inputs=[gr.Image(type="pil", label="Image"),
                gr.Dropdown(choices, value=default, label="Modèle"),
                gr.Radio(C.CFG["precisions"], value=prec0, label="Quantification"),
                gr.Radio(["Légender", "Juger une légende"], value="Légender", label="Tâche"),
                gr.Textbox(label="Légende à juger (tâche « Juger »)", placeholder="A dog runs on the beach.")],
        outputs=[gr.Textbox(label="Résultat", lines=5), gr.Textbox(label="Coût")],
        examples=[[str(p), default, prec0, "Légender", ""] for p in example_paths],
        title="Projet 7 — VLMs légers : légender ou juger une image",
        description=(f"Modèle par défaut : {default} (adaptateur LoRA léger, notebook 03). "
                     "Les modèles d'origine restent dans la liste pour comparer." if adapted else
                     "Modèles d'origine Qwen2-VL-2B et SmolVLM-500M ; l'adaptateur LoRA apparaît ici "
                     "après la partie B du notebook 03."),
        cache_examples=False,
    )


_srv = {"proc": None}


def launch_react(restart=False, port=8000):
    """Lance (ou relance) l'interface React + FastAPI du dossier demo/ dans un processus séparé."""
    p = _srv["proc"]
    if p is not None and p.poll() is None:
        if not restart:
            print("Serveur déjà lancé : launch_react(restart=True) pour le relancer.")
            return
        p.terminate(); p.wait(timeout=30)
    try:                                                # un autre serveur occupe déjà le port ?
        socket.create_connection(("127.0.0.1", port), timeout=1).close()
        raise RuntimeError(f"Le port {port} est déjà utilisé : arrêtez l'ancien serveur ou choisissez un autre port.")
    except OSError:
        pass
    release()                                           # libère la VRAM tenue par le noyau
    M.free_clip()
    free_gpu()
    app_dir = C.ROOT / "demo"
    assert (app_dir / "backend" / "app.py").exists(), "demo/backend/app.py introuvable"
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(app_dir / "backend" / "requirements.txt")],
                   check=True)
    env = dict(os.environ, PROJET7_ROOT=str(C.ROOT))
    log = open(app_dir / "serveur.log", "w")
    _srv["proc"] = subprocess.Popen([sys.executable, "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", str(port)],
                                    cwd=app_dir / "backend", env=env, stdout=log, stderr=subprocess.STDOUT)
    for _ in range(60):
        if _srv["proc"].poll() is not None:
            raise RuntimeError("Le serveur s'est arrêté : voir demo/serveur.log")
        try:
            socket.create_connection(("127.0.0.1", port), timeout=1).close()
            break
        except OSError:
            time.sleep(1)
    else:
        raise RuntimeError("Le serveur n'a pas démarré : voir demo/serveur.log")
    print("Modèle par défaut :", demo_choices()[1])
    try:
        from google.colab.output import eval_js
        print("Interface :", eval_js(f"google.colab.kernel.proxyPort({port})"))
    except ImportError:
        print(f"Serveur sur http://localhost:{port}")
    return _srv["proc"]


def stop_react():
    if _srv["proc"] is not None:
        _srv["proc"].terminate()
