"""Vérifie la lecture des images sur des cas difficiles, sans GPU ni modèle.

    cd backend && python test_images.py            # tests de lecture seuls
    cd backend && python test_images.py --api      # + appels /api/caption et /api/judge avec un VLM factice

Chaque image de test a une moitié haute ROUGE et une moitié basse BLEUE quand elle est bien lue :
on vérifie ainsi l'orientation, les couleurs, la transparence et la taille finale envoyée au modèle.
Les images générées sont gardées dans backend/exemples_test/ pour les essayer dans l'interface.
"""
import io
import sys
import types
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from images import HEIF, MIN_SIDE, ImageError, load_image, prepare_image

OUT = Path(__file__).with_name("exemples_test")
RED, BLUE, WHITE = (220, 30, 40), (30, 60, 200), (255, 255, 255)


def base(w=640, h=480):
    im = Image.new("RGB", (w, h), BLUE)
    ImageDraw.Draw(im).rectangle((0, 0, w, h // 2), fill=RED)
    return im


def save(im, fmt, **kw):
    b = io.BytesIO()
    im.save(b, fmt, **kw)
    return b.getvalue()


def exif_rotated():
    # Pixels stockés couchés + balise Orientation=6 : c'est ce que produit un téléphone tenu en portrait
    im = base(480, 640).rotate(90, expand=True)
    ex = Image.Exif()
    ex[0x0112] = 6
    return save(im, "JPEG", exif=ex, quality=95)


def rgba_png():
    im = Image.new("RGBA", (500, 500), (0, 0, 0, 0))     # fond transparent (noir à 0 % d'opacité)
    d = ImageDraw.Draw(im)
    d.rectangle((150, 60, 350, 240), fill=RED + (255,))
    d.rectangle((150, 260, 350, 440), fill=BLUE + (255,))
    return save(im, "PNG")


def gif_anim():
    f1 = base(320, 240).convert("P", palette=Image.ADAPTIVE)
    f2 = Image.new("RGB", (320, 240), (0, 200, 0)).convert("P")
    return save(f1, "GIF", save_all=True, append_images=[f2], duration=200, loop=0)


def png16():
    arr = np.zeros((480, 640), np.uint16)
    arr[:240] = 60000
    arr[240:] = 9000
    return save(Image.fromarray(arr), "PNG")


def cmyk_jpeg():
    return save(base().convert("CMYK"), "JPEG", quality=95)


def webp_alpha():
    im = base().convert("RGBA")
    im.putalpha(Image.new("L", im.size, 255))
    return save(im, "WEBP", quality=90)


def tiff_multi():
    return save(base(), "TIFF", save_all=True, append_images=[Image.new("RGB", (640, 480), (0, 200, 0))])


def heic():
    return save(base(), "HEIF", quality=90) if HEIF else None


CASES = [
    # nom, octets, attendu : "ok" (moitié haute rouge / basse bleue), "gray" (deux gris), "error"
    ("01_jpeg_normal.jpg", save(base(), "JPEG", quality=95), "ok"),
    ("02_photo_telephone_exif6.jpg", exif_rotated(), "ok"),
    ("03_png_transparent.png", rgba_png(), "ok-white"),
    ("04_gif_anime.gif", gif_anim(), "ok"),
    ("05_png_16_bits.png", png16(), "gray"),
    ("06_jpeg_cmyk.jpg", cmyk_jpeg(), "ok"),
    ("07_webp_alpha.webp", webp_alpha(), "ok"),
    ("08_tiff_multipage.tif", tiff_multi(), "ok"),
    ("09_bmp.bmp", save(base(), "BMP"), "ok"),
    ("10_niveaux_de_gris.jpg", save(base().convert("L"), "JPEG"), "gray"),
    ("11_panorama_4000x200.jpg", save(base(4000, 200), "JPEG"), "ok-shape"),
    ("12_minuscule_20x16.png", save(base(20, 16), "PNG"), "ok-shape"),
    ("13_portrait_1080x1920.jpg", save(base(1080, 1920), "JPEG"), "ok"),
    ("14_heic_iphone.heic", heic(), "ok"),
    ("15_jpeg_tronque.jpg", save(base(), "JPEG")[:3000], "error"),
    ("16_pas_une_image.jpg", b"ceci n'est pas une image", "error"),
    ("17_vide.jpg", b"", "error"),
]


def halves(im):
    a = np.asarray(im, dtype=np.float32)
    h = a.shape[0]
    return a[: h // 3].reshape(-1, 3).mean(0), a[2 * h // 3:].reshape(-1, 3).mean(0)


def check(name, data, expect):
    try:
        raw = load_image(data)
    except ImageError as e:
        return expect == "error", f"refusée : {e}"
    if expect == "error":
        return False, "aurait dû être refusée"
    img = prepare_image(raw)
    w, h = img.size
    shape_ok = max(w, h) <= 448 and min(w, h) >= MIN_SIDE and max(w, h) / min(w, h) <= 4.0 + 1e-6 and img.mode == "RGB"
    if expect == "ok-white":
        a = np.asarray(img, dtype=np.float32)
        corner = a[:20, :20].mean()
        top, bot = a[a.shape[0] // 4, a.shape[1] // 2], a[3 * a.shape[0] // 4, a.shape[1] // 2]
        ok = corner > 245 and top[0] > 150 and top[2] < 100 and bot[2] > 150
        return ok and shape_ok, f"fond {corner:.0f}/255, {w}×{h}"
    if expect == "ok-shape":
        a = np.asarray(img, dtype=np.float32)
        center = a[h // 2 - 1: h // 2 + 1].reshape(-1, 3)
        return shape_ok and len(center) > 0, f"{raw.width}×{raw.height} → {w}×{h} (complétée en blanc)"
    top, bot = halves(img)
    if expect == "gray":
        ok = abs(top[0] - top[2]) < 10 and top.mean() - bot.mean() > 10 and 5 < bot.mean() and top.mean() < 250
    else:
        ok = top[0] > 150 and top[2] < 100 and bot[2] > 150 and bot[0] < 100
    return ok and shape_ok, f"{raw.width}×{raw.height} → {w}×{h}, haut {top.round().astype(int).tolist()}, bas {bot.round().astype(int).tolist()}"


def run_reading():
    OUT.mkdir(exist_ok=True)
    fails = 0
    for name, data, expect in CASES:
        if data is None:
            print(f"  —  {name:32s} ignoré (pillow-heif non installé)")
            continue
        (OUT / name).write_bytes(data)
        ok, msg = check(name, data, expect)
        fails += not ok
        print(f"  {'OK ' if ok else 'ÉCHEC'} {name:32s} {msg}")
    return fails


def install_fake_vlm():
    """VLM factice : sa « légende » décrit les couleurs et la taille de l'image qu'il reçoit."""
    import os
    os.environ.pop("PROJET7_NO_INFERENCE", None)
    fake = types.ModuleType("vlm")
    fake.HAS_CUDA = True
    fake.CFG = {"models": {"Qwen2-VL-2B": {}, "SmolVLM-500M": {}}, "max_new_tokens": 40}
    fake.free_gpu = fake.sync = fake.reset_peak = lambda: None
    fake.peak_gb = lambda: 1.0
    fake.load_vlm = lambda k, p: ("m", "p", {"load_s": 0.1, "footprint_gb": 1.0})

    def describe(im):
        top, bot = halves(im)
        col = lambda c: "red" if c[0] > 150 and c[2] < 100 else "blue" if c[2] > 150 and c[0] < 100 else "other"
        return f"{col(top)} above {col(bot)} ({im.width}x{im.height})"
    fake.caption_images = lambda m, p, s, ims, bs, n: ([describe(i) for i in ims], 5)
    fake.judge_pairs = lambda m, p, s, ims, caps, bs: ([3.5], [0.95], [[0.05, 0.1, 0.15, 0.7]])
    fake.clip_score = lambda ims, txt: [0.7]
    fake.register_adapter = lambda *a: None
    sys.modules["vlm"] = fake


def run_api():
    """Appels HTTP réels sur l'API avec le VLM factice."""
    install_fake_vlm()
    from fastapi.testclient import TestClient
    import app as api
    c = TestClient(api.app)
    fails = 0
    for name, data, expect in CASES:
        if data is None:
            continue
        r = c.post("/api/caption", files={"image": (name, data)}, data={"model": "SmolVLM-500M", "precision": "nf4"})
        j = c.post("/api/judge", files={"image": (name, data)},
                   data={"model": "Qwen2-VL-2B", "precision": "fp16", "caption": "red above blue"})
        if expect == "error":
            ok = r.status_code == 400 and j.status_code == 400
            msg = r.json().get("detail", "")
        else:
            body = r.json()
            ok = r.status_code == 200 and j.status_code == 200 and body.get("seen", {}).get("jpeg", "").startswith("data:image/jpeg")
            if expect == "ok":
                ok = ok and body["caption"].startswith("red above blue")
            msg = body.get("caption", body)
        fails += not ok
        print(f"  {'OK ' if ok else 'ÉCHEC'} {name:32s} {r.status_code} {msg}")
    return fails


if __name__ == "__main__":
    print(f"Lecture des images (pillow-heif : {'oui' if HEIF else 'non'})")
    n = run_reading()
    if "--api" in sys.argv:
        print("\nAPI avec VLM factice")
        n += run_api()
    print(f"\n{'Tout est bon.' if n == 0 else f'{n} échec(s).'} Images de test : {OUT}")
    sys.exit(1 if n else 0)
