"""Lecture robuste des images envoyées à l'API (sans dépendance à torch).

Problèmes corrigés par rapport à `Image.open(...).convert("RGB")` du notebook :
- photos de téléphone : l'orientation EXIF n'était pas appliquée → le modèle voyait l'image couchée ;
- PNG / WebP / GIF transparents : le fond transparent devenait noir → légendes fausses ;
- PNG 16 bits et images en niveaux de gris 'I' / 'F' : conversion saturée → image toute blanche ;
- CMYK (JPEG d'imprimerie) : couleurs inversées selon les fichiers ;
- GIF animés : seule la première image est gardée ;
- HEIC / HEIF (iPhone) : illisible sans pillow-heif ;
- panoramas très allongés ou très petites images : après réduction à 448 px, un côté pouvait
  tomber sous 28 px, ce que Qwen2-VL refuse ;
- fichiers trop gros ou qui ne sont pas des images : message clair au lieu d'une erreur 500.
"""
import io

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

try:  # HEIC / HEIF (photos iPhone) si pillow-heif est installé
    import pillow_heif
    pillow_heif.register_heif_opener()
    HEIF = True
except Exception:
    HEIF = False

MAX_BYTES = 25 * 1024 * 1024
MAX_PIXELS = 90_000_000               # au-delà : refus (protection « bombe de décompression »)
Image.MAX_IMAGE_PIXELS = MAX_PIXELS
MIN_SIDE = 56                          # 2 × le facteur 28 de Qwen2-VL
MAX_RATIO = 4.0                        # au-delà, on complète par des bandes blanches
WHITE = (255, 255, 255)


class ImageError(ValueError):
    """Erreur destinée à l'utilisateur (message en français)."""


def load_image(data: bytes) -> Image.Image:
    """Octets → image PIL RGB 8 bits, bien orientée, fond blanc."""
    if not data:
        raise ImageError("Fichier vide.")
    if len(data) > MAX_BYTES:
        raise ImageError(f"Image trop lourde ({len(data) / 1e6:.0f} Mo, maximum {MAX_BYTES // 1024 // 1024} Mo).")
    try:
        img = Image.open(io.BytesIO(data))
        if img.width * img.height > MAX_PIXELS:
            raise Image.DecompressionBombError
        img.seek(0)          # première image d'un GIF / TIFF multi-pages
        img.load()
    except Image.DecompressionBombError:
        raise ImageError("Image trop grande (plus de 90 mégapixels).")
    except UnidentifiedImageError:
        head = data[:16]
        if b"ftypheic" in head or b"ftypheix" in head or b"ftypmif1" in head or b"ftyphevc" in head:
            raise ImageError("Photo HEIC (iPhone) : installez pillow-heif sur le serveur "
                             "(pip install pillow-heif) ou convertissez-la en JPEG.")
        raise ImageError("Ce fichier n'est pas une image lisible (formats acceptés : JPEG, PNG, WebP, GIF, BMP, TIFF"
                         + (", HEIC" if HEIF else "") + ").")
    except Exception as e:
        raise ImageError(f"Image endommagée ou tronquée ({type(e).__name__}).")

    img = ImageOps.exif_transpose(img)  # orientation des photos de téléphone
    return to_rgb(img)


def to_rgb(img: Image.Image) -> Image.Image:
    mode = img.mode
    # Niveaux de gris en 16 bits / entiers / flottants : remise à l'échelle 0–255
    if mode in ("I;16", "I;16B", "I;16L", "I;16N", "I", "F"):
        arr = np.asarray(img, dtype=np.float32)
        lo, hi = float(arr.min()), float(arr.max())
        if mode.startswith("I;16") or (mode == "I" and lo >= 0 and hi <= 65535 and hi > 255):
            arr = arr / 257.0                                   # 16 bits → 8 bits, sans changer l'aspect
        elif not (lo >= 0 and hi <= 255):
            arr = (arr - lo) / (hi - lo or 1.0) * 255.0         # plage inconnue (flottants…) : étirement
        return Image.fromarray(np.clip(arr, 0, 255).round().astype(np.uint8), "L").convert("RGB")
    # Transparence : composition sur fond blanc (et non noir)
    if mode in ("RGBA", "LA", "PA", "RGBa", "La") or (mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, WHITE)
        bg.paste(rgba, mask=rgba.getchannel("A"))
        return bg
    if mode == "CMYK":
        # Les JPEG CMYK d'Adobe sont stockés inversés : Pillow les corrige au décodage ;
        # convert('RGB') donne alors les bonnes couleurs.
        return img.convert("RGB")
    if mode != "RGB":
        return img.convert("RGB")
    return img


def prepare_image(img: Image.Image, size: int = 448) -> Image.Image:
    """Réduction à `size` px côté max (comme le notebook), puis garde-fous de forme."""
    img = img.copy()
    img.thumbnail((size, size), Image.BICUBIC)
    w, h = img.size
    # Rapport largeur/hauteur borné et petit côté ≥ MIN_SIDE : on complète en blanc, centré
    tw = max(w, MIN_SIDE, int(np.ceil(h / MAX_RATIO)))
    th = max(h, MIN_SIDE, int(np.ceil(w / MAX_RATIO)))
    if (tw, th) != (w, h):
        canvas = Image.new("RGB", (tw, th), WHITE)
        canvas.paste(img, ((tw - w) // 2, (th - h) // 2))
        img = canvas
    return img
