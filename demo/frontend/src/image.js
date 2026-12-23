// Prépare l'image dans le navigateur avant l'envoi :
// - orientation EXIF appliquée (photos de téléphone),
// - transparence posée sur fond blanc,
// - réduction à 1024 px côté max (envoi rapide ; le serveur réduit ensuite à 448 px),
// - réencodage en JPEG : tout format que le navigateur sait afficher (PNG, WebP, GIF, AVIF, BMP,
//   HEIC sur Safari…) arrive au serveur dans un format qu'il sait lire.
// L'aperçu affiché est exactement l'image envoyée.

const MAX_SIDE = 1024
const IMG_EXT = /\.(jpe?g|jfif|png|webp|gif|bmp|avif|heic|heif|tiff?)$/i
const SERVER_ONLY = /\.(heic|heif|tiff?)$/i   // formats lus par le serveur mais pas par tous les navigateurs

export class ImageInputError extends Error {}

function decodeViaImg(file) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file)
    const el = new Image()
    el.onload = () => resolve({ src: el, w: el.naturalWidth, h: el.naturalHeight, revoke: () => URL.revokeObjectURL(url) })
    el.onerror = () => { URL.revokeObjectURL(url); reject(new Error('decode')) }
    el.src = url
  })
}

async function decode(file) {
  if (typeof createImageBitmap === 'function') {
    try {
      const bmp = await createImageBitmap(file, { imageOrientation: 'from-image' })
      return { src: bmp, w: bmp.width, h: bmp.height, revoke: () => bmp.close?.() }
    } catch { /* on tente avec <img> */ }
  }
  return decodeViaImg(file)
}

export async function prepareImage(file) {
  const kind = file.type || (file.name.match(/\.[^.]+$/)?.[0] ?? '?')
  if (!file.type.startsWith('image/') && !IMG_EXT.test(file.name)) {
    throw new ImageInputError(`« ${file.name} » n’est pas une image (type : ${file.type || 'inconnu'}).`)
  }
  if (file.size === 0) throw new ImageInputError(`« ${file.name} » est vide.`)
  if (file.size > 40 * 1024 * 1024) throw new ImageInputError(`« ${file.name} » est trop lourde (${(file.size / 1e6).toFixed(0)} Mo, maximum 40 Mo).`)

  let d
  try {
    d = await decode(file)
  } catch {
    if (SERVER_ONLY.test(file.name) || /hei[cf]|tiff/i.test(file.type)) {
      // Chrome / Firefox ne lisent ni le HEIC ni le TIFF : on l'envoie tel quel, le serveur le lit
      // (Pillow pour le TIFF, pillow-heif pour le HEIC) et renvoie l'image qu'il a vue.
      const kind = file.name.split('.').pop().toUpperCase()
      return { file, name: file.name, url: null, raw: true, info: { kind, note: `${kind} : aperçu impossible dans ce navigateur, l’image est envoyée telle quelle au serveur, qui la lira.` } }
    }
    throw new ImageInputError(`Ce navigateur ne sait pas lire « ${file.name} » : fichier endommagé ou format non pris en charge. Convertissez-la en JPEG ou PNG.`)
  }

  const s = Math.min(1, MAX_SIDE / Math.max(d.w, d.h))
  const w = Math.max(1, Math.round(d.w * s)), h = Math.max(1, Math.round(d.h * s))
  const canvas = document.createElement('canvas')
  canvas.width = w; canvas.height = h
  const ctx = canvas.getContext('2d')
  ctx.fillStyle = '#ffffff'
  ctx.fillRect(0, 0, w, h)
  ctx.imageSmoothingQuality = 'high'
  ctx.drawImage(d.src, 0, 0, w, h)
  d.revoke()
  const blob = await new Promise((r) => canvas.toBlob(r, 'image/jpeg', 0.92))
  if (!blob) throw new ImageInputError(`Impossible de préparer « ${file.name} ».`)
  const name = file.name.replace(/\.[^.]+$/, '') + '.jpg'
  return {
    file: new File([blob], name, { type: 'image/jpeg' }),
    name,
    url: URL.createObjectURL(blob),
    info: { kind: kind.replace('image/', '').toUpperCase(), w0: d.w, h0: d.h, w, h },
  }
}
