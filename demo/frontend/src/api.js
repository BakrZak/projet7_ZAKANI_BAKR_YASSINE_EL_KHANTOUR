import * as mock from './mock.js'

// URL du backend : même origine par défaut (backend qui sert le frontend, ou proxy Vite en dev).
const BASE = (import.meta.env.VITE_API_URL || '').replace(/\/$/, '')
const FORCE_DEMO = import.meta.env.VITE_DEMO === '1'

export const PREC_LABEL = { fp16: 'FP16', int8: 'INT8', nf4: 'NF4' }
export const modelInfo = (m) => {
  if (MODEL_INFO[m]) return MODEL_INFO[m]
  const base = m.replace(/-LoRA$/, '')
  return MODEL_INFO[base] ? { params: MODEL_INFO[base].params, sub: 'adaptateur LoRA léger (notebook 03)', lora: true } : { params: '?', sub: '' }
}
export const MODEL_INFO = {
  'Qwen2-VL-2B': { params: '≈ 2,2 B', sub: 'ViT 675 M + Qwen2-1.5B · ≈ 256 jetons visuels' },
  'SmolVLM-500M': { params: '≈ 0,5 B', sub: 'SigLIP 93 M + SmolLM2-360M · 64 jetons visuels' },
}

let demo = FORCE_DEMO
export const isDemo = () => demo

export async function detect() {
  if (FORCE_DEMO) return mock.health
  try {
    const r = await fetch(`${BASE}/api/health`)
    if (!r.ok) throw new Error(r.statusText)
    demo = false
    return await r.json()
  } catch {
    demo = true
    return mock.health
  }
}

async function call(path, opts) {
  const r = await fetch(`${BASE}${path}`, opts)
  if (!r.ok) {
    let msg = r.statusText
    try { msg = (await r.json()).detail || msg } catch { /* réponse non JSON */ }
    throw new Error(msg)
  }
  return r.json()
}

export const imageUrl = (name) => `${BASE}/api/images/${encodeURIComponent(name)}`

// img = { file, url, name, example? }
export async function caption(img, model, precision) {
  if (demo) return mock.caption(img, model, precision)
  const fd = new FormData()
  fd.append('image', img.file, img.name); fd.append('model', model); fd.append('precision', precision)
  return call('/api/caption', { method: 'POST', body: fd })
}

export async function judge(img, text, model, precision) {
  if (demo) return mock.judge(img, text, model, precision)
  const fd = new FormData()
  fd.append('image', img.file, img.name); fd.append('caption', text)
  fd.append('model', model); fd.append('precision', precision)
  return call('/api/judge', { method: 'POST', body: fd })
}

export async function results() {
  return demo ? mock.results : call('/api/results')
}

export async function examples() {
  if (demo) return mock.EXAMPLES.map((e) => ({ name: e.id, url: e.url, example: e.id }))
  const { images } = await call('/api/examples')
  return images.map((n) => ({ name: n, url: imageUrl(n) }))
}

export async function explorerCaptions(params) {
  if (demo) return mock.explorerCaptions(params)
  const qs = new URLSearchParams({ offset: params.offset || 0, limit: params.limit || 12, q: params.q || '' })
  return call(`/api/explorer/captions?${qs}`)
}

export async function explorerJudge(params) {
  if (demo) {
    const res = mock.explorerJudge(params)
    let items = res.items
    if (params.level) items = items.filter((x) => Math.min(4, Math.max(1, Math.round(x.human))) === params.level)
    if (params.sort === 'sous-note') items = [...items].sort((a, b) => (a.vlm - a.human) - (b.vlm - b.human))
    if (params.sort === 'sur-note') items = [...items].sort((a, b) => (b.vlm - b.human) - (a.vlm - a.human))
    return { ...res, items, total: items.length }
  }
  const qs = new URLSearchParams({ config: params.config || '', sort: params.sort || 'desaccord', level: params.level || 0, offset: params.offset || 0, limit: params.limit || 12 })
  return call(`/api/explorer/judge?${qs}`)
}

// Fichier image à partir d'une URL d'exemple servie par le backend
export async function fileFromUrl(url, name) {
  const b = await (await fetch(url)).blob()
  return new File([b], name, { type: b.type || 'image/jpeg' })
}
