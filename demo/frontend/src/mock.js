// Mode démonstration : tout ce fichier est SIMULÉ. Aucun chiffre ici n'est un résultat du projet.
// Il sert uniquement à voir l'interface sans GPU ni backend.

const svg = (body, sky = ['#9fd3f5', '#e9f6ff']) =>
  'data:image/svg+xml;utf8,' +
  encodeURIComponent(`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 448 336">
  <defs><linearGradient id="s" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="${sky[0]}"/><stop offset="1" stop-color="${sky[1]}"/></linearGradient></defs>
  <rect width="448" height="336" fill="url(#s)"/>${body}</svg>`)

export const EXAMPLES = [
  {
    id: 'ex-plage.jpg', keys: ['dog', 'beach', 'run', 'sand', 'water'],
    url: svg(`<rect y="210" width="448" height="126" fill="#e8cf98"/><path d="M0 200 Q112 185 224 200 T448 200 V215 H0Z" fill="#3f8fc7"/>
      <g transform="translate(180 220)"><ellipse cx="40" cy="30" rx="48" ry="20" fill="#7a4a24"/><circle cx="92" cy="14" r="17" fill="#7a4a24"/>
      <rect x="6" y="40" width="9" height="34" fill="#5d3519"/><rect x="62" y="40" width="9" height="34" fill="#5d3519"/><path d="M-6 22 l-24 -12" stroke="#5d3519" stroke-width="8" stroke-linecap="round"/></g>
      <circle cx="380" cy="60" r="28" fill="#ffd34d"/>`),
    caps: { 'Qwen2-VL-2B': 'A brown dog runs along a sandy beach next to the water.', 'SmolVLM-500M': 'A dog is running on the beach.' },
    lora: 'A brown dog runs on the beach near the water.',
  },
  {
    id: 'ex-neige.jpg', keys: ['skier', 'snow', 'hill', 'ski', 'person'],
    url: svg(`<path d="M0 336 L0 190 Q200 120 448 230 L448 336Z" fill="#fbfdff"/><path d="M40 160 l60 -80 l60 80Z" fill="#6d8798"/><path d="M80 105 l20 -25 l20 25 l-20 8Z" fill="#fff"/>
      <g transform="translate(230 150) rotate(18)"><rect x="-4" y="0" width="16" height="36" fill="#d22" rx="4"/><circle cx="4" cy="-10" r="10" fill="#f2c9a0"/><rect x="-26" y="52" width="70" height="5" fill="#222"/><path d="M-2 36 l-6 18 M10 36 l8 18" stroke="#223" stroke-width="7"/></g>`, ['#7fb2d8', '#dceaf4']),
    caps: { 'Qwen2-VL-2B': 'A skier in a red jacket skis down a snowy slope.', 'SmolVLM-500M': 'A person skiing down a snowy hill.' },
    lora: 'A skier in red skis down a snowy hill.',
  },
  {
    id: 'ex-velo.jpg', keys: ['man', 'bike', 'bicycle', 'street', 'rides'],
    url: svg(`<rect y="250" width="448" height="86" fill="#5b5b5b"/><rect x="0" y="80" width="120" height="170" fill="#c9785a"/><rect x="330" y="60" width="118" height="190" fill="#e0b25c"/>
      <g fill="none" stroke="#111" stroke-width="6"><circle cx="170" cy="250" r="34"/><circle cx="290" cy="250" r="34"/><path d="M170 250 L215 200 L290 250 M215 200 L260 200 L290 250"/></g>
      <rect x="215" y="135" width="22" height="55" fill="#2a64b8" rx="6"/><circle cx="226" cy="122" r="13" fill="#8a5a3b"/>`, ['#bcd9ee', '#eef6fb']),
    caps: { 'Qwen2-VL-2B': 'A man in a blue shirt rides a bicycle down a city street.', 'SmolVLM-500M': 'A man riding a bike on the street.' },
    lora: 'A man in a blue shirt rides his bike down the street.',
  },
  {
    id: 'ex-balancoire.jpg', keys: ['girl', 'child', 'swing', 'park', 'playground'],
    url: svg(`<rect y="250" width="448" height="86" fill="#6fae4f"/><path d="M110 250 L150 60 L300 60 L340 250" fill="none" stroke="#7b5232" stroke-width="12"/>
      <path d="M210 60 L200 200 M250 60 L240 200" stroke="#444" stroke-width="3"/><rect x="190" y="196" width="60" height="8" fill="#7b5232"/>
      <rect x="208" y="150" width="24" height="44" fill="#e2508a" rx="6"/><circle cx="220" cy="137" r="13" fill="#f0c49c"/>`, ['#8cc8ef', '#f3fbff']),
    caps: { 'Qwen2-VL-2B': 'A young girl in a pink dress plays on a swing at a park.', 'SmolVLM-500M': 'A child on a swing in a park.' },
    lora: 'A little girl in pink is swinging on a swing.',
  },
  {
    id: 'ex-chat.jpg', keys: ['cat', 'sofa', 'couch', 'sleeping', 'lying'],
    url: svg(`<rect width="448" height="336" fill="#efe3cf"/><rect x="40" y="150" width="368" height="120" rx="18" fill="#3c6e71"/><rect x="40" y="110" width="368" height="70" rx="18" fill="#2f5a5c"/>
      <rect x="20" y="140" width="50" height="140" rx="14" fill="#2f5a5c"/><rect x="378" y="140" width="50" height="140" rx="14" fill="#2f5a5c"/>
      <ellipse cx="230" cy="150" rx="70" ry="30" fill="#e08a2e"/><circle cx="300" cy="138" r="24" fill="#e08a2e"/><path d="M286 118 l6 -16 l8 14 M306 116 l8 -14 l4 16" fill="#e08a2e"/>
      <path d="M162 158 q-30 20 -10 40" stroke="#e08a2e" stroke-width="10" fill="none" stroke-linecap="round"/><rect x="0" y="270" width="448" height="66" fill="#b98b5e"/>`, ['#efe3cf', '#efe3cf']),
    caps: { 'Qwen2-VL-2B': 'An orange cat is lying on a green sofa in a living room.', 'SmolVLM-500M': 'A cat sleeping on a couch.' },
    lora: 'An orange cat lies on a green couch.',
  },
  {
    id: 'ex-port.jpg', keys: ['boats', 'boat', 'harbor', 'water', 'sailboats'],
    url: svg(`<rect y="190" width="448" height="146" fill="#2a6f97"/><path d="M0 205 h448 M0 230 h448 M0 262 h448" stroke="#61a5c2" stroke-width="3" stroke-dasharray="30 18"/>
      <g transform="translate(70 120)"><path d="M0 70 h110 l-18 24 h-74z" fill="#fff"/><path d="M52 66 V0 l46 62z" fill="#f4f4f4"/><path d="M48 66 V10 l-36 52z" fill="#e63946"/></g>
      <g transform="translate(260 140) scale(.8)"><path d="M0 70 h110 l-18 24 h-74z" fill="#1d3557"/><path d="M52 66 V0 l46 62z" fill="#fff"/></g>
      <rect x="380" y="120" width="68" height="72" fill="#adb5bd"/>`, ['#ffd6a5', '#fdf0d5']),
    caps: { 'Qwen2-VL-2B': 'Two sailboats float in a harbor at sunset.', 'SmolVLM-500M': 'Boats on the water.' },
    lora: 'Two sailboats are in the water.',
  },
  {
    id: 'ex-foot.jpg', keys: ['soccer', 'ball', 'children', 'kids', 'field', 'playing'],
    url: svg(`<rect y="170" width="448" height="166" fill="#55a630"/><path d="M0 250 h448" stroke="#fff" stroke-width="3" opacity=".7"/><circle cx="224" cy="250" r="40" stroke="#fff" stroke-width="3" fill="none" opacity=".7"/>
      <g transform="translate(140 175)"><rect x="-10" y="0" width="22" height="42" rx="6" fill="#ffd60a"/><circle cx="1" cy="-12" r="12" fill="#8d5524"/><path d="M-4 42 l-8 28 M8 42 l14 24" stroke="#222" stroke-width="7"/></g>
      <g transform="translate(290 180)"><rect x="-10" y="0" width="22" height="42" rx="6" fill="#0077b6"/><circle cx="1" cy="-12" r="12" fill="#f1c27d"/><path d="M-4 42 l-12 24 M8 42 l6 28" stroke="#222" stroke-width="7"/></g>
      <circle cx="210" cy="240" r="11" fill="#fff" stroke="#222" stroke-width="2"/>`, ['#a2d2ff', '#e7f3ff']),
    caps: { 'Qwen2-VL-2B': 'Two children play soccer on a grassy field.', 'SmolVLM-500M': 'Kids playing soccer.' },
    lora: 'Two children are playing soccer in the grass.',
  },
  {
    id: 'ex-surf.jpg', keys: ['surfer', 'wave', 'surfing', 'ocean', 'surfboard'],
    url: svg(`<rect y="150" width="448" height="186" fill="#0077b6"/><path d="M0 230 Q90 120 200 190 T448 170 V336 H0Z" fill="#00b4d8"/><path d="M60 190 Q110 150 170 185" stroke="#fff" stroke-width="10" fill="none" stroke-linecap="round"/>
      <g transform="translate(240 150) rotate(-12)"><ellipse cx="0" cy="40" rx="62" ry="9" fill="#ffb703"/><rect x="-8" y="-6" width="18" height="40" rx="6" fill="#222"/><circle cx="1" cy="-18" r="11" fill="#c68642"/>
      <path d="M-6 0 l-26 -14 M8 2 l26 -10" stroke="#222" stroke-width="7" stroke-linecap="round"/></g>`, ['#90e0ef', '#caf0f8']),
    caps: { 'Qwen2-VL-2B': 'A surfer in a black wetsuit rides a wave on a yellow surfboard.', 'SmolVLM-500M': 'A man surfing a wave.' },
    lora: 'A surfer rides a wave.',
  },
]

const hash = (s) => [...s].reduce((h, c) => (h * 31 + c.charCodeAt(0)) >>> 0, 7)
const sleep = (ms) => new Promise((r) => setTimeout(r, ms))
const NOT_ANALYSED = 'Mode démonstration : aucun modèle ne tourne dans cette page, votre image n’est donc pas analysée. Choisissez une image d’exemple, ou lancez l’interface depuis Colab (notebook 05) pour une vraie légende.'

// Coûts simulés (ordre de grandeur plausible sur T4, à remplacer par les vraies mesures)
const COST = {
  'Qwen2-VL-2B|fp16': [0.42, 4.6, 4.4], 'Qwen2-VL-2B|int8': [1.9, 2.9, 2.6], 'Qwen2-VL-2B|nf4': [0.61, 2.0, 1.6],
  'SmolVLM-500M|fp16': [0.16, 1.3, 1.0], 'SmolVLM-500M|int8': [0.85, 0.9, 0.6], 'SmolVLM-500M|nf4': [0.24, 0.7, 0.4],
  'SmolVLM-500M-LoRA|fp16': [0.15, 1.3, 1.0], 'SmolVLM-500M-LoRA|int8': [0.88, 0.9, 0.62], 'SmolVLM-500M-LoRA|nf4': [0.26, 0.72, 0.42],
}
let loaded = null

async function simulate(model, precision) {
  const label = `${model}|${precision}`
  const [sec, vram, foot] = COST[label]
  let load_s = null
  if (loaded !== label) { load_s = model.startsWith('Qwen') ? 14.2 : 5.1; loaded = label; await sleep(700) }
  await sleep(250 + sec * 400)
  return { seconds: sec, peak_vram_gb: vram, footprint_gb: foot, load_s }
}

export async function caption({ example, name }, model, precision) {
  const ex0 = EXAMPLES.find((e) => e.id === example)
  if (!ex0) throw new Error(NOT_ANALYSED)
  const cost = await simulate(model, precision)
  const ex = EXAMPLES.find((e) => e.id === example)
  if (!ex) throw new Error(NOT_ANALYSED)
  let cap = model.endsWith('-LoRA') ? ex.lora : ex.caps[model]
  if (precision === 'nf4' && ex && model.startsWith('Smol')) cap = cap.replace('is running', 'runs').replace('riding', 'rides')
  return { model, precision, caption: cap, n_tokens: cap.split(' ').length + 2, ...cost }
}

export async function judge({ example, name }, text, model, precision) {
  const ex = EXAMPLES.find((e) => e.id === example)
  if (!ex) throw new Error(NOT_ANALYSED)
  const cost = await simulate(model, precision)
  const words = text.toLowerCase().match(/[a-z]+/g) || []
  const hits = ex.keys.filter((k) => words.some((w) => w === k || (w.length > 3 && (w.startsWith(k) || k.startsWith(w))))).length
  const strength = model.startsWith('Qwen') ? 0.95 : 0.75
  const target = 1 + Math.min(3, hits * strength + (precision === 'nf4' ? -0.1 : 0))
  const raw = [1, 2, 3, 4].map((k) => Math.exp(-((k - target) ** 2) / (model.startsWith('Qwen') ? 0.5 : 0.9)))
  const z = raw.reduce((a, b) => a + b, 0)
  const dist = raw.map((v) => v / z)
  const score = dist.reduce((a, p, i) => a + p * (i + 1), 0)
  return {
    model, precision, score, dist, digit_mass: model.startsWith('Qwen') ? 0.97 : 0.81,
    clipscore: 0.55 + 0.08 * Math.min(hits, 4), ...cost,
  }
}

export const health = {
  ok: true, inference: true, gpu: { name: 'GPU simulé', vram_gb: 15 }, loaded: null,
  has_results: true, has_images: true, models: ['SmolVLM-500M-LoRA', 'Qwen2-VL-2B', 'SmolVLM-500M'],
  default_model: 'SmolVLM-500M-LoRA',
  lora_judge: { avant: 0.36, apres: 0.31, delta: -0.05, ci: '[−0.08; −0.02]', base_better: true },
  precisions: ['fp16', 'int8', 'nf4'], vram_budget_gb: 12, demo: true,
}

// ---------------- tableaux d'exemple (mêmes colonnes que les CSV du notebook) ----------------
const eff = [
  ['Qwen2-VL-2B', 'fp16', 4.42, 5.31, 6.8, 0.118, 71.2, 0.061],
  ['Qwen2-VL-2B', 'int8', 2.61, 3.62, 9.9, 0.512, 16.4, 0.244],
  ['Qwen2-VL-2B', 'nf4', 1.58, 2.66, 8.1, 0.171, 49.0, 0.083],
  ['SmolVLM-500M', 'fp16', 1.03, 1.52, 3.1, 0.047, 152.0, 0.019],
  ['SmolVLM-500M', 'int8', 0.62, 1.14, 4.2, 0.231, 31.5, 0.097],
  ['SmolVLM-500M', 'nf4', 0.41, 0.93, 3.8, 0.072, 101.3, 0.031],
].map(([model, precision, f, v, l, s, t, j]) => ({
  model, precision, footprint_gb: f, pic_vram_gb: v, '≤ 12 Go': true, load_s: l,
  caption_s_per_img: s, caption_tok_per_s: t, judge_s_per_pair: j,
}))

const qual = [
  ['Humain (réf. 1 vs 4 autres)', 'Humain (réf. 1 vs 4 autres)', '—', 0.61, 0.21, 0.24, 0.47, 0.86, 11.6, 0.762],
  ['Qwen2-VL-2B|fp16', 'Qwen2-VL-2B', 'fp16', 0.66, 0.22, 0.23, 0.48, 0.64, 11.2, 0.794],
  ['Qwen2-VL-2B|int8', 'Qwen2-VL-2B', 'int8', 0.66, 0.22, 0.23, 0.48, 0.63, 11.2, 0.792],
  ['Qwen2-VL-2B|nf4', 'Qwen2-VL-2B', 'nf4', 0.65, 0.21, 0.22, 0.47, 0.60, 11.5, 0.788],
  ['SmolVLM-500M|fp16', 'SmolVLM-500M', 'fp16', 0.62, 0.18, 0.21, 0.45, 0.49, 8.9, 0.751],
  ['SmolVLM-500M|int8', 'SmolVLM-500M', 'int8', 0.62, 0.18, 0.21, 0.45, 0.48, 8.9, 0.750],
  ['SmolVLM-500M|nf4', 'SmolVLM-500M', 'nf4', 0.60, 0.17, 0.20, 0.44, 0.44, 9.3, 0.739],
].map(([s, m, p, b1, b4, me, r, c, len, cs]) => ({
  système: s, model: m, precision: p, 'BLEU-1': b1, 'BLEU-4': b4, METEOR: me, 'ROUGE-L': r, CIDEr: c,
  len_mots: len, 'CIDEr IC95': `[${(c - 0.05).toFixed(3)}; ${(c + 0.05).toFixed(3)}]`, CLIPScore: cs,
  'CLIPScore IC95': `[${(cs - 0.01).toFixed(3)}; ${(cs + 0.01).toFixed(3)}]`,
}))

const corr = [
  ['Humain (1 expert vs 2 autres)', 0.73, 0.70, 0.76, null, null, null],
  ['CLIPScore (ViT-B/32)', 0.50, 0.46, 0.54, 0.62, 0.64, null],
  ['VLM-juge Qwen2-VL-2B|fp16', 0.55, 0.51, 0.59, 0.68, 0.70, 0.97],
  ['VLM-juge Qwen2-VL-2B|int8', 0.55, 0.51, 0.59, 0.68, 0.70, 0.97],
  ['VLM-juge Qwen2-VL-2B|nf4', 0.53, 0.49, 0.57, 0.66, 0.68, 0.96],
  ['VLM-juge SmolVLM-500M|fp16', 0.36, 0.31, 0.41, 0.45, 0.47, 0.81],
  ['VLM-juge SmolVLM-500M|int8', 0.36, 0.31, 0.41, 0.45, 0.46, 0.81],
  ['VLM-juge SmolVLM-500M|nf4', 0.31, 0.26, 0.36, 0.39, 0.41, 0.78],
].map(([m, t, lo, hi, sp, pe, ma]) => ({
  méthode: m, 'Kendall τc': t, 'τc IC95 bas': lo, 'τc IC95 haut': hi, 'Spearman ρ': sp, 'Pearson r': pe, 'masse sur 1–4': ma,
}))

const fid = [
  ['Qwen2-VL-2B', 'int8', 0.91, 0.94, -0.004, 0.62],
  ['Qwen2-VL-2B', 'nf4', 0.54, 0.71, -0.031, 0.04],
  ['SmolVLM-500M', 'int8', 0.89, 0.93, -0.006, 0.55],
  ['SmolVLM-500M', 'nf4', 0.41, 0.62, -0.052, 0.003],
].map(([m, p, same, b, d, pv]) => ({
  modèle: m, précision: p, 'légendes identiques à FP16': same, 'BLEU-4 vs FP16': b, 'Δ CIDEr moyen': d, 'p (Wilcoxon)': pv,
}))

// Extension LoRA (notebook 03) — courbes et tableaux simulés
const noise = (i) => (Math.sin(i * 12.9898) * 43758.5453) % 1
const trainLog = {
  model: 'SmolVLM-500M', best_step: 650,
  train: Array.from({ length: 750 }, (_, i) => {
    const step = i + 1, lr = step < 37 ? 2e-4 * step / 37 : 1e-4 * (1 + Math.cos(Math.PI * (step - 37) / 713))
    return { step, loss: 1.74 + 0.85 * Math.exp(-step / 90) + 0.09 * noise(step), lr }
  }),
  dev: [0, 50, 100, 150, 200, 250, 300, 350, 400, 450, 500, 550, 600, 650, 700, 750].map((step) => ({ step, loss: 1.85 + 0.72 * Math.exp(-step / 110) + (step > 650 ? 0.003 * (step - 650) / 50 : 0) })),
  stats: { train_time_min: 13.4, updates: 750, samples_seen: 12000, peak_vram_gb: 6.1, dev_loss_init: 2.57, dev_loss_best: 1.856,
    best_step: 650, stopped_early: false, trainable_params_M: 8.68, total_params_M: 516, n_train_images: 6000, n_dev: 250 },
}
const loraTab = [
  ['SmolVLM-500M|fp16', 'fp16', 'non', 0.49, 0.18, 0.21, 0.751, 8.9, 0.36, 0.81, 0.047],
  ['SmolVLM-500M-LoRA|fp16', 'fp16', 'oui', 0.71, 0.24, 0.24, 0.756, 11.2, 0.31, 0.62, 0.052],
  ['SmolVLM-500M|nf4', 'nf4', 'non', 0.44, 0.17, 0.20, 0.739, 9.3, 0.31, 0.78, 0.072],
  ['SmolVLM-500M-LoRA|nf4', 'nf4', 'oui', 0.66, 0.23, 0.23, 0.747, 11.0, 0.28, 0.60, 0.078],
].map(([sys, p, l, c, b4, me, cs, len, t, mass, s]) => ({ système: sys, modèle: 'SmolVLM-500M', précision: p, LoRA: l, CIDEr: c, 'BLEU-4': b4, METEOR: me,
  CLIPScore: cs, len_mots: len, 'Kendall τc': t, 'masse sur 1–4': mass, 's / image': s }))
const loraTests = [
  ['fp16', 'CIDEr', 0.49, 0.71, '[+0.17; +0.27]', 0.64, 0.0001], ['fp16', 'CLIPScore', 0.751, 0.756, '[+0.001; +0.009]', 0.55, 0.02],
  ['fp16', 'τc du juge', 0.36, 0.31, '[−0.08; −0.02]', null, null],
  ['nf4', 'CIDEr', 0.44, 0.66, '[+0.17; +0.27]', 0.63, 0.0001], ['nf4', 'CLIPScore', 0.739, 0.747, '[+0.004; +0.012]', 0.57, 0.004],
  ['nf4', 'τc du juge', 0.31, 0.28, '[−0.06; +0.00]', null, null],
].map(([p, m, a, b, ci, imp, pv]) => ({ précision: p, métrique: m, avant: a, après: b, Δ: b - a, 'Δ IC95': ci, 'images améliorées': imp, 'p (Wilcoxon)': pv }))

export const results = { efficacite: eff, qualite: qual, correlation: corr, fidelite: fid, synthese: null, config: null,
  lora: loraTab, lora_tests: loraTests, lora_log: trainLog, demo: true }

const CONFIGS = Object.keys(COST)
export function explorerCaptions({ q = '' }) {
  const items = EXAMPLES.map((e) => ({
    image: e.id, url: e.url,
    refs: [EXAMPLES.indexOf(e) === 0 ? 'A brown dog is running through the sand near the ocean.' : e.caps['Qwen2-VL-2B'].replace('A ', 'The ')],
    captions: Object.fromEntries(CONFIGS.map((c) => {
      const [m, p] = c.split('|'); let t = m.endsWith('-LoRA') ? e.lora : e.caps[m]
      if (p === 'nf4') t = t.replace(' next to the water', '').replace(' in a red jacket', '')
      return [c, t]
    })),
  })).filter((it) => !q || JSON.stringify(it).toLowerCase().includes(q.toLowerCase()))
  return { total: items.length, configs: CONFIGS, items }
}

export function explorerJudge({ config }) {
  const pairs = [
    [0, 'A dog runs on the beach.', [4, 4, 4], 3.71], [1, 'A dog runs on the beach.', [1, 1, 1], 1.92],
    [2, 'A man rides his bike past old buildings.', [4, 3, 4], 2.41], [3, 'Two children play soccer in a field.', [1, 2, 1], 2.88],
    [1, 'A person in red skis down a mountain.', [4, 4, 3], 3.52], [3, 'A girl swings on a swing set.', [4, 4, 4], 3.80],
  ]
  const items = pairs.map(([i, caption, ex, vlm]) => {
    const human = ex.reduce((a, b) => a + b, 0) / 3
    const raw = [1, 2, 3, 4].map((k) => Math.exp(-((k - vlm) ** 2) / 0.7)); const z = raw.reduce((a, b) => a + b, 0)
    return { image: EXAMPLES[i].id, url: EXAMPLES[i].url, caption, experts: ex, human, vlm, mass: 0.9, dist: raw.map((v) => v / z) }
  }).sort((a, b) => Math.abs(b.vlm - b.human) - Math.abs(a.vlm - a.human))
  return { total: items.length, config: config || CONFIGS[0], configs: CONFIGS, items }
}
