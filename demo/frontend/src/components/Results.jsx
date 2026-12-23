import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import * as api from '../api.js'
import { ConfigTag, fmt, useTip } from './ui.jsx'
import Training from './Training.jsx'

const PRECS = ['fp16', 'int8', 'nf4']
const pct = (a, b) => (100 * (a - b)) / b
const signed = (v, d = 0) => `${v > 0 ? '+' : v < 0 ? '−' : ''}${fmt(Math.abs(v), d)}`

export default function Results({ health }) {
  const [data, setData] = useState(null)
  const [error, setError] = useState(null)
  useEffect(() => { api.results().then(setData).catch((e) => setError(e.message)) }, [])

  if (error) return <section><p className="err">{error}</p></section>
  if (!data) return <section><p className="small">Chargement des résultats…</p></section>
  const training = (data.lora || data.lora_log) && <Training lora={data.lora} tests={data.lora_tests} log={data.lora_log} />
  if (!data.efficacite || !data.qualite)
    return (
      <>
        <section>
          <div className="empty">
            Tableaux du notebook 04 introuvables dans <code>{health.root || 'projet7_vlm'}/results</code>.<br />
            Exécutez les sections 3 à 6 du notebook, puis rechargez cette page.
          </div>
        </section>
        {training}
      </>
    )

  const eff = data.efficacite
  const qual = data.qualite.filter((r) => r.precision !== '—')
  const human = data.qualite.find((r) => r.precision === '—')
  const vram = Object.fromEntries(eff.map((r) => [`${r.model}|${r.precision}`, r]))
  const points = qual.map((r) => ({ ...r, label: r['système'], vram: vram[r['système']]?.pic_vram_gb })).filter((r) => r.vram != null)
  const models = [...new Set(eff.map((r) => r.model))]

  return (
    <>
      {data.demo && <p className="small" style={{ marginTop: 18 }}>Chiffres d’exemple simulés, à remplacer par ceux du notebook : lancez le backend sur le dossier <code>projet7_vlm</code>.</p>}
      {training}
      <Findings eff={eff} qual={qual} human={human} corr={data.correlation} models={models} />

      <section>
        <h2>Efficacité : mémoire et vitesse</h2>
        <p className="lede">Même jeu d’images, lots de 8, GPU T4. Le pic de VRAM est comparé au budget de {fmt(health.vram_budget_gb || 12, 0)} Go imposé par le sujet.</p>
        <div className="eff-grid">
          <EffPanel rows={eff} models={models} col="footprint_gb" title="Empreinte des poids" unit="Go" />
          <EffPanel rows={eff} models={models} col="pic_vram_gb" title="Pic de VRAM" unit="Go" budget={health.vram_budget_gb || 12} />
          <EffPanel rows={eff} models={models} col="caption_s_per_img" title="Temps de légendage" unit="s / image" d={3} />
        </div>
        <style>{`.eff-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:28px}@media(max-width:860px){.eff-grid{grid-template-columns:minmax(0,1fr)}}`}</style>
      </section>

      <section>
        <h2>Qualité des légendes en fonction de la mémoire</h2>
        <p className="lede">Chaque point est une configuration ; le trait relie les trois précisions d’un même modèle. Plus haut et plus à gauche, c’est mieux.</p>
        <div className="sc-grid">
          <Scatter points={points} metric="CIDEr" human={human?.CIDEr} />
          <Scatter points={points} metric="CLIPScore" human={human?.CLIPScore} />
        </div>
        <style>{`.sc-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:28px}@media(max-width:860px){.sc-grid{grid-template-columns:minmax(0,1fr)}}`}</style>
        <details>
          <summary>Tableau complet de qualité (BLEU, METEOR, ROUGE-L, CIDEr, CLIPScore)</summary>
          <Table rows={data.qualite} cols={['système', 'BLEU-1', 'BLEU-4', 'METEOR', 'ROUGE-L', 'CIDEr', 'CIDEr IC95', 'CLIPScore', 'CLIPScore IC95', 'len_mots']} />
        </details>
        {data.fidelite && (
          <details>
            <summary>Fidélité de la quantification (légendes INT8 / NF4 vs FP16)</summary>
            <Table rows={data.fidelite} cols={['modèle', 'précision', 'légendes identiques à FP16', 'BLEU-4 vs FP16', 'Δ CIDEr moyen', 'p (Wilcoxon)']} pctCols={['légendes identiques à FP16']} />
          </details>
        )}
      </section>

      {data.correlation && (
        <section>
          <h2>VLM-juge : accord avec les experts humains</h2>
          <p className="lede">Kendall τ<sub>c</sub> entre le score du modèle et la note moyenne de trois experts (Flickr8k-Expert). Trait = IC 95 % par bootstrap ; pour l’humain, min–max des trois experts.</p>
          <TauChart rows={data.correlation} />
          <details>
            <summary>Tableau des corrélations</summary>
            <Table rows={data.correlation} cols={['méthode', 'Kendall τc', 'τc IC95 bas', 'τc IC95 haut', 'Spearman ρ', 'Pearson r', 'masse sur 1–4']} />
          </details>
        </section>
      )}

      <details style={{ marginTop: 18 }}>
        <summary>Tableau d’efficacité</summary>
        <Table rows={eff} cols={['model', 'precision', 'footprint_gb', 'pic_vram_gb', '≤ 12 Go', 'load_s', 'caption_s_per_img', 'caption_tok_per_s', 'judge_s_per_pair']} />
      </details>
    </>
  )
}

/* -------- conclusions calculées à partir des tableaux (comme la synthèse du notebook 04) -------- */
function Findings({ eff, qual, human, corr, models }) {
  const best = [...qual].sort((a, b) => b.CIDEr - a.CIDEr)[0]
  const get = (m, p) => ({ e: eff.find((r) => r.model === m && r.precision === p), q: qual.find((r) => r['système'] === `${m}|${p}`) })
  const vlmJ = (corr || []).filter((r) => r['méthode'].startsWith('VLM'))
  const bestJ = [...vlmJ].sort((a, b) => b['Kendall τc'] - a['Kendall τc'])[0]
  const clipJ = (corr || []).find((r) => r['méthode'].startsWith('CLIP'))
  const humJ = (corr || []).find((r) => r['méthode'].startsWith('Humain'))
  const tiles = models.map((m) => {
    const a = get(m, 'fp16'), b = get(m, 'nf4')
    if (!a.e || !b.e || !a.q || !b.q) return null
    return { m, mem: pct(b.e.footprint_gb, a.e.footprint_gb), cider: pct(b.q.CIDEr, a.q.CIDEr), speed: pct(b.e.caption_s_per_img, a.e.caption_s_per_img) }
  }).filter(Boolean)

  return (
    <section className="find">
      <style>{`
        .find h2{font-size:clamp(24px,3vw,34px)}
        .tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:0;border-top:1.5px solid var(--ink);margin-top:14px}
        .tile{padding:14px 16px 14px 0;border-bottom:1px solid var(--line)}
        .tile b{display:block;font-size:clamp(32px,4vw,44px);line-height:1;font-weight:800;font-stretch:112%;margin:6px 0}
        .tile span{font-size:14px;color:var(--muted)}
      `}</style>
      <h2>
        {best ? <>Meilleure légende : {best['système'].replace('|', ' ').replace(/fp16|int8|nf4/, (x) => api.PREC_LABEL[x])}, CIDEr {fmt(best.CIDEr, 3)}</> : 'Synthèse'}
        {human ? <span style={{ color: 'var(--muted)', fontWeight: 500 }}> — plafond humain {fmt(human.CIDEr, 3)}</span> : null}
      </h2>
      <div className="tiles">
        {tiles.map((t) => (
          <div className="tile" key={t.m}>
            <span>{t.m} · NF4 vs FP16, mémoire des poids</span>
            <b>{signed(t.mem)} %</b>
            <span>CIDEr {signed(t.cider, 1)} % · temps/image {signed(t.speed)} %</span>
          </div>
        ))}
        {bestJ && (
          <div className="tile">
            <span>Meilleur VLM-juge · {bestJ['méthode'].replace('VLM-juge ', '').replace(/\|(\w+)/, (_, p) => ' ' + (api.PREC_LABEL[p] || p))}</span>
            <b>τ<sub style={{ fontSize: '0.45em' }}>c</sub> {fmt(bestJ['Kendall τc'], 3)}</b>
            <span>CLIPScore {fmt(clipJ?.['Kendall τc'], 3)} · humain {fmt(humJ?.['Kendall τc'], 3)}</span>
          </div>
        )}
      </div>
    </section>
  )
}

/* -------- petits multiples : barres horizontales groupées par modèle -------- */
function EffPanel({ rows, models, col, title, unit, budget, d = 2 }) {
  const max = Math.max(...rows.map((r) => r[col] ?? 0)) * 1.25
  const over = budget ? rows.filter((r) => r[col] > budget) : []
  const w = (v) => `${(v / max) * 100}%`
  return (
    <div className="ep">
      <style>{`
        .ep h3{display:flex;justify-content:space-between;gap:8px}.ep h3 small{font-weight:400;color:var(--muted);font-size:13px}
        .ep-m{font-size:13px;font-weight:700;margin:10px 0 4px}
        .ep-plot{position:relative}
        .ep-row{display:grid;grid-template-columns:42px minmax(0,1fr);align-items:center;gap:8px;height:24px;font-size:13px}
        .ep-row .lab{color:var(--muted)}
        .ep-track{position:relative;height:16px}
        .ep-track i{position:absolute;left:0;top:0;bottom:0;background:var(--c);border-radius:0 4px 4px 0}
        .ep-track em{position:absolute;top:-1px;font-style:normal;padding-left:6px;white-space:nowrap}
      `}</style>
      <h3>{title}<small>{unit}</small></h3>
      {budget && <div className="small" style={{ color: over.length ? 'var(--red)' : 'var(--ok)', fontWeight: 600 }}>{over.length ? `${over.length} configuration(s) au-dessus de ${fmt(budget, 0)} Go` : `Budget ${fmt(budget, 0)} Go respecté par les ${rows.length} configurations`}</div>}
      {models.map((m) => (
        <div key={m}>
          <div className="ep-m">{m}</div>
          <div className="ep-plot">
            {PRECS.map((p) => {
              const r = rows.find((x) => x.model === m && x.precision === p)
              return (
                <div className={`ep-row p-${p}`} key={p} title={r ? `${m} ${api.PREC_LABEL[p]} : ${fmt(r[col], d)} ${unit}` : ''}>
                  <span className="lab">{api.PREC_LABEL[p]}</span>
                  <span className="ep-track">
                    {r ? <><i style={{ width: w(r[col]) }} /><em style={{ left: w(r[col]) }}>{fmt(r[col], d)}</em></> : <em className="small">non calculé</em>}
                  </span>
                </div>
              )
            })}
          </div>
        </div>
      ))}
    </div>
  )
}

/* -------- nuage qualité / VRAM -------- */
function Scatter({ points, metric, human }) {
  const box = useRef(null)
  const [W, setW] = useState(480)
  const tip = useTip()
  useLayoutEffect(() => {
    const ro = new ResizeObserver(([e]) => setW(e.contentRect.width))
    ro.observe(box.current)
    return () => ro.disconnect()
  }, [])
  const narrow = W < 420
  const H = 300, m = { l: 48, r: narrow ? 16 : 104, t: 16, b: 40 }
  const xs = points.map((p) => p.vram), ys = points.map((p) => p[metric]).concat(human ?? [])
  const x0 = 0, x1 = Math.max(...xs) * 1.15
  const yPad = (Math.max(...ys) - Math.min(...ys)) * 0.25 || 0.05
  const y0 = Math.min(...ys) - yPad, y1 = Math.max(...ys) + yPad
  const X = (v) => m.l + ((v - x0) / (x1 - x0)) * (W - m.l - m.r)
  const Y = (v) => m.t + (1 - (v - y0) / (y1 - y0)) * (H - m.t - m.b)
  const yt = ticks(y0, y1, 4), xt = ticks(x0, x1, W < 420 ? 3 : 5)
  const byModel = {}
  points.forEach((p) => (byModel[p.model] ||= []).push(p))

  return (
    <div ref={tip.ref} style={{ position: 'relative' }}>
      <h3>{metric} <span className="small" style={{ fontWeight: 400 }}>en fonction du pic de VRAM (Go)</span></h3>
      <div ref={box} style={{ height: H }}>
        <svg width={W} height={H} role="img" aria-label={`${metric} selon la VRAM`} style={{ display: 'block', overflow: 'visible' }}>
          {yt.map((t) => (
            <g key={t}>
              <line x1={m.l} x2={W - m.r} y1={Y(t)} y2={Y(t)} stroke="var(--line)" />
              <text x={m.l - 8} y={Y(t) + 4} fontSize="12" textAnchor="end" fill="var(--muted)">{fmt(t, metric === 'CIDEr' ? 2 : 3)}</text>
            </g>
          ))}
          {xt.map((t) => <text key={t} x={X(t)} y={H - m.b + 18} fontSize="12" textAnchor="middle" fill="var(--muted)">{fmt(t, 1)}</text>)}
          <line x1={m.l} x2={W - m.r} y1={H - m.b} y2={H - m.b} stroke="var(--ink)" />
          {human != null && (
            <g>
              <line x1={m.l} x2={W - m.r} y1={Y(human)} y2={Y(human)} stroke="var(--grey)" strokeDasharray="5 4" />
              <text x={W - m.r} y={Y(human) - 6} fontSize="12" textAnchor="end" fill="var(--muted)">plafond humain {fmt(human, 3)}</text>
            </g>
          )}
          {Object.values(byModel).map((ps) => {
            const s = [...ps].sort((a, b) => a.vram - b.vram)
            return <polyline key={s[0].model} points={s.map((p) => `${X(p.vram)},${Y(p[metric])}`).join(' ')} fill="none" stroke="var(--grey)" strokeWidth="1.5" />
          })}
          {Object.entries(byModel).map(([model, ps]) => {
            const right = [...ps].sort((a, b) => b.vram - a.vram)[0]
            return !narrow && <text key={model} x={X(right.vram) + 12} y={Y(right[metric]) + 4} fontSize="12" fontWeight="700" fill="var(--ink)">{model}</text>
          })}
          {points.map((p) => {
            const cx = X(p.vram), cy = Y(p[metric]), square = p.model.startsWith('Smol')
            const html = <><ConfigTag label={p.label} /><br />{metric} {fmt(p[metric], 3)} · VRAM {fmt(p.vram)} Go</>
            const ev = { onMouseMove: (e) => tip.show(e, html), onMouseLeave: tip.hide }
            return (
              <g key={p.label} className={`p-${p.precision}`}>
                <circle cx={cx} cy={cy} r="14" fill="transparent" {...ev} />
                {square
                  ? <rect x={cx - 6} y={cy - 6} width="12" height="12" rx="2" fill="var(--c)" stroke="var(--bg)" strokeWidth="2" pointerEvents="none" />
                  : <circle cx={cx} cy={cy} r="6.5" fill="var(--c)" stroke="var(--bg)" strokeWidth="2" pointerEvents="none" />}
              </g>
            )
          })}
        </svg>
      </div>
      <div className="small" style={{ display: 'flex', flexWrap: 'wrap', gap: '4px 14px', marginTop: 6 }}>
        {PRECS.map((p) => <span key={p} className={`p-${p}`}><span className="dot" />{api.PREC_LABEL[p]}</span>)}
        <span>● Qwen2-VL-2B · ■ SmolVLM-500M</span>
      </div>
      {tip.node}
    </div>
  )
}

function ticks(a, b, n) {
  const step0 = (b - a) / n, mag = 10 ** Math.floor(Math.log10(step0))
  const step = [1, 2, 2.5, 5, 10].map((k) => k * mag).find((s) => s >= step0)
  const out = []
  for (let v = Math.ceil(a / step) * step; v <= b + 1e-9; v += step) out.push(+v.toFixed(6))
  return out
}

/* -------- τc avec IC 95 % -------- */
function TauChart({ rows }) {
  const tip = useTip()
  const max = Math.min(1, Math.max(...rows.map((r) => r['τc IC95 haut'] ?? r['Kendall τc'])) * 1.12)
  const L = (v) => `${(v / max) * 100}%`
  return (
    <div ref={tip.ref} className="tau" style={{ position: 'relative' }}>
      <style>{`
        .tau-row{display:grid;grid-template-columns:minmax(0,230px) minmax(0,1fr);gap:12px;align-items:center;min-height:34px;border-bottom:1px solid var(--line)}
        .tau-name{font-size:14px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
        .tau-track{position:relative;height:18px}
        .tau-track i{position:absolute;left:0;top:2px;bottom:2px;background:var(--c);border-radius:0 4px 4px 0}
        .tau-ci{position:absolute;top:50%;height:10px;border:1.5px solid var(--ink);border-top:0;border-bottom:0;transform:translateY(-50%)}
        .tau-ci::after{content:'';position:absolute;left:0;right:0;top:50%;border-top:1.5px solid var(--ink)}
        .tau-v{position:absolute;top:-1px;font-size:13px;padding-left:8px;white-space:nowrap}
        @media(max-width:600px){.tau-row{grid-template-columns:minmax(0,1fr);padding:6px 0}}
      `}</style>
      {rows.map((r) => {
        const name = r['méthode'], isVlm = name.startsWith('VLM'), lab = name.replace('VLM-juge ', '')
        const p = isVlm ? lab.split('|')[1] : 'none'
        const t = r['Kendall τc'], lo = r['τc IC95 bas'], hi = r['τc IC95 haut']
        const html = <>{name}<br />τc {fmt(t, 3)} [{fmt(lo, 3)} ; {fmt(hi, 3)}]{r['Spearman ρ'] != null && <><br />Spearman {fmt(r['Spearman ρ'], 3)} · Pearson {fmt(r['Pearson r'], 3)}</>}{r['masse sur 1–4'] != null && <><br />masse sur 1–4 : {fmt(r['masse sur 1–4'] * 100, 0)} %</>}</>
        return (
          <div key={name} className={`tau-row p-${p}`} onMouseMove={(e) => tip.show(e, html)} onMouseLeave={tip.hide}>
            <span className="tau-name">{isVlm ? <ConfigTag label={lab} /> : <b>{name}</b>}</span>
            <span className="tau-track">
              <i style={{ width: L(t) }} />
              {lo != null && hi != null && <span className="tau-ci" style={{ left: L(lo), width: `calc(${L(hi)} - ${L(lo)})` }} />}
              <span className="tau-v" style={{ left: L(Math.max(t, hi ?? t)) }}>{fmt(t, 3)}</span>
            </span>
          </div>
        )
      })}
      {tip.node}
    </div>
  )
}

/* -------- tableau générique -------- */
function Table({ rows, cols, pctCols = [] }) {
  const present = cols.filter((c) => rows.some((r) => r[c] !== undefined))
  return (
    <div className="scroll">
      <table>
        <thead><tr>{present.map((c) => <th key={c} className={typeof rows[0][c] === 'number' ? 'n' : ''}>{c}</th>)}</tr></thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i}>
              {present.map((c) => {
                const v = r[c]
                if (typeof v === 'number') return <td key={c} className="n">{pctCols.includes(c) ? `${fmt(v * 100, 1)} %` : fmt(v, 3)}</td>
                if (typeof v === 'boolean') return <td key={c}>{v ? 'oui' : 'non'}</td>
                if (typeof v === 'string' && v.includes('|')) return <td key={c}><ConfigTag label={v.replace('VLM-juge ', '')} /></td>
                return <td key={c}>{v ?? '—'}</td>
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
