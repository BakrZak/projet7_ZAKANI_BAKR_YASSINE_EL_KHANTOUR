import { useRef, useState } from 'react'
import { PREC_LABEL, modelInfo } from '../api.js'

export const fmt = (v, d = 2) =>
  v === null || v === undefined || Number.isNaN(v) ? '—' : Number(v).toLocaleString('fr-FR', { minimumFractionDigits: d, maximumFractionDigits: d })

export const SCALE = [
  [1, 'sans rapport avec l’image'],
  [2, 'aspects mineurs seulement'],
  [3, 'presque juste, erreurs mineures'],
  [4, 'décrit l’image sans erreur'],
]

export function ConfigTag({ label }) {
  const [m, p] = label.split('|')
  return (
    <span className={`p-${p || 'none'}`} style={{ whiteSpace: 'nowrap' }}>
      <span className="dot" />{m}{p ? ` · ${PREC_LABEL[p]}` : ''}
    </span>
  )
}

/* Échelle 1–4 avec le score continu du VLM-juge */
export function ScoreScale({ score, human }) {
  const pos = (v) => `${((v - 1) / 3) * 100}%`
  return (
    <div className="scale" role="img" aria-label={`Score ${fmt(score)} sur 4`}>
      <div className="scale-track">
        {human != null && <span className="scale-h" style={{ left: pos(human) }} title={`Experts : ${fmt(human)}`} />}
        <span className="scale-m" style={{ left: pos(score) }} />
      </div>
      <div className="scale-ticks">{[1, 2, 3, 4].map((k) => <span key={k} style={{ left: pos(k) }}>{k}</span>)}</div>
      <style>{`
        .scale{padding:10px 8px 4px}
        .scale-track{position:relative;height:6px;background:var(--line)}
        .scale-m{position:absolute;top:50%;width:18px;height:18px;border-radius:50%;background:var(--ink);border:3px solid var(--bg);transform:translate(-50%,-50%)}
        .scale-h{position:absolute;top:50%;width:4px;height:22px;background:var(--red);transform:translate(-50%,-50%)}
        .scale-ticks{position:relative;height:20px;font-size:13px;color:var(--muted)}
        .scale-ticks span{position:absolute;transform:translateX(-50%);top:4px}
      `}</style>
    </div>
  )
}

/* Distribution p(1..4) : barres HTML horizontales, valeur écrite à droite */
export function DistBars({ dist }) {
  return (
    <div className="dist">
      {dist.map((p, i) => (
        <div key={i} className="dist-row" title={SCALE[i][1]}>
          <span className="dist-k">{i + 1}</span>
          <span className="dist-bar"><i style={{ width: `${Math.max(p * 100, 0.5)}%` }} /></span>
          <span className="dist-v">{fmt(p * 100, 0)} %</span>
        </div>
      ))}
      <style>{`
        .dist{display:grid;gap:4px}
        .dist-row{display:grid;grid-template-columns:16px minmax(0,1fr) 46px;align-items:center;gap:8px;font-size:13px}
        .dist-k{color:var(--muted);font-weight:700}
        .dist-bar{height:12px;background:var(--panel)}
        .dist-bar i{display:block;height:100%;background:var(--ink);border-radius:0 3px 3px 0}
        .dist-v{text-align:right;color:var(--muted)}
      `}</style>
    </div>
  )
}

/* Grille 2 × 3 des configurations : chaque cellule est un interrupteur */
export function ConfigGrid({ models, precisions, selected, onToggle, disabled = () => null }) {
  return (
    <div className="cgrid" role="group" aria-label="Configurations à lancer">
      <span />
      {precisions.map((p) => <b key={p} className={`p-${p}`}><span className="dot" />{PREC_LABEL[p]}</b>)}
      {models.map((m) => (
        <Row key={m} m={m} precisions={precisions} selected={selected} onToggle={onToggle} disabled={disabled} />
      ))}
      <style>{`
        .cgrid{display:grid;grid-template-columns:minmax(0,1.6fr) repeat(3,minmax(0,1fr));border-top:1.5px solid var(--ink)}
        .cgrid>b{font-size:14px;padding:8px 6px;text-align:center;white-space:nowrap}
        .cgrid .mname{padding:10px 8px 10px 0;border-top:1px solid var(--line);line-height:1.25}
        .cgrid .mname strong{display:block;font-size:15px}
        .cgrid .mname small{color:var(--muted);font-size:13px}
        .cgrid .tag{display:inline-block;margin-left:6px;padding:1px 6px;font-size:12px;font-weight:700;color:#fff;background:var(--red);vertical-align:2px}
        .cgrid .cell{border:0;border-top:1px solid var(--line);border-left:1px solid var(--line);background:transparent;min-height:58px;display:grid;place-items:center}
        .cgrid .cell .box{width:24px;height:24px;border:2px solid var(--c);border-radius:4px;display:grid;place-items:center;color:#fff;font-size:15px;font-weight:800}
        .cgrid .cell[aria-pressed='true']{background:var(--panel)}
        .cgrid .cell[aria-pressed='true'] .box{background:var(--c)}
        .cgrid .cell:disabled{opacity:.35;cursor:not-allowed}
      `}</style>
    </div>
  )
}
function Row({ m, precisions, selected, onToggle, disabled }) {
  return (
    <>
      <div className="mname">
        <strong>{m}{modelInfo(m).lora && <span className="tag">entraîné</span>}</strong>
        <small>{modelInfo(m).params} paramètres{modelInfo(m).lora ? ' · affiné sur Flickr8k' : ''}</small>
      </div>
      {precisions.map((p) => {
        const id = `${m}|${p}`, on = selected.includes(id), why = disabled(p)
        return (
          <button key={p} className={`cell p-${p}`} aria-pressed={on} disabled={!!why} title={why || `${m} en ${PREC_LABEL[p]}`}
            aria-label={`${m} ${PREC_LABEL[p]}`} onClick={() => onToggle(id)}>
            <span className="box">{on ? '✓' : ''}</span>
          </button>
        )
      })}
    </>
  )
}

/* Info-bulle partagée pour les graphiques */
export function useTip() {
  const ref = useRef(null)
  const [tip, setTip] = useState(null)
  const show = (e, html) => {
    const r = ref.current.getBoundingClientRect()
    let x = e.clientX - r.left + 14, y = e.clientY - r.top + 14
    if (x > r.width - 240) x = Math.max(4, x - 260)
    setTip({ x, y, html })
  }
  const hide = () => setTip(null)
  const node = tip && <div className="tip" style={{ left: tip.x, top: tip.y }}>{tip.html}</div>
  return { ref, show, hide, node }
}
