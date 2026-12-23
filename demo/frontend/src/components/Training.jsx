import { useLayoutEffect, useRef, useState } from 'react'
import * as api from '../api.js'
import { ConfigTag, fmt, useTip } from './ui.jsx'

// Section « Entraînement LoRA » de l'onglet Résultats (notebook 03, partie B)
export default function Training({ lora, tests, log }) {
  const stats = log?.stats
  const model = log?.model || lora?.[0]?.['modèle'] || 'SmolVLM-500M'
  const t = (prec, metric) => tests?.find((r) => r['précision'] === prec && r['métrique'] === metric)
  const p0 = tests?.[0]?.['précision'] || 'fp16'
  const cider = t(p0, 'CIDEr'), clip = t(p0, 'CLIPScore'), tau = t(p0, 'τc du juge')
  const signedFmt = (v, d) => (v == null ? '—' : `${v > 0 ? '+' : v < 0 ? '−' : ''}${fmt(Math.abs(v), d)}`)

  return (
    <section className="trn">
      <style>{`
        .trn .tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));border-top:1.5px solid var(--ink);margin:6px 0 22px}
        .trn .tile{padding:14px 16px 14px 0;border-bottom:1px solid var(--line)}
        .trn .tile b{display:block;font-size:clamp(28px,3.4vw,38px);line-height:1.05;font-weight:800;font-stretch:112%;margin:6px 0}
        .trn .tile span{font-size:14px;color:var(--muted)}
        .trn .meta{display:flex;flex-wrap:wrap;gap:4px 22px;font-size:14px;color:var(--muted);margin:0 0 18px}
        .trn .meta b{color:var(--ink);font-weight:600}
      `}</style>
      <h2>Entraînement : {model} affiné par LoRA sur le train Flickr8k</h2>
      <p className="lede">
        Adaptateur LoRA appris sur le split <i>train</i> (aucune image ni légende de l’évaluation), choisi sur le split <i>dev</i>,
        puis réévalué avec le même protocole (notebook 04). Δ = après − avant, sur les mêmes images ; IC 95 % par bootstrap.
      </p>

      {tests && (
        <div className="tiles">
          {cider && <Tile label={`CIDEr (${api.PREC_LABEL[p0]})`} big={`${fmt(cider.avant, 3)} → ${fmt(cider['après'], 3)}`}
            sub={`Δ ${signedFmt(cider['Δ'], 3)} ${cider['Δ IC95']} · ${fmt((cider['images améliorées'] ?? 0) * 100, 0)} % d’images améliorées`} />}
          {clip && <Tile label="CLIPScore (fidélité à l’image)" big={`${fmt(clip.avant, 3)} → ${fmt(clip['après'], 3)}`}
            sub={`Δ ${signedFmt(clip['Δ'], 3)} ${clip['Δ IC95']}`} />}
          {tau && <Tile label="τc du VLM-juge (oubli ?)" big={`${fmt(tau.avant, 3)} → ${fmt(tau['après'], 3)}`}
            sub={`Δ ${signedFmt(tau['Δ'], 3)} ${tau['Δ IC95']}`} />}
        </div>
      )}

      {stats && (
        <p className="meta">
          <span>Durée <b>{fmt(stats.train_time_min, 1)} min</b></span>
          <span>Mises à jour <b>{stats.updates}</b>{stats.stopped_early ? ' (arrêt anticipé)' : ''}</span>
          <span>Paramètres entraînés <b>{fmt(stats.trainable_params_M, stats.trainable_params_M < 1 ? 3 : 1)} M</b> sur {fmt(stats.total_params_M, stats.total_params_M < 1 ? 2 : 0)} M ({fmt((100 * stats.trainable_params_M) / stats.total_params_M, 2)} %)</span>
          {stats.peak_vram_gb != null && <span>Pic VRAM <b>{fmt(stats.peak_vram_gb)} Go</b></span>}
          <span>Perte dev <b>{fmt(stats.dev_loss_init, 3)} → {fmt(stats.dev_loss_best, 3)}</b></span>
          <span>Train <b>{stats.n_train_images}</b> images</span>
        </p>
      )}

      {log?.dev?.length > 0 && <LossChart log={log} />}

      {lora && (
        <details open>
          <summary>Avant / après, toutes précisions</summary>
          <div className="scroll"><table>
            <thead><tr>{['Système', 'CIDEr', 'BLEU-4', 'METEOR', 'CLIPScore', 'Mots', 'τc juge', 'Masse 1–4', 's / image'].map((h, i) => <th key={h} className={i ? 'n' : ''}>{h}</th>)}</tr></thead>
            <tbody>{lora.map((r) => (
              <tr key={r['système']} style={r.LoRA === 'oui' ? { fontWeight: 600 } : null}>
                <td><ConfigTag label={r['système']} /></td>
                <td className="n">{fmt(r.CIDEr, 3)}</td><td className="n">{fmt(r['BLEU-4'], 3)}</td><td className="n">{fmt(r.METEOR, 3)}</td>
                <td className="n">{fmt(r.CLIPScore, 3)}</td><td className="n">{fmt(r.len_mots, 1)}</td>
                <td className="n">{fmt(r['Kendall τc'], 3)}</td><td className="n">{fmt((r['masse sur 1–4'] ?? 0) * 100, 0)} %</td>
                <td className="n">{fmt(r['s / image'], 3)}</td>
              </tr>
            ))}</tbody>
          </table></div>
        </details>
      )}
      {tests && (
        <details>
          <summary>Tests appariés (Wilcoxon, bootstrap)</summary>
          <div className="scroll"><table>
            <thead><tr>{['Précision', 'Métrique', 'Avant', 'Après', 'Δ', 'IC 95 % de Δ', 'Images améliorées', 'p'].map((h, i) => <th key={h} className={i > 1 ? 'n' : ''}>{h}</th>)}</tr></thead>
            <tbody>{tests.map((r, i) => (
              <tr key={i}>
                <td className={`p-${r['précision']}`}><span className="dot" />{api.PREC_LABEL[r['précision']]}</td><td>{r['métrique']}</td>
                <td className="n">{fmt(r.avant, 3)}</td><td className="n">{fmt(r['après'], 3)}</td><td className="n">{signedFmt(r['Δ'], 3)}</td>
                <td className="n">{r['Δ IC95']}</td><td className="n">{r['images améliorées'] == null ? '—' : `${fmt(r['images améliorées'] * 100, 0)} %`}</td>
                <td className="n">{r['p (Wilcoxon)'] == null ? '—' : r['p (Wilcoxon)'] < 0.001 ? '< 0,001' : fmt(r['p (Wilcoxon)'], 3)}</td>
              </tr>
            ))}</tbody>
          </table></div>
        </details>
      )}
    </section>
  )
}

function Tile({ label, big, sub }) {
  return <div className="tile"><span>{label}</span><b>{big}</b><span>{sub}</span></div>
}

/* Courbe de perte : train (moyenne glissante) + dev, réticule au survol */
function LossChart({ log }) {
  const box = useRef(null)
  const [W, setW] = useState(700)
  const [hover, setHover] = useState(null)
  const tip = useTip()
  useLayoutEffect(() => {
    const ro = new ResizeObserver(([e]) => setW(e.contentRect.width))
    ro.observe(box.current)
    return () => ro.disconnect()
  }, [])
  const train = log.train || [], dev = log.dev || []
  let ema = null
  const smooth = train.map((p) => ({ step: p.step, loss: (ema = ema == null ? p.loss : 0.9 * ema + 0.1 * p.loss) }))
  const H = 300, narrow = W < 480, m = { l: 48, r: narrow ? 14 : 92, t: 14, b: 38 }
  const xmax = Math.max(1, ...train.map((p) => p.step), ...dev.map((p) => p.step))
  const ys = [...smooth.map((p) => p.loss), ...dev.map((p) => p.loss)]
  const ylo = Math.min(...ys), yhi = Math.max(...ys), pad = (yhi - ylo) * 0.08 || 0.1
  const X = (v) => m.l + (v / xmax) * (W - m.l - m.r)
  const Y = (v) => m.t + (1 - (v - (ylo - pad)) / (yhi - ylo + 2 * pad)) * (H - m.t - m.b)
  const path = (pts) => pts.map((p, i) => `${i ? 'L' : 'M'}${X(p.step).toFixed(1)},${Y(p.loss).toFixed(1)}`).join('')
  const yt = niceTicks(ylo - pad, yhi + pad, 4), xt = niceTicks(0, xmax, narrow ? 3 : 6)
  const best = log.best_step ?? log.stats?.best_step
  const last = smooth[smooth.length - 1], lastDev = dev[dev.length - 1]
  // Étiquettes en bout de courbe, écartées de 15 px au moins si les deux courbes finissent proches
  const endLabels = [last && { t: 'train', x: X(last.step) + 8, y: Y(last.loss) + 4 },
                     lastDev && { t: 'dev', x: X(lastDev.step) + 8, y: Y(lastDev.loss) + 4 }].filter(Boolean).sort((a, b) => a.y - b.y)
  if (endLabels.length === 2 && endLabels[1].y - endLabels[0].y < 15) {
    const mid = (endLabels[0].y + endLabels[1].y) / 2
    endLabels[0].y = mid - 7.5; endLabels[1].y = mid + 7.5
  }

  const onMove = (e) => {
    const r = e.currentTarget.getBoundingClientRect()
    const step = Math.max(0, Math.min(xmax, ((e.clientX - r.left - m.l) / (W - m.l - m.r)) * xmax))
    const near = (arr) => arr.reduce((a, b) => (Math.abs(b.step - step) < Math.abs(a.step - step) ? b : a), arr[0])
    const tr = smooth.length ? near(smooth) : null, dv = near(dev)
    setHover({ step: tr?.step ?? dv.step })
    tip.show(e, <>mise à jour {tr?.step ?? dv.step}{tr && <><br />train (lissée) {fmt(tr.loss, 3)}</>}<br />dev (pas {dv.step}) {fmt(dv.loss, 3)}</>)
  }

  return (
    <div ref={tip.ref} style={{ position: 'relative', marginBottom: 18 }}>
      <h3>Perte sur la légende <span className="small" style={{ fontWeight: 400 }}>entropie croisée par jeton, selon la mise à jour</span></h3>
      <div ref={box} style={{ height: H }}>
        <svg width={W} height={H} role="img" aria-label="Courbes de perte train et dev" style={{ display: 'block' }}
          onMouseMove={onMove} onMouseLeave={() => { setHover(null); tip.hide() }}>
          {yt.map((v) => <g key={v}><line x1={m.l} x2={W - m.r} y1={Y(v)} y2={Y(v)} stroke="var(--line)" />
            <text x={m.l - 8} y={Y(v) + 4} fontSize="12" textAnchor="end" fill="var(--muted)">{fmt(v, 2)}</text></g>)}
          {xt.map((v) => <text key={v} x={X(v)} y={H - m.b + 18} fontSize="12" textAnchor="middle" fill="var(--muted)">{v}</text>)}
          <line x1={m.l} x2={W - m.r} y1={H - m.b} y2={H - m.b} stroke="var(--ink)" />
          {best != null && <g>
            <line x1={X(best)} x2={X(best)} y1={m.t} y2={H - m.b} stroke="var(--grey)" strokeDasharray="4 4" />
            <text x={X(best) - 6} y={m.t + 12} fontSize="12" textAnchor="end" fill="var(--muted)">adaptateur gardé</text>
          </g>}
          {train.length > 0 && <path d={path(train)} fill="none" stroke="var(--fp16)" strokeOpacity="0.22" strokeWidth="1" />}
          {smooth.length > 0 && <path d={path(smooth)} fill="none" stroke="var(--fp16)" strokeWidth="2" />}
          <path d={path(dev)} fill="none" stroke="var(--int8)" strokeWidth="2" />
          {dev.map((p) => <circle key={p.step} cx={X(p.step)} cy={Y(p.loss)} r="4" fill="var(--int8)" stroke="var(--bg)" strokeWidth="2" />)}
          {!narrow && endLabels.map((l) => <text key={l.t} x={l.x} y={l.y} fontSize="12" fontWeight="700" fill="var(--ink)">{l.t}</text>)}
          {hover && <line x1={X(hover.step)} x2={X(hover.step)} y1={m.t} y2={H - m.b} stroke="var(--ink)" strokeWidth="1" />}
        </svg>
      </div>
      <div className="small" style={{ display: 'flex', gap: 16, marginTop: 4 }}>
        <span><span className="dot" style={{ background: 'var(--fp16)' }} />train (moyenne glissante)</span>
        <span><span className="dot" style={{ background: 'var(--int8)' }} />dev</span>
      </div>
      {tip.node}
    </div>
  )
}

function niceTicks(a, b, n) {
  const s0 = (b - a) / n, mag = 10 ** Math.floor(Math.log10(s0))
  const s = [1, 2, 2.5, 5, 10].map((k) => k * mag).find((v) => v >= s0)
  const out = []
  for (let v = Math.ceil(a / s) * s; v <= b + 1e-9; v += s) out.push(+v.toFixed(6))
  return out
}
