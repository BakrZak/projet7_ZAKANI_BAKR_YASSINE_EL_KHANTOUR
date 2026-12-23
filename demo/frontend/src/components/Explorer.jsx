import { useEffect, useState } from 'react'
import * as api from '../api.js'
import { ConfigTag, DistBars, ScoreScale, fmt } from './ui.jsx'

const LIMIT = 12

export default function Explorer() {
  const [view, setView] = useState('captions')
  return (
    <section>
      <style>{`
        .ex-bar{display:flex;flex-wrap:wrap;gap:10px 16px;align-items:center;margin:4px 0 18px}
        .ex-bar input[type=search],.ex-bar select{min-height:44px;padding:8px 10px;border:1.5px solid var(--ink);background:var(--bg);font-size:16px}
        .ex-bar label{font-size:14px;display:flex;gap:8px;align-items:center}
        .ex-item{display:grid;grid-template-columns:minmax(0,300px) minmax(0,1fr);gap:22px;padding:18px 0;border-top:1.5px solid var(--ink)}
        @media(max-width:700px){.ex-item{grid-template-columns:minmax(0,1fr)}}
        .ex-img{width:100%;aspect-ratio:4/3;object-fit:cover;background:var(--panel);display:block}
        .ex-name{font-size:13px;color:var(--muted);margin-top:4px}
        .ex-caps{display:grid;gap:0}
        .ex-cap{display:grid;grid-template-columns:minmax(0,250px) minmax(0,1fr);gap:12px;padding:6px 0;border-bottom:1px solid var(--line);font-size:15px}
        .ex-cap.ref{color:var(--muted)}
        .ex-cap .same{color:var(--muted)}
        @media(max-width:520px){.ex-cap{grid-template-columns:minmax(0,1fr);gap:2px}}
        .pager{display:flex;gap:10px;align-items:center;margin-top:18px}
        .gap-tag{display:inline-block;font-weight:800;font-size:22px;font-stretch:112%}
        .ex-j{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:20px;align-items:start}
        @media(max-width:900px){.ex-j{grid-template-columns:minmax(0,1fr)}}
        .ex-q{font-size:19px;line-height:1.35;margin:0 0 10px;font-weight:500}
        .ex-nums{display:flex;gap:22px;flex-wrap:wrap;font-size:14px;color:var(--muted)}
        .ex-nums b{display:block;color:var(--ink);font-size:24px;font-weight:800;font-stretch:112%}
      `}</style>
      <h2>Explorateur</h2>
      <p className="lede">Parcourez les sorties brutes enregistrées par le notebook (<code>results/run_*.json</code>) : légendes des six configurations, et paires où le VLM-juge et les experts divergent.</p>
      <div className="seg" style={{ marginBottom: 14 }}>
        <button aria-pressed={view === 'captions'} onClick={() => setView('captions')}>Légendes</button>
        <button aria-pressed={view === 'judge'} onClick={() => setView('judge')}>VLM-juge vs experts</button>
      </div>
      {view === 'captions' ? <Captions /> : <Judge />}
    </section>
  )
}

const src = (it) => it.url || api.imageUrl(it.image)

function Captions() {
  const [q, setQ] = useState('')
  const [offset, setOffset] = useState(0)
  const [res, setRes] = useState(null)
  const [err, setErr] = useState(null)
  useEffect(() => {
    const t = setTimeout(() => api.explorerCaptions({ q, offset, limit: LIMIT }).then(setRes).catch((e) => setErr(e.message)), 200)
    return () => clearTimeout(t)
  }, [q, offset])
  if (err) return <p className="err">{err}</p>
  if (!res) return <p className="small">Chargement…</p>
  if (!res.configs.length) return <div className="empty">Aucun fichier <code>run_*.json</code> trouvé : exécutez la section 3 du notebook.</div>
  const norm = (s) => (s || '').toLowerCase().replace(/[^a-z0-9 ]/g, '').trim()
  return (
    <>
      <div className="ex-bar">
        <input type="search" placeholder="Chercher un mot : dog, snow, girl…" value={q} onChange={(e) => { setQ(e.target.value); setOffset(0) }} aria-label="Rechercher dans les légendes" />
        <span className="small">{res.total} image{res.total > 1 ? 's' : ''}</span>
      </div>
      {res.items.length === 0 && <div className="empty">Aucune légende ne contient « {q} ».</div>}
      {res.items.map((it) => (
        <article className="ex-item" key={it.image}>
          <div><img className="ex-img" src={src(it)} alt={it.refs[0] || it.image} loading="lazy" /><div className="ex-name">{it.image}</div></div>
          <div className="ex-caps">
            {it.refs[0] && <div className="ex-cap ref"><span>Référence humaine</span><span>{it.refs[0]}</span></div>}
            {res.configs.map((c) => {
              const t = it.captions[c], base = it.captions[c.split('|')[0] + '|fp16']
              const same = !c.endsWith('fp16') && base && norm(t) === norm(base)
              return (
                <div className="ex-cap" key={c}>
                  <ConfigTag label={c} />
                  <span className={same ? 'same' : ''}>{t ?? '—'}{same && ' (= FP16)'}</span>
                </div>
              )
            })}
          </div>
        </article>
      ))}
      <Pager offset={offset} total={res.total} setOffset={setOffset} />
    </>
  )
}

function Judge() {
  const [config, setConfig] = useState('')
  const [sort, setSort] = useState('desaccord')
  const [level, setLevel] = useState(0)
  const [offset, setOffset] = useState(0)
  const [res, setRes] = useState(null)
  const [err, setErr] = useState(null)
  useEffect(() => { api.explorerJudge({ config, sort, level, offset, limit: LIMIT }).then(setRes).catch((e) => setErr(e.message)) }, [config, sort, level, offset])
  if (err) return <p className="err">{err}</p>
  if (!res) return <p className="small">Chargement…</p>
  if (!res.configs.length) return <div className="empty">Aucun résultat de jugement : exécutez la section 3 du notebook (fichiers <code>run_*.json</code> et <code>data/subset_judge.csv</code>).</div>
  return (
    <>
      <div className="ex-bar">
        <label>Juge
          <select value={res.config} onChange={(e) => { setConfig(e.target.value); setOffset(0) }}>
            {res.configs.map((c) => <option key={c} value={c}>{c.split('|')[0]} · {api.PREC_LABEL[c.split('|')[1]]}</option>)}
          </select>
        </label>
        <label>Tri
          <select value={sort} onChange={(e) => { setSort(e.target.value); setOffset(0) }}>
            <option value="desaccord">Plus grand désaccord</option>
            <option value="sous-note">Le VLM sous-note</option>
            <option value="sur-note">Le VLM sur-note</option>
          </select>
        </label>
        <label>Note experte
          <select value={level} onChange={(e) => { setLevel(+e.target.value); setOffset(0) }}>
            <option value={0}>Toutes</option>{[1, 2, 3, 4].map((k) => <option key={k} value={k}>≈ {k}</option>)}
          </select>
        </label>
        <span className="small">{res.total} paires</span>
      </div>
      {res.items.map((it, i) => {
        const gap = it.vlm - it.human
        return (
          <article className="ex-item" key={`${it.image}-${i}`}>
            <div><img className="ex-img" src={src(it)} alt="" loading="lazy" /><div className="ex-name">{it.image}</div></div>
            <div>
              <p className="ex-q">« {it.caption} »</p>
              <div className="ex-j">
                <div>
                  <div className="ex-nums">
                    <span>Experts<b>{fmt(it.human)}</b>{it.experts.join(' · ')}</span>
                    <span>VLM<b>{fmt(it.vlm)}</b>masse {fmt(it.mass * 100, 0)} %</span>
                    <span>Écart<b style={{ color: Math.abs(gap) >= 1 ? 'var(--red)' : 'var(--ink)' }}>{gap > 0 ? '+' : '−'}{fmt(Math.abs(gap))}</b>{gap > 0 ? 'sur-note' : 'sous-note'}</span>
                  </div>
                  <ScoreScale score={it.vlm} human={it.human} />
                  <div className="small"><span style={{ display: 'inline-block', width: 4, height: 12, background: 'var(--red)', marginRight: 6, verticalAlign: -1 }} />note des experts · ● score du VLM</div>
                </div>
                <DistBars dist={it.dist} />
              </div>
            </div>
          </article>
        )
      })}
      <Pager offset={offset} total={res.total} setOffset={setOffset} />
    </>
  )
}

function Pager({ offset, total, setOffset }) {
  if (total <= LIMIT) return null
  return (
    <div className="pager">
      <button className="btn ghost" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - LIMIT))}>Précédent</button>
      <span className="small">{offset + 1}–{Math.min(total, offset + LIMIT)} sur {total}</span>
      <button className="btn ghost" disabled={offset + LIMIT >= total} onClick={() => setOffset(offset + LIMIT)}>Suivant</button>
    </div>
  )
}
