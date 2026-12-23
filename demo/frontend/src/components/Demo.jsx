import { useEffect, useRef, useState } from 'react'
import * as api from '../api.js'
import { prepareImage } from '../image.js'
import { ConfigGrid, ConfigTag, DistBars, ScoreScale, SCALE, fmt } from './ui.jsx'

const ORDER = (models, precs) => models.flatMap((m) => precs.map((p) => `${m}|${p}`))

export default function Demo({ health }) {
  const { models, precisions } = health
  const [img, setImg] = useState(null)
  const [examples, setExamples] = useState([])
  const [task, setTask] = useState('caption')
  const [text, setText] = useState('A dog runs on the beach.')
  const trained = health.default_model
  const [selected, setSelected] = useState(() => [trained ? `${trained}|fp16` : 'SmolVLM-500M|nf4'])
  const [runs, setRuns] = useState([]) // [{label, status, res, error}]
  const [busy, setBusy] = useState(false)
  const [drag, setDrag] = useState(false)
  const [imgError, setImgError] = useState(null)
  const [reading, setReading] = useState(false)
  const fileRef = useRef(null)

  useEffect(() => { api.examples().then(setExamples).catch(() => setExamples([])) }, [])

  const noGpu = !health.demo && !health.gpu
  const disabled = (p) => (noGpu && p !== 'fp16' ? 'INT8 et NF4 nécessitent un GPU (bitsandbytes)' : null)

  const pickFile = async (file) => {
    if (!file) return
    setImgError(null); setReading(true); setRuns([])
    try {
      const prepared = await prepareImage(file)
      setImg({ ...prepared, uploaded: true })
    } catch (e) {
      setImgError(e.message)
    } finally {
      setReading(false)
    }
  }
  const pickExample = async (ex) => {
    setRuns([]); setImgError(null)
    if (api.isDemo()) return setImg({ ...ex })
    try {
      const prepared = await prepareImage(await api.fileFromUrl(ex.url, ex.name))
      setImg({ ...prepared, name: ex.name, example: ex.name })
    } catch (e) {
      setImgError(`Exemple illisible : ${e.message}`)
    }
  }
  const toggle = (id) => setSelected((s) => (s.includes(id) ? s.filter((x) => x !== id) : [...s, id]))

  const run = async () => {
    const order = ORDER(models, precisions).filter((l) => selected.includes(l))
    setBusy(true)
    setRuns(order.map((label) => ({ label, status: 'attente', task })))
    for (const label of order) {
      const [m, p] = label.split('|')
      setRuns((rs) => rs.map((r) => (r.label === label ? { ...r, status: 'en cours' } : r)))
      try {
        const res = task === 'caption' ? await api.caption(img, m, p) : await api.judge(img, text.trim(), m, p)
        setRuns((rs) => rs.map((r) => (r.label === label ? { ...r, status: 'ok', res } : r)))
      } catch (e) {
        setRuns((rs) => rs.map((r) => (r.label === label ? { ...r, status: 'erreur', error: e.message } : r)))
      }
    }
    setBusy(false)
  }

  const canRun = img && selected.length && !busy && (health.demo || health.inference) && (task === 'caption' || text.trim())
  const seen = runs.find((r) => r.status === 'ok' && r.res?.seen)?.res.seen
  const fp16Of = (label) => runs.find((r) => r.label === label.split('|')[0] + '|fp16' && r.status === 'ok')?.res

  return (
    <section className="demo">
      <style>{`
        .demo-grid{display:grid;grid-template-columns:minmax(0,5fr) minmax(0,6fr);gap:32px;align-items:start}
        @media(max-width:900px){.demo-grid{grid-template-columns:minmax(0,1fr)}}
        .step{margin-bottom:22px}
        .step>h3 span{color:var(--red);margin-right:6px}
        .drop{position:relative;border:2px dashed var(--line);background:var(--panel);aspect-ratio:4/3;display:grid;place-items:center;text-align:center;padding:16px;cursor:pointer}
        .drop.over{border-color:var(--red)}
        .drop img{position:absolute;inset:0;width:100%;height:100%;object-fit:contain;background:var(--panel)}
        .drop .change{position:absolute;right:8px;bottom:8px;background:var(--ink);color:var(--bg);font-size:13px;padding:6px 10px}
        .demo-note{margin:10px 0 0;padding:10px 12px;border-left:4px solid var(--red);background:var(--panel);font-size:14px}
        .seen{display:flex;gap:10px;align-items:center;margin-top:10px}
        .seen img{width:84px;height:63px;object-fit:contain;background:var(--panel);flex:none}
        .exs{display:grid;grid-template-columns:repeat(auto-fill,minmax(68px,1fr));gap:8px;margin-top:10px}
        .exs button{aspect-ratio:4/3;padding:0;border:2px solid transparent;background:var(--panel)}
        .exs button[aria-pressed='true']{border-color:var(--red)}
        .exs img{width:100%;height:100%;object-fit:cover;display:block}
        textarea{width:100%;min-height:72px;font-size:16px;padding:10px;border:1.5px solid var(--ink);background:var(--bg);margin-top:10px;resize:vertical}
        .scale-legend{font-size:13px;color:var(--muted);margin:6px 0 0;padding:0;list-style:none;columns:2;column-gap:16px}
        .runbar{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin-top:14px}
        .out{display:grid;gap:14px}
        .card{border-top:4px solid var(--c);background:var(--panel);padding:14px 16px}
        .card-h{display:flex;justify-content:space-between;gap:10px;font-weight:700;font-size:15px}
        .card-h em{font-style:normal;font-weight:500;color:var(--muted);font-size:13px}
        .cap{font-size:20px;line-height:1.35;margin:10px 0 8px;font-weight:500}
        .badge{display:inline-block;font-size:12px;font-weight:700;padding:2px 8px;border:1.5px solid var(--ink);margin-left:6px;vertical-align:2px}
        .score{display:flex;align-items:baseline;gap:8px;margin:6px 0 0}
        .score b{font-size:44px;line-height:1;font-weight:800;font-stretch:112%}
        .score span{color:var(--muted)}
        .judge-cols{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:18px;align-items:center}
        @media(max-width:520px){.judge-cols{grid-template-columns:minmax(0,1fr)}}
        .kv{display:flex;flex-wrap:wrap;gap:4px 16px;font-size:13px;color:var(--muted);margin-top:10px;border-top:1px solid var(--line);padding-top:8px}
        .kv b{color:var(--ink);font-weight:600}
        .pulse{display:inline-block;width:8px;height:8px;border-radius:50%;background:var(--red);margin-right:6px;animation:pl 1s infinite alternate}
        @keyframes pl{to{opacity:.2}}
      `}</style>

      <div className="demo-grid">
        <div>
          <div className="step">
            <h3><span>1</span>Image</h3>
            <div className={`drop ${drag ? 'over' : ''}`} tabIndex={0} role="button" aria-label="Choisir une image"
              onClick={() => fileRef.current.click()} onKeyDown={(e) => (e.key === 'Enter' || e.key === ' ') && fileRef.current.click()}
              onDragOver={(e) => { e.preventDefault(); setDrag(true) }} onDragLeave={() => setDrag(false)}
              onDrop={(e) => { e.preventDefault(); setDrag(false); pickFile(e.dataTransfer.files[0]) }}>
              {reading ? <div><strong>Lecture de l’image…</strong></div>
                : img?.url ? <><img src={img.url} alt="Image choisie" /><span className="change">Changer</span></>
                : img ? <div><strong>{img.name}</strong><div className="small">{img.info?.note}</div><span className="change">Changer</span></div>
                : <div><strong>Déposez une image ici</strong><div className="small">ou cliquez pour parcourir · JPEG, PNG, WebP, GIF, BMP, HEIC…</div></div>}
              <input ref={fileRef} type="file" accept="image/*,.heic,.heif" hidden
                onChange={(e) => { pickFile(e.target.files[0]); e.target.value = '' }} />
            </div>
            {imgError && <p className="err" role="alert" style={{ fontSize: 14, margin: '8px 0 0' }}>{imgError}</p>}
            {img?.info?.w0 && (
              <p className="small" style={{ margin: '6px 0 0' }}>
                {img.info.kind} {img.info.w0}×{img.info.h0}
                {img.info.w !== img.info.w0 ? ` → envoyée en ${img.info.w}×${img.info.h}` : ''} · orientation et transparence corrigées · réduite à 448 px côté max par le serveur
              </p>
            )}
            {api.isDemo() && img?.uploaded && (
              <p className="demo-note" role="status">
                <b>Mode démonstration : votre image n’est pas analysée.</b> Aucun modèle ne tourne dans cette page : seules les images d’exemple ont des sorties préparées.
                Pour une vraie légende, lancez l’interface depuis Colab (notebook 05_demo).
              </p>
            )}
            {seen && (
              <div className="seen">
                <img src={seen.jpeg} alt="Image telle que reçue par le modèle" />
                <span className="small">Image reçue par le modèle : {seen.w}×{seen.h} px (originale {seen.orig_w}×{seen.orig_h}). Si elle est couchée ou abîmée ici, la légende le sera aussi.</span>
              </div>
            )}
            {examples.length > 0 && (
              <>
                <div className="exs" aria-label="Exemples">
                  {examples.map((ex) => (
                    <button key={ex.name} aria-pressed={img?.name === ex.name} onClick={() => pickExample(ex)} title={ex.name}>
                      <img src={ex.url} alt={`Exemple ${ex.name}`} />
                    </button>
                  ))}
                </div>
                <div className="small">{api.isDemo() ? `${examples.length} illustrations d’exemple, avec sorties préparées (mode démonstration)` : `${examples.length} images du sous-ensemble de test Flickr8k`}</div>
              </>
            )}
          </div>

          <div className="step">
            <h3><span>2</span>Tâche</h3>
            <div className="seg">
              <button aria-pressed={task === 'caption'} onClick={() => { setTask('caption'); setRuns([]) }}>Légender</button>
              <button aria-pressed={task === 'judge'} onClick={() => { setTask('judge'); setRuns([]) }}>Juger une légende</button>
            </div>
            {task === 'judge' && (
              <>
                <textarea value={text} onChange={(e) => setText(e.target.value)} placeholder="A dog runs on the beach." aria-label="Légende à juger (en anglais)" />
                <ul className="scale-legend">{SCALE.map(([k, t]) => <li key={k}><b>{k}</b> — {t}</li>)}</ul>
              </>
            )}
          </div>

          <div className="step">
            <h3><span>3</span>Configurations</h3>
            {trained
              ? <p className="small" style={{ margin: '0 0 8px' }}>Présélectionné : <b style={{ color: 'var(--ink)' }}>{trained}</b>, le modèle adapté par LoRA (notebook 03). Cochez un modèle d’origine pour comparer.</p>
              : !health.demo && <p className="demo-note" style={{ margin: '0 0 10px' }}><b>Aucun modèle entraîné trouvé.</b> Exécutez la partie B du notebook 03, puis relancez ce serveur avec lui.</p>}
            {task === 'judge' && trained && health.lora_judge?.base_better && selected.some((l) => l.startsWith(trained)) && (
              <p className="demo-note" style={{ margin: '0 0 10px' }}>
                Pour <b>juger</b>, le modèle d’origine reste plus fiable : l’entraînement a fait baisser l’accord avec les experts
                (τc {fmt(health.lora_judge.avant, 3)} → {fmt(health.lora_judge.apres, 3)}, IC de Δ {health.lora_judge.ci}).
              </p>
            )}
            <ConfigGrid models={models} precisions={precisions} selected={selected} onToggle={toggle} disabled={disabled} />
            <div className="runbar">
              <button className="btn" disabled={!canRun} onClick={run}>
                {busy ? 'Calcul…' : `Lancer sur ${selected.length} configuration${selected.length > 1 ? 's' : ''}`}
              </button>
              <button className="btn ghost" disabled={busy} onClick={() => setSelected(ORDER(models, precisions).filter((l) => !disabled(l.split('|')[1])))}>Toutes</button>
              <button className="btn ghost" disabled={busy} onClick={() => setSelected([])}>Aucune</button>
            </div>
            {!health.demo && !health.inference
              ? <p className="err" style={{ fontSize: 14 }}>Inférence indisponible sur ce serveur ({health.inference_error || 'désactivée'}). Les onglets Résultats et Explorateur restent utilisables.</p>
              : <p className="small">Un seul modèle reste en mémoire : changer de configuration le recharge (≈ 5 à 15 s).</p>}
          </div>
        </div>

        <div>
          <h3>Résultats</h3>
          {runs.length === 0 ? (
            <div className="empty">
              {img ? 'Choisissez une ou plusieurs configurations puis lancez.' : 'Commencez par choisir une image.'}
              <div className="small" style={{ marginTop: 6 }}>Cochez les trois précisions d’un même modèle pour voir ce que la quantification change.</div>
            </div>
          ) : (
            <div className="out" aria-live="polite">
              {runs.map((r) => <RunCard key={r.label} r={r} fp16={fp16Of(r.label)} />)}
            </div>
          )}
        </div>
      </div>
    </section>
  )
}

function RunCard({ r, fp16 }) {
  const p = r.label.split('|')[1]
  const res = r.res
  return (
    <article className={`card p-${p}`}>
      <div className="card-h">
        <ConfigTag label={r.label} />
        <em>{r.status === 'en cours' ? <><span className="pulse" />calcul</> : r.status === 'attente' ? 'en attente' : r.status === 'erreur' ? '' : `${fmt(res.seconds)} s`}</em>
      </div>
      {r.status === 'erreur' && <p className="err">{r.error}</p>}
      {r.status === 'ok' && r.task === 'caption' && (
        <p className="cap">
          « {res.caption} »
          {p !== 'fp16' && fp16 && (
            <span className="badge">{norm(fp16.caption) === norm(res.caption) ? 'identique à FP16' : 'diffère de FP16'}</span>
          )}
        </p>
      )}
      {r.status === 'ok' && r.task === 'judge' && (
        <div className="judge-cols">
          <div>
            <div className="score"><b>{fmt(res.score)}</b><span>/ 4</span></div>
            <ScoreScale score={res.score} />
          </div>
          <DistBars dist={res.dist} />
        </div>
      )}
      {r.status === 'ok' && (
        <div className="kv">
          {r.task === 'judge' && <span>CLIPScore <b>{fmt(res.clipscore, 3)}</b></span>}
          {r.task === 'judge' && <span title="Probabilité totale sur les jetons 1 à 4 : faible = format non respecté">Masse sur 1–4 <b>{fmt(res.digit_mass * 100, 0)} %</b></span>}
          {res.peak_vram_gb != null && <span>Pic VRAM <b>{fmt(res.peak_vram_gb)} Go</b></span>}
          {res.footprint_gb != null && <span>Poids <b>{fmt(res.footprint_gb)} Go</b></span>}
          {r.task === 'caption' && res.n_tokens != null && <span>Jetons <b>{res.n_tokens}</b></span>}
          {res.load_s != null && <span>Chargement <b>{fmt(res.load_s, 1)} s</b></span>}
        </div>
      )}
    </article>
  )
}
const norm = (s) => (s.toLowerCase().match(/[a-z0-9]+/g) || []).join(' ')
