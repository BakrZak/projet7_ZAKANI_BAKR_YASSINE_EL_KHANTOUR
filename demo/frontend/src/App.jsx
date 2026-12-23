import { useEffect, useState } from 'react'
import * as api from './api.js'
import Demo from './components/Demo.jsx'
import Results from './components/Results.jsx'
import Explorer from './components/Explorer.jsx'
import Method from './components/Method.jsx'

const TABS = [
  ['demo', 'Démo'],
  ['resultats', 'Résultats'],
  ['explorateur', 'Explorateur'],
  ['methode', 'Méthode'],
]
const fromHash = () => (TABS.some(([id]) => id === location.hash.slice(1)) ? location.hash.slice(1) : 'demo')

export default function App() {
  const [tab, setTab] = useState(fromHash)
  const [health, setHealth] = useState(null)
  useEffect(() => {
    const on = () => setTab(fromHash())
    addEventListener('hashchange', on)
    api.detect().then(setHealth)
    return () => removeEventListener('hashchange', on)
  }, [])

  const demo = health?.demo
  return (
    <>
      <header className="top">
        <div className="wrap head">
          <div>
            <h1>VLMs légers : <span>légender</span> et <span>juger</span> une image</h1>
            <p>Qwen2-VL-2B contre SmolVLM-500M, en FP16, INT8 et NF4 · Flickr8k et Flickr8k-Expert · Projet 7</p>
            {health && (
              <p className="trained-line">
                {health.default_model
                  ? <><i className="ok" />Modèle par défaut : <b>{health.default_model}</b>, adaptateur LoRA léger (notebook 03)</>
                  : <><i />Pas encore d’adaptateur LoRA : exécutez la partie B du notebook 03</>}
              </p>
            )}
          </div>
          {health && (
            <div className={`status ${demo ? 'demo' : ''}`} title={health.root || ''}>
              <i />
              {demo ? 'Mode démonstration'
                : health.gpu ? `${health.gpu.name} · ${health.gpu.vram_gb} Go`
                  : health.inference ? 'Backend sur CPU (FP16 seulement)' : 'Backend : résultats seulement'}
            </div>
          )}
        </div>
        {demo && (
          <div className="demo-banner">
            <div className="wrap"><b>Données simulées.</b> Aucun backend joint : légendes, scores et chiffres sont des exemples. Lancez <code>backend/app.py</code> pour utiliser les vrais modèles et vos résultats.</div>
          </div>
        )}
        <nav className="wrap"><div className="tabs">
          {TABS.map(([id, label]) => <a key={id} href={`#${id}`} aria-current={tab === id ? 'page' : undefined}>{label}</a>)}
        </div></nav>
      </header>

      <main className="wrap">
        {!health ? <p className="small" style={{ marginTop: 24 }}>Connexion au backend…</p>
          : tab === 'demo' ? <Demo health={health} />
            : tab === 'resultats' ? <Results health={health} />
              : tab === 'explorateur' ? <Explorer />
                : <Method />}
      </main>

      <footer><div className="wrap">
        <p>Décodage glouton, 40 jetons max · consigne : « Describe this image in one short sentence. » · le juge lit p(1..4) du prochain jeton et renvoie son espérance.</p>
        <p>Les légendes générées peuvent halluciner des objets ou inférer un genre ou un âge à partir de l’apparence : à relire avant toute réutilisation. Images Flickr8k : recherche non commerciale uniquement.</p>
      </div></footer>
    </>
  )
}
