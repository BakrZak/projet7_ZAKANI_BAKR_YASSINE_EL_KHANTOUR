// Résumé de la méthode, repris des sections 1, 2 et 8 du notebook.
const MODELS = [
  ['Éditeur', 'Alibaba Qwen (2024)', 'Hugging Face (2025)'],
  ['Paramètres', '≈ 2,2 B', '≈ 0,5 B'],
  ['Encodeur visuel', 'ViT ≈ 675 M, résolution dynamique', 'SigLIP base 93 M + pixel shuffle'],
  ['Modèle de langue', 'Qwen2-1.5B', 'SmolLM2-360M'],
  ['Jetons visuels / image', '≈ 256 (max 448²)', '64 (sans tuiles)'],
  ['Licence', 'Apache 2.0', 'Apache 2.0'],
]
const QUANT = [
  ['fp16', 'FP16', 'référence', '2 octets', 'flottants demi-précision'],
  ['int8', 'INT8', 'LLM.int8() (Dettmers et al., 2022)', '1 octet', 'les outliers d’activation restent en FP16'],
  ['nf4', 'NF4', 'QLoRA (Dettmers et al., 2023)', '≈ 0,5 octet', '4 bits NormalFloat + double quantification'],
]

export default function Method() {
  return (
    <section className="meth">
      <style>{`
        .meth-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:36px}
        @media(max-width:860px){.meth-grid{grid-template-columns:minmax(0,1fr)}}
        .meth p,.meth li{max-width:68ch}
        .formula{font-size:20px;padding:16px 18px;background:var(--panel);border-left:4px solid var(--red);margin:10px 0;overflow-x:auto;white-space:nowrap}
        .meth ol{padding-left:20px}.meth li{margin-bottom:6px}
      `}</style>
      <h2>Ce que l’interface mesure</h2>
      <p className="lede">Trois questions : un VLM de 0,5 B légende-t-il presque aussi bien qu’un VLM de 2 B ? Que coûte et que rapporte la quantification ? Un petit VLM peut-il noter une légende comme un expert humain ?</p>

      <div className="meth-grid">
        <div>
          <h3>Les deux modèles</h3>
          <div className="scroll"><table>
            <thead><tr><th /><th>Qwen2-VL-2B-Instruct</th><th>SmolVLM-500M-Instruct</th></tr></thead>
            <tbody>{MODELS.map(([k, a, b]) => <tr key={k}><td>{k}</td><td>{a}</td><td>{b}</td></tr>)}</tbody>
          </table></div>
        </div>
        <div>
          <h3>Quantification (bitsandbytes)</h3>
          <div className="scroll"><table>
            <thead><tr><th>Précision</th><th>Méthode</th><th>Par poids</th><th>Principe</th></tr></thead>
            <tbody>{QUANT.map(([p, l, m, o, d]) => <tr key={p}><td className={`p-${p}`}><span className="dot" /><b>{l}</b></td><td>{m}</td><td>{o}</td><td>{d}</td></tr>)}</tbody>
          </table></div>
          <p className="small">Les calculs restent en FP16. Activations et cache KV ne sont pas quantifiés : d’où la mesure du pic de VRAM réel.</p>
        </div>
      </div>

      <div className="meth-grid" style={{ marginTop: 28 }}>
        <div>
          <h3>Score continu du VLM-juge</h3>
          <p>Au lieu de lire le chiffre généré, on lit la probabilité du prochain jeton sur « 1 », « 2 », « 3 », « 4 » et on prend l’espérance :</p>
          <div className="formula">s = Σ<sub>k=1..4</sub> k · p(k) / Σ<sub>j</sub> p(j)</div>
          <p>Une seule passe avant, pas de génération. La masse Σ p(j) sert de diagnostic : faible, elle signale que le modèle ne respecte pas le format demandé.</p>
          <p className="small">Échelle de Flickr8k-Expert (Hodosh et al., 2013) : 1 sans rapport · 2 aspects mineurs · 3 presque juste · 4 sans erreur. Références : CLIPScore (Hessel et al., 2021, τc publié ≈ 0,51) et accord inter-experts.</p>
        </div>
        <div>
          <h3>Limites à garder en tête</h3>
          <ol>
            <li><b>Hallucinations</b> : un VLM peut décrire des objets absents ; relire avant de réutiliser les légendes (par exemple pour entraîner une LoRA).</li>
            <li><b>Biais</b> : Flickr8k surreprésente certaines scènes ; les modèles infèrent genre et âge depuis l’apparence.</li>
            <li><b>VLM-juge</b> : un τc modéré permet de classer des systèmes en moyenne, pas de noter une légende isolée.</li>
            <li><b>Vie privée</b> : ne pas utiliser l’outil pour identifier des personnes.</li>
            <li><b>Coût</b> : la quantification réduit la mémoire mais pas toujours le temps (INT8 est plus lent).</li>
            <li><b>Extension LoRA (notebook 03)</b> : l’adaptateur LoRA apprend surtout le style des légendes Flickr8k ; il hérite de leurs biais et de leur licence non commerciale, et peut dégrader le VLM-juge (oubli).</li>
          </ol>
        </div>
      </div>
    </section>
  )
}
