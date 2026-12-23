import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import { viteSingleFile } from 'vite-plugin-singlefile'

// `npm run dev`        → interface sur :5173, appels /api relayés vers le backend FastAPI (:8000)
// `npm run build`      → frontend/dist, servi directement par le backend
// `npm run build:demo` → un seul fichier HTML autonome, en mode démonstration (données simulées)
export default defineConfig(({ mode }) => ({
  plugins: [react(), ...(mode === 'demo' ? [viteSingleFile()] : [])],
  build: { outDir: mode === 'demo' ? 'dist-demo' : 'dist' },
  server: { proxy: { '/api': 'http://localhost:8000' } },
}))
