import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// The console speaks only to the np-core API. The proxy target is configurable so a
// deployment can point at a remote service without a rebuild.
const API_TARGET = process.env.NP_API_URL ?? 'http://127.0.0.1:8010'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5180,
    proxy: {
      '/api': {
        target: API_TARGET,
        changeOrigin: true,
      },
    },
  },
  build: {
    outDir: 'dist',
    sourcemap: true,
  },
})
