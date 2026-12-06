import { defineConfig } from 'vite'

export default defineConfig({
  test: {
    setupFiles: ['./src/test-setup.ts'],
  },
  build: {
    outDir: '../src/evidence_rag/static/workbench',
    assetsDir: 'ui-assets',
    emptyOutDir: true,
  },
  server: {
    proxy: {
      '/ask': 'http://127.0.0.1:8000',
      '/health': 'http://127.0.0.1:8000',
      '/corpus': 'http://127.0.0.1:8000',
    },
  },
})
