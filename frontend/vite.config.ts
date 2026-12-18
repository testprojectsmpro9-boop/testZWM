import react from '@vitejs/plugin-react';
import { defineConfig } from 'vite';
import { fileURLToPath, URL } from 'node:url';

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  resolve: {
    alias: {
      '@': fileURLToPath(new URL('./src', import.meta.url)),
    },
  },
  server: {
    port: 5173,
    // Besides localhost, only Microsoft Dev Tunnels host names may reach the dev server.
    allowedHosts: ['.devtunnels.ms'],
    proxy: {
      // Same-origin API: the browser calls /api on the dev server (or tunnel URL) and only
      // the dev server talks to the backend. 127.0.0.1, not localhost: on Windows localhost
      // may resolve to ::1 while uvicorn listens on 127.0.0.1.
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
      },
    },
  },
});
