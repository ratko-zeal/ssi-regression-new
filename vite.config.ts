import { defineConfig } from 'vitest/config';
import react from '@vitejs/plugin-react';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('.', import.meta.url));

export default defineConfig({
  root: 'site',
  publicDir: 'public',
  plugins: [react()],
  server: {
    // The logos are read from the live app's folder (read only), not copied.
    fs: { allow: [root] },
    proxy: { '/api': 'http://127.0.0.1:8787' },
  },
  build: {
    outDir: 'dist',
    emptyOutDir: true,
    chunkSizeWarningLimit: 4000,
  },
  test: {
    root,
    include: ['site/src/**/*.test.ts', 'api/**/*.test.ts'],
  },
});
