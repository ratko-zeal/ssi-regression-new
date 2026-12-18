import js from '@eslint/js';
import tseslint from 'typescript-eslint';
import reactHooks from 'eslint-plugin-react-hooks';
import globals from 'globals';

export default tseslint.config(
  { ignores: ['site/dist', 'node_modules', '.wrangler', '.venv', 'streamlit_app', 'outputs'] },
  js.configs.recommended,
  ...tseslint.configs.recommended,
  {
    files: ['site/src/**/*.{ts,tsx}'],
    languageOptions: { globals: globals.browser },
    plugins: { 'react-hooks': reactHooks },
    rules: reactHooks.configs.recommended.rules,
  },
  {
    files: ['api/**/*.ts', 'vite.config.ts', 'eslint.config.js', 'site/src/test/**', 'site/src/**/*.test.ts'],
    languageOptions: { globals: { ...globals.node, ...globals.worker } },
  },
);
