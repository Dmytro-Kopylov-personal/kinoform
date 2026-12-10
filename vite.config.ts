import { defineConfig } from 'vite';

export default defineConfig({
  base: './',
  worker: {
    format: 'es',
  },
  server: {
    port: 5173,
    headers: {
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'require-corp',
    },
  },
  preview: {
    headers: {
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'require-corp',
    },
  },
  optimizeDeps: {
    exclude: ['onnxruntime-web'],
  },
  build: {
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (id.includes('node_modules/onnxruntime-web')) return 'ort-web';
          if (id.includes('/src/story/')) return 'story-monograph';
          if (id.includes('/src/lab0/')) return 'lab0-reference';
          if (id.includes('/src/gpu/') || id.includes('/src/shaders/') || id.includes('/src/media/')) {
            return 'gpu-engine';
          }
          if (id.includes('/src/ui/') || id.includes('/src/graph/') || id.includes('/src/labs/')) {
            return 'workbench-ui';
          }
          return undefined;
        },
      },
    },
  },
  assetsInclude: ['**/*.wgsl', '**/*.onnx'],
});
