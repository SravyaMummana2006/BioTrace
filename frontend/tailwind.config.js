/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        canvas: '#F8F9FA',
        surface: '#FFFFFF',
        panel: '#F1F5F9',
        hover: '#EAEEF4',
        active: '#E0F2FE',
        teal: {
          DEFAULT: '#0F766E',
          hover: '#115E59',
          light: '#CCFBF1',
          border: '#99F6E4',
          accent: '#0D9488',
        },
        success: { DEFAULT: '#16A34A', bg: '#DCFCE7', border: '#86EFAC' },
        alert: { DEFAULT: '#DC2626', bg: '#FEE2E2', border: '#FCA5A5' },
        warning: { DEFAULT: '#D97706', bg: '#FEF3C7', border: '#FCD34D' },
        neutral: { DEFAULT: '#64748B', bg: '#F1F5F9', border: '#CBD5E1' },
        ink: { 900: '#0F172A', 700: '#334155', 500: '#64748B', 400: '#94A3B8' },
        border: { subtle: '#E2E8F0', strong: '#CBD5E1' },
      },
      fontFamily: {
        sans: ['"Segoe UI"', 'system-ui', '-apple-system', 'sans-serif'],
        mono: ['Consolas', '"SF Mono"', 'Menlo', 'monospace'],
      },
      boxShadow: {
        card: '0 1px 2px rgba(15, 23, 42, 0.04)',
      },
    },
  },
  plugins: [],
};
