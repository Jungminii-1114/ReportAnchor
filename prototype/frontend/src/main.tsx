import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import '@fontsource-variable/noto-sans-kr';
import '@fontsource-variable/noto-serif-kr';
import '@fontsource-variable/jetbrains-mono';
import App from './App';
import { BrandIntro } from './BrandIntro';
import './styles.css';

createRoot(document.getElementById('root')!).render(
  <StrictMode><BrandIntro><App /></BrandIntro></StrictMode>,
);
