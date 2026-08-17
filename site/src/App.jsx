import React, { useState, useEffect } from 'react';
import { Routes, Route } from 'react-router-dom';
import HeaderNav from './components/HeaderNav';
import LandingPage from './pages/LandingPage';
import PaperDetailPage from './pages/PaperDetailPage';
import OpenQuestionsPage from './pages/OpenQuestionsPage';

export default function App() {
  const [theme, setTheme] = useState('dark');

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
  }, [theme]);

  const toggleTheme = () => {
    setTheme((prev) => (prev === 'dark' ? 'light' : 'dark'));
  };

  return (
    <div className="container">
      <HeaderNav theme={theme} toggleTheme={toggleTheme} />
      <Routes>
        <Route path="/" element={<LandingPage />} />
        <Route path="/paper/:id" element={<PaperDetailPage />} />
        <Route path="/open-questions" element={<OpenQuestionsPage />} />
        <Route path="*" element={<LandingPage />} />
      </Routes>
      <footer style={{ marginTop: '2rem', textAlign: 'center', color: 'var(--text-muted)', fontSize: '0.8rem', borderTop: '1px solid var(--border-color)', paddingTop: '1rem' }}>
        [ CNN Architecture Deep-Dive — Paper Implementations + Ablation Notebook ] // Single GPU Benchmark (NVIDIA RTX 5050)
      </footer>
    </div>
  );
}
