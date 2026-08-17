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

  const githubUrl = "https://github.com/Dhruvdesai793/cnn-papers-exp";

  return (
    <div className="container">
      <HeaderNav theme={theme} toggleTheme={toggleTheme} />
      <Routes>
        <Route path="/" element={<LandingPage />} />
        <Route path="/paper/:id" element={<PaperDetailPage />} />
        <Route path="/open-questions" element={<OpenQuestionsPage />} />
        <Route path="*" element={<LandingPage />} />
      </Routes>
      <footer style={{ marginTop: '2.5rem', textAlign: 'center', color: 'var(--text-muted)', fontSize: '0.85rem', borderTop: '1px solid var(--border-color)', paddingTop: '1.25rem' }}>
        <div>CNN Architecture Lab Notebook — From-Scratch PyTorch Implementations</div>
        <div style={{ marginTop: '0.4rem' }}>
          <a
            href={githubUrl}
            target="_blank"
            rel="noopener noreferrer"
            className="cli-btn"
            style={{ fontSize: '0.8rem', display: 'inline-block' }}
          >
            [ ★ Star Dhruvdesai793/cnn-papers-exp on GitHub ]
          </a>
        </div>
      </footer>
    </div>
  );
}
