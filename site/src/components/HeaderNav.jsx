import React from 'react';
import { Link, useLocation } from 'react-router-dom';

export default function HeaderNav({ theme, toggleTheme }) {
  const location = useLocation();

  const navItems = [
    { path: '/', label: 'Paper Matrix' },
    { path: '/paper/01-lenet5', label: '01 LeNet-5' },
    { path: '/paper/02-alexnet', label: '02 AlexNet' },
    { path: '/paper/03-vggnet', label: '03 VGGNet' },
    { path: '/paper/04-resnet', label: '04 ResNet' },
    { path: '/paper/05-resnext', label: '05 ResNeXt' },
    { path: '/paper/06-unet', label: '06 U-Net' },
    { path: '/paper/07-unet-plusplus', label: '07 U-Net++' },
    { path: '/paper/08-deeplabv3plus', label: '08 DeepLabv3+' },
    { path: '/open-questions', label: 'Unresolved Questions' }
  ];

  const githubUrl = "https://github.com/Dhruvdesai793/cnn-papers-exp";

  return (
    <header className="panel" style={{ marginBottom: '1.5rem' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.75rem', flexWrap: 'wrap', gap: '0.5rem' }}>
        <div>
          <span style={{ fontWeight: 'bold', fontSize: '1.1rem', color: 'var(--accent-color)', fontFamily: 'var(--font-display)' }}>
            CNN Architecture Deep-Dive
          </span>
          <span style={{ color: 'var(--text-muted)', marginLeft: '0.5rem', fontSize: '0.85rem' }}>
            From-Scratch PyTorch Implementations & Ablations (NVIDIA RTX 5050)
          </span>
        </div>
        <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap' }}>
          <a
            href={githubUrl}
            target="_blank"
            rel="noopener noreferrer"
            className="cli-btn"
            style={{ borderColor: 'var(--accent-color)', fontWeight: 'bold' }}
          >
            [ ★ Star on GitHub ]
          </a>
          <button onClick={toggleTheme} className="cli-btn">
            [ Theme: {theme === 'dark' ? 'Dark' : 'Light'} ]
          </button>
        </div>
      </div>
      <nav style={{ display: 'flex', flexWrap: 'wrap', gap: '0.4rem', borderTop: '1px solid var(--border-color)', paddingTop: '0.5rem' }}>
        {navItems.map((item) => {
          const isActive = location.pathname === item.path;
          return (
            <Link
              key={item.path}
              to={item.path}
              className="cli-btn"
              style={{
                backgroundColor: isActive ? 'var(--accent-color)' : 'transparent',
                color: isActive ? 'var(--bg-color)' : 'var(--accent-color)',
                fontWeight: isActive ? 'bold' : 'normal'
              }}
            >
              [ {item.label} ]
            </Link>
          );
        })}
      </nav>
    </header>
  );
}
