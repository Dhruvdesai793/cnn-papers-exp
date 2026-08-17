import React from 'react';
import { Link } from 'react-router-dom';
import { PAPERS_DATA } from '../data/papersData';

export default function LandingPage() {
  const githubUrl = "https://github.com/Dhruvdesai793/cnn-papers-exp";

  return (
    <div>
      <div className="panel">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '0.5rem', marginBottom: '0.75rem' }}>
          <div className="panel-header" style={{ marginBottom: 0, borderBottom: 'none' }}>
            Research Notebook & Architecture Progression
          </div>
          <a
            href={githubUrl}
            target="_blank"
            rel="noopener noreferrer"
            className="cli-btn"
            style={{ fontWeight: 'bold', borderColor: 'var(--accent-color)' }}
          >
            [ ★ Star Repo on GitHub ]
          </a>
        </div>

        <p style={{ marginBottom: '1rem', fontSize: '1.05rem', lineHeight: '1.7', borderTop: '1px dashed var(--border-color)', paddingTop: '0.75rem' }}>
          Welcome to my hands-on CNN lab notebook. I implemented 8 seminal Computer Vision architectures from scratch in PyTorch — from the 1998 LeNet-5 baseline to modern DeepLabv3+. 
          Instead of using textbook definitions, I ran targeted ablation experiments on an <strong>NVIDIA RTX 5050 GPU</strong>, swapping one component at a time (activations, pooling, residual skips, cardinality, or dilation rates) to observe directly what breaks and what improves performance.
        </p>

        <div className="grid-2" style={{ marginBottom: '1.5rem', marginTop: '1.25rem' }}>
          <div style={{ border: '1px solid var(--border-color)', padding: '0.85rem' }}>
            <div style={{ fontWeight: 'bold', color: 'var(--accent-color)', marginBottom: '0.3rem', fontFamily: 'var(--font-display)' }}>
              Hardware & Benchmark Setup
            </div>
            <div style={{ fontSize: '0.9rem', lineHeight: '1.6' }}>
              Single NVIDIA RTX 5050 GPU (8GB VRAM)<br />
              Image resolutions chosen to balance real receptive fields without exploding compute.<br />
              Training time: ~1 to 20 minutes per 15-epoch experiment.
            </div>
          </div>
          <div style={{ border: '1px solid var(--border-color)', padding: '0.85rem' }}>
            <div style={{ fontWeight: 'bold', color: 'var(--accent-green)', marginBottom: '0.3rem', fontFamily: 'var(--font-display)' }}>
              Open Source Repository
            </div>
            <div style={{ fontSize: '0.9rem', lineHeight: '1.6' }}>
              Explore source code, models, and experiments on GitHub: <br />
              <a href={githubUrl} target="_blank" rel="noopener noreferrer" style={{ fontWeight: 'bold' }}>
                github.com/Dhruvdesai793/cnn-papers-exp
              </a>
            </div>
          </div>
        </div>

        <h2 style={{ marginBottom: '0.75rem' }}>The 8 Architecture Milestones</h2>
        <table>
          <thead>
            <tr>
              <th>Model</th>
              <th>Year</th>
              <th>Dataset</th>
              <th>Params</th>
              <th>Key Innovation</th>
              <th>Action</th>
            </tr>
          </thead>
          <tbody>
            {PAPERS_DATA.map((paper) => (
              <tr key={paper.id}>
                <td>
                  <Link to={`/paper/${paper.id}`} style={{ fontWeight: 'bold', color: 'var(--accent-color)' }}>
                    {paper.title}
                  </Link>
                  <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>{paper.authors}</div>
                </td>
                <td>{paper.year}</td>
                <td><span className="tag">{paper.dataset}</span></td>
                <td>{paper.params}</td>
                <td style={{ fontSize: '0.9rem', lineHeight: '1.5' }}>{paper.oneLiner}</td>
                <td>
                  <Link to={`/paper/${paper.id}`} className="cli-btn" style={{ fontSize: '0.78rem' }}>
                    Read Notes &gt;
                  </Link>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
