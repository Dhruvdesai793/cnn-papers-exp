import React from 'react';
import { Link } from 'react-router-dom';
import { PAPERS_DATA } from '../data/papersData';

export default function OpenQuestionsPage() {
  return (
    <div>
      <div className="panel">
        <div className="panel-header">Unresolved Questions & Conceptual Mysteries</div>
        <p style={{ marginBottom: '1.25rem', lineHeight: '1.7' }}>
          While implementing these 8 architectures from scratch and running ablation sweeps, several conceptual gaps and theoretical mysteries emerged that aren't fully answered by textbook explanations.
          Below is my raw running log of open questions across all 8 papers.
        </p>

        {PAPERS_DATA.map((paper) => (
          <div
            key={paper.id}
            style={{
              border: '1px solid var(--border-color)',
              padding: '1.1rem',
              marginBottom: '1.25rem',
              backgroundColor: 'rgba(0, 0, 0, 0.1)'
            }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.6rem', flexWrap: 'wrap', gap: '0.5rem' }}>
              <Link to={`/paper/${paper.id}`} style={{ fontWeight: 'bold', fontSize: '1.1rem', color: 'var(--accent-color)' }}>
                {paper.title} ({paper.year}) — {paper.paperTitle}
              </Link>
              <span className="tag">{paper.dataset}</span>
            </div>

            <div style={{ marginBottom: '0.75rem', padding: '0.6rem', borderLeft: '3px solid var(--accent-red)', backgroundColor: 'rgba(255,85,85,0.05)' }}>
              <strong style={{ color: 'var(--accent-red)', display: 'block', marginBottom: '0.2rem', fontSize: '0.85rem' }}>
                OPEN QUESTION / THEORETICAL PUZZLE:
              </strong>
              <div style={{ fontSize: '0.95rem', lineHeight: '1.6', fontStyle: 'italic' }}>
                "{paper.reflections.openQuestion}"
              </div>
            </div>

            <div style={{ fontSize: '0.85rem', lineHeight: '1.6', color: 'var(--text-muted)' }}>
              <strong style={{ color: 'var(--text-main)' }}>Context from Lab Notes:</strong> {paper.reflections.confused}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
