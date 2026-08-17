import React from 'react';
import { Link } from 'react-router-dom';
import { PAPERS_DATA } from '../data/papersData';

export default function OpenQuestionsPage() {
  return (
    <div>
      <div className="panel">
        <div className="panel-header">Unresolved Questions & Conceptual Mysteries</div>
        <p style={{ marginBottom: '1.25rem', fontSize: '1.05rem', lineHeight: '1.7' }}>
          Research isn't about having all the answers immediately. As I built and experimented with these 8 architectures from scratch, several puzzling questions emerged.
          Here is my running log of open questions across each paper.
        </p>

        {PAPERS_DATA.map((paper) => (
          <div
            key={paper.id}
            style={{
              border: '1px solid var(--border-color)',
              padding: '1.1rem',
              marginBottom: '1.25rem',
              backgroundColor: 'rgba(0, 0, 0, 0.08)'
            }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.6rem', flexWrap: 'wrap', gap: '0.5rem' }}>
              <Link to={`/paper/${paper.id}`} style={{ fontWeight: 'bold', fontSize: '1.15rem', color: 'var(--accent-color)' }}>
                {paper.title} ({paper.year})
              </Link>
              <span className="tag">{paper.dataset}</span>
            </div>

            <div style={{ marginBottom: '0.75rem', padding: '0.75rem', borderLeft: '3px solid var(--accent-red)', backgroundColor: 'rgba(239,68,68,0.06)' }}>
              <strong style={{ color: 'var(--accent-red)', display: 'block', marginBottom: '0.25rem', fontSize: '0.88rem', fontFamily: 'var(--font-display)' }}>
                OPEN QUESTION:
              </strong>
              <div style={{ fontSize: '1rem', lineHeight: '1.6', fontStyle: 'italic' }}>
                "{paper.reflections.openQuestion}"
              </div>
            </div>

            <div style={{ fontSize: '0.92rem', lineHeight: '1.6', color: 'var(--text-muted)' }}>
              <strong style={{ color: 'var(--text-main)' }}>Context from Lab Notes:</strong> {paper.reflections.confused}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
