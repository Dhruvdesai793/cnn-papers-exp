import React from 'react';
import { useParams, Link } from 'react-router-dom';
import { PAPERS_DATA } from '../data/papersData';
import ChartViewer from '../components/ChartViewer';
import MetricTable from '../components/MetricTable';

export default function PaperDetailPage() {
  const { id } = useParams();
  const currentIndex = PAPERS_DATA.findIndex((p) => p.id === id);
  const paper = PAPERS_DATA[currentIndex];

  if (!paper) {
    return (
      <div className="panel">
        <h2>Paper Not Found</h2>
        <p style={{ margin: '1rem 0' }}>The requested paper identifier could not be found.</p>
        <Link to="/" className="cli-btn">[ Return to Overview Matrix ]</Link>
      </div>
    );
  }

  const prevPaper = currentIndex > 0 ? PAPERS_DATA[currentIndex - 1] : null;
  const nextPaper = currentIndex < PAPERS_DATA.length - 1 ? PAPERS_DATA[currentIndex + 1] : null;

  const isSegmentation = ['06-unet', '07-unet-plusplus', '08-deeplabv3plus'].includes(paper.id);

  const columns = [
    { key: 'name', label: 'Experiment Variant' },
    ...(isSegmentation
      ? [
          { key: 'valMiou', label: 'Val mIoU (%)', format: (val) => `${val}%` },
          { key: 'valDice', label: 'Val Dice (%)', format: (val) => val ? `${val}%` : 'N/A' }
        ]
      : [
          { key: 'valAcc', label: 'Val Acc (%)', format: (val) => `${val}%` },
          { key: 'trainAcc', label: 'Train Acc (%)', format: (val) => `${val}%` }
        ]),
    { key: 'valLoss', label: 'Val Loss' }
  ];

  const chartKeys = paper.ablations.map((a) => a.name);

  return (
    <div>
      <div className="panel">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '0.5rem', marginBottom: '1rem' }}>
          <div>
            <span className="tag tag-green">{paper.title}</span>
            <span className="tag">{paper.year}</span>
            <span className="tag">{paper.dataset}</span>
          </div>
          <Link to="/" className="cli-btn">[ Back to All Papers ]</Link>
        </div>

        <h1 style={{ border: 'none', padding: 0, marginBottom: '0.4rem' }}>{paper.title}</h1>
        <div style={{ color: 'var(--text-muted)', fontSize: '0.95rem', marginBottom: '1.25rem' }}>
          "{paper.paperTitle}" — {paper.authors}
        </div>

        <div className="grid-2" style={{ borderTop: '1px dashed var(--border-color)', paddingTop: '1rem' }}>
          <div>
            <h3 style={{ fontSize: '1.05rem', color: 'var(--accent-color)', marginBottom: '0.4rem' }}>
              What is {paper.title}?
            </h3>
            <p style={{ fontSize: '0.98rem', lineHeight: '1.65' }}>{paper.summary}</p>
          </div>
          <div>
            <h3 style={{ fontSize: '1.05rem', color: 'var(--accent-green)', marginBottom: '0.4rem' }}>
              The Big Breakthrough
            </h3>
            <p style={{ fontSize: '0.98rem', lineHeight: '1.65' }}>{paper.breakthrough}</p>
          </div>
        </div>

        <div style={{ marginTop: '1.25rem', padding: '0.85rem', backgroundColor: 'rgba(0, 0, 0, 0.15)', border: '1px solid var(--border-color)' }}>
          <div style={{ fontFamily: 'var(--font-display)', fontWeight: 'bold', fontSize: '0.9rem', color: 'var(--accent-color)', marginBottom: '0.4rem' }}>
            Hardware Specs & Training Profile (RTX 5050 GPU)
          </div>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '1.5rem', fontSize: '0.9rem', fontFamily: 'var(--font-mono)' }}>
            <div>Parameters: <strong>{paper.params}</strong></div>
            <div>FLOPs: <strong>{paper.flops}</strong></div>
            <div>Peak VRAM: <strong>{paper.vram}</strong></div>
            <div>Time per Exp: <strong>{paper.trainTime}</strong></div>
          </div>
        </div>
      </div>

      <ChartViewer
        data={paper.epochsData}
        keys={chartKeys}
        title={`${paper.title} Epoch Trajectories`}
        yUnit={isSegmentation ? "% mIoU" : "% Acc"}
      />

      <MetricTable
        data={paper.ablations}
        columns={columns}
        title={`${paper.title} Component Swap Ablation Benchmark`}
      />

      <div className="panel">
        <div className="panel-header">Personal Lab Notes & Reflections</div>

        <div style={{ marginBottom: '1.25rem' }}>
          <h3 style={{ color: 'var(--accent-color)', fontSize: '1.05rem', marginBottom: '0.3rem' }}>
            1. What Confused Me at First
          </h3>
          <p style={{ fontSize: '1rem', lineHeight: '1.7' }}>{paper.reflections.confused}</p>
        </div>

        <div style={{ marginBottom: '1.25rem' }}>
          <h3 style={{ color: 'var(--accent-green)', fontSize: '1.05rem', marginBottom: '0.3rem' }}>
            2. What Surprised Me in the Data
          </h3>
          <p style={{ fontSize: '1rem', lineHeight: '1.7' }}>{paper.reflections.surprised}</p>
        </div>

        <div>
          <h3 style={{ color: 'var(--accent-red)', fontSize: '1.05rem', marginBottom: '0.3rem' }}>
            3. Open Question I'm Still Figuring Out
          </h3>
          <p style={{ fontSize: '1rem', lineHeight: '1.7', fontStyle: 'italic' }}>"{paper.reflections.openQuestion}"</p>
        </div>
      </div>

      {/* Progression Navigation Footer */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginTop: '1.5rem', flexWrap: 'wrap', gap: '0.75rem' }}>
        {prevPaper ? (
          <Link to={`/paper/${prevPaper.id}`} className="cli-btn">
            &lt; Previous: {prevPaper.title}
          </Link>
        ) : <div />}

        <Link to="/" className="cli-btn">
          [ Return to Overview Matrix ]
        </Link>

        {nextPaper ? (
          <Link to={`/paper/${nextPaper.id}`} className="cli-btn">
            Next: {nextPaper.title} &gt;
          </Link>
        ) : <div />}
      </div>
    </div>
  );
}
