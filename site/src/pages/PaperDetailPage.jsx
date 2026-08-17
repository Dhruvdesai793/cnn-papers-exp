import React from 'react';
import { useParams, Link } from 'react-router-dom';
import { PAPERS_DATA } from '../data/papersData';
import ChartViewer from '../components/ChartViewer';
import MetricTable from '../components/MetricTable';

export default function PaperDetailPage() {
  const { id } = useParams();
  const paper = PAPERS_DATA.find((p) => p.id === id);

  if (!paper) {
    return (
      <div className="panel">
        <h2>Paper Record Not Found [{id}]</h2>
        <p style={{ margin: '1rem 0' }}>The requested paper identifier could not be found in the notebook database.</p>
        <Link to="/" className="cli-btn">[ Return to Paper Matrix ]</Link>
      </div>
    );
  }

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
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: '0.5rem' }}>
          <div>
            <span className="tag tag-green">{paper.title}</span>
            <span className="tag">{paper.year}</span>
            <span className="tag">{paper.dataset}</span>
            <h1 style={{ border: 'none', padding: 0, margin: '0.3rem 0' }}>{paper.title} Implementation & Ablation Study</h1>
            <div style={{ color: 'var(--text-muted)', fontSize: '0.9rem', fontStyle: 'italic' }}>
              "{paper.paperTitle}" — {paper.authors} ({paper.year})
            </div>
          </div>
          <Link to="/" className="cli-btn">[ &lt; Return to Matrix ]</Link>
        </div>

        <div className="grid-2" style={{ marginTop: '1.25rem', paddingTop: '1rem', borderTop: '1px dashed var(--border-color)' }}>
          <div>
            <div style={{ fontWeight: 'bold', color: 'var(--accent-color)', marginBottom: '0.3rem' }}>
              Hardware Benchmark Profile (RTX 5050)
            </div>
            <div>Trainable Parameters: <strong>{paper.params}</strong></div>
            <div>Estimated FLOPs: <strong>{paper.flops}</strong></div>
            <div>Peak VRAM Usage: <strong>{paper.vram}</strong></div>
            <div>Average Training Time: <strong>{paper.trainTime}</strong></div>
          </div>
          <div>
            <div style={{ fontWeight: 'bold', color: 'var(--accent-color)', marginBottom: '0.3rem' }}>
              Architectural Concept & Core Thesis
            </div>
            <div style={{ fontSize: '0.88rem', lineHeight: '1.6' }}>{paper.summary}</div>
          </div>
        </div>

        {paper.mathFormula && (
          <div style={{ marginTop: '1rem', padding: '0.75rem', backgroundColor: 'rgba(0,0,0,0.15)', border: '1px solid var(--border-color)' }}>
            <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)', marginBottom: '0.2rem' }}>MATHEMATICAL FORMULATION</div>
            <code style={{ fontSize: '0.95rem', color: 'var(--accent-green)' }}>{paper.mathFormula}</code>
          </div>
        )}
      </div>

      <ChartViewer
        data={paper.epochsData}
        keys={chartKeys}
        title={`${paper.title} Accuracy & Loss Curves`}
        yUnit={isSegmentation ? "% mIoU" : "% Acc"}
      />

      <MetricTable
        data={paper.ablations}
        columns={columns}
        title={`${paper.title} Component Swap Ablation Benchmark`}
      />

      <div className="panel">
        <div className="panel-header">Personal Lab Notebook & Field Notes</div>

        <div style={{ marginBottom: '1.25rem' }}>
          <h3 style={{ color: 'var(--accent-color)', fontSize: '1rem' }}>
            1. Initial Misconceptions & What Tripped Me Up
          </h3>
          <p style={{ lineHeight: '1.7', marginTop: '0.3rem' }}>{paper.reflections.confused}</p>
        </div>

        <div style={{ marginBottom: '1.25rem' }}>
          <h3 style={{ color: 'var(--accent-green)', fontSize: '1rem' }}>
            2. Surprising Data & Empirical Takeaways
          </h3>
          <p style={{ lineHeight: '1.7', marginTop: '0.3rem' }}>{paper.reflections.surprised}</p>
        </div>

        <div>
          <h3 style={{ color: 'var(--accent-red)', fontSize: '1rem' }}>
            3. Open Questions I Still Don't Fully Get
          </h3>
          <p style={{ lineHeight: '1.7', marginTop: '0.3rem', fontStyle: 'italic' }}>"{paper.reflections.openQuestion}"</p>
        </div>
      </div>
    </div>
  );
}
