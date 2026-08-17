import React from 'react';
import { Link } from 'react-router-dom';
import { PAPERS_DATA } from '../data/papersData';

export default function LandingPage() {
  return (
    <div>
      <div className="panel">
        <div className="panel-header">Research Notebook Overview & Benchmark Matrix</div>
        <p style={{ marginBottom: '1rem', lineHeight: '1.7' }}>
          This is my personal lab notebook documenting from-scratch PyTorch implementations of 8 seminal CNN architectures.
          Instead of relying on pre-packaged <code style={{ color: 'var(--accent-color)' }}>torchvision.models</code>, I built each architecture directly from the paper's original structural specification and ran targeted ablation experiments on a single <strong>NVIDIA RTX 5050 GPU (8GB VRAM)</strong>.
          Every experiment swaps exactly one component at a time (activation, pooling, depth, residual skips, cardinality, or dilation rates) to isolate what actually drives performance.
        </p>

        <div className="grid-2" style={{ marginBottom: '1.5rem' }}>
          <div style={{ border: '1px solid var(--border-color)', padding: '0.85rem' }}>
            <div style={{ fontWeight: 'bold', color: 'var(--accent-color)', marginBottom: '0.4rem' }}>
              Hardware & Environment Constraints
            </div>
            <div>GPU: NVIDIA RTX 5050 (Single GPU, ~8GB VRAM)</div>
            <div>Resolution Strategy: Scaled per paper (32x32 to 216x216)</div>
            <div>Training Budget: ~1 to 20 minutes per 15-epoch experiment</div>
          </div>
          <div style={{ border: '1px solid var(--border-color)', padding: '0.85rem' }}>
            <div style={{ fontWeight: 'bold', color: 'var(--accent-color)', marginBottom: '0.4rem' }}>
              Experimental Methodology
            </div>
            <div>Total Architectures Built: 8</div>
            <div>Systematic Ablations Conducted: 24 Controlled Runs</div>
            <div>Datasets Used: MNIST, CIFAR-10, CIFAR-100, Oxford Pet, VOC 2012</div>
          </div>
        </div>

        <table>
          <thead>
            <tr>
              <th>Paper / Model</th>
              <th>Year & Authors</th>
              <th>Selected Dataset</th>
              <th>Parameters</th>
              <th>FLOPs</th>
              <th>VRAM & Runtime</th>
              <th>Core Empirical Takeaway</th>
            </tr>
          </thead>
          <tbody>
            {PAPERS_DATA.map((paper) => (
              <tr key={paper.id}>
                <td>
                  <Link to={`/paper/${paper.id}`} style={{ fontWeight: 'bold', color: 'var(--accent-color)' }}>
                    {paper.title}
                  </Link>
                  <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>[{paper.id}]</div>
                </td>
                <td style={{ fontSize: '0.85rem' }}>
                  <div style={{ fontWeight: '600' }}>{paper.paperTitle}</div>
                  <div style={{ color: 'var(--text-muted)' }}>{paper.authors} ({paper.year})</div>
                </td>
                <td><span className="tag">{paper.dataset}</span></td>
                <td>{paper.params}</td>
                <td>{paper.flops}</td>
                <td style={{ fontSize: '0.8rem' }}>{paper.vram}<br/>{paper.trainTime}</td>
                <td style={{ fontSize: '0.85rem', lineHeight: '1.5' }}>{paper.oneLiner}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
