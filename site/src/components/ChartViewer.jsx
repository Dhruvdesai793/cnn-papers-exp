import React from 'react';
import { ResponsiveContainer, LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend } from 'recharts';

export default function ChartViewer({ data, keys, title, yUnit = "%" }) {
  const colors = ['#ffb000', '#33ff33', '#ff5555', '#33b5e5'];

  return (
    <div className="panel">
      <div className="panel-header">Training & Validation Performance Trajectories — {title}</div>
      <div style={{ width: '100%', height: 320, fontFamily: 'var(--font-mono)' }}>
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data} margin={{ top: 10, right: 30, left: 0, bottom: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="var(--border-color)" opacity={0.6} />
            <XAxis dataKey="epoch" stroke="var(--text-muted)" tick={{ fill: 'var(--text-muted)', fontSize: 12 }} label={{ value: 'Epoch', position: 'insideBottomRight', offset: -5, fill: 'var(--text-muted)' }} />
            <YAxis stroke="var(--text-muted)" tick={{ fill: 'var(--text-muted)', fontSize: 12 }} unit={yUnit} />
            <Tooltip
              contentStyle={{
                backgroundColor: 'var(--panel-bg)',
                borderColor: 'var(--border-color)',
                borderRadius: 0,
                color: 'var(--text-main)',
                fontFamily: 'var(--font-mono)',
                fontSize: 12
              }}
            />
            <Legend wrapperStyle={{ fontFamily: 'var(--font-mono)', fontSize: 12, paddingTop: 10 }} />
            {keys.map((key, idx) => (
              <Line
                key={key}
                type="monotone"
                dataKey={key}
                stroke={colors[idx % colors.length]}
                strokeWidth={2}
                dot={{ r: 3, fill: colors[idx % colors.length] }}
                activeDot={{ r: 5 }}
              />
            ))}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
