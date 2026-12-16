import { useId, useState } from 'react'
import { Area, AreaChart, CartesianGrid, Cell, Pie, PieChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Activity, ChartPie } from 'lucide-react'
import type { Visibility } from '../api'
import { categories, number, PanelTitle, State, time } from './common'

const tooltipStyle = { backgroundColor: '#151f32', border: '1px solid #293852', borderRadius: '10px', fontSize: '12px' }

export function VisibilityChart({ values, description }: { values: Visibility[]; description: string }) {
  const gradientId = useId()
  const [mode, setMode] = useState<'peak' | 'mean'>('peak')
  const label = mode === 'peak' ? 'Pic' : 'Moyenne'
  return <section className="panel chart-panel"><PanelTitle title="Véhicules visibles" subtitle={description}
    aside={values.length > 0 && <div className="segmented" aria-label="Mesure de visibilité">
      <button type="button" aria-pressed={mode === 'peak'} onClick={() => setMode('peak')}>Pic</button>
      <button type="button" aria-pressed={mode === 'mean'} onClick={() => setMode('mean')}>Moyenne</button>
    </div>} />
    {values.length > 0 ? <div className="visibility-chart" role="group" aria-label="Véhicules visibles par seconde">
      <ResponsiveContainer width="100%" height="100%">
        <AreaChart data={values} margin={{ top: 12, right: 12, bottom: 0, left: -17 }}>
          <defs><linearGradient id={gradientId} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#407bff" stopOpacity={0.35} />
            <stop offset="100%" stopColor="#407bff" stopOpacity={0.025} />
          </linearGradient></defs>
          <CartesianGrid stroke="#243049" strokeDasharray="3 5" vertical={false} />
          <XAxis dataKey="second" tickFormatter={value => time(Number(value))} axisLine={false} tickLine={false} minTickGap={26} tick={{ fill: '#91a1ba', fontSize: 11 }} />
          <YAxis allowDecimals={mode === 'mean'} domain={[0, 'auto']} axisLine={false} tickLine={false} tick={{ fill: '#91a1ba', fontSize: 11 }} />
          <Tooltip contentStyle={tooltipStyle} labelStyle={{ color: '#9cacc3' }} itemStyle={{ color: '#e5efff' }} labelFormatter={value => time(Number(value))}
            formatter={value => [number(Number(value)), label]} />
          <Area type="monotone" dataKey={mode} stroke="#5688ff" strokeWidth={2.5}
            fill={`url(#${gradientId})`} dot={values.length === 1} activeDot={{ r: 5, stroke: '#b6d5ff' }} isAnimationActive={false} />
        </AreaChart>
      </ResponsiveContainer>
    </div> : <State icon={Activity} title="Aucune série disponible" text="Une analyse avec YOLO alimente ce graphique." />}
  </section>
}

export function CategoryChart({ counts, subtitle = 'Observations cumulées sur les images analysées' }: {
  counts: Record<string, number>; subtitle?: string
}) {
  const rows = categories.map(category => ({ ...category, value: counts[category.name] ?? 0 }))
  const total = rows.reduce((sum, row) => sum + row.value, 0)
  const [highlight, setHighlight] = useState<string | null>(null)
  const current = rows.find(row => row.name === highlight)
  return <section className="panel chart-panel"><PanelTitle title="Catégories de véhicules" subtitle={subtitle} />
    <div className="category-chart">
      <div className="donut" aria-label={`${total} observations`}>
        {total > 0 ? <ResponsiveContainer width="100%" height="100%">
          <PieChart><Pie data={rows.filter(row => row.value > 0)} dataKey="value" nameKey="label"
            innerRadius="74%" outerRadius="94%" paddingAngle={3} stroke="none" startAngle={90} endAngle={-270}
            isAnimationActive={false} onMouseLeave={() => setHighlight(null)} onMouseEnter={row => setHighlight(row.name ?? null)}>
            {rows.filter(row => row.value > 0).map(row => <Cell key={row.name} fill={row.color} opacity={!highlight || highlight === row.name ? 1 : 0.35} />)}
          </Pie></PieChart>
        </ResponsiveContainer> : <div className="donut-placeholder" />}
        <div className="donut-center">{total > 0 ? <><strong>{number(current?.value ?? total)}</strong><span>{current?.label ?? 'Observations'}</span></> : <ChartPie size={28} />}</div>
      </div>
      <div className="legend">{rows.map(row => <button key={row.name} type="button" disabled={!total}
        aria-pressed={highlight === row.name} onClick={() => setHighlight(highlight === row.name ? null : row.name)}>
        <i style={{ background: row.color }} /><span>{row.label}</span><strong>{total ? number(row.value) : '—'}</strong>
      </button>)}</div>
    </div>
  </section>
}
