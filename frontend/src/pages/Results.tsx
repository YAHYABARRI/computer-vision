import { useState } from 'react'
import {
  Activity, ArrowLeftRight, ArrowUpRight, CarFront, ChartNoAxesCombined, ChevronLeft, ChevronRight,
  Clock3, Crosshair, Fingerprint, ListFilter, Play, ScanLine, Search, Video,
} from 'lucide-react'
import { Link } from 'react-router-dom'
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import type { Crossing, Job, PlateResult, Result } from '../api'
import { useResult } from '../api'
import { CategoryChart, VisibilityChart } from '../components/charts'
import { categories, direction, ErrorMessage, Exports, JobPicker, Loading, NoAnalysis, number, PageTitle, PanelTitle, Stat, State, time } from '../components/common'
import { Button } from '../components/ui/button'

type Props = { jobs: Job[]; job?: Job; loading: boolean }
const videoLink = (job: Job, timestamp: number) => `/analysis?job=${job.id}&t=${timestamp}`
const plateStates = { confirmed: 'Confirmée', uncertain: 'Reconnaissance incertaine', unreadable: 'Plaque illisible' }

function PlateTable({ job, plates }: { job: Job; plates: PlateResult[] }) {
  const [page, setPage] = useState(0)
  const pages = Math.max(1, Math.ceil(plates.length / 15))
  const current = Math.min(page, pages - 1)
  return <section className="panel padded">
    <PanelTitle title="Plaques marocaines"
      subtitle={job.options.plate_show_full ? 'Numéros complets autorisés pour cette analyse' : 'Numéros de série masqués'}
      aside={<ScanLine size={19} className="muted" />} />
    {plates.length === 0 ? <State icon={ScanLine} title="Aucune plaque dans les résultats filtrés" /> :
      <><div className="table-wrap"><table>
        <thead><tr><th>Instant</th><th>ID véhicule</th><th>Plaque</th><th>État</th><th>Détection YOLO</th><th>Lecture OCR</th><th>Images concordantes</th><th><span className="sr-only">Lire</span></th></tr></thead>
        <tbody>{plates.slice(current * 15, (current + 1) * 15).map(plate => <tr key={plate.track_id}>
          <td className="mono">{time(plate.timestamp, true)}</td>
          <td><strong className="mono">#{plate.track_id}</strong></td>
          <td>{plate.plate ? <bdi dir="ltr">{plate.plate}</bdi> : '—'}</td>
          <td><span className={`job-status ${plate.status === 'confirmed' ? 'completed' : 'queued'}`}>
            <i />{plateStates[plate.status]}
          </span></td>
          <td>{number(plate.detection_confidence * 100)} %</td>
          <td>{plate.ocr_confidence == null ? '—' : `${number(plate.ocr_confidence * 100)} %`}</td>
          <td>{plate.agreeing_frames}</td>
          <td><Button asChild variant="ghost" size="icon"><Link to={videoLink(job, plate.timestamp)}
            aria-label={`Voir la plaque du véhicule ${plate.track_id} dans la vidéo`}><Play size={15} /></Link></Button></td>
        </tr>)}</tbody>
      </table></div>
      {pages > 1 && <div className="pagination"><span>Page {current + 1} sur {pages}</span>
        <Button variant="outline" size="icon" aria-label="Page précédente des plaques" disabled={!current} onClick={() => setPage(current - 1)}><ChevronLeft size={17} /></Button>
        <Button variant="outline" size="icon" aria-label="Page suivante des plaques" disabled={current === pages - 1} onClick={() => setPage(current + 1)}><ChevronRight size={17} /></Button>
      </div>}</>}
  </section>
}

function EventTimeline({ job, result, events }: { job: Job; result: Result; events: Crossing[] }) {
  const [selected, setSelected] = useState<Crossing>()
  const current = selected && events.includes(selected) ? selected : events[0]
  return <section className="panel padded">
    <PanelTitle title="Franchissements détectés" subtitle="Sélectionnez un repère ou un événement pour retrouver son instant." aside={<ArrowLeftRight size={19} className="muted" />} />
    {job.options.crossing && events.length > 0 ? <>
      <div className="timeline">
        <div className="timeline-track">
          {events.map((event, index) => <button type="button" key={index} className={event === current ? 'selected' : ''}
            style={{ left: `${event.timestamp / result.duration * 100}%` }}
            aria-label={`ID ${event.track_id} à ${time(event.timestamp, true)}`} aria-pressed={event === current}
            title={`ID ${event.track_id} · ${time(event.timestamp, true)}`} onClick={() => setSelected(event)} />)}
        </div>
        <div className="timeline-labels"><span>00:00</span><span>{time(result.duration, true)}</span></div>
      </div>
      {current && <div className="timeline-current"><span className="mono">{time(current.timestamp, true)}</span>
        <div><strong>ID {current.track_id} · {current.category}</strong><small>{direction(current.direction)} · Segment {current.segment}</small></div>
        <Button asChild size="sm" variant="outline"><Link to={videoLink(job, current.timestamp)}><Play size={14} /> Lire l’instant</Link></Button>
      </div>}
      <div className="event-list">{events.map((event, index) => <button type="button" key={index} aria-pressed={event === current}
        onClick={() => setSelected(event)}><span className="mono">{time(event.timestamp, true)}</span>
        <span>ID {event.track_id} · {event.category}</span><span>{direction(event.direction)}</span><ChevronRight size={16} /></button>)}</div>
    </> : <State icon={ArrowLeftRight} title={job.options.crossing ? 'Aucun franchissement' : 'Module de franchissement désactivé'}
      text={job.options.crossing ? 'Aucun événement ne correspond aux filtres ou à la polyligne analysée.' : 'Activez le module et configurez une polyligne dans le studio.'} />}
  </section>
}

function TrackContent({ job, result }: { job: Job; result: Result }) {
  const [id, setId] = useState('')
  const [category, setCategory] = useState('')
  const [from, setFrom] = useState('')
  const [to, setTo] = useState('')
  const [page, setPage] = useState(0)
  const after = from === '' ? -Infinity : Number(from)
  const before = to === '' ? Infinity : Number(to)
  const matches = (trackId: number, type: string) => (!id.trim() || String(trackId) === id.trim().replace(/^#/, '')) &&
    (!category || category === type)
  const tracks = result.tracks.filter(track => after <= before && matches(track.id, track.category) && track.last >= after && track.first <= before)
  const events = result.events.filter(event => matches(event.track_id, event.category) && event.timestamp >= after && event.timestamp <= before)
  const trackCategories = new Map(result.tracks.map(track => [track.id, track.category]))
  const plates = result.plates?.filter(plate => matches(plate.track_id, trackCategories.get(plate.track_id) ?? '') &&
    plate.timestamp >= after && plate.timestamp <= before)
  const pages = Math.max(1, Math.ceil(tracks.length / 15))
  const currentPage = Math.min(page, pages - 1)

  return <>
    <div className="stats-grid three">
      <Stat icon={Fingerprint} tone="violet" label="IDs distincts" value={result.distinct_ids} detail="Sur toute la séquence" />
      <Stat icon={ArrowLeftRight} tone="amber" label="Franchissements" value={result.crossings} detail="Sur la polyligne de référence" index={1} />
      <Stat icon={Clock3} tone="cyan" label="Durée analysée" value={time(result.duration, true)} detail={`${number(result.frames)} images traitées`} index={2} />
    </div>
    <section className="panel padded"><PanelTitle title="Filtres" aside={<ListFilter size={19} className="muted" />} />
      <div className="filters">
        <label className="field"><span>ID du véhicule</span><span className="input-icon"><Search size={16} />
          <input type="search" value={id} placeholder="Par ex. 12" onChange={event => { setId(event.target.value); setPage(0) }} /></span></label>
        <label className="field"><span>Catégorie</span><select value={category} onChange={event => { setCategory(event.target.value); setPage(0) }}>
          <option value="">Toutes les catégories</option>{categories.map(row => <option key={row.name} value={row.name}>{row.label}</option>)}</select></label>
        <label className="field"><span>Début (s)</span><input type="number" min="0" step="0.1" placeholder="0" value={from}
          onChange={event => { setFrom(event.target.value); setPage(0) }} /></label>
        <label className="field"><span>Fin (s)</span><input type="number" min="0" step="0.1" placeholder={String(Math.ceil(result.duration))} value={to}
          onChange={event => { setTo(event.target.value); setPage(0) }} /></label>
        <Button variant="outline" onClick={() => { setId(''); setCategory(''); setFrom(''); setTo(''); setPage(0) }}>Réinitialiser</Button>
      </div>
      {after > before && <ErrorMessage>La fin doit être postérieure ou égale au début.</ErrorMessage>}
    </section>
    {plates && <PlateTable job={job} plates={plates} />}
    <EventTimeline job={job} result={result} events={events} />
    <section className="panel padded">
      <PanelTitle title="Véhicules suivis" subtitle={`${number(tracks.length)} résultat(s) · ${number(result.distinct_ids)} IDs observés`}
        aside={<Crosshair size={19} className="muted" />} />
      {tracks.length === 0 ? <State icon={Crosshair} title={job.options.tracking ? 'Aucun véhicule correspondant' : 'Suivi BoT-SORT désactivé'} /> :
        <><div className="table-wrap"><table>
          <thead><tr><th>ID</th><th>Catégorie</th><th>Première vue</th><th>Dernière vue</th><th>Observations</th><th>Confiance moyenne</th><th><span className="sr-only">Lire</span></th></tr></thead>
          <tbody>{tracks.slice(currentPage * 15, (currentPage + 1) * 15).map(track => <tr key={track.id}>
            <td><strong className="mono">#{track.id}</strong></td>
            <td><span className="category-label"><i style={{ background: categories.find(row => row.name === track.category)?.color }} />{track.category}</span></td>
            <td className="mono">{time(track.first, true)}</td><td className="mono">{time(track.last, true)}</td>
            <td>{number(track.observations)}</td><td>{number(track.confidence * 100)} %</td>
            <td><Button asChild variant="ghost" size="icon"><Link aria-label={`Voir le véhicule ${track.id} dans la vidéo`} to={videoLink(job, track.first)}><Play size={15} /></Link></Button></td>
          </tr>)}</tbody>
        </table></div>
        {pages > 1 && <div className="pagination"><span>Page {currentPage + 1} sur {pages}</span>
          <Button variant="outline" size="icon" aria-label="Page précédente" disabled={currentPage === 0} onClick={() => setPage(currentPage - 1)}><ChevronLeft size={17} /></Button>
          <Button variant="outline" size="icon" aria-label="Page suivante" disabled={currentPage === pages - 1} onClick={() => setPage(currentPage + 1)}><ChevronRight size={17} /></Button>
        </div>}</>}
    </section>
  </>
}

export function Tracking({ jobs, job, loading }: Props) {
  const result = useResult(job)
  return <div className="page-stack">
    <PageTitle title="Suivi & événements" subtitle="Retrouvez les trajectoires, les identifiants et les franchissements."
      action={job && <JobPicker jobs={jobs} job={job} />} />
    {loading || result.loading ? <Loading /> : result.error ? <ErrorMessage>{result.error}</ErrorMessage> :
      job && result.result ? <TrackContent key={job.id} job={job} result={result.result} /> : <NoAnalysis />}
  </div>
}

function CrossingChart({ job, result }: { job: Job; result: Result }) {
  const data = Object.entries(result.directions).map(([name, count]) => ({ name: direction(name), count }))
  return <section className="panel chart-panel">
    <PanelTitle title="Franchissements par sens" subtitle="Passages par rapport à la polyligne de référence"
      aside={job.options.crossing && <Button variant="outline" size="sm" asChild><Link to={`/tracking?job=${job.id}`}>Événements <ArrowUpRight size={15} /></Link></Button>} />
    {data.length > 0 ? <div className="crossing-chart">
      <ResponsiveContainer height="100%" width="100%">
        <BarChart data={data} layout="vertical" margin={{ left: 15, right: 20 }}>
          <CartesianGrid stroke="#26354d" strokeDasharray="4 5" horizontal={false} />
          <XAxis type="number" allowDecimals={false} axisLine={false} tickLine={false} tick={{ fill: '#91a1ba', fontSize: 12 }} />
          <YAxis type="category" dataKey="name" width={115} axisLine={false} tickLine={false} tick={{ fill: '#aab9ce', fontSize: 11 }} />
          <Tooltip cursor={{ fill: '#ffffff09' }} contentStyle={{ background: '#151f32', border: '1px solid #293852', borderRadius: 10 }}
            formatter={value => [number(Number(value)), 'Franchissements']} />
          <Bar dataKey="count" fill="#27becb" radius={[0, 6, 6, 0]} barSize={23} isAnimationActive={false} />
        </BarChart>
      </ResponsiveContainer></div> :
      <State icon={ScanLine} title={job.options.crossing ? 'Aucun franchissement confirmé' : 'Franchissements non mesurés'}
        text={job.options.crossing ? 'Aucun véhicule suivi n’a franchi la polyligne sur cette séquence.' : 'Ce module est désactivé pour cette analyse.'} />}
  </section>
}

export function Analytics({ jobs, job, loading }: Props) {
  const state = useResult(job)
  const result = state.result
  return <div className="page-stack">
    <PageTitle title="Statistiques" subtitle="Explorez les mesures et exportez les résultats par analyse."
      action={job && <JobPicker jobs={jobs} job={job} />} />
    {loading || state.loading ? <Loading /> : state.error ? <ErrorMessage>{state.error}</ErrorMessage> : job && result ? <>
      <div className="stats-grid">
        <Stat icon={CarFront} tone="blue" label="Véhicules visibles" value={result.peak_visible} detail="Pic sur une même image" />
        <Stat icon={Activity} tone="cyan" label="Visibilité moyenne" value={result.mean_visible} detail="Véhicules par image" index={1} />
        <Stat icon={Fingerprint} tone="violet" label="IDs distincts" value={result.distinct_ids} detail="Identifiants BoT-SORT observés" index={2} />
        <Stat icon={ArrowLeftRight} tone="amber" label="Franchissements" value={result.crossings} detail="Événements confirmés" index={3} />
      </div>
      <div className="dashboard-charts">
        <VisibilityChart values={result.visibility} description="Pic et moyenne par seconde de vidéo" />
        <CategoryChart counts={result.categories} />
      </div>
      <CrossingChart job={job} result={result} />
      <div id="exports"><Exports result={result} job={job} /></div>
      <div className="result-footer"><ChartNoAxesCombined size={16} />{number(result.frames)} images analysées · {time(result.duration, true)} · {number(result.fps)} i/s
        <Button variant="ghost" asChild size="sm"><Link to={videoLink(job, 0)}><Video size={16} /> Ouvrir la vidéo</Link></Button></div>
    </> : <NoAnalysis />}
  </div>
}
