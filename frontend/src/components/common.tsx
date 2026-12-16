import type { ReactNode } from 'react'
import { ArrowDownToLine, ArrowUpRight, CircleAlert, FileVideo, LoaderCircle, ScanLine } from 'lucide-react'
import type { LucideIcon } from 'lucide-react'
import { motion, useReducedMotion } from 'motion/react'
import { Link, useSearchParams } from 'react-router-dom'
import { fileUrl, type Job, type Result } from '../api'
import { Button } from './ui/button'

const numbers = new Intl.NumberFormat('fr-FR', { maximumFractionDigits: 2 })
const dates = new Intl.DateTimeFormat('fr-FR', { dateStyle: 'medium', timeStyle: 'short', timeZone: 'Africa/Casablanca' })
export const number = (value?: number | null) => value == null ? '—' : numbers.format(value)
export const date = (value: string) => dates.format(new Date(value))
export const time = (seconds?: number | null, precise = false) => {
  if (seconds == null) return '—'
  const whole = Math.floor(seconds)
  const parts = [Math.floor(whole / 60).toString().padStart(2, '0'), (whole % 60).toString().padStart(2, '0')]
  return parts.join(':') + (precise ? `.${Math.floor((seconds - whole + 0.00001) * 100).toString().padStart(2, '0')}` : '')
}
export const categories = [
  { name: 'voiture', label: 'Voitures', color: '#4980ff' },
  { name: 'moto', label: 'Motos', color: '#24d3dd' },
  { name: 'camion', label: 'Camions', color: '#a388ff' },
  { name: 'bus', label: 'Bus', color: '#f5b46a' },
]
export const direction = (value: string) => ({ NEGATIVE_TO_POSITIVE: 'Négatif → positif', POSITIVE_TO_NEGATIVE: 'Positif → négatif' })[value] ?? value.replaceAll('_', ' ')

export function PageTitle({ title, subtitle, action }: { title: string; subtitle: string; action?: ReactNode }) {
  return <div className="page-heading"><div><h1>{title}</h1><p>{subtitle}</p></div>{action}</div>
}

export function State({ title, text, icon: Icon = ScanLine, action }: {
  title: string; text?: string; icon?: LucideIcon; action?: ReactNode
}) {
  return <div className="empty-state"><span className="metric-icon blue"><Icon size={20} /></span>
    <strong>{title}</strong>{text && <p>{text}</p>}{action}</div>
}

export function ErrorMessage({ children }: { children: ReactNode }) {
  return <div className="feedback error" role="alert"><CircleAlert size={17} /> <span>{children}</span></div>
}

export function Loading({ text = 'Chargement…' }: { text?: string }) {
  return <div className="loading" role="status"><LoaderCircle className="spin" size={18} />{text}</div>
}

export function Stat({ icon: Icon, tone, label, value, detail, index = 0 }: {
  icon: LucideIcon; tone: string; label: string; value?: number | string | null; detail: string; index?: number
}) {
  const reduceMotion = useReducedMotion()
  return <motion.div className={`stat panel accent-${tone}`} initial={reduceMotion ? false : { opacity: 0, y: 8 }}
    animate={{ opacity: 1, y: 0 }} transition={{ delay: index * 0.045, duration: 0.26 }}>
    <div className="stat-top"><span>{label}</span><span className={`metric-icon ${tone}`}><Icon size={17} /></span></div>
    <strong>{typeof value === 'string' ? value : number(value)}</strong><small>{detail}</small>
  </motion.div>
}

export function PanelTitle({ title, subtitle, aside }: { title: string; subtitle?: string; aside?: ReactNode }) {
  return <div className="panel-heading"><div><h2>{title}</h2>{subtitle && <p>{subtitle}</p>}</div>{aside}</div>
}

export function JobStatus({ job }: { job: Job }) {
  const labels = { completed: 'Terminée', queued: 'En attente', running: 'En cours', failed: 'Échec' }
  return <span className={`job-status ${job.status}`}><i />{labels[job.status]}</span>
}

export function JobPicker({ jobs, job }: { jobs: Job[]; job?: Job }) {
  const [, setParams] = useSearchParams()
  return <label className="inline-field"><FileVideo size={17} /><span className="sr-only">Choisir une analyse</span>
    <select value={job?.id ?? ''} onChange={event => setParams({ job: event.target.value })}>
      {!job && <option value="">Sélectionner une analyse</option>}
      {jobs.map(item => <option value={item.id} key={item.id}>{item.video_name} · {date(item.created_at)}</option>)}
    </select></label>
}

export function NoAnalysis() {
  return <section className="panel"><State icon={FileVideo} title="Aucun résultat disponible"
    text="Sélectionnez une vidéo et lancez une analyse pour consulter ses résultats."
    action={<Button asChild size="sm"><Link to="/analysis">Ouvrir l’analyse vidéo <ArrowUpRight size={15} /></Link></Button>} /></section>
}

const exportsLabels: Record<string, string> = {
  'result.json': 'Résumé et résultats · JSON',
  'tracking.csv': 'Observations de suivi · CSV',
  'detections.csv': 'Détections par image · CSV',
  'events.csv': 'Franchissements · CSV',
  'markings.csv': 'Marquages routiers · CSV',
  'annotated.mp4': 'Vidéo annotée · MP4',
  'diagnostics.mp4': 'Diagnostic OpenCV · MP4',
}

export function Exports({ result, job }: { result: Result; job: Job }) {
  return <section className="panel padded">
    <PanelTitle title="Exports" subtitle="Téléchargez les fichiers produits par cette analyse." />
    <div className="export-list">{result.exports.map(file =>
      <Button key={file} asChild variant="outline" size="sm">
        <a href={`${fileUrl(job.id, file)}?download=true`} download><ArrowDownToLine size={15} />{exportsLabels[file] ?? file}</a>
      </Button>)}</div>
  </section>
}
