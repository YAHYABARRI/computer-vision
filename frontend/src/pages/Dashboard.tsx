import { Activity, ArrowDownRight, ArrowLeftRight, ArrowRight, ArrowUpRight, CarFront, Clapperboard, Fingerprint, Layers3, Play, ScanLine } from 'lucide-react'
import { lazy, Suspense } from 'react'
import { Link } from 'react-router-dom'
import { posterUrl, useResult, type Job, type Video } from '../api'
import { date, ErrorMessage, JobStatus, Loading, number, PageTitle, PanelTitle, Stat, State, time } from '../components/common'
import { Button } from '../components/ui/button'

const VisibilityChart = lazy(() => import('../components/charts').then(module => ({ default: module.VisibilityChart })))
const CategoryChart = lazy(() => import('../components/charts').then(module => ({ default: module.CategoryChart })))

function Hero() {
  return <section className="hero">
    <div className="hero-visual" aria-hidden="true">
      <div className="hero-shot">
        <img src="/traffic-scene.jpg" alt="" />
        <span className="detection-box detection-one"><span>VOITURE</span></span>
        <span className="detection-box detection-two"><span>VOITURE</span></span>
      </div>
      <div className="hero-grid" />
      <div className="hero-caption"><ScanLine size={15} /> APERÇU · FLUX ROUTIER</div>
    </div>
    <div className="hero-content">
      <span className="hero-kicker"><ScanLine size={14} /> STUDIO DE VISION</span>
      <h2>Analysez la route.<br /><span>Image par image.</span></h2>
      <p>Détectez les véhicules, suivez leurs trajectoires et explorez les événements de vos vidéos routières.</p>
      <div className="hero-actions">
        <Button asChild><Link to="/analysis"><Play size={16} fill="currentColor" /> Nouvelle analyse <ArrowUpRight size={15} /></Link></Button>
        <Button variant="ghost" asChild><Link to="/tracking">Suivi & événements <ArrowRight size={16} /></Link></Button>
      </div>
    </div>
  </section>
}

function combined(jobs: Job[], key: 'distinct_ids' | 'crossings') {
  const values = jobs.flatMap(job => job.summary?.[key] == null ? [] : [job.summary[key]])
  return values.length ? values.reduce((sum, value) => sum + value, 0) : null
}

export default function Dashboard({ jobs, videos, loading }: { jobs: Job[]; videos: Video[]; loading: boolean }) {
  const finished = jobs.filter(job => job.status === 'completed')
  const latestDetection = finished.find(job => job.options.yolo)
  const { result, error, loading: loadingResult } = useResult(latestDetection)
  const counts: Record<string, number> = {}
  for (const job of finished) for (const [category, count] of Object.entries(job.summary?.categories ?? {})) {
    counts[category] = (counts[category] ?? 0) + count
  }
  const peaks = finished.flatMap(job => job.summary?.peak_visible == null ? [] : [job.summary.peak_visible])

  return <div className="page-stack">
    <PageTitle title="Vue d’ensemble" subtitle="Vos analyses vidéo et les observations qui en résultent."
      action={<div className="library-chip"><Layers3 size={15} />{loading ? 'Bibliothèque' : `${number(videos.length)} vidéos disponibles`}</div>} />
    <Hero />
    <div className="stats-grid" aria-label="Indicateurs du projet">
      <Stat icon={Clapperboard} tone="blue" label="Analyses terminées" value={loading ? null : finished.length} detail="Dans l’espace de travail" />
      <Stat icon={CarFront} tone="cyan" label="Véhicules visibles" value={peaks.length ? Math.max(...peaks) : null} detail="Pic sur une même image" index={1} />
      <Stat icon={Fingerprint} tone="violet" label="IDs distincts" value={combined(finished, 'distinct_ids')} detail="Somme des IDs par analyse" index={2} />
      <Stat icon={ArrowLeftRight} tone="amber" label="Franchissements" value={combined(finished, 'crossings')} detail="Événements confirmés" index={3} />
    </div>
    {error && <ErrorMessage>{error}</ErrorMessage>}
    <div className="dashboard-charts">
      <Suspense fallback={<div className="panel chart-panel"><Loading /></div>}>
        {loading || loadingResult ? <div className="panel chart-panel"><PanelTitle title="Véhicules visibles" /><Loading /></div> :
          <VisibilityChart values={result?.visibility ?? []} description={latestDetection ? `Dernière analyse · ${latestDetection.video_name}` : 'Évolution au fil de la dernière analyse'} />}
      </Suspense>
      <Suspense fallback={<div className="panel chart-panel"><Loading /></div>}>
        {loading ? <div className="panel chart-panel"><PanelTitle title="Catégories de véhicules" /><Loading /></div> : <CategoryChart counts={counts} />}
      </Suspense>
    </div>
    <section className="panel history padded">
      <PanelTitle title="Analyses récentes" subtitle="Reprenez une session ou retrouvez sa vidéo annotée."
        aside={finished.length > 0 && <Button asChild variant="outline" size="sm"><Link to="/analytics">Statistiques <ArrowUpRight size={15} /></Link></Button>} />
      {loading ? <Loading /> : jobs.length === 0 ?
        <State icon={Activity} title="Prêt pour votre première analyse" text="Sélectionnez une vidéo du projet ou importez votre propre séquence." /> :
        <div className="table-wrap"><table>
          <thead><tr><th>Vidéo</th><th>Date</th><th>Durée analysée</th><th>État</th><th><span className="sr-only">Ouvrir</span></th></tr></thead>
          <tbody>{jobs.slice(0, 8).map(job => <tr key={job.id}>
            <td><div className="video-cell"><img src={posterUrl(job.video_id)} alt="" /><strong title={job.video_name}>{job.video_name}</strong></div></td>
            <td>{date(job.created_at)}</td><td className="mono">{time(job.summary?.duration)}</td>
            <td><JobStatus job={job} /></td><td><Button asChild variant="ghost" size="icon">
              <Link aria-label={`Ouvrir l’analyse de ${job.video_name}`} to={`/analysis?job=${job.id}`}><ArrowDownRight size={17} /></Link>
            </Button></td>
          </tr>)}</tbody>
        </table></div>}
    </section>
  </div>
}
