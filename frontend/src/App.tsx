import { lazy, Suspense, useCallback, useEffect, useRef, useState } from 'react'
import {
  Activity, ArrowDownToLine, ChartNoAxesCombined, ChevronRight, Clapperboard, Cpu,
  Crosshair, LayoutGrid, Server, Video as VideoIcon,
} from 'lucide-react'
import { BrowserRouter, Link, NavLink, Route, Routes, useLocation, useSearchParams } from 'react-router-dom'
import { isActive, request, type Job, type Video } from './api'
import { ErrorMessage, Loading } from './components/common'
import { Button } from './components/ui/button'
import Dashboard from './pages/Dashboard'
const Analysis = lazy(() => import('./pages/Analysis'))
const Analytics = lazy(() => import('./pages/Results').then(module => ({ default: module.Analytics })))
const Tracking = lazy(() => import('./pages/Results').then(module => ({ default: module.Tracking })))

const sections = [
  { path: '/', label: 'Vue d’ensemble', icon: LayoutGrid },
  { path: '/analysis', label: 'Analyse vidéo', icon: Clapperboard },
  { path: '/tracking', label: 'Suivi & événements', icon: Crosshair },
  { path: '/analytics', label: 'Statistiques', icon: ChartNoAxesCombined },
]

function Workspace() {
  const [videos, setVideos] = useState<Video[]>([])
  const [jobs, setJobs] = useState<Job[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [modelReady, setModelReady] = useState<boolean>()
  const [platesReady, setPlatesReady] = useState(false)
  const loadedLibrary = useRef(false)
  const location = useLocation()
  const [params] = useSearchParams()
  const active = jobs.find(job => job.status === 'running') ?? jobs.find(isActive)
  const activeId = active?.id
  const selected = jobs.find(job => job.id === params.get('job'))
  const completed = jobs.filter(job => job.status === 'completed')
  const selectedResult = completed.find(job => job.id === selected?.id) ?? completed[0]
  const current = sections.find(section => section.path === location.pathname)

  const refresh = useCallback(async (includeVideos = false) => {
    try {
      const requests = [request<Job[]>('/jobs'), request<{ model_ready: boolean; plates_ready?: boolean }>('/health')] as const
      const [jobsData, healthData] = await Promise.all(requests)
      setJobs(jobsData)
      setModelReady(healthData.model_ready)
      setPlatesReady(Boolean(healthData.plates_ready))
      if (includeVideos || !loadedLibrary.current) {
        setVideos(await request<Video[]>('/videos'))
        loadedLibrary.current = true
      }
      setError('')
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Connexion au serveur impossible.')
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    void refresh(true)
    const timer = window.setInterval(() => { void refresh() }, 6500)
    return () => window.clearInterval(timer)
  }, [refresh])

  const upsertJob = useCallback((job: Job) => setJobs(previous => {
    const exists = previous.some(item => item.id === job.id)
    return exists ? previous.map(item => item.id === job.id ? job : item) : [job, ...previous]
  }), [])

  useEffect(() => {
    if (!activeId) return
    const stream = new EventSource(`/api/jobs/${activeId}/stream`)
    stream.onmessage = ({ data }) => {
      const job: Job = JSON.parse(data)
      upsertJob(job)
      if (!isActive(job)) stream.close()
    }
    stream.onerror = () => stream.close()
    return () => stream.close()
  }, [activeId, upsertJob])

  useEffect(() => { window.scrollTo({ top: 0, behavior: 'instant' }) }, [location.pathname])

  return <div className="app-shell">
    <aside className="sidebar">
      <Link to="/" className="brand"><img src="/vision.svg" alt="" /><span>Smart Vehicle<strong>Vision</strong></span></Link>
      <nav aria-label="Navigation principale">
        <span className="nav-heading">ESPACE DE TRAVAIL</span>
        {sections.map(({ path, icon: Icon, label }) => <NavLink to={path} end key={path} aria-label={label}>
          <Icon size={18} strokeWidth={1.8} /><span>{label}</span>
          <ChevronRight className="nav-chevron" size={14} />
        </NavLink>)}
      </nav>
      <div className="sidebar-footer"><span className="engine-icon"><Cpu size={17} /></span>
        <div><strong>YOLO26n</strong><small>BoT-SORT · OpenCV</small></div>
        <i className={modelReady && !error ? 'ready-dot' : 'muted-dot'} title={modelReady ? 'Modèle disponible' : 'Modèle non vérifié'} />
      </div>
    </aside>
    <div className="workspace">
      <header className="topbar">
        <Link to="/" className="compact-brand"><img src="/vision.svg" alt="Smart Vehicle Vision" /></Link>
        <div className="breadcrumb"><span>Espace de travail</span><ChevronRight size={14} /><strong>{current?.label ?? 'Smart Vehicle Vision'}</strong></div>
        <div className="topbar-actions">
          {active ? <Link className="service-status busy" to={`/analysis?job=${active.id}`}><Activity size={14} />Analyse en cours</Link> :
            <span className={`service-status ${error ? 'offline' : ''}`}><i className={error || loading ? 'muted-dot' : 'ready-dot'} />
              {loading ? 'Connexion…' : error ? 'Serveur indisponible' : 'Serveur connecté'}</span>}
          {location.pathname !== '/analysis' && <Button asChild variant="outline" size="sm" className="topbar-link">
            {location.pathname === '/analytics' ? <a href="#exports"><ArrowDownToLine size={16} /> Exports</a> : <Link to="/analysis"><VideoIcon size={16} /> Studio vidéo</Link>}
          </Button>}
        </div>
      </header>
      <main id="main" className="main-content">
        {error && <div className="connection-alert"><ErrorMessage><Server size={15} /> {error}</ErrorMessage>
          <Button size="sm" variant="outline" onClick={() => { void refresh(true) }}>Réessayer</Button></div>}
        <Suspense fallback={<Loading />}><Routes>
          <Route path="/" element={<Dashboard jobs={jobs} videos={videos} loading={loading} />} />
          <Route path="/analysis" element={<Analysis jobs={jobs} videos={videos} job={selected} loading={loading} platesReady={platesReady}
            onJob={upsertJob} onVideo={video => setVideos(previous => [...previous, video])} />} />
          <Route path="/tracking" element={<Tracking jobs={completed} job={selectedResult} loading={loading} />} />
          <Route path="/analytics" element={<Analytics jobs={completed} job={selectedResult} loading={loading} />} />
          <Route path="*" element={<Dashboard jobs={jobs} videos={videos} loading={loading} />} />
        </Routes></Suspense>
      </main>
    </div>
  </div>
}

export default function App() {
  return <BrowserRouter><Workspace /></BrowserRouter>
}
