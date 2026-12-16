import { useEffect, useRef, useState } from 'react'
import type { KeyboardEvent, MouseEvent, ReactNode } from 'react'
import {
  ArrowDownToLine, ArrowUpRight, BoxSelect, Clapperboard, Crosshair, Film, GitCompareArrows,
  LoaderCircle, Map, Route, ScanLine, Settings2, UploadCloud, X, Zap,
} from 'lucide-react'
import { motion } from 'motion/react'
import { Link, useSearchParams } from 'react-router-dom'
import { fileUrl, isActive, originalUrl, posterUrl, request, upload, type Job, type Options, type Point, type Video } from '../api'
import { date, ErrorMessage, JobStatus, Loading, number, PageTitle, PanelTitle, State, time } from '../components/common'
import { Button } from '../components/ui/button'
import { Slider } from '../components/ui/slider'
import { Switch } from '../components/ui/switch'

const defaults: Options = {
  yolo: true, tracking: true, trajectories: true, road_markings: true, crossing: false,
  confidence: 0.25, camera: 'fixed', line: [], roi: [], debug: false, max_frames: null,
  plates: false, plate_show_full: false,
}
const stages: Record<string, string> = {
  queued: 'En attente de traitement', initializing: 'Initialisation du pipeline', processing: 'Traitement des images',
  encoding: 'Encodage H.264', debug: 'Encodage de la vidéo de diagnostic',
}
type Mode = 'original' | 'annotated' | 'compare' | 'diagnostics'
type Editor = 'line' | 'roi'

function Player({ video, job, mode, timestamp }: { video: Video; job?: Job; mode: Mode; timestamp: number }) {
  const [error, setError] = useState(false)
  const [ready, setReady] = useState(false)
  const follower = useRef<HTMLVideoElement>(null)
  const primary = useRef<HTMLVideoElement>(null)
  const source = mode === 'original' || !job ? originalUrl(video.id) :
    fileUrl(job.id, mode === 'diagnostics' ? 'diagnostics.mp4' : 'annotated.mp4')

  useEffect(() => {
    const player = primary.current
    if (!player || timestamp <= 0) return
    const seek = () => {
      if (player.readyState < 1 || !Number.isFinite(player.duration)) return
      const target = Math.min(timestamp, player.duration)
      if (Math.abs(player.currentTime - target) > 0.015) player.currentTime = target
    }
    player.addEventListener('loadedmetadata', seek, { once: true })
    player.addEventListener('loadeddata', seek, { once: true })
    seek()
    return () => {
      player.removeEventListener('loadedmetadata', seek)
      player.removeEventListener('loadeddata', seek)
    }
  }, [source, timestamp])

  function synchronize(leader: HTMLVideoElement, force = false) {
    const target = follower.current
    if (!target || !target.readyState) return
    if (force || Math.abs(target.currentTime - leader.currentTime) > 0.1) {
      target.currentTime = Math.min(leader.currentTime, target.duration)
    }
    target.playbackRate = leader.playbackRate
  }

  return <div className={`player-layout ${mode === 'compare' ? 'compare' : ''}`}>
    {mode === 'compare' && <div className="video-pane"><span className="video-tag">Originale</span>
      <video ref={follower} src={originalUrl(video.id)} poster={posterUrl(video.id)} preload="auto" playsInline muted
        aria-label="Vidéo originale synchronisée" onError={() => setError(true)} onLoadedMetadata={event => {
          if (primary.current) event.currentTarget.currentTime = primary.current.currentTime
        }} /></div>}
    <div className="video-pane">
      <span className="video-tag">{mode === 'original' ? 'Originale' : mode === 'diagnostics' ? 'Diagnostic' : 'Annotée'}</span>
      <video ref={primary} src={source} poster={mode === 'original' ? posterUrl(video.id) : undefined}
        preload={timestamp > 0 ? 'auto' : 'metadata'} controls playsInline aria-label={mode === 'original' ? 'Vidéo originale' : 'Vidéo annotée'}
        onError={() => setError(true)}
        onLoadedMetadata={event => {
          setReady(true)
          synchronize(event.currentTarget, true)
        }}
        onPlaying={event => {
          const leader = event.currentTarget
          synchronize(leader, true)
          void follower.current?.play().then(() => {
            if (!leader.paused) synchronize(leader)
          }).catch(() => undefined)
        }}
        onPause={() => follower.current?.pause()} onEnded={() => follower.current?.pause()}
        onWaiting={() => follower.current?.pause()}
        onSeeked={event => synchronize(event.currentTarget, true)}
        onTimeUpdate={event => synchronize(event.currentTarget)}
        onRateChange={event => synchronize(event.currentTarget)} />
      {!ready && !error && <span className="video-loading"><LoaderCircle size={17} className="spin" /> Chargement vidéo</span>}
    </div>
    {error && <ErrorMessage>Impossible de lire la vidéo. Vérifiez la connexion au serveur ou téléchargez le fichier.</ErrorMessage>}
  </div>
}

function GeometryEditor({ video, kind, points, polygons, change, add, clear, close }: {
  video: Video; kind: Editor; points: Point[]; polygons: Point[][];
  change: (points: Point[]) => void; add: () => void; clear: () => void; close: () => void
}) {
  const coordinates = (items: Point[]) => items.map(([x, y]) => `${x * video.width},${y * video.height}`).join(' ')
  const minimum = kind === 'line' ? 2 : 3
  const [cursor, setCursor] = useState<Point>([0.5, 0.5])
  function addPoint(point: Point) {
    if (points.length >= 50 || points.some(([x, y]) =>
      Math.abs(point[0] - x) < 2 / video.width && Math.abs(point[1] - y) < 2 / video.height)) return
    change([...points, point])
  }
  function place(event: MouseEvent<HTMLButtonElement>) {
    if (event.detail === 0) {
      addPoint(cursor)
      return
    }
    const rect = event.currentTarget.getBoundingClientRect()
    const point: Point = [(event.clientX - rect.left) / rect.width, (event.clientY - rect.top) / rect.height]
    setCursor(point)
    addPoint(point)
  }
  function move(event: KeyboardEvent<HTMLButtonElement>) {
    const shifts: Record<string, Point> = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }
    const shift = shifts[event.key]
    if (!shift) return
    event.preventDefault()
    const step = event.shiftKey ? 0.05 : 0.01
    setCursor(([x, y]) => [Math.max(0, Math.min(1, x + step * shift[0])), Math.max(0, Math.min(1, y + step * shift[1]))])
  }
  return <div className="geometry">
    <button className="geometry-image" type="button" onClick={place} onKeyDown={move} aria-label="Déplacez le repère avec les flèches et ajoutez un point avec Entrée">
      <img src={posterUrl(video.id)} alt="Première image de la vidéo pour positionner les points" draggable={false} />
      <svg viewBox={`0 0 ${video.width} ${video.height}`} aria-hidden="true">
        {kind === 'roi' && polygons.map((polygon, index) => <polygon key={index} points={coordinates(polygon)} />)}
        {kind === 'roi' && points.length >= 3 ? <polygon points={coordinates(points)} /> : <polyline points={coordinates(points)} />}
        {points.map(([x, y], index) => <circle r={video.width / 140} key={index} cx={x * video.width} cy={y * video.height} />)}
        <circle className="geometry-cursor" r={video.width / 90} cx={cursor[0] * video.width} cy={cursor[1] * video.height} />
      </svg>
    </button>
    <div className="geometry-footer"><span>{kind === 'line' ? 'Cliquez pour placer au moins deux points.' : 'Cliquez pour tracer les contours de la chaussée.'}</span>
      <div>
        <Button type="button" size="sm" variant="ghost" onClick={() => change(points.slice(0, -1))} disabled={!points.length}>Annuler le point</Button>
        <Button type="button" size="sm" variant="ghost" onClick={clear}>Réinitialiser</Button>
        {kind === 'roi' && <Button type="button" size="sm" variant="outline" onClick={add} disabled={points.length < 3 || polygons.length >= 9}>Ajouter une zone</Button>}
        <Button type="button" size="sm" onClick={close} disabled={points.length > 0 && points.length < minimum}>Terminer</Button>
      </div>
    </div>
  </div>
}

function Module({ icon, title, text, active, disabled, toggle }: {
  icon: ReactNode; title: string; text: string; active: boolean; disabled?: boolean; toggle: (checked: boolean) => void
}) {
  return <div className="module"><span className="module-icon">{icon}</span><div><strong>{title}</strong><small>{text}</small></div>
    <Switch checked={active} disabled={disabled} onCheckedChange={toggle} aria-label={title} /></div>
}

function AnalysisWorkspace({ videos, video, job, timestamp, platesReady, onJob, onVideo, select }: {
  videos: Video[]; video?: Video; job?: Job; timestamp: number; platesReady: boolean; onJob: (job: Job) => void;
  onVideo: (video: Video) => void; select: (id: string, isJob?: boolean) => void
}) {
  const [options, setOptions] = useState<Options>(job?.options ?? defaults)
  const [mode, setMode] = useState<Mode>()
  const [editor, setEditor] = useState<Editor>()
  const [draft, setDraft] = useState<Point[]>([])
  const [importProgress, setImportProgress] = useState<number>()
  const [dragging, setDragging] = useState(false)
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState('')
  const picker = useRef<HTMLInputElement>(null)
  const running = job && isActive(job)
  const completed = job?.status === 'completed'
  const playableMode = completed ? mode ?? 'annotated' : 'original'
  const canStart = Boolean(video && !editor && (options.yolo || options.road_markings) &&
    (!options.crossing || options.line.length >= 2 || video.configured_line) && (!options.plates || platesReady))
  const set = (changes: Partial<Options>) => setOptions(previous => ({ ...previous, ...changes }))

  async function importFile(file?: File) {
    if (!file || importProgress !== undefined) return
    setError('')
    if (file.size > 1024 ** 3) {
      setError('La vidéo dépasse la limite de 1 Go.')
      return
    }
    setImportProgress(0)
    try {
      const imported = await upload(file, setImportProgress)
      onVideo(imported)
      select(imported.id)
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Impossible d’importer la vidéo.')
    } finally {
      setImportProgress(undefined)
      if (picker.current) picker.current.value = ''
    }
  }

  async function start() {
    if (!video || !canStart || submitting || running) return
    setError('')
    setSubmitting(true)
    try {
      const created = await request<Job>('/jobs', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ...options, video_id: video.id }),
      })
      onJob(created)
      select(created.id, true)
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Impossible de lancer l’analyse.')
    } finally {
      setSubmitting(false)
    }
  }

  function openEditor(kind: Editor) {
    setDraft(kind === 'line' ? options.line : [])
    setEditor(kind)
  }
  function finishEditor() {
    if (editor === 'line') set({ line: draft })
    if (editor === 'roi' && draft.length >= 3) set({ roi: [...options.roi, draft] })
    setEditor(undefined)
    setDraft([])
  }

  return <div className="studio-grid">
    <div className="page-stack studio-main">
      <section className="panel video-panel">
        <div className="video-toolbar"><div><span className="module-icon"><Film size={18} /></span><div><h2>{video?.name ?? 'Lecteur vidéo'}</h2>
          <p>{video ? `${video.width} × ${video.height}${video.fps ? ` · ${number(video.fps)} i/s` : ''} · ${time(video.duration)}` : 'Sélectionnez une source vidéo'}</p></div></div>
          {completed && !editor && <div className="segmented" aria-label="Version de la vidéo">
            {([['original', 'Originale'], ['annotated', 'Annotée'], ['compare', 'Comparer'],
              ...(job.options.debug ? [['diagnostics', 'Diagnostic']] : [])] as [Mode, string][]).map(([value, label]) => <button type="button" key={value}
              aria-pressed={playableMode === value} onClick={() => setMode(value)}>{value === 'compare' && <GitCompareArrows size={14} />}{label}</button>)}
          </div>}
        </div>
        {video && editor ? <GeometryEditor video={video} kind={editor} points={draft} polygons={options.roi} change={setDraft}
          add={() => { set({ roi: [...options.roi, draft] }); setDraft([]) }} clear={() => {
            setDraft([])
            if (editor === 'roi') set({ roi: [] })
          }} close={finishEditor} />
          : video ? <Player key={`${video.id}:${job?.id}:${playableMode}:${timestamp}`} video={video} job={job} mode={playableMode} timestamp={timestamp} />
            : <State icon={Clapperboard} title="Aucune vidéo sélectionnée" text="Importez un fichier ou choisissez une vidéo de la bibliothèque." />}
        {video && <div className="player-footer">
          <span><span className="muted-dot" />{video.origin === 'library' ? 'Bibliothèque du projet' : 'Vidéo importée'}</span>
          <a href={`${originalUrl(video.id)}?download=true`} download><ArrowDownToLine size={15} /> Originale</a>
          {completed && <a href={`${fileUrl(job.id, 'annotated.mp4')}?download=true`} download><ArrowDownToLine size={15} /> Annotée</a>}
        </div>}
      </section>

      <section className="panel padded">
        <PanelTitle title="Source vidéo" subtitle="Choisissez une vidéo du projet ou importez un fichier." />
        <div className="source-grid">
          <label className="field"><span>Bibliothèque</span><select value={video?.id ?? ''} onChange={event => select(event.target.value)}>
            {!video && <option value="">Choisir une vidéo</option>}
            <optgroup label="Vidéos du projet">{videos.filter(item => item.origin === 'library').map(item => <option key={item.id} value={item.id}>{item.name}</option>)}</optgroup>
            {videos.some(item => item.origin === 'upload') && <optgroup label="Vidéos importées">
              {videos.filter(item => item.origin === 'upload').map(item => <option key={item.id} value={item.id}>{item.name}</option>)}
            </optgroup>}
          </select></label>
          <input ref={picker} type="file" accept=".mp4,.m4v,.mov,.avi,.mkv,.webm" hidden
            onChange={event => { void importFile(event.target.files?.[0]) }} />
          <button className={`dropzone ${dragging ? 'dragging' : ''}`} type="button" disabled={importProgress !== undefined}
            onClick={() => picker.current?.click()} onDragOver={event => { event.preventDefault(); setDragging(true) }}
            onDragLeave={() => setDragging(false)} onDrop={event => { event.preventDefault(); setDragging(false); void importFile(event.dataTransfer.files[0]) }}>
            {importProgress === undefined ? <UploadCloud size={22} /> : <LoaderCircle size={22} className="spin" />}
            <span><strong>{importProgress === undefined ? 'Importer une vidéo' : importProgress === 100 ? 'Validation du fichier…' : `Import en cours · ${importProgress} %`}</strong>
              <small>MP4, M4V, MOV, AVI, MKV, WebM · 1 Go max.</small></span>
          </button>
        </div>
      </section>
    </div>

    <div className="page-stack studio-aside">
      <section className="panel padded pipeline">
        <PanelTitle title="Pipeline d’analyse" subtitle="Choisissez les traitements à exécuter." aside={<Settings2 size={19} className="muted" />} />
        <div className="module-list">
          <Module icon={<BoxSelect size={17} />} title="Détection YOLO" text="Classes et boîtes englobantes" active={options.yolo} disabled={running}
            toggle={yolo => set(yolo ? { yolo } : { yolo, tracking: false, trajectories: false, crossing: false, plates: false, plate_show_full: false })} />
          <Module icon={<Crosshair size={17} />} title="Suivi BoT-SORT" text="Identifiant par véhicule" active={options.tracking} disabled={running || !options.yolo}
            toggle={tracking => set(tracking ? { tracking } : { tracking, trajectories: false, crossing: false, plates: false, plate_show_full: false })} />
          <Module icon={<ScanLine size={17} />} title="Plaques marocaines"
            text={platesReady ? 'Localisation et lecture arabe avec PaddleOCR' : 'Installez les modèles de plaques sur le serveur'}
            active={Boolean(options.plates)} disabled={running || !options.tracking || (!platesReady && !options.plates)}
            toggle={plates => set(plates ? { plates } : { plates, plate_show_full: false })} />
          {options.plates && <Module icon={<Film size={17} />} title="Conserver les plaques complètes"
            text="Numéros visibles dans la vidéo annotée et le résultat JSON" active={Boolean(options.plate_show_full)}
            disabled={running} toggle={plate_show_full => set({ plate_show_full })} />}
          <Module icon={<Route size={17} />} title="Trajectoires" text="Historique visuel des positions" active={options.trajectories} disabled={running || !options.tracking}
            toggle={trajectories => set({ trajectories })} />
          <Module icon={<ScanLine size={17} />} title="Marquages routiers" text="Détection automatique OpenCV" active={options.road_markings} disabled={running}
            toggle={road_markings => set(road_markings ? { road_markings } : { road_markings, debug: false })} />
          <Module icon={<GitCompareArrows size={17} />} title="Franchissements" text="Passages sur une polyligne" active={options.crossing} disabled={running || !options.tracking}
            toggle={crossing => set({ crossing })} />
        </div>
        {options.crossing && <div className="subsetting"><small>{options.line.length >= 2 ? `${options.line.length} points définis` :
          video?.configured_line ? 'Polyligne préconfigurée' : 'Tracez une ligne sur la vidéo.'}</small>
          <Button type="button" variant="outline" size="sm" disabled={!video || running} onClick={() => openEditor('line')}>Tracer</Button></div>}
        <div className="confidence">
          <div><strong>Seuil de confiance</strong><output className="mono">{Math.round(options.confidence * 100)} %</output></div>
          <Slider min={1} max={100} value={[Math.round(options.confidence * 100)]} onValueChange={([value]) => set({ confidence: value / 100 })}
            disabled={!options.yolo || running} />
          <div className="range-labels"><span>1 %</span><span>100 %</span></div>
        </div>
        <details className="advanced">
          <summary>Réglages avancés</summary>
          <label className="field"><span>Profil de caméra</span><select value={options.camera} disabled={running || !options.road_markings}
            onChange={event => set({ camera: event.target.value as Options['camera'] })}><option value="fixed">Caméra fixe</option><option value="moving">Caméra mobile</option></select></label>
          <div className="subsetting"><small>{options.roi.length ? `${options.roi.length} zone(s) dessinée(s)` : video?.configured_roi ? 'Chaussée préconfigurée' : 'Zone de chaussée automatique'}</small>
            <Button type="button" variant="outline" size="sm" disabled={!video || running || !options.road_markings} onClick={() => openEditor('roi')}><Map size={15} />Tracer</Button></div>
          <Module icon={<Settings2 size={16} />} title="Diagnostic OpenCV" text="Mosaïque des étapes de détection" active={options.debug} disabled={running || !options.road_markings} toggle={debug => set({ debug })} />
          <label className="field"><span>Limite d’images (facultatif)</span><input type="number" min={1} value={options.max_frames ?? ''} placeholder="Vidéo complète"
            disabled={running} onChange={event => set({ max_frames: event.target.value ? Math.max(1, Number(event.target.value)) : null })} /></label>
        </details>
        <Button className="launch-button" disabled={!canStart || running || submitting} onClick={() => { void start() }}>
          {running || submitting ? <LoaderCircle className="spin" size={17} /> : <Zap size={17} />}
          {running ? 'Analyse en cours' : submitting ? 'Lancement…' : 'Lancer l’analyse'}{!running && !submitting && <ArrowUpRight size={16} />}
        </Button>
        {error && <ErrorMessage>{error}</ErrorMessage>}
      </section>

      {job && <section className="panel padded progress-panel">
        <PanelTitle title="État de l’analyse" aside={<JobStatus job={job} />} />
        {running && <div role="status"><div className="progress-label">
          <span>{stages[job.stage] ?? 'Traitement'}</span><strong>{job.progress == null ? '—' : `${job.progress} %`}</strong></div>
          <div className="progress-track" role="progressbar" aria-label="Progression de l’analyse" aria-valuenow={job.progress ?? undefined}>
            <motion.div className={job.progress == null ? 'indeterminate' : ''} animate={{ width: job.progress == null ? '30%' : `${job.progress}%` }} />
          </div>
          <p>{number(job.frames)}{job.total_frames != null ? ` / ${number(job.total_frames)}` : ''} images traitées</p></div>}
        {job.status === 'failed' && <ErrorMessage>{job.error ?? 'L’analyse a échoué.'}</ErrorMessage>}
        {completed && <><p className="muted">{number(job.frames)} images traitées · {time(job.summary?.duration)}</p>
          <div className="progress-links"><Link to={`/tracking?job=${job.id}`}>{job.options.plates ? 'Suivi et plaques' : 'Suivi & événements'} <ArrowUpRight size={14} /></Link>
            <Link to={`/analytics?job=${job.id}`}>Statistiques <ArrowUpRight size={14} /></Link></div></>}
      </section>}
    </div>
  </div>
}

export default function Analysis({ jobs, videos, job, loading, platesReady, onJob, onVideo }: {
  jobs: Job[]; videos: Video[]; job?: Job; loading: boolean; platesReady: boolean; onJob: (job: Job) => void; onVideo: (video: Video) => void
}) {
  const [params, setParams] = useSearchParams()
  const id = job?.video_id ?? params.get('video')
  const video = videos.find(item => item.id === id) ?? (!id ? videos.find(item => item.id === 'FrontVehcilesTraffic720p') ?? videos[0] : undefined)
  const seekTime = Number(params.get('t'))
  const timestamp = Number.isFinite(seekTime) ? Math.max(0, seekTime) : 0
  const select = (value: string, isJob = false) => setParams({ [isJob ? 'job' : 'video']: value })
  return <div className="page-stack">
    <PageTitle title="Analyse vidéo" subtitle="Configurez les modules et comparez la vidéo originale aux annotations."
      action={job && <Button variant="outline" size="sm" asChild><Link to={`/analysis?video=${job.video_id}`}><X size={15} /> Nouvelle session</Link></Button>} />
    {jobs.length > 0 && <label className="inline-field session-select"><Film size={17} /><span className="sr-only">Historique des analyses</span>
      <select value={job?.id ?? ''} onChange={event => event.target.value ? select(event.target.value, true) : select(video?.id ?? '')}>
        <option value="">Nouvelle session</option>{jobs.map(item => <option key={item.id} value={item.id}>{item.video_name} · {date(item.created_at)}</option>)}
      </select></label>}
    {loading && !video ? <Loading text="Chargement de la bibliothèque…" /> : <AnalysisWorkspace key={`${job?.id ?? 'new'}:${video?.id ?? 'empty'}`}
      videos={videos} video={video} job={job} timestamp={timestamp} platesReady={platesReady} select={select} onJob={onJob} onVideo={onVideo} />}
  </div>
}
