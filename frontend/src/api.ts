import { useEffect, useState } from 'react'

export type Point = [number, number]
export type Video = {
  id: string; name: string; origin: 'library' | 'upload'; width: number; height: number
  fps: number | null; duration: number | null; configured_line: boolean; configured_roi: boolean
}
export type Options = {
  yolo: boolean; tracking: boolean; trajectories: boolean; road_markings: boolean; crossing: boolean
  confidence: number; camera: 'fixed' | 'moving'; line: Point[]; roi: Point[][]; debug: boolean
  max_frames: number | null
  plates?: boolean
  plate_show_full?: boolean
}
export type Summary = {
  duration: number; fps: number; frames: number; detections: number | null; peak_visible: number | null
  mean_visible: number | null; distinct_ids: number | null; crossings: number | null
  categories: Record<string, number>
}
export type VehicleTrack = { id: number; first: number; last: number; category: string; observations: number; confidence: number }
export type Crossing = { track_id: number; timestamp: number; direction: string; segment: number; category: string }
export type Visibility = { second: number; peak: number; mean: number }
export type PlateResult = {
  track_id: number; timestamp: number; status: 'confirmed' | 'uncertain' | 'unreadable'
  plate: string | null; detection_confidence: number; ocr_confidence: number | null
  observations: number; agreeing_frames: number
}
export type Result = Summary & {
  tracks: VehicleTrack[]; events: Crossing[]; visibility: Visibility[]; directions: Record<string, number>; exports: string[]
  plates?: PlateResult[]
}
export type Job = {
  id: string; video_id: string; video_name: string; created_at: string
  status: 'queued' | 'running' | 'completed' | 'failed'
  stage: string; progress: number | null; frames: number; total_frames: number | null
  options: Options; summary: Summary | null; error?: string
}

export const isActive = (job: Job) => job.status === 'running' || job.status === 'queued'
export const posterUrl = (id: string) => `/api/videos/${id}/poster`
export const originalUrl = (id: string) => `/api/videos/${id}/original`
export const fileUrl = (id: string, file: string) => `/api/jobs/${id}/files/${file}`

export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`/api${path}`, init)
  if (!response.ok) {
    const data = await response.json().catch(() => ({}))
    const detail = Array.isArray(data.detail) ? data.detail.map(({ msg }: { msg: string }) => msg).join(' · ') : data.detail
    throw new Error(detail || `Le serveur est indisponible (HTTP ${response.status}).`)
  }
  return response.json()
}

export function upload(file: File, onProgress: (value: number) => void): Promise<Video> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest()
    xhr.open('POST', '/api/videos')
    xhr.responseType = 'json'
    xhr.upload.onprogress = event => { if (event.lengthComputable) onProgress(Math.round(event.loaded / event.total * 100)) }
    xhr.onerror = () => reject(new Error('La connexion a été interrompue pendant l’import.'))
    xhr.onload = () => xhr.status === 201 ? resolve(xhr.response) :
      reject(new Error(xhr.response?.detail || 'Impossible d’importer cette vidéo.'))
    const form = new FormData()
    form.append('file', file)
    xhr.send(form)
  })
}

export function useResult(job?: Job) {
  const id = job?.status === 'completed' ? job.id : undefined
  const [state, setState] = useState<{ id?: string; result?: Result; error?: string }>({})
  useEffect(() => {
    if (!id) return
    const controller = new AbortController()
    request<Result>(`/jobs/${id}/result`, { signal: controller.signal })
      .then(result => setState({ id, result }))
      .catch(error => { if (!controller.signal.aborted) setState({ id, error: error.message }) })
    return () => controller.abort()
  }, [id])
  const current = id && id === state.id ? state : undefined
  return { loading: Boolean(id && !current), result: current?.result, error: current?.error }
}
