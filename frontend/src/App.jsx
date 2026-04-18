import { useEffect, useRef, useState } from 'react'
import './App.css'

const API_BASE = 'http://127.0.0.1:8000'
const BACKEND_WS_URL = 'ws://127.0.0.1:8000/ws'

function App() {
  const canvasRef = useRef(null)
  const socketRef = useRef(null)

  const [isConnected, setIsConnected] = useState(false)
  const [lastMessage, setLastMessage] = useState('No backend message yet.')
  const [videoFile, setVideoFile] = useState(null)
  const [videoPreviewUrl, setVideoPreviewUrl] = useState('')
  const [isAnalyzing, setIsAnalyzing] = useState(false)
  const [errorMessage, setErrorMessage] = useState('')
  const [result, setResult] = useState(null)

  const [detModel, setDetModel] = useState('auto')
  const [segModel, setSegModel] = useState('auto')
  const [confidence, setConfidence] = useState(0.25)
  const [iou, setIou] = useState(0.45)
  const [frameStride, setFrameStride] = useState(8)
  const [maxFrames, setMaxFrames] = useState(360)
  const [useSegmentation, setUseSegmentation] = useState(true)

  useEffect(() => {
    let disposed = false
    const ws = new WebSocket(BACKEND_WS_URL)
    socketRef.current = ws

    ws.onopen = () => {
      if (disposed) {
        ws.close()
        return
      }
      setIsConnected(true)
    }
    ws.onmessage = (event) => {
      if (!disposed) {
        setLastMessage(event.data)
      }
    }
    ws.onerror = () => {
      if (!disposed) {
        setIsConnected(false)
      }
    }
    ws.onclose = () => {
      if (!disposed) {
        setIsConnected(false)
      }
    }

    return () => {
      disposed = true
      if (socketRef.current === ws) {
        socketRef.current = null
      }
      if (ws.readyState === WebSocket.OPEN) {
        ws.close(1000, 'App unmounted')
      }
    }
  }, [])

  useEffect(() => {
    return () => {
      if (videoPreviewUrl) {
        URL.revokeObjectURL(videoPreviewUrl)
      }
    }
  }, [videoPreviewUrl])

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) {
      return
    }

    const context = canvas.getContext('2d')
    if (!context) {
      return
    }

    const particles = Array.from({ length: 48 }, () => ({
      x: Math.random() * 1000,
      y: Math.random() * 600,
      vx: (Math.random() - 0.5) * 1.6,
      vy: (Math.random() - 0.5) * 1.6,
      radius: 1 + Math.random() * 2.8,
    }))

    let frame = 0
    let width = 0
    let height = 0

    const resizeCanvas = () => {
      const ratio = window.devicePixelRatio || 1
      const bounds = canvas.getBoundingClientRect()

      width = bounds.width
      height = bounds.height

      canvas.width = Math.floor(width * ratio)
      canvas.height = Math.floor(height * ratio)
      context.setTransform(ratio, 0, 0, ratio, 0, 0)
    }

    const render = () => {
      context.clearRect(0, 0, width, height)

      const glow = context.createRadialGradient(
        width * 0.75,
        height * 0.15,
        40,
        width * 0.75,
        height * 0.15,
        width * 0.8,
      )
      glow.addColorStop(0, 'rgba(255, 163, 72, 0.35)')
      glow.addColorStop(1, 'rgba(255, 163, 72, 0)')
      context.fillStyle = glow
      context.fillRect(0, 0, width, height)

      context.strokeStyle = 'rgba(115, 245, 221, 0.22)'
      for (let i = 0; i < particles.length; i += 1) {
        const a = particles[i]

        for (let j = i + 1; j < particles.length; j += 1) {
          const b = particles[j]
          const dx = a.x - b.x
          const dy = a.y - b.y
          const distance = Math.sqrt(dx * dx + dy * dy)

          if (distance < 90) {
            context.globalAlpha = 1 - distance / 90
            context.beginPath()
            context.moveTo(a.x, a.y)
            context.lineTo(b.x, b.y)
            context.stroke()
          }
        }
      }

      context.globalAlpha = 1
      particles.forEach((particle, index) => {
        particle.x += particle.vx
        particle.y += particle.vy

        if (particle.x < 0 || particle.x > width) {
          particle.vx *= -1
        }
        if (particle.y < 0 || particle.y > height) {
          particle.vy *= -1
        }

        context.beginPath()
        context.fillStyle = index % 3 === 0 ? '#9be7ff' : '#ffd089'
        context.arc(particle.x, particle.y, particle.radius, 0, Math.PI * 2)
        context.fill()
      })

      frame = window.requestAnimationFrame(render)
    }

    resizeCanvas()
    render()
    window.addEventListener('resize', resizeCanvas)

    return () => {
      window.cancelAnimationFrame(frame)
      window.removeEventListener('resize', resizeCanvas)
    }
  }, [])

  const handleVideoChange = (event) => {
    const file = event.target.files?.[0] ?? null
    setVideoFile(file)
    setResult(null)

    if (videoPreviewUrl) {
      URL.revokeObjectURL(videoPreviewUrl)
    }

    if (file) {
      setVideoPreviewUrl(URL.createObjectURL(file))
    } else {
      setVideoPreviewUrl('')
    }
  }

  const handleAnalyze = async (event) => {
    event.preventDefault()

    if (!videoFile) {
      setErrorMessage('Please select a video file first.')
      return
    }

    setErrorMessage('')
    setIsAnalyzing(true)
    setResult(null)

    const formData = new FormData()
    formData.append('video', videoFile)
    formData.append('det_model', detModel.trim() || 'auto')
    formData.append('seg_model', useSegmentation ? segModel.trim() || 'auto' : '')
    formData.append('confidence', String(confidence))
    formData.append('iou', String(iou))
    formData.append('frame_stride', String(frameStride))
    formData.append('max_frames', String(maxFrames))
    formData.append('use_segmentation', String(useSegmentation))
    formData.append('write_annotated_video', 'true')

    try {
      const response = await fetch(`${API_BASE}/api/analyze-video`, {
        method: 'POST',
        body: formData,
      })

      if (!response.ok) {
        let details = 'Backend request failed.'
        try {
          const payload = await response.json()
          details = payload.detail ?? details
        } catch {
          details = 'Backend returned an invalid response.'
        }
        throw new Error(details)
      }

      const payload = await response.json()
      setResult(payload)

      if (socketRef.current?.readyState === WebSocket.OPEN) {
        socketRef.current.send(`Analysis complete for job ${payload.job_id}`)
      }
    } catch (error) {
      setErrorMessage(error.message)
    } finally {
      setIsAnalyzing(false)
    }
  }

  return (
    <main className="app-shell">
      <header className="top-panel">
        <div>
          <p className="eyebrow">Underwater Waste Intelligence</p>
          <h1>Video Detection Pipeline</h1>
          <p className="subtext">
            Upload video, apply underwater preprocessing, detect waste, segment masks, and rank risk.
          </p>
        </div>
        <div className="status-wrap">
          <span className={`status-dot ${isConnected ? 'online' : 'offline'}`} />
          <span>{isConnected ? 'WebSocket Connected' : 'WebSocket Disconnected'}</span>
        </div>
      </header>

      <section className="canvas-card">
        <canvas ref={canvasRef} aria-label="Animated canvas background" />
      </section>

      <section className="control-card">
        <form className="form-grid" onSubmit={handleAnalyze}>
          <label className="field">
            <span>Video Input</span>
            <input type="file" accept="video/*" onChange={handleVideoChange} />
          </label>

          <label className="field">
            <span>Detector Model</span>
            <input value={detModel} onChange={(event) => setDetModel(event.target.value)} />
          </label>

          <label className="field">
            <span>Segmentation Model</span>
            <input
              value={segModel}
              onChange={(event) => setSegModel(event.target.value)}
              disabled={!useSegmentation}
            />
          </label>

          <label className="field">
            <span>Confidence</span>
            <input
              type="number"
              step="0.01"
              min="0.01"
              max="1"
              value={confidence}
              onChange={(event) => setConfidence(Number(event.target.value))}
            />
          </label>

          <label className="field">
            <span>IoU</span>
            <input
              type="number"
              step="0.01"
              min="0.01"
              max="1"
              value={iou}
              onChange={(event) => setIou(Number(event.target.value))}
            />
          </label>

          <label className="field">
            <span>Frame Stride</span>
            <input
              type="number"
              min="1"
              value={frameStride}
              onChange={(event) => setFrameStride(Number(event.target.value))}
            />
          </label>

          <label className="field">
            <span>Max Frames</span>
            <input
              type="number"
              min="1"
              value={maxFrames}
              onChange={(event) => setMaxFrames(Number(event.target.value))}
            />
          </label>

          <label className="toggle">
            <input
              type="checkbox"
              checked={useSegmentation}
              onChange={(event) => setUseSegmentation(event.target.checked)}
            />
            <span>Enable segmentation stage</span>
          </label>

          <button type="submit" disabled={isAnalyzing}>
            {isAnalyzing ? 'Analyzing...' : 'Run Detection'}
          </button>
        </form>

        {errorMessage && <p className="error-msg">{errorMessage}</p>}
      </section>

      <section className="video-grid">
        <article className="video-card">
          <h2>Input Video</h2>
          {videoPreviewUrl ? (
            <video src={videoPreviewUrl} controls preload="metadata" />
          ) : (
            <p>No input video selected yet.</p>
          )}
        </article>

      </section>

      <section className="ws-panel">
        <p className="message">Backend message: {lastMessage}</p>
      </section>

      {result && (
        <section className="result-card">
          <h2>Analysis Summary</h2>
          <div className="stats-grid">
            <div>
              <p className="stat-label">Frames Read</p>
              <p className="stat-value">{result.summary.frames_read}</p>
            </div>
            <div>
              <p className="stat-label">Frames Analyzed</p>
              <p className="stat-value">{result.summary.frames_analyzed}</p>
            </div>
            <div>
              <p className="stat-label">Detections</p>
              <p className="stat-value">{result.summary.total_detections}</p>
            </div>
            <div>
              <p className="stat-label">Average Severity</p>
              <p className="stat-value">{result.summary.avg_severity}</p>
            </div>
            <div>
              <p className="stat-label">Max Severity</p>
              <p className="stat-value">{result.summary.max_severity}</p>
            </div>
          </div>

          <h3>Class Risk Breakdown</h3>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Class</th>
                  <th>Count</th>
                  <th>Avg Confidence</th>
                  <th>Max Severity</th>
                </tr>
              </thead>
              <tbody>
                {result.class_summary.map((item) => (
                  <tr key={item.class_name}>
                    <td>{item.class_name}</td>
                    <td>{item.count}</td>
                    <td>{item.avg_confidence}</td>
                    <td>{item.max_severity}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </main>
  )
}

export default App
