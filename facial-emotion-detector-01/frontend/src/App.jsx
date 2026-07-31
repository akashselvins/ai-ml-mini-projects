import { useEffect, useRef, useState } from 'react'

const API_URL = 'http://localhost:8000'

export default function App() {
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState(null)
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const [cameraOpen, setCameraOpen] = useState(false)
  const videoRef = useRef(null)
  const streamRef = useRef(null)

  useEffect(() => () => stopCamera(), [])

  function selectImage(imageFile) {
    if (!imageFile) return
    if (!['image/jpeg', 'image/png', 'image/webp'].includes(imageFile.type)) {
      setError('Please choose a JPG, PNG, or WEBP image.')
      return
    }
    if (imageFile.size > 8 * 1024 * 1024) {
      setError('Choose an image smaller than 8 MB.')
      return
    }
    setFile(imageFile)
    setPreview(URL.createObjectURL(imageFile))
    setResult(null)
    setError('')
  }

  async function openCamera() {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: true })
      streamRef.current = stream
      setCameraOpen(true)
      setTimeout(() => { if (videoRef.current) videoRef.current.srcObject = stream }, 0)
    } catch {
      setError('Camera access was blocked. You can still upload an image.')
    }
  }

  function stopCamera() {
    streamRef.current?.getTracks().forEach((track) => track.stop())
    streamRef.current = null
    setCameraOpen(false)
  }

  function capturePhoto() {
    const video = videoRef.current
    if (!video) return
    const canvas = document.createElement('canvas')
    canvas.width = video.videoWidth
    canvas.height = video.videoHeight
    canvas.getContext('2d').drawImage(video, 0, 0)
    canvas.toBlob((blob) => {
      if (blob) selectImage(new File([blob], 'webcam-photo.jpg', { type: 'image/jpeg' }))
    }, 'image/jpeg', 0.92)
    stopCamera()
  }

  async function analyze() {
    if (!file) return setError('Upload an image or take a webcam photo first.')
    setLoading(true)
    setError('')
    setResult(null)
    const data = new FormData()
    data.append('file', file)
    try {
      const response = await fetch(`${API_URL}/predict`, { method: 'POST', body: data })
      const body = await response.json()
      if (!response.ok) throw new Error(body.detail || 'Prediction failed.')
      setResult(body)
    } catch (requestError) {
      setError(requestError.message || 'Could not connect to the API. Start the FastAPI server and try again.')
    } finally {
      setLoading(false)
    }
  }

  return (
    <main className="page-shell">
      <section className="hero">
        <p className="eyebrow">Deep learning mini project</p>
        <h1>Facial Emotion Detector</h1>
        <p className="subtitle">Upload a clear, front-facing photo or take a webcam snapshot to estimate its dominant facial expression.</p>
      </section>

      <section className="app-grid" aria-label="Emotion detector">
        <div className="card input-card">
          <h2>1. Add a photo</h2>
          {!cameraOpen && !preview && <label className="dropzone">
            <input type="file" accept="image/jpeg,image/png,image/webp" onChange={(event) => selectImage(event.target.files?.[0])} />
            <span className="upload-icon">↑</span><strong>Choose an image</strong><small>JPG, PNG, or WEBP · up to 8 MB</small>
          </label>}
          {cameraOpen && <div className="camera"><video ref={videoRef} autoPlay playsInline /><button onClick={capturePhoto}>Capture photo</button><button className="text-button" onClick={stopCamera}>Cancel</button></div>}
          {preview && !cameraOpen && <><img className="preview" src={preview} alt="Selected for emotion analysis" /><label className="replace"><input type="file" accept="image/jpeg,image/png,image/webp" onChange={(event) => selectImage(event.target.files?.[0])} />Replace image</label></>}
          {!cameraOpen && <button className="text-button camera-button" onClick={openCamera}>Use webcam instead</button>}
          <button className="primary-button" onClick={analyze} disabled={loading}>{loading ? 'Analyzing expression…' : 'Analyze emotion'}</button>
          {error && <p className="error" role="alert">{error}</p>}
        </div>

        <div className="card result-card">
          <h2>2. Prediction</h2>
          {!result && <div className="empty-state"><span>◌</span><p>Your emotion result will appear here.</p></div>}
          {result && <><div className="emotion"><span>Detected expression</span><strong>{result.emotion.label}</strong><b>{result.emotion.score}% confidence</b></div><div className="scores">{result.predictions.map((prediction) => <div className="score-row" key={prediction.label}><div><span>{prediction.label}</span><span>{prediction.score}%</span></div><i><i style={{ width: `${prediction.score}%` }} /></i></div>)}</div></>}
        </div>
      </section>
      <p className="notice">This tool estimates visible facial expressions, not a person's feelings or mental health. Results may be inaccurate.</p>
    </main>
  )
}
