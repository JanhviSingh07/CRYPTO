import React, { useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import './replay.css'

async function read(path, signal) {
  const response = await fetch(path, { signal })
  const data = await response.json()
  if (!response.ok) throw new Error(data.detail || 'Replay request failed.')
  return data
}

function clock(value) {
  return value ? new Date(value).toISOString().slice(11, 19) + ' UTC' : '—'
}

function ReplayChart({ event, position }) {
  const canvas = useRef(null)
  useEffect(() => {
    const node = canvas.current
    if (!node || !event?.points.length) return
    function draw() {
      const width = node.clientWidth
      const height = node.clientHeight
      const ratio = window.devicePixelRatio || 1
      node.width = width * ratio
      node.height = height * ratio
      const ctx = node.getContext('2d')
      const palette = getComputedStyle(node)
      const themeColor = (name) => palette.getPropertyValue(name).trim()
      ctx.scale(ratio, ratio)
      const { points, announcement, peak } = event
      const shown = points.slice(0, position + 1)
      // Use the whole time range for stable playback. Price scale uses only revealed rows.
      const start = Date.parse(points[0].time)
      const duration = Math.max(Date.parse(points.at(-1).time) - start, 1)
      const x = (time) => 58 + (Date.parse(time) - start) / duration * (width - 78)
      const low = Math.min(...shown.map((point) => point.close))
      const high = Math.max(...shown.map((point) => point.close))
      const spread = high - low || Math.max(high * 0.01, 1e-12)
      const y = (price) => height - 33 - ((price - low) / spread) * (height - 65)
      ctx.font = '11px system-ui'
      for (let i = 0; i < 4; i++) {
        const value = low + (spread * i) / 3
        ctx.strokeStyle = themeColor('--chart-grid')
        ctx.beginPath()
        ctx.moveTo(58, y(value))
        ctx.lineTo(width - 20, y(value))
        ctx.stroke()
        ctx.fillStyle = themeColor('--text-muted')
        ctx.fillText(value.toPrecision(4), 4, y(value) + 4)
      }
      const currentTime = Date.parse(shown.at(-1).time)
      ctx.lineWidth = 2
      for (const [time, color] of [[announcement, themeColor('--chart-announcement')], [peak, themeColor('--chart-peak')]]) {
        const stamp = Date.parse(time)
        if (stamp < start || stamp > currentTime) continue
        ctx.strokeStyle = color
        ctx.setLineDash([4, 4])
        ctx.beginPath()
        ctx.moveTo(x(time), 20)
        ctx.lineTo(x(time), height - 24)
        ctx.stroke()
        ctx.setLineDash([])
      }
      ctx.strokeStyle = themeColor('--chart-price')
      ctx.lineWidth = 2
      ctx.beginPath()
      shown.forEach((point, i) => {
        if (i === 0) ctx.moveTo(x(point.time), y(point.close))
        else ctx.lineTo(x(point.time), y(point.close))
      })
      ctx.stroke()
      for (const point of shown.filter((bar) => bar.recorded_alert)) {
        ctx.fillStyle = themeColor('--chart-alert')
        ctx.beginPath()
        ctx.arc(x(point.time), y(point.close), 5, 0, 2 * Math.PI)
        ctx.fill()
      }
    }
    draw()
    const observer = new ResizeObserver(draw)
    observer.observe(node)
    return () => observer.disconnect()
  }, [event, position])
  return <canvas ref={canvas} aria-label="Historical closing price with announcement, peak and recorded alert markers" />
}

function PostAlertStudy() {
  const [unavailable, setUnavailable] = useState(false)
  return <section className="panel post-alert-study" aria-labelledby="post-alert-title">
    <h2 id="post-alert-title">Post-alert price path</h2>
    <p>Historical chronological test. Matched event alerts and sampled quiet-day alerts.</p>
    {unavailable
      ? <p role="status">Run the post-alert study to generate the chart.</p>
      : <img src="/api/post-alert-study/figure" onError={() => setUnavailable(true)}
          loading="lazy" alt="Median returns 1, 5 and 15 minutes after XGBoost alerts, with confidence intervals and sample counts" />}
  </section>
}

function App() {
  const [events, setEvents] = useState([])
  const [selected, setSelected] = useState('')
  const [event, setEvent] = useState(null)
  const [position, setPosition] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    const request = new AbortController()
    read('/api/events', request.signal).then((list) => {
      setEvents(list)
      const first = list.find((item) => item.has_recorded_match) ?? list[0]
      if (first) setSelected(first.id)
    }).catch((err) => { if (err.name !== 'AbortError') setError(err.message) })
    return () => request.abort()
  }, [])

  useEffect(() => {
    if (!selected) return
    const request = new AbortController()
    setEvent(null)
    setError('')
    setPosition(0)
    setPlaying(false)
    read('/api/replay/' + encodeURIComponent(selected), request.signal)
      .then(setEvent)
      .catch((err) => { if (err.name !== 'AbortError') setError(err.message) })
    return () => request.abort()
  }, [selected])

  const last = (event?.points.length ?? 1) - 1
  useEffect(() => {
    if (!playing || position >= last) return
    const timer = setTimeout(() => setPosition((value) => value + 1), 350)
    return () => clearTimeout(timer)
  }, [playing, position, last])
  const point = event?.points[position]
  const finished = position >= last

  return <main>
    <header><p>Historical replay</p><h1>Crypto Manipulation Detector</h1></header>
    <label htmlFor="event">Replay event</label>
    <select id="event" value={selected} onChange={(e) => setSelected(e.target.value)}>
      {events.map((item) => <option key={item.id} value={item.id}>
        {item.pair} · {item.announcement.slice(0, 16).replace('T', ' ')} UTC · {item.split.replaceAll('_', ' ')}
      </option>)}
    </select>
    {error && <p role="alert" className="error">{error}</p>}
    {!event && !error && <p role="status">Loading replay…</p>}
    {event && point && <>
      <section className="stats" aria-label="Current replay candle">
        <div><span>Candle close</span><strong>{clock(point.time)}</strong></div>
        <div><span>Close price</span><strong>{point.close.toPrecision(6)} BTC</strong></div>
        <div><span>XGBoost score</span><strong>{point.score.toFixed(4)}</strong></div>
        <div><span>Validation threshold</span><strong>{event.threshold?.toFixed(4) ?? 'Disabled'}</strong></div>
      </section>
      <section className="panel">
        <div className="legend">
          <span className="price">Closing price</span><span className="announcement">Announcement</span>
          <span className="peak">Observed peak</span><span className="alert">Recorded alert</span>
        </div>
        <ReplayChart event={event} position={position} />
        <div className="controls">
          <button onClick={() => {
            if (finished) { setPosition(0); setPlaying(true) }
            else setPlaying(!playing)
          }}>{finished ? 'Replay' : playing ? 'Pause' : 'Play'}</button>
          <input aria-label="Replay candle" type="range" min="0" max={last} value={position}
            onChange={(e) => { setPosition(Number(e.target.value)); setPlaying(false) }} />
          <span>{position + 1}/{last + 1}</span>
        </div>
        <p className="status">{point.recorded_alert
          ? point.matched_this_event ? 'Recorded alert matched this event' : 'Recorded alert'
          : point.passes_threshold ? 'Above threshold · no recorded emission' : 'Below alert threshold'}</p>
      </section>
    </>}
    <PostAlertStudy />
  </main>
}

createRoot(document.getElementById('root')).render(<App />)
