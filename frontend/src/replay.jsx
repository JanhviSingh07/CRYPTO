import React, { useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import './replay.css'

async function read(path, signal, method = 'GET') {
  const response = await fetch(path, { signal, cache: 'no-store', method })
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

function signedMargin(value) {
  return (value > 0 ? '+' : '') + value.toFixed(3)
}

function AlertExplanation({ explanation, time }) {
  if (!explanation) return null
  return <section className="panel alert-explanation" aria-labelledby="alert-explanation-title">
    <h2 id="alert-explanation-title">Why the model flagged this candle</h2>
    <p>Recorded alert at {clock(time)}. TreeSHAP shows the five features with the largest impact on the model score.</p>
    <div className="live-table-wrap">
      <table className="live-table">
        <thead><tr><th scope="col">Feature</th><th scope="col">Candle value</th>
          <th scope="col">Contribution (log-odds)</th></tr></thead>
        <tbody>{explanation.top_features.map(({ name, value, contribution }) =>
          <tr key={name}>
            <th scope="row">{name.replaceAll('_', ' ')}</th>
            <td>{value.toPrecision(4)}</td>
            <td>{signedMargin(contribution)}</td>
          </tr>)}</tbody>
      </table>
    </div>
    <details>
      <summary>How to read the contributions</summary>
      <p>Positive contributions raise the score and negative contributions lower it.
        The model combines these values on the log-odds scale before converting to its displayed score.</p>
      <p>Base margin {signedMargin(explanation.base_margin)}.
        Other feature contributions total {signedMargin(explanation.remaining_margin)}.</p>
    </details>
  </section>
}

function HistoricalReplay() {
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
  const firstAlert = event?.points.findIndex((candle) => candle.recorded_alert) ?? -1

  return <>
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
        {firstAlert >= 0 && <button className="jump-alert" onClick={() => {
          setPlaying(false)
          setPosition(firstAlert)
        }}>Jump to first alert</button>}
        <p className="status">{point.recorded_alert
          ? point.matched_this_event ? 'Recorded alert matched this event' : 'Recorded alert'
          : point.passes_threshold ? 'Above threshold · no recorded emission' : 'Below alert threshold'}</p>
      </section>
      <AlertExplanation explanation={point.explanation} time={point.time} />
    </>}
    <PostAlertStudy />
  </>
}

const feedStatus = {
  connecting: 'Connecting to Binance',
  reconnecting: 'Reconnecting to Binance',
  awaiting_close: 'Connected · waiting for a closed candle',
  live: 'Live feed',
  stale: 'Connected · last candle is stale',
}

const priceFormat = new Intl.NumberFormat('en-US', {
  minimumFractionDigits: 2,
  maximumFractionDigits: 2,
})

function LiveFeaturePanel({ features }) {
  const [result, setResult] = useState(null)
  const [checking, setChecking] = useState(false)
  const ready = features?.state === 'ready'
  const onWebSocket = features?.source === 'websocket'

  async function verify() {
    setChecking(true)
    setResult(null)
    try {
      setResult(await read('/api/live/features/check', undefined, 'POST'))
    } catch (error) {
      setResult({ message: error.message })
    } finally {
      setChecking(false)
    }
  }

  return <section className="live-feature-panel" aria-labelledby="live-features-title">
    <div className="live-heading">
      <h3 id="live-features-title">Rolling features</h3>
      <span className="feed-status">{ready ? '14 features ready' :
        features?.state === 'invalid_window' ? 'Candle window needs repair' :
        `Warm-up: ${features?.consecutive_candles ?? 0}/${features?.required_candles ?? 31} candles`}</span>
    </div>
    {ready && <p className="feature-source">
      Latest feature row · {clock(features.close_ms)} · {onWebSocket ? 'Binance WebSocket' : 'Binance REST history'}
    </p>}
    <div className="feature-actions">
      <button disabled={!ready || !onWebSocket || checking} onClick={verify}>
        {checking ? 'Checking…' : 'Check offline parity'}
      </button>
      {ready && !onWebSocket && <span>Available after the next WebSocket candle closes.</span>}
    </div>
    {result && <p className="feature-result" role="status">{result.message ??
      (result.passed ? `Parity passed · ${result.features}/${result.features} features match · ${clock(result.close_ms)}`
        : `Parity mismatch · ${result.mismatched_features.join(', ')}`)}</p>}
    {ready && <details className="feature-values">
      <summary>View feature values</summary>
      <dl>{Object.entries(features.values).map(([name, value]) =>
        <div key={name}><dt>{name.replaceAll('_', ' ')}</dt><dd>{value.toPrecision(5)}</dd></div>
      )}</dl>
    </details>}
  </section>
}

const scoringStatus = {
  awaiting_websocket: 'Waiting for a closed WebSocket candle',
  awaiting_features: 'Waiting for a complete feature window',
  model_unavailable: 'Reference model or saved policy unavailable',
}

const scoringDecisions = {
  below_threshold: 'Below threshold',
  cooldown: 'Above threshold · alert suppressed by cooldown',
  demo_alert: 'Demo alert emitted',
  alerts_disabled: 'Saved policy disables alerts',
}

function LiveScorePanel({ scoring, isCurrent }) {
  const scored = scoring?.state === 'scored'
  return <section className="live-feature-panel live-score-panel" aria-labelledby="live-score-title">
    <div className="live-heading">
      <h3 id="live-score-title">Live XGBoost score</h3>
      <span className="feed-status">Experimental</span>
    </div>
    <p className="feature-source">Uses the historical validation threshold. Live performance is unvalidated.</p>
    {scored ? <>
      <dl className="live-stats">
        <div><dt>Model score</dt><dd>{scoring.score.toFixed(6)}</dd></div>
        <div><dt>Validation threshold</dt><dd>{scoring.threshold?.toFixed(6) ?? 'Disabled'}</dd></div>
        <div><dt>Scored candle close</dt><dd>{clock(scoring.close_ms)}</dd></div>
      </dl>
      <p className="score-decision" role="status">
        {!isCurrent && 'Last scored candle · '}{scoringDecisions[scoring.decision]}
      </p>
    </> : <p className="score-decision" role="status">
      {scoringStatus[scoring?.state] ?? 'Waiting for live data'}
    </p>}
    {scoring?.last_alert_close_ms != null &&
      <p className="feature-source">Last demo alert this session · {clock(scoring.last_alert_close_ms)}</p>}
  </section>
}

function LiveCandles() {
  const [snapshot, setSnapshot] = useState(null)
  const [error, setError] = useState(false)

  useEffect(() => {
    const request = new AbortController()
    let timer
    async function refresh() {
      try {
        const data = await read('/api/live', request.signal)
        if (request.signal.aborted) return
        setSnapshot(data)
        setError(false)
      } catch {
        if (request.signal.aborted) return
        setError(true)
      }
      if (!request.signal.aborted) timer = setTimeout(refresh, 2000)
    }
    refresh()
    return () => {
      request.abort()
      clearTimeout(timer)
    }
  }, [])

  const last = snapshot?.candles[0]
  const status = error ? 'Local API unavailable · retrying' :
    snapshot ? feedStatus[snapshot.status] : 'Connecting to local API'
  const age = snapshot?.last_candle_age_ms
  return <section className="panel live-panel" aria-labelledby="live-title">
    <div className="live-heading">
      <h2 id="live-title">BTC/USDT · Binance Spot</h2>
      <p className="feed-status" role="status">{status}</p>
    </div>
    <dl className="live-stats">
      <div><dt>Last closed price</dt><dd>{last ? priceFormat.format(last.close) + ' USDT' : '—'}</dd></div>
      <div><dt>Last candle close</dt><dd>{clock(last?.close_ms)}</dd></div>
      <div><dt>Candle age</dt><dd>{age == null ? '—' : Math.floor(age / 1000) + ' s'}</dd></div>
      <div><dt>Missing minutes between closes</dt><dd>{snapshot?.missed_minutes ?? '—'}</dd></div>
    </dl>
    <LiveScorePanel scoring={snapshot?.scoring} isCurrent={!error && snapshot?.status === 'live'} />
    <LiveFeaturePanel features={snapshot?.features} />
    {last && <div className="live-table-wrap">
      <table className="live-table">
        <caption>Recent closed one-minute candles</caption>
        <thead><tr><th scope="col">Close time</th><th scope="col">Close (USDT)</th><th scope="col">Volume (BTC)</th></tr></thead>
        <tbody>
          {snapshot.candles.slice(0, 10).map((candle) => <tr key={candle.open_ms}>
            <td>{clock(candle.close_ms)}</td>
            <td>{priceFormat.format(candle.close)}</td>
            <td>{candle.volume.toFixed(4)}</td>
          </tr>)}
        </tbody>
      </table>
    </div>}
  </section>
}

function App() {
  const [view, setView] = useState('replay')
  return <main>
    <header><p>{view === 'replay' ? 'Historical replay' : 'Live market data'}</p>
      <h1>Crypto Manipulation Detector</h1></header>
    <nav className="view-switch" aria-label="Dashboard view">
      <button aria-pressed={view === 'replay'} onClick={() => setView('replay')}>Historical replay</button>
      <button aria-pressed={view === 'live'} onClick={() => setView('live')}>Live candles</button>
    </nav>
    {view === 'replay' ? <HistoricalReplay /> : <LiveCandles />}
  </main>
}

createRoot(document.getElementById('root')).render(<App />)
