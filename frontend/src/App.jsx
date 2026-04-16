import { useEffect, useMemo, useState } from 'react';

const API_BASE = 'http://127.0.0.1:8000';
const CAMERAS = [0, 1, 2, 3];
const ROTATION_INTERVAL_MS = 6000; // Auto-rotate every 6 seconds

function statusClass(status) {
  return status?.toLowerCase() === 'good' ? 'good' : 'defective';
}

export default function App() {
  const [cameraStatus, setCameraStatus] = useState({});
  const [activeCam, setActiveCam] = useState(0);
  const [autoRotate, setAutoRotate] = useState(true);

  // Poll the latest statuses from the log
  useEffect(() => {
    const fetchStatus = async () => {
      try {
        const res = await fetch(`${API_BASE}/latest-status`);
        if (!res.ok) return;
        const data = await res.json();
        setCameraStatus(data.cameras || {});
      } catch (err) {
        console.error('Status fetch failed', err);
      }
    };

    fetchStatus();
    const id = setInterval(fetchStatus, 2000);
    return () => clearInterval(id);
  }, []);

  // Auto-rotate the active camera to save bandwidth/resources (one by one)
  useEffect(() => {
    if (!autoRotate) return;
    const rotId = setInterval(() => {
      setActiveCam((prev) => (prev + 1) % CAMERAS.length);
    }, ROTATION_INTERVAL_MS);
    return () => clearInterval(rotId);
  }, [autoRotate]);

  const alerts = useMemo(() => {
    return CAMERAS
      .map((cam) => ({ cam, info: cameraStatus[String(cam)] || cameraStatus[cam] }))
      .filter((entry) => entry.info && entry.info.status?.toLowerCase() === 'defective');
  }, [cameraStatus]);

  // Derived info for the currently active single camera
  const info = cameraStatus[String(activeCam)] || cameraStatus[activeCam] || {};
  const label = info.status || 'Loading...';
  const confidence = info.confidence != null ? `${(info.confidence * 100).toFixed(1)}%` : '--';

  return (
    <div className="layout">
      <header className="hero">
        <div>
          <p className="kicker">Factory Vision Control — Sequential Mode</p>
          <h1>Tyre Health Live Monitor</h1>
        </div>
        <div className="legend">
          <span><i className="dot good" /> Good</span>
          <span><i className="dot defective" /> Defective</span>
        </div>
      </header>

      <div className="controls">
        <div className="cam-selector">
          {CAMERAS.map((cam) => (
            <button 
              key={cam} 
              className={activeCam === cam ? 'active' : ''}
              onClick={() => {
                setActiveCam(cam);
                setAutoRotate(false); 
              }}
            >
              Cam {cam}
            </button>
          ))}
        </div>
        <button 
          className={`toggle ${autoRotate ? 'active' : ''}`}
          onClick={() => setAutoRotate(!autoRotate)}
        >
          {autoRotate ? 'Auto-Rotate ON' : 'Auto-Rotate OFF'}
        </button>
      </div>

      <main className="grid">
        <section className="cam-card">
          <div className="cam-head">
            <h2>Camera {activeCam} Feed</h2>
            <span className={`badge ${statusClass(label)}`}>{label}</span>
          </div>
          
          {/* Using a key forces React to completely destroy and re-create the img element when picking a new camera, correctly destroying the old MJPEG stream connection to the backend */}
          <div className="video-container">
               <img 
                 key={activeCam} 
                 src={`${API_BASE}/stream?camera=${activeCam}`} 
                 alt={`Camera ${activeCam} stream`} 
                 loading="lazy" 
               />
          </div>
          
          <div className="metrics">
            <p>Confidence: <strong>{confidence}</strong></p>
            <p>Crack Detection: <strong>{info.crack_score ?? '--'}</strong></p>
            <p>Wear Heuristic: <strong>{info.wear_score ?? '--'}</strong></p>
          </div>
        </section>
      </main>

      <aside className="alerts">
        <h3>Alerts Panel (All Cameras)</h3>
        {alerts.length === 0 ? (
          <p className="no-alert">No active defects across history</p>
        ) : (
          alerts.map((a) => (
            <article key={a.cam} className="alert-item">
              <p>Camera {a.cam} flagged Defective tyre</p>
              <small>Confidence {(a.info.confidence * 100).toFixed(1)}%</small>
            </article>
          ))
        )}
      </aside>
    </div>
  );
}
