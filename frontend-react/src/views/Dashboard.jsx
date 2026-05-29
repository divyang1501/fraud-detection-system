import React, { useState, useEffect, useRef } from 'react';
import { 
  Play, 
  Pause, 
  AlertTriangle, 
  ShieldCheck, 
  DollarSign, 
  Percent, 
  ListFilter,
  ShieldAlert
} from 'lucide-react';
import { 
  AreaChart, 
  Area, 
  XAxis, 
  YAxis, 
  Tooltip, 
  ResponsiveContainer,
  BarChart,
  Bar
} from 'recharts';

export default function Dashboard() {
  const [isPlaying, setIsPlaying] = useState(true);
  const [logs, setLogs] = useState([]);
  const [stats, setStats] = useState({
    totalChecked: 0,
    flaggedFraud: 0,
    totalVolume: 0,
    blockedVolume: 0
  });
  const [chartData, setChartData] = useState([]);
  const [alerts, setAlerts] = useState([]);
  
  const timerRef = useRef(null);

  // Fetch transaction helper
  const fetchLiveTransaction = async () => {
    try {
      const res = await fetch('http://localhost:8000/api/live-stream-transaction');
      if (!res.ok) throw new Error('API offline');
      const tx = await res.json();
      
      const newLog = {
        id: Date.now() + Math.random(),
        timestamp: new Date().toLocaleTimeString(),
        amount: tx.amount,
        time: tx.time,
        probability: tx.probability,
        isFraud: tx.is_fraud,
        riskLevel: tx.risk_level,
        trueClass: tx.true_class
      };

      // Update logs list (limit to 12 logs)
      setLogs(prev => [newLog, ...prev.slice(0, 11)]);

      // Update statistics
      setStats(prev => {
        const nextTotal = prev.totalChecked + 1;
        const nextFraud = prev.flaggedFraud + (tx.is_fraud ? 1 : 0);
        const nextVol = prev.totalVolume + tx.amount;
        const nextBlocked = prev.blockedVolume + (tx.is_fraud ? tx.amount : 0);
        return {
          totalChecked: nextTotal,
          flaggedFraud: nextFraud,
          totalVolume: nextVol,
          blockedVolume: nextBlocked
        };
      });

      // Update alerts if it is fraud
      if (tx.is_fraud) {
        setAlerts(prev => [newLog, ...prev.slice(0, 4)]);
      }

      // Update chart history (keep last 15 points)
      setChartData(prev => {
        const nextData = [
          ...prev, 
          { 
            time: newLog.timestamp, 
            amount: tx.amount, 
            risk: tx.probability * 100 
          }
        ];
        if (nextData.length > 15) return nextData.slice(1);
        return nextData;
      });

    } catch (err) {
      console.error("Live feed fetch error:", err);
    }
  };

  // Poll loop
  useEffect(() => {
    if (isPlaying) {
      // Immediate fetch
      fetchLiveTransaction();
      
      timerRef.current = setInterval(() => {
        fetchLiveTransaction();
      }, 2500);
    } else {
      if (timerRef.current) clearInterval(timerRef.current);
    }

    return () => {
      if (timerRef.current) clearInterval(timerRef.current);
    };
  }, [isPlaying]);

  // Derived metrics
  const fraudRate = stats.totalChecked > 0 
    ? ((stats.flaggedFraud / stats.totalChecked) * 100).toFixed(1) 
    : '0.0';

  const riskDataDistribution = [
    { name: 'Low Risk', count: logs.filter(l => l.riskLevel === 'LOW').length },
    { name: 'Med Risk', count: logs.filter(l => l.riskLevel === 'MEDIUM').length },
    { name: 'High Risk', count: logs.filter(l => l.riskLevel === 'HIGH').length }
  ];

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Real-Time Threat Telemetry</h1>
          <p className="page-subtitle">Live stream analyzer monitoring credit card transactions</p>
        </div>
        <div style={{ display: 'flex', gap: '0.75rem' }}>
          <button 
            className={`btn ${isPlaying ? 'btn-secondary' : 'btn-primary'}`} 
            onClick={() => setIsPlaying(!isPlaying)}
          >
            {isPlaying ? (
              <>
                <Pause size={16} /> Pause Live Feed
              </>
            ) : (
              <>
                <Play size={16} /> Resume Live Feed
              </>
            )}
          </button>
        </div>
      </div>

      {/* KPI Cards */}
      <div className="kpi-grid">
        <div className="glass-card kpi-card">
          <div className="kpi-header">
            <span>TRANSACTIONS ANALYZED</span>
            <div className="kpi-icon-container" style={{ backgroundColor: 'rgba(59, 130, 246, 0.1)', color: '#3b82f6' }}>
              <ListFilter size={18} />
            </div>
          </div>
          <div className="kpi-value">{stats.totalChecked.toLocaleString()}</div>
          <div className="kpi-trend" style={{ color: '#9ca3af' }}>
            System online & scanning...
          </div>
        </div>

        <div className="glass-card kpi-card">
          <div className="kpi-header">
            <span>FRAUD DETECTED</span>
            <div className="kpi-icon-container" style={{ backgroundColor: 'rgba(239, 68, 68, 0.1)', color: '#ef4444' }}>
              <ShieldAlert size={18} />
            </div>
          </div>
          <div className="kpi-value" style={{ color: stats.flaggedFraud > 0 ? '#ef4444' : 'inherit' }}>
            {stats.flaggedFraud.toLocaleString()}
          </div>
          <div className="kpi-trend" style={{ color: stats.flaggedFraud > 0 ? '#ef4444' : '#9ca3af' }}>
            Flagged items isolated
          </div>
        </div>

        <div className="glass-card kpi-card">
          <div className="kpi-header">
            <span>DETECTION RATE</span>
            <div className="kpi-icon-container" style={{ backgroundColor: 'rgba(245, 158, 11, 0.1)', color: '#f59e0b' }}>
              <Percent size={18} />
            </div>
          </div>
          <div className="kpi-value">{fraudRate}%</div>
          <div className="kpi-trend" style={{ color: '#9ca3af' }}>
            XGBoost confidence metrics
          </div>
        </div>

        <div className="glass-card kpi-card">
          <div className="kpi-header">
            <span>TOTAL BLOCKED AMT</span>
            <div className="kpi-icon-container" style={{ backgroundColor: 'rgba(16, 185, 129, 0.1)', color: '#10b981' }}>
              <DollarSign size={18} />
            </div>
          </div>
          <div className="kpi-value" style={{ color: '#10b981' }}>
            ${stats.blockedVolume.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}
          </div>
          <div className="kpi-trend" style={{ color: '#10b981' }}>
            Saved capital assets
          </div>
        </div>
      </div>

      {/* Main Grid: Terminal Log and Live Charts */}
      <div className="grid-2col">
        {/* Terminal Log */}
        <div className="glass-card terminal-container">
          <div className="terminal-header">
            <h3 style={{ fontSize: '1.05rem', fontWeight: 600 }}>Security Log Terminal</h3>
            <div className="system-status">
              <div 
                className="status-indicator" 
                style={{ 
                  backgroundColor: isPlaying ? '#10b981' : '#f59e0b',
                  animation: isPlaying ? 'pulse 1.5s infinite ease-in-out' : 'none'
                }}
              />
              <span>{isPlaying ? 'MONITORING ACTIVE' : 'MONITORING PAUSED'}</span>
            </div>
          </div>
          
          <div className="terminal-logs">
            {logs.length === 0 ? (
              <div style={{ color: '#6b7280', textAlign: 'center', padding: '4rem 0' }}>
                Waiting for incoming transaction stream...
              </div>
            ) : (
              logs.map((log) => (
                <div 
                  key={log.id} 
                  className={`log-entry ${log.isFraud ? 'danger' : log.riskLevel === 'MEDIUM' ? 'warning' : 'safe'}`}
                >
                  <span className="log-timestamp">[{log.timestamp}]</span>
                  <span className="log-msg">
                    TX amount <strong>${log.amount.toFixed(2)}</strong> (Time elapsed: {Math.floor(log.time)}s). 
                    Risk probability: <strong>{(log.probability * 100).toFixed(2)}%</strong>. 
                  </span>
                  <span className={`badge ${log.isFraud ? 'danger' : log.riskLevel === 'MEDIUM' ? 'warning' : 'safe'}`}>
                    {log.riskLevel} Risk
                  </span>
                </div>
              ))
            )}
          </div>
        </div>

        {/* Charts Panel */}
        <div className="glass-card" style={{ display: 'flex', flexDirection: 'column', height: '480px' }}>
          <h3 style={{ fontSize: '1.05rem', fontWeight: 600, marginBottom: '1.5rem' }}>Transaction Risk Profiler</h3>
          <div style={{ flex: 1, minHeight: 0 }}>
            {chartData.length < 2 ? (
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', height: '100%', color: '#6b7280', fontSize: '0.9rem' }}>
                Gathering live chart telemetry...
              </div>
            ) : (
              <ResponsiveContainer width="100%" height="95%">
                <AreaChart data={chartData} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
                  <defs>
                    <linearGradient id="colorRisk" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor="#3b82f6" stopOpacity={0.4}/>
                      <stop offset="95%" stopColor="#3b82f6" stopOpacity={0.0}/>
                    </linearGradient>
                  </defs>
                  <XAxis dataKey="time" stroke="#6b7280" fontSize={10} tickLine={false} />
                  <YAxis stroke="#6b7280" fontSize={10} tickLine={false} domain={[0, 100]} label={{ value: 'Risk Score (%)', angle: -90, position: 'insideLeft', offset: 10, style: { fill: '#6b7280', fontSize: '10px' } }} />
                  <Tooltip 
                    contentStyle={{ backgroundColor: '#111827', borderColor: 'rgba(255,255,255,0.08)', borderRadius: '8px', color: '#f3f4f6' }}
                    labelStyle={{ color: '#9ca3af' }}
                  />
                  <Area type="monotone" dataKey="risk" stroke="#3b82f6" strokeWidth={2} fillOpacity={1} fill="url(#colorRisk)" name="Fraud Probability %" />
                </AreaChart>
              </ResponsiveContainer>
            )}
          </div>
        </div>
      </div>

      {/* Alerts Grid Section */}
      <div className="glass-card" style={{ marginTop: '1.5rem' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '1.25rem' }}>
          <ShieldAlert size={20} style={{ color: '#ef4444' }} />
          <h3 style={{ fontSize: '1.1rem', fontWeight: 600 }}>Active High-Risk Isolated Threats</h3>
        </div>
        
        {alerts.length === 0 ? (
          <div style={{ padding: '2rem', textAlign: 'center', color: '#6b7280', fontSize: '0.9rem' }}>
            No high-risk fraud cases detected in this session yet.
          </div>
        ) : (
          <div className="table-container" style={{ border: 'none', marginTop: 0 }}>
            <table className="custom-table">
              <thead>
                <tr>
                  <th>Detection Time</th>
                  <th>Amount</th>
                  <th>PCA Time Ref</th>
                  <th>Calculated Risk</th>
                  <th>System Actions Taken</th>
                </tr>
              </thead>
              <tbody>
                {alerts.map((alert) => (
                  <tr key={alert.id}>
                    <td>{alert.timestamp}</td>
                    <td style={{ fontWeight: 600, color: '#ef4444' }}>${alert.amount.toFixed(2)}</td>
                    <td>{alert.time.toFixed(1)}s</td>
                    <td>
                      <span className="badge danger">
                        {(alert.probability * 100).toFixed(2)}% Risk
                      </span>
                    </td>
                    <td style={{ color: '#fca5a5', fontSize: '0.85rem' }}>
                      🚫 Transaction Rejected • Card Frozen • SMS Alert Dispatched
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
