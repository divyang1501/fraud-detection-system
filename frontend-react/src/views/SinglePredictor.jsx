import React, { useState } from 'react';
import { 
  ShieldCheck, 
  ShieldAlert, 
  HelpCircle, 
  Wand2, 
  RefreshCw 
} from 'lucide-react';

export default function SinglePredictor() {
  const [time, setTime] = useState(0);
  const [amount, setAmount] = useState(12.50);
  const [vFeatures, setVFeatures] = useState(() => {
    const initial = {};
    for (let i = 1; i <= 28; i++) {
      initial[`V${i}`] = 0.0;
    }
    return initial;
  });
  
  const [activeVTab, setActiveVTab] = useState('v1_10');
  const [loading, setLoading] = useState(false);
  const [prediction, setPrediction] = useState(null);

  // Handle single feature input change
  const handleVChange = (name, val) => {
    setVFeatures(prev => ({
      ...prev,
      [name]: parseFloat(val) || 0.0
    }));
  };

  // Preset templates for quick testing
  const loadPreset = (type) => {
    if (type === 'fraud') {
      setTime(150000);
      setAmount(999.00);
      // Set features matching historical extreme anomalies
      const fraudPreset = {};
      for (let i = 1; i <= 28; i++) {
        // Typically fraud on this dataset has highly negative V3, V5, V7, V14, V17
        if ([3, 5, 7, 14, 17].includes(i)) {
          fraudPreset[`V${i}`] = -6.5;
        } else if ([4, 11, 12].includes(i)) {
          fraudPreset[`V${i}`] = 5.0; // Positive indicators
        } else {
          fraudPreset[`V${i}`] = 0.1;
        }
      }
      setVFeatures(fraudPreset);
    } else {
      // Normal/Safe preset
      setTime(42000);
      setAmount(25.40);
      const safePreset = {};
      for (let i = 1; i <= 28; i++) {
        safePreset[`V${i}`] = 0.02 * (Math.random() - 0.5);
      }
      setVFeatures(safePreset);
    }
    setPrediction(null);
  };

  // Run prediction
  const handlePredict = async (e) => {
    e.preventDefault();
    setLoading(true);
    
    // Construct flat array: Time, V1-V28, Amount
    const features = [
      parseFloat(time) || 0.0,
      ...Array.from({ length: 28 }, (_, i) => vFeatures[`V${i + 1}`]),
      parseFloat(amount) || 0.0
    ];

    try {
      const res = await fetch('http://localhost:8000/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ features })
      });

      if (!res.ok) throw new Error('Model API offline');
      const data = await res.json();
      setPrediction(data);
    } catch (err) {
      alert(`Prediction failed: ${err.message}`);
    } finally {
      setLoading(false);
    }
  };

  // Reset inputs
  const handleReset = () => {
    setTime(0);
    setAmount(10.00);
    const cleared = {};
    for (let i = 1; i <= 28; i++) {
      cleared[`V${i}`] = 0.0;
    }
    setVFeatures(cleared);
    setPrediction(null);
  };

  // Needle degrees: 0% risk -> -90deg, 100% risk -> 90deg
  const riskPercent = prediction ? prediction.fraud_probability * 100 : 0;
  const needleRotation = -90 + (prediction ? prediction.fraud_probability * 180 : 0);
  
  // Dynamic color for filled track
  const getRiskColor = (prob) => {
    if (prob > 0.7) return '#ef4444'; // Red
    if (prob > 0.3) return '#f59e0b'; // Yellow
    return '#10b981'; // Green
  };

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Risk Assessor</h1>
          <p className="page-subtitle">Evaluate isolated transaction parameter vectors manually</p>
        </div>
      </div>

      <div className="grid-2col">
        {/* Input Form Panel */}
        <div className="glass-card">
          <h3 style={{ fontSize: '1.05rem', fontWeight: 600, marginBottom: '1.5rem' }}>Transaction Parameters</h3>
          
          <form onSubmit={handlePredict}>
            {/* Quick Presets */}
            <div style={{ display: 'flex', gap: '0.5rem', marginBottom: '1.5rem' }}>
              <span style={{ fontSize: '0.8rem', color: 'var(--text-secondary)', display: 'flex', alignItems: 'center' }}>Presets:</span>
              <button type="button" className="btn btn-secondary" style={{ padding: '0.35rem 0.75rem', fontSize: '0.75rem' }} onClick={() => loadPreset('safe')}>
                🟢 Legitimate Profile
              </button>
              <button type="button" className="btn btn-secondary" style={{ padding: '0.35rem 0.75rem', fontSize: '0.75rem' }} onClick={() => loadPreset('fraud')}>
                🔴 Fraudulent Profile
              </button>
            </div>

            {/* Time & Amount */}
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1.25rem', marginBottom: '1.25rem' }}>
              <div className="form-group">
                <label className="form-label">Time Offset (Seconds from reference)</label>
                <input 
                  type="number" 
                  className="form-input" 
                  value={time} 
                  onChange={(e) => setTime(e.target.value)} 
                  min="0"
                  step="1"
                />
              </div>
              <div className="form-group">
                <label className="form-label">Transaction Amount ($ USD)</label>
                <input 
                  type="number" 
                  className="form-input" 
                  value={amount} 
                  onChange={(e) => setAmount(e.target.value)} 
                  min="0.01"
                  step="0.01"
                  required
                />
              </div>
            </div>

            {/* V1-V28 tabs */}
            <div className="form-group">
              <label className="form-label" style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
                Anonymized PCA Elements (V1 - V28)
                <HelpCircle size={14} style={{ color: 'var(--text-muted)' }} title="Mathematical components mapped via principal components." />
              </label>

              <div className="tabs-container" style={{ margin: '0.5rem 0 1rem 0' }}>
                <button 
                  type="button" 
                  className={`tab-btn ${activeVTab === 'v1_10' ? 'active' : ''}`}
                  onClick={() => setActiveVTab('v1_10')}
                  style={{ fontSize: '0.85rem', padding: '0.5rem' }}
                >
                  V1 - V10
                </button>
                <button 
                  type="button" 
                  className={`tab-btn ${activeVTab === 'v11_20' ? 'active' : ''}`}
                  onClick={() => setActiveVTab('v11_20')}
                  style={{ fontSize: '0.85rem', padding: '0.5rem' }}
                >
                  V11 - V20
                </button>
                <button 
                  type="button" 
                  className={`tab-btn ${activeVTab === 'v21_28' ? 'active' : ''}`}
                  onClick={() => setActiveVTab('v21_28')}
                  style={{ fontSize: '0.85rem', padding: '0.5rem' }}
                >
                  V21 - V28
                </button>
              </div>

              <div className="input-tabs-box">
                {activeVTab === 'v1_10' && (
                  <div className="input-grid-three">
                    {Array.from({ length: 10 }, (_, i) => i + 1).map(num => (
                      <div className="form-group" key={num}>
                        <label className="form-label" style={{ fontSize: '0.75rem' }}>V{num}</label>
                        <input 
                          type="number" 
                          className="form-input" 
                          style={{ padding: '0.5rem', fontSize: '0.85rem' }}
                          value={vFeatures[`V${num}`]} 
                          onChange={(e) => handleVChange(`V${num}`, e.target.value)} 
                          step="0.0001"
                        />
                      </div>
                    ))}
                  </div>
                )}

                {activeVTab === 'v11_20' && (
                  <div className="input-grid-three">
                    {Array.from({ length: 10 }, (_, i) => i + 11).map(num => (
                      <div className="form-group" key={num}>
                        <label className="form-label" style={{ fontSize: '0.75rem' }}>V{num}</label>
                        <input 
                          type="number" 
                          className="form-input" 
                          style={{ padding: '0.5rem', fontSize: '0.85rem' }}
                          value={vFeatures[`V${num}`]} 
                          onChange={(e) => handleVChange(`V${num}`, e.target.value)} 
                          step="0.0001"
                        />
                      </div>
                    ))}
                  </div>
                )}

                {activeVTab === 'v21_28' && (
                  <div className="input-grid-three">
                    {Array.from({ length: 8 }, (_, i) => i + 21).map(num => (
                      <div className="form-group" key={num}>
                        <label className="form-label" style={{ fontSize: '0.75rem' }}>V{num}</label>
                        <input 
                          type="number" 
                          className="form-input" 
                          style={{ padding: '0.5rem', fontSize: '0.85rem' }}
                          value={vFeatures[`V${num}`]} 
                          onChange={(e) => handleVChange(`V${num}`, e.target.value)} 
                          step="0.0001"
                        />
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>

            <div style={{ display: 'flex', gap: '0.75rem', marginTop: '2rem' }}>
              <button 
                type="button" 
                className="btn btn-secondary" 
                onClick={handleReset}
                disabled={loading}
              >
                <RefreshCw size={16} /> Reset Parameters
              </button>
              <button 
                type="submit" 
                className="btn btn-primary" 
                style={{ flex: 1 }}
                disabled={loading}
              >
                {loading ? 'Evaluating...' : '🔮 Analyze Transaction Risk'}
              </button>
            </div>
          </form>
        </div>

        {/* Prediction Results Panel */}
        <div className="glass-card" style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', minHeight: '380px' }}>
          <h3 style={{ fontSize: '1.05rem', fontWeight: 600, width: '100%', textAlign: 'left', marginBottom: '1.5rem' }}>
            Risk Assessment Result
          </h3>

          {!prediction ? (
            <div style={{ textAlign: 'center', color: 'var(--text-secondary)', padding: '3rem 1.5rem', flex: 1, display: 'flex', flexDirection: 'column', justifyContent: 'center', alignItems: 'center' }}>
              <Wand2 size={48} style={{ color: 'var(--text-muted)', marginBottom: '1rem', opacity: 0.5 }} />
              <p style={{ fontWeight: 500, fontSize: '0.95rem' }}>Awaiting Input Parameters</p>
              <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)', marginTop: '0.25rem' }}>
                Load a template profile or enter values and click analyze to calculate XGBoost risk indicators.
              </p>
            </div>
          ) : (
            <div style={{ width: '100%', flex: 1, display: 'flex', flexDirection: 'column', alignItems: 'center' }}>
              {/* Dial Meter Widget */}
              <div className="gauge-visual">
                <div className="gauge-arc" />
                <div 
                  className="gauge-fill" 
                  style={{ 
                    borderColor: `${getRiskColor(prediction.fraud_probability)} ${getRiskColor(prediction.fraud_probability)} transparent transparent`,
                    transform: `rotate(${needleRotation}deg)`
                  }} 
                />
                <div 
                  className="gauge-needle" 
                  style={{ transform: `rotate(${needleRotation}deg)` }} 
                />
              </div>
              <div className="gauge-value-display" style={{ color: getRiskColor(prediction.fraud_probability) }}>
                {riskPercent.toFixed(1)}%
              </div>
              <span style={{ fontSize: '0.8rem', color: 'var(--text-secondary)', textTransform: 'uppercase', letterSpacing: '1px', fontWeight: 600, marginTop: '0.25rem' }}>
                Fraud Risk Index
              </span>

              {/* Status banner alerts */}
              <div style={{ width: '100%', marginTop: '2rem' }}>
                {prediction.is_fraud ? (
                  <div className="alert-banner danger">
                    <ShieldAlert size={20} />
                    <div>
                      <strong style={{ display: 'block', fontSize: '0.9rem' }}>TRANSACTION BLOCKED</strong>
                      <span style={{ fontSize: '0.8rem' }}>Calculated risk exceeds system parameters. Automated freeze measures initiated.</span>
                    </div>
                  </div>
                ) : (
                  <div className="alert-banner success">
                    <ShieldCheck size={20} />
                    <div>
                      <strong style={{ display: 'block', fontSize: '0.9rem' }}>TRANSACTION APPROVED</strong>
                      <span style={{ fontSize: '0.8rem' }}>Meets legitimate verification metrics. Behavior matches normal user profile.</span>
                    </div>
                  </div>
                )}
              </div>

              {/* Detail list */}
              <div className="table-container" style={{ width: '100%', marginTop: '1rem', border: 'none' }}>
                <table className="custom-table" style={{ fontSize: '0.85rem' }}>
                  <tbody>
                    <tr>
                      <td style={{ color: 'var(--text-secondary)', padding: '8px' }}>Verdict</td>
                      <td style={{ fontWeight: 600, textAlign: 'right', color: prediction.is_fraud ? '#ef4444' : '#10b981', padding: '8px' }}>
                        {prediction.is_fraud ? 'FRAUDULENT' : 'LEGITIMATE'}
                      </td>
                    </tr>
                    <tr>
                      <td style={{ color: 'var(--text-secondary)', padding: '8px' }}>Risk Assessment Level</td>
                      <td style={{ fontWeight: 600, textAlign: 'right', color: getRiskColor(prediction.fraud_probability), padding: '8px' }}>
                        {prediction.risk_level}
                      </td>
                    </tr>
                    <tr>
                      <td style={{ color: 'var(--text-secondary)', padding: '8px' }}>Amount Evaluated</td>
                      <td style={{ fontWeight: 600, textAlign: 'right', padding: '8px' }}>
                        ${parseFloat(amount).toFixed(2)}
                      </td>
                    </tr>
                    <tr>
                      <td style={{ color: 'var(--text-secondary)', padding: '8px' }}>Temporal Identifier</td>
                      <td style={{ textAlign: 'right', padding: '8px' }}>
                        {time}s
                      </td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
