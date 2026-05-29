import React, { useState, useEffect } from 'react';
import { 
  BarChart, 
  Bar, 
  Cell,
  XAxis, 
  YAxis, 
  Tooltip, 
  ResponsiveContainer, 
  LineChart, 
  Line 
} from 'recharts';
import { 
  Cpu, 
  Activity, 
  CheckCircle, 
  ShieldAlert, 
  TrendingUp, 
  Percent 
} from 'lucide-react';

export default function Diagnostics() {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    const fetchDiagnostics = async () => {
      try {
        const res = await fetch('http://localhost:8000/api/model-diagnostics');
        if (!res.ok) throw new Error('API server diagnostics endpoint failed');
        const json = await res.json();
        setData(json);
      } catch (err) {
        setError(err.message);
      } finally {
        setLoading(false);
      }
    };
    fetchDiagnostics();
  }, []);

  if (loading) {
    return (
      <div className="glass-card" style={{ textAlign: 'center', padding: '4rem 2rem' }}>
        <div style={{ fontSize: '1.25rem', fontWeight: 600, marginBottom: '0.5rem' }}>Analyzing XGBoost Model...</div>
        <p style={{ color: 'var(--text-secondary)', fontSize: '0.9rem' }}>Running evaluations on historical test data split...</p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="glass-card" style={{ padding: '2rem', borderLeft: '4px solid var(--color-danger)' }}>
        <h3 style={{ color: 'var(--color-danger)', display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.5rem' }}>
          <ShieldAlert size={20} /> Diagnostics Offline
        </h3>
        <p style={{ color: 'var(--text-secondary)', fontSize: '0.9rem' }}>
          Could not communicate with the Python FastAPI server. Details: {error}
        </p>
      </div>
    );
  }

  const {
    accuracy,
    precision,
    recall,
    f1,
    roc_auc,
    pr_auc,
    confusion_matrix: cm,
    roc_curve: rocPoints,
    pr_curve: prPoints,
    feature_importance: featureImp
  } = data;

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Model Diagnostics</h1>
          <p className="page-subtitle">Evaluation metrics and intelligence configurations for the active XGBoost engine</p>
        </div>
      </div>

      {/* KPI Cards */}
      <div className="kpi-grid">
        <div className="glass-card kpi-card">
          <div className="kpi-header">
            <span>ACCURACY RATE</span>
            <div className="kpi-icon-container" style={{ backgroundColor: 'rgba(59, 130, 246, 0.1)', color: '#3b82f6' }}>
              <CheckCircle size={18} />
            </div>
          </div>
          <div className="kpi-value">{(accuracy * 100).toFixed(3)}%</div>
          <div className="kpi-trend" style={{ color: 'var(--color-success)' }}>
            High-precision fit
          </div>
        </div>

        <div className="glass-card kpi-card">
          <div className="kpi-header">
            <span>F1-SCORE (FRAUD)</span>
            <div className="kpi-icon-container" style={{ backgroundColor: 'rgba(239, 68, 68, 0.1)', color: '#ef4444' }}>
              <ShieldAlert size={18} />
            </div>
          </div>
          <div className="kpi-value">{(f1 * 100).toFixed(1)}%</div>
          <div className="kpi-trend" style={{ color: 'var(--text-secondary)' }}>
            Balanced recall/precision
          </div>
        </div>

        <div className="glass-card kpi-card">
          <div className="kpi-header">
            <span>ROC-AUC SCORE</span>
            <div className="kpi-icon-container" style={{ backgroundColor: 'rgba(245, 158, 11, 0.1)', color: '#f59e0b' }}>
              <TrendingUp size={18} />
            </div>
          </div>
          <div className="kpi-value">{(roc_auc * 100).toFixed(2)}%</div>
          <div className="kpi-trend" style={{ color: 'var(--color-success)' }}>
            Discriminatory power
          </div>
        </div>

        <div className="glass-card kpi-card">
          <div className="kpi-header">
            <span>PR-AUC SCORE</span>
            <div className="kpi-icon-container" style={{ backgroundColor: 'rgba(16, 185, 129, 0.1)', color: '#10b981' }}>
              <Percent size={18} />
            </div>
          </div>
          <div className="kpi-value">{(pr_auc * 100).toFixed(2)}%</div>
          <div className="kpi-trend" style={{ color: 'var(--text-secondary)' }}>
            Area under PR Curve
          </div>
        </div>
      </div>

      <div className="grid-equal-2col">
        {/* Confusion Matrix Card */}
        <div className="glass-card" style={{ display: 'flex', flexDirection: 'column', height: '400px' }}>
          <h3 style={{ fontSize: '1.05rem', fontWeight: 600, marginBottom: '1.5rem' }}>Confusion Matrix (Test Split)</h3>
          
          <div style={{ flex: 1, display: 'flex', flexDirection: 'column', justifyContent: 'center', alignItems: 'center' }}>
            <div style={{ display: 'grid', gridTemplateColumns: '110px 120px 120px', gap: '6px', textAlign: 'center' }}>
              <div></div>
              <div style={{ fontSize: '0.8rem', fontWeight: 600, color: 'var(--text-secondary)' }}>Actual Legitimate</div>
              <div style={{ fontSize: '0.8rem', fontWeight: 600, color: 'var(--text-secondary)' }}>Actual Fraudulent</div>
              
              <div style={{ fontSize: '0.8rem', fontWeight: 600, color: 'var(--text-secondary)', display: 'flex', alignItems: 'center', justifyContent: 'flex-end', paddingRight: '12px' }}>
                Predicted Legitimate
              </div>
              <div style={{ padding: '2rem 0.5rem', background: 'rgba(16, 185, 129, 0.12)', border: '1px solid rgba(16,185,129,0.25)', borderRadius: '6px' }}>
                <div style={{ fontWeight: 700, fontSize: '1.25rem' }}>{cm.tn.toLocaleString()}</div>
                <span style={{ fontSize: '0.7rem', color: 'var(--text-secondary)', textTransform: 'uppercase', fontWeight: 500 }}>True Negative</span>
              </div>
              <div style={{ padding: '2rem 0.5rem', background: 'rgba(239, 68, 68, 0.05)', border: '1px solid rgba(239,68,68,0.1)', borderRadius: '6px' }}>
                <div style={{ fontWeight: 700, fontSize: '1.25rem' }}>{cm.fn.toLocaleString()}</div>
                <span style={{ fontSize: '0.7rem', color: 'var(--text-secondary)', textTransform: 'uppercase', fontWeight: 500 }}>False Negative</span>
              </div>
              
              <div style={{ fontSize: '0.8rem', fontWeight: 600, color: 'var(--text-secondary)', display: 'flex', alignItems: 'center', justifyContent: 'flex-end', paddingRight: '12px' }}>
                Predicted Fraudulent
              </div>
              <div style={{ padding: '2rem 0.5rem', background: 'rgba(239, 68, 68, 0.05)', border: '1px solid rgba(239,68,68,0.1)', borderRadius: '6px' }}>
                <div style={{ fontWeight: 700, fontSize: '1.25rem' }}>{cm.fp.toLocaleString()}</div>
                <span style={{ fontSize: '0.7rem', color: 'var(--text-secondary)', textTransform: 'uppercase', fontWeight: 500 }}>False Positive</span>
              </div>
              <div style={{ padding: '2rem 0.5rem', background: 'rgba(239, 68, 68, 0.18)', border: '1px solid rgba(239,68,68,0.35)', borderRadius: '6px' }}>
                <div style={{ fontWeight: 700, fontSize: '1.25rem' }}>{cm.tp.toLocaleString()}</div>
                <span style={{ fontSize: '0.7rem', color: 'var(--text-secondary)', textTransform: 'uppercase', fontWeight: 500 }}>True Positive</span>
              </div>
            </div>
            
            <p style={{ color: 'var(--text-muted)', fontSize: '0.75rem', marginTop: '2rem', textAlign: 'center', maxWidth: '380px' }}>
              Note: Test set captures high imbalance typical in fraud detection. Accuracy is high, but F1, Precision, and Recall are key indicators.
            </p>
          </div>
        </div>

        {/* Global Feature Importance */}
        <div className="glass-card" style={{ display: 'flex', flexDirection: 'column', height: '400px' }}>
          <h3 style={{ fontSize: '1.05rem', fontWeight: 600, marginBottom: '1rem' }}>Global Feature Importance (XGBoost)</h3>
          <div style={{ flex: 1, minHeight: 0 }}>
            {featureImp && featureImp.length > 0 ? (
              <ResponsiveContainer width="100%" height="95%">
                <BarChart 
                  data={featureImp.slice(0, 15)} 
                  layout="vertical"
                  margin={{ top: 5, right: 15, left: -10, bottom: 5 }}
                >
                  <XAxis type="number" stroke="#6b7280" fontSize={9} tickLine={false} />
                  <YAxis type="category" dataKey="feature" stroke="#6b7280" fontSize={10} width={60} tickLine={false} />
                  <Tooltip 
                    contentStyle={{ backgroundColor: '#111827', borderColor: 'var(--border-color)', color: '#fff' }} 
                  />
                  <Bar dataKey="importance" name="Information Gain">
                    {featureImp.slice(0, 15).map((entry, index) => {
                      // Alternate colors to look dynamic
                      const color = index < 3 ? '#ef4444' : index < 8 ? '#f59e0b' : '#3b82f6';
                      return <Cell key={`cell-${index}`} fill={color} fillOpacity={0.8} />;
                    })}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            ) : (
              <p style={{ color: 'var(--text-muted)', fontSize: '0.9rem', textAlign: 'center', padding: '3rem' }}>No feature importance data loaded</p>
            )}
          </div>
        </div>
      </div>

      <div className="grid-equal-2col" style={{ marginTop: '1.5rem' }}>
        {/* ROC Curve */}
        <div className="glass-card" style={{ height: '380px', display: 'flex', flexDirection: 'column' }}>
          <div style={{ marginBottom: '1rem' }}>
            <h3 style={{ fontSize: '1rem', fontWeight: 600 }}>Receiver Operating Characteristic (ROC)</h3>
            <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>TPR vs FPR • Area = {roc_auc.toFixed(4)}</span>
          </div>
          <div style={{ flex: 1, minHeight: 0 }}>
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={rocPoints} margin={{ top: 10, right: 10, left: -25, bottom: 0 }}>
                <XAxis dataKey="x" type="number" domain={[0, 1]} stroke="#6b7280" fontSize={10} tickLine={false} label={{ value: 'FPR', position: 'insideBottomRight', offset: -5, style: { fill: '#6b7280', fontSize: 10 } }} />
                <YAxis dataKey="y" type="number" domain={[0, 1]} stroke="#6b7280" fontSize={10} tickLine={false} label={{ value: 'TPR', angle: -90, position: 'insideLeft', offset: 10, style: { fill: '#6b7280', fontSize: 10 } }} />
                <Tooltip contentStyle={{ backgroundColor: '#111827', borderColor: 'var(--border-color)', color: '#fff' }} />
                <Line type="monotone" dataKey="y" stroke="#3b82f6" strokeWidth={2.5} dot={false} name="ROC Curve" />
                {/* Diagonal baseline */}
                <Line type="linear" dataKey="x" stroke="#4b5563" strokeDasharray="3 3" dot={false} name="Random" />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* PR Curve */}
        <div className="glass-card" style={{ height: '380px', display: 'flex', flexDirection: 'column' }}>
          <div style={{ marginBottom: '1rem' }}>
            <h3 style={{ fontSize: '1rem', fontWeight: 600 }}>Precision-Recall Curve (PR-AUC)</h3>
            <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>Precision vs Recall • Area = {pr_auc.toFixed(4)}</span>
          </div>
          <div style={{ flex: 1, minHeight: 0 }}>
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={prPoints} margin={{ top: 10, right: 10, left: -25, bottom: 0 }}>
                <XAxis dataKey="x" type="number" domain={[0, 1]} stroke="#6b7280" fontSize={10} tickLine={false} label={{ value: 'Recall', position: 'insideBottomRight', offset: -5, style: { fill: '#6b7280', fontSize: 10 } }} />
                <YAxis dataKey="y" type="number" domain={[0, 1]} stroke="#6b7280" fontSize={10} tickLine={false} label={{ value: 'Precision', angle: -90, position: 'insideLeft', offset: 10, style: { fill: '#6b7280', fontSize: 10 } }} />
                <Tooltip contentStyle={{ backgroundColor: '#111827', borderColor: 'var(--border-color)', color: '#fff' }} />
                <Line type="monotone" dataKey="y" stroke="#f59e0b" strokeWidth={2.5} dot={false} name="Precision" />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Model Optimization summary */}
      <div className="glass-card" style={{ marginTop: '1.5rem' }}>
        <h3 style={{ fontSize: '1.05rem', fontWeight: 600, display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '1rem' }}>
          <Cpu size={18} style={{ color: 'var(--color-primary)' }} /> Engine Specifications & Pipeline Configuration
        </h3>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: '1.5rem', fontSize: '0.85rem' }}>
          <div>
            <strong style={{ display: 'block', color: 'var(--text-secondary)', marginBottom: '0.25rem' }}>Core Estimator</strong>
            <span style={{ color: 'var(--text-primary)' }}>XGBoost Classifier (`XGBClassifier`)</span>
          </div>
          <div>
            <strong style={{ display: 'block', color: 'var(--text-secondary)', marginBottom: '0.25rem' }}>Hyperparameters</strong>
            <span style={{ color: 'var(--text-primary)' }}>estimators=200, depth=6, lr=0.1, random_state=42</span>
          </div>
          <div>
            <strong style={{ display: 'block', color: 'var(--text-secondary)', marginBottom: '0.25rem' }}>Imbalance Handling</strong>
            <span style={{ color: 'var(--text-primary)' }}>SMOTE (Training) + Scale Pos Weight (Ratio)</span>
          </div>
          <div>
            <strong style={{ display: 'block', color: 'var(--text-secondary)', marginBottom: '0.25rem' }}>Evaluation Metric</strong>
            <span style={{ color: 'var(--text-primary)' }}>Area Under Precision-Recall Curve (AUCPR)</span>
          </div>
        </div>
      </div>
    </div>
  );
}
