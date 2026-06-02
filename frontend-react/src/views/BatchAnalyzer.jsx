import React, { useState } from 'react';
import { 
  UploadCloud, 
  Database, 
  FileText, 
  CheckCircle2, 
  Download, 
  SlidersHorizontal,
  ChevronLeft,
  ChevronRight,
  TrendingUp,
  Percent,
  DollarSign,
  ShieldAlert
} from 'lucide-react';
import { 
  PieChart, 
  Pie, 
  Cell, 
  ResponsiveContainer, 
  BarChart, 
  Bar, 
  XAxis, 
  YAxis, 
  Tooltip, 
  ScatterChart, 
  Scatter, 
  ZAxis,
  LineChart,
  Line,
  AreaChart,
  Area
} from 'recharts';

export default function BatchAnalyzer() {
  const [loading, setLoading] = useState(false);
  const [file, setFile] = useState(null);
  const [results, setResults] = useState(null);
  const [activeTab, setActiveTab] = useState('visuals');
  
  // Table Pagination & Filters
  const [riskFilter, setRiskFilter] = useState('ALL');
  const [sortField, setSortField] = useState('probability');
  const [sortOrder, setSortOrder] = useState('desc');
  const [currentPage, setCurrentPage] = useState(1);
  const itemsPerPage = 10;

  // Handle file select
  const handleFileChange = (e) => {
    if (e.target.files && e.target.files[0]) {
      setFile(e.target.files[0]);
      setResults(null);
    }
  };

  // Upload and analyze file
  const analyzeDataset = async (fileToUpload) => {
    setLoading(true);
    const formData = new FormData();
    formData.append('file', fileToUpload);

    try {
      const res = await fetch('http://localhost:8000/api/predict-batch', {
        method: 'POST',
        body: formData
      });

      if (!res.ok) {
        const errorDetail = await res.json();
        throw new Error(errorDetail.detail || 'Failed to analyze');
      }

      const data = await res.json();
      setResults(data);
      setCurrentPage(1);
    } catch (err) {
      alert(`Error: ${err.message}`);
    } finally {
      setLoading(false);
    }
  };

  // Convert JSON to CSV in-memory to trigger batch analysis for Sample Data
  const loadSampleDataset = async () => {
    setLoading(true);
    try {
      // Get sample JSON data
      const sampleRes = await fetch('http://localhost:8000/api/sample-data');
      if (!sampleRes.ok) throw new Error('Could not fetch sample data');
      const sampleJson = await sampleRes.json();

      if (sampleJson.length === 0) throw new Error('Sample dataset is empty');

      // Convert to CSV
      const headers = Object.keys(sampleJson[0]);
      const csvRows = [headers.join(',')];
      
      for (const row of sampleJson) {
        const values = headers.map(header => {
          const val = row[header];
          return typeof val === 'string' ? `"${val}"` : val;
        });
        csvRows.push(values.join(','));
      }
      
      const csvString = csvRows.join('\n');
      const blob = new Blob([csvString], { type: 'text/csv' });
      const mockFile = new File([blob], 'sample_evaluation_data.csv', { type: 'text/csv' });
      
      setFile(mockFile);
      await analyzeDataset(mockFile);
    } catch (err) {
      alert(`Sample data error: ${err.message}`);
      setLoading(false);
    }
  };

  // Trigger file download
  const downloadReport = () => {
    if (!results || !results.predictions) return;
    
    const hasDesc = !!results.predictions[0]?.description;
    const headers = hasDesc 
      ? ['Transaction_Details', 'Time', 'Amount', 'Fraud_Probability', 'Risk_Level', 'Predicted_Class']
      : ['Time', 'Amount', 'Fraud_Probability', 'Risk_Level', 'Predicted_Class'];
      
    const csvRows = [headers.join(',')];
    
    results.predictions.forEach(tx => {
      const row = hasDesc
        ? [`"${(tx.description || '').replace(/"/g, '""')}"`, tx.time, tx.amount, tx.probability, tx.risk, tx.class]
        : [tx.time, tx.amount, tx.probability, tx.risk, tx.class];
      csvRows.push(row.join(','));
    });
    
    const csvString = csvRows.join('\n');
    const blob = new Blob([csvString], { type: 'text/csv' });
    const url = window.URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.setAttribute('href', url);
    a.setAttribute('download', `fraudguard_analysis_report_${Date.now()}.csv`);
    a.click();
  };

  // Filter & Sort table data
  const getProcessedPredictions = () => {
    if (!results || !results.predictions) return [];
    
    let filtered = [...results.predictions];
    
    if (riskFilter !== 'ALL') {
      filtered = filtered.filter(tx => tx.risk === riskFilter);
    }
    
    filtered.sort((a, b) => {
      let aVal = a[sortField];
      let bVal = b[sortField];
      
      if (sortOrder === 'asc') {
        return aVal > bVal ? 1 : -1;
      } else {
        return aVal < bVal ? 1 : -1;
      }
    });
    
    return filtered;
  };

  const processedData = getProcessedPredictions();
  const totalPages = Math.ceil(processedData.length / itemsPerPage);
  const paginatedData = processedData.slice(
    (currentPage - 1) * itemsPerPage,
    currentPage * itemsPerPage
  );

  // Correlation heatmap rendering helper
  const renderHeatmap = () => {
    if (!results || !results.charts || !results.charts.correlation_matrix) return null;
    const { columns, matrix } = results.charts.correlation_matrix;
    
    const shortColName = (name) => {
      if (name === 'Fraud_Probability') return 'Probability';
      return name;
    };

    return (
      <table style={{ borderCollapse: 'collapse', margin: '0 auto', fontSize: '0.7rem', width: 'max-content' }}>
        <thead>
          <tr>
            <th style={{ padding: '4px 8px', background: 'transparent' }}></th>
            {columns.map(col => (
              <th 
                key={col} 
                style={{ 
                  padding: '6px 4px', 
                  fontWeight: 600, 
                  textAlign: 'center', 
                  fontSize: '0.65rem',
                  color: 'var(--text-secondary)'
                }}
              >
                {shortColName(col)}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {columns.map((rowLabel, rowIndex) => (
            <tr key={rowLabel}>
              <td style={{ padding: '4px 8px', fontWeight: 600, textAlign: 'right', fontSize: '0.65rem', whiteSpace: 'nowrap', color: 'var(--text-secondary)' }}>
                {shortColName(rowLabel)}
              </td>
              {matrix[rowIndex].map((val, colIndex) => {
                const absVal = Math.abs(val);
                const color = val >= 0 
                  ? `rgba(239, 68, 68, ${absVal * 0.85})` 
                  : `rgba(59, 130, 246, ${absVal * 0.85})`;
                const textColor = absVal > 0.45 ? '#fff' : 'var(--text-primary)';
                
                return (
                  <td 
                    key={colIndex} 
                    style={{ 
                      backgroundColor: color, 
                      color: textColor, 
                      width: '32px', 
                      height: '32px', 
                      textAlign: 'center', 
                      border: '1px solid rgba(255,255,255,0.04)',
                      fontWeight: absVal > 0.6 ? 700 : 400
                    }}
                    title={`${rowLabel} vs ${columns[colIndex]}: ${val.toFixed(3)}`}
                  >
                    {val.toFixed(2)}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    );
  };

  const COLORS = ['#10b981', '#f59e0b', '#ef4444']; // Low, Med, High

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Batch Analytics Hub</h1>
          <p className="page-subtitle">Process credit card datasets for aggregate threat modeling</p>
        </div>
      </div>

      {/* Upload Zone */}
      <div className="glass-card" style={{ marginBottom: '2rem' }}>
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '2rem', alignItems: 'center' }}>
          <div>
            <h3 style={{ fontSize: '1.05rem', fontWeight: 600, marginBottom: '0.5rem' }}>Dataset Ingestion</h3>
            <p style={{ color: 'var(--text-secondary)', fontSize: '0.85rem', marginBottom: '1.5rem' }}>
              Upload any spreadsheet in CSV format. The file must contain columns for <strong>Time</strong> and <strong>Amount</strong> (additional transaction metadata fields are automatically extracted).
            </p>
            
            <div style={{ display: 'flex', gap: '0.75rem' }}>
              <button 
                type="button" 
                className="btn btn-secondary" 
                style={{ flex: 1 }} 
                onClick={loadSampleDataset}
                disabled={loading}
              >
                <Database size={16} /> Load Evaluation Dataset
              </button>
            </div>
          </div>

          <div style={{ borderLeft: '1px solid var(--border-color)', paddingLeft: '2rem' }}>
            <label className="upload-zone">
              <UploadCloud size={32} style={{ color: 'var(--color-primary)' }} />
              <div>
                <p style={{ fontSize: '0.95rem', fontWeight: 600, marginBottom: '0.25rem' }}>
                  {file ? file.name : 'Choose CSV file...'}
                </p>
                <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                  {file ? `${(file.size / 1024).toFixed(1)} KB` : 'Drag and drop or browse files'}
                </p>
              </div>
              <input 
                type="file" 
                className="file-input" 
                accept=".csv" 
                onChange={handleFileChange} 
                disabled={loading}
              />
            </label>
            {file && !results && (
              <button 
                className="btn btn-primary" 
                style={{ width: '100%', marginTop: '0.75rem' }}
                onClick={() => analyzeDataset(file)}
                disabled={loading}
              >
                {loading ? 'Analyzing transactions...' : 'Analyze Uploaded File'}
              </button>
            )}
          </div>
        </div>
      </div>

      {loading && (
        <div className="glass-card" style={{ textAlign: 'center', padding: '4rem 2rem' }}>
          <div style={{ fontSize: '1.25rem', fontWeight: 600, marginBottom: '0.5rem' }}>Evaluating Transactions...</div>
          <p style={{ color: 'var(--text-secondary)', fontSize: '0.9rem' }}>FastAPI model server processing dataset features...</p>
        </div>
      )}

      {results && (
        <div>
          {/* KPIs */}
          <div className="kpi-grid">
            <div className="glass-card kpi-card">
              <div className="kpi-header">
                <span>TOTAL PROCESSED</span>
                <div className="kpi-icon-container" style={{ backgroundColor: 'rgba(59, 130, 246, 0.1)', color: '#3b82f6' }}>
                  <FileText size={18} />
                </div>
              </div>
              <div className="kpi-value">{results.kpis.total_transactions.toLocaleString()}</div>
              <div className="kpi-trend" style={{ color: 'var(--text-muted)' }}>Transactions compiled</div>
            </div>

            <div className="glass-card kpi-card">
              <div className="kpi-header">
                <span>FLAGGED FRAUD</span>
                <div className="kpi-icon-container" style={{ backgroundColor: 'rgba(239, 68, 68, 0.1)', color: '#ef4444' }}>
                  <ShieldAlert size={18} style={{ color: '#ef4444' }} />
                </div>
              </div>
              <div className="kpi-value" style={{ color: '#ef4444' }}>{results.kpis.flagged_fraud.toLocaleString()}</div>
              <div className="kpi-trend" style={{ color: '#ef4444' }}>Isolated records</div>
            </div>

            <div className="glass-card kpi-card">
              <div className="kpi-header">
                <span>FRAUD RATE</span>
                <div className="kpi-icon-container" style={{ backgroundColor: 'rgba(245, 158, 11, 0.1)', color: '#f59e0b' }}>
                  <Percent size={18} />
                </div>
              </div>
              <div className="kpi-value">{results.kpis.fraud_rate_pct}%</div>
              <div className="kpi-trend" style={{ color: 'var(--text-muted)' }}>Dataset proportion</div>
            </div>

            <div className="glass-card kpi-card">
              <div className="kpi-header">
                <span>FLAGGED VOLUME</span>
                <div className="kpi-icon-container" style={{ backgroundColor: 'rgba(16, 185, 129, 0.1)', color: '#10b981' }}>
                  <DollarSign size={18} />
                </div>
              </div>
              <div className="kpi-value" style={{ color: '#10b981' }}>
                ${results.kpis.flagged_volume_usd.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}
              </div>
              <div className="kpi-trend" style={{ color: '#10b981' }}>Suspicious valuation</div>
            </div>
          </div>

          {/* Tabs */}
          <div className="tabs-container">
            <button 
              className={`tab-btn ${activeTab === 'visuals' ? 'active' : ''}`}
              onClick={() => setActiveTab('visuals')}
            >
              📊 Visual Analytics
            </button>
            <button 
              className={`tab-btn ${activeTab === 'logs' ? 'active' : ''}`}
              onClick={() => setActiveTab('logs')}
            >
              📋 Logs & CSV Export
            </button>
            {results.has_labels && (
              <button 
                className={`tab-btn ${activeTab === 'metrics' ? 'active' : ''}`}
                onClick={() => setActiveTab('metrics')}
              >
                🛡️ Model Validation Metrics
              </button>
            )}
          </div>

          {/* TAB 1: VISUAL ANALYTICS */}
          {activeTab === 'visuals' && (
            <div>
              <div className="grid-equal-2col">
                {/* Pie Chart */}
                <div className="glass-card" style={{ height: '360px', display: 'flex', flexDirection: 'column' }}>
                  <h3 style={{ fontSize: '1rem', fontWeight: 600, marginBottom: '1rem' }}>Transaction Class Distribution</h3>
                  <div style={{ flex: 1, minHeight: 0 }}>
                    <ResponsiveContainer width="100%" height="100%">
                      <PieChart>
                        <Pie
                          data={results.charts.class_distribution}
                          cx="50%"
                          cy="50%"
                          innerRadius={60}
                          outerRadius={90}
                          paddingAngle={5}
                          dataKey="value"
                          label={({ name, percent }) => `${name} (${(percent * 100).toFixed(1)}%)`}
                        >
                          <Cell fill="#10b981" />
                          <Cell fill="#ef4444" />
                        </Pie>
                        <Tooltip />
                      </PieChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                {/* Risk Level Distribution */}
                <div className="glass-card" style={{ height: '360px', display: 'flex', flexDirection: 'column' }}>
                  <h3 style={{ fontSize: '1rem', fontWeight: 600, marginBottom: '1rem' }}>Risk Score Tiers</h3>
                  <div style={{ flex: 1, minHeight: 0 }}>
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={results.charts.risk_distribution}>
                        <XAxis dataKey="name" stroke="#6b7280" fontSize={11} tickLine={false} />
                        <YAxis stroke="#6b7280" fontSize={11} tickLine={false} />
                        <Tooltip contentStyle={{ backgroundColor: '#111827', borderColor: 'var(--border-color)', color: '#fff' }} />
                        <Bar dataKey="value" name="Transactions count">
                          <Cell fill="#10b981" />
                          <Cell fill="#f59e0b" />
                          <Cell fill="#ef4444" />
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              </div>

              <div className="grid-2col">
                {/* Scatter plot */}
                <div className="glass-card" style={{ height: '400px', display: 'flex', flexDirection: 'column' }}>
                  <h3 style={{ fontSize: '1rem', fontWeight: 600, marginBottom: '1rem' }}>Transaction Amount vs Fraud Probability</h3>
                  <div style={{ flex: 1, minHeight: 0 }}>
                    <ResponsiveContainer width="100%" height="100%">
                      <ScatterChart margin={{ top: 10, right: 10, bottom: 10, left: -25 }}>
                        <XAxis type="number" dataKey="amount" name="Amount" stroke="#6b7280" unit="$" fontSize={10} />
                        <YAxis type="number" dataKey="probability" name="Probability" stroke="#6b7280" domain={[0, 1]} fontSize={10} />
                        <ZAxis type="category" dataKey="risk" name="Risk" />
                        <Tooltip 
                          cursor={{ strokeDasharray: '3 3' }}
                          contentStyle={{ backgroundColor: '#111827', borderColor: 'var(--border-color)', color: '#fff' }} 
                        />
                        {/* Render points by risk level color */}
                        <Scatter 
                          name="Transactions" 
                          data={results.charts.scatter_plot} 
                        >
                          {results.charts.scatter_plot.map((entry, index) => (
                            <Cell 
                              key={`cell-${index}`} 
                              fill={entry.class === 1 ? '#ef4444' : entry.risk === 'MEDIUM' ? '#f59e0b' : '#10b981'} 
                              fillOpacity={entry.class === 1 ? 0.9 : 0.4}
                            />
                          ))}
                        </Scatter>
                      </ScatterChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                {/* Heatmap */}
                <div className="glass-card" style={{ height: '400px', display: 'flex', flexDirection: 'column' }}>
                  <h3 style={{ fontSize: '1rem', fontWeight: 600, marginBottom: '0.25rem' }}>Feature Correlation Heatmap</h3>
                  <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)', marginBottom: '0.5rem' }}>Correlation of key parameters and features</span>
                  <div style={{ flex: 1, width: '100%', overflowX: 'auto', overflowY: 'hidden', paddingBottom: '10px' }}>
                    {renderHeatmap()}
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* TAB 2: LOGS & TABLE */}
          {activeTab === 'logs' && (
            <div className="glass-card">
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '1rem', marginBottom: '1.5rem' }}>
                <div style={{ display: 'flex', gap: '1rem', alignItems: 'center' }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                    <SlidersHorizontal size={14} style={{ color: 'var(--text-secondary)' }} />
                    <span style={{ fontSize: '0.85rem', color: 'var(--text-secondary)' }}>Risk Filter:</span>
                  </div>
                  <select 
                    className="form-input" 
                    style={{ width: '130px', padding: '0.4rem 0.6rem', fontSize: '0.85rem' }}
                    value={riskFilter}
                    onChange={(e) => { setRiskFilter(e.target.value); setCurrentPage(1); }}
                  >
                    <option value="ALL">All Risk Levels</option>
                    <option value="LOW">Low Risk</option>
                    <option value="MEDIUM">Medium Risk</option>
                    <option value="HIGH">High Risk</option>
                  </select>

                  <select 
                    className="form-input" 
                    style={{ width: '150px', padding: '0.4rem 0.6rem', fontSize: '0.85rem' }}
                    value={`${sortField}-${sortOrder}`}
                    onChange={(e) => {
                      const [field, order] = e.target.value.split('-');
                      setSortField(field);
                      setSortOrder(order);
                      setCurrentPage(1);
                    }}
                  >
                    <option value="probability-desc">Probability (Highest)</option>
                    <option value="probability-asc">Probability (Lowest)</option>
                    <option value="amount-desc">Amount (Highest)</option>
                    <option value="amount-asc">Amount (Lowest)</option>
                    <option value="time-asc">Time (Earliest)</option>
                  </select>
                </div>

                <button className="btn btn-secondary" onClick={downloadReport}>
                  <Download size={16} /> Export Predicted Dataset (CSV)
                </button>
              </div>

              <div style={{ marginBottom: '0.5rem', fontSize: '0.85rem', color: 'var(--text-secondary)' }}>
                Showing {processedData.length.toLocaleString()} of {results.predictions.length.toLocaleString()} evaluated transactions
              </div>

              <div className="table-container" style={{ marginTop: 0 }}>
                <table className="custom-table">
                  <thead>
                    <tr>
                      <th>Index</th>
                      {results.predictions[0]?.description && <th>Transaction Details</th>}
                      <th>Time Offset</th>
                      <th>Amount</th>
                      <th>Risk score</th>
                      <th>Verdict</th>
                    </tr>
                  </thead>
                  <tbody>
                    {paginatedData.map((tx, idx) => (
                      <tr key={idx}>
                        <td style={{ color: 'var(--text-muted)' }}>{(currentPage - 1) * itemsPerPage + idx + 1}</td>
                        {tx.description && <td style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', maxWidth: '300px', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }} title={tx.description}>{tx.description}</td>}
                        <td>{tx.time.toFixed(1)}s</td>
                        <td style={{ fontWeight: 600 }}>${tx.amount.toFixed(2)}</td>
                        <td>{(tx.probability * 100).toFixed(2)}%</td>
                        <td>
                          <span className={`badge ${tx.class === 1 ? 'danger' : tx.risk === 'MEDIUM' ? 'warning' : 'safe'}`}>
                            {tx.risk}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              {/* Pagination controls */}
              {totalPages > 1 && (
                <div style={{ display: 'flex', justifyContent: 'center', alignItems: 'center', gap: '1rem', marginTop: '1.5rem' }}>
                  <button 
                    className="btn btn-secondary" 
                    style={{ padding: '0.4rem 0.8rem' }}
                    onClick={() => setCurrentPage(prev => Math.max(1, prev - 1))}
                    disabled={currentPage === 1}
                  >
                    <ChevronLeft size={16} />
                  </button>
                  <span style={{ fontSize: '0.85rem', color: 'var(--text-secondary)' }}>
                    Page {currentPage} of {totalPages}
                  </span>
                  <button 
                    className="btn btn-secondary" 
                    style={{ padding: '0.4rem 0.8rem' }}
                    onClick={() => setCurrentPage(prev => Math.min(totalPages, prev + 1))}
                    disabled={currentPage === totalPages}
                  >
                    <ChevronRight size={16} />
                  </button>
                </div>
              )}

              {/* Suspicious Top list */}
              <div style={{ marginTop: '2rem' }}>
                <h4 style={{ fontSize: '0.95rem', fontWeight: 600, color: '#ef4444', marginBottom: '1rem', display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                  <ShieldAlert size={16} /> Top 10 Most Critical Risk Log Entries
                </h4>
                <div className="table-container">
                  <table className="custom-table" style={{ fontSize: '0.85rem' }}>
                    <thead>
                      <tr>
                        <th>Rank</th>
                        {results.top_suspicious[0]?.description && <th>Transaction Details</th>}
                        <th>Time Offset</th>
                        <th>Amount</th>
                        <th>Risk Score</th>
                        <th>Level</th>
                      </tr>
                    </thead>
                    <tbody>
                      {results.top_suspicious.map((tx, idx) => (
                        <tr key={idx} style={{ backgroundColor: 'rgba(239, 68, 68, 0.03)' }}>
                          <td style={{ color: '#ef4444', fontWeight: 600 }}>#{idx + 1}</td>
                          {tx.description && <td style={{ fontSize: '0.8rem', color: 'var(--text-secondary)', maxWidth: '300px', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }} title={tx.description}>{tx.description}</td>}
                          <td>{tx.time.toFixed(1)}s</td>
                          <td style={{ fontWeight: 600, color: '#ef4444' }}>${tx.amount.toFixed(2)}</td>
                          <td style={{ fontWeight: 600 }}>{(tx.probability * 100).toFixed(2)}%</td>
                          <td>
                            <span className="badge danger">Critical</span>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          )}

          {/* TAB 3: PERFORMANCE METRICS */}
          {activeTab === 'metrics' && results.evaluation_summary && (
            <div>
              <div className="grid-equal-2col">
                {/* Performance Cards */}
                <div className="glass-card" style={{ display: 'flex', flexDirection: 'column', justifyContent: 'center' }}>
                  <h3 style={{ fontSize: '1rem', fontWeight: 600, marginBottom: '1.5rem' }}>Classification Metrics</h3>
                  
                  <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1rem' }}>
                    <div style={{ padding: '1rem', borderRadius: '8px', background: 'rgba(255,255,255,0.02)', border: '1px solid var(--border-color)' }}>
                      <div style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>Accuracy</div>
                      <div style={{ fontSize: '1.5rem', fontWeight: 700, color: 'var(--color-primary)' }}>
                        {(results.evaluation_summary.accuracy * 100).toFixed(2)}%
                      </div>
                    </div>
                    <div style={{ padding: '1rem', borderRadius: '8px', background: 'rgba(255,255,255,0.02)', border: '1px solid var(--border-color)' }}>
                      <div style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>Precision (Fraud)</div>
                      <div style={{ fontSize: '1.5rem', fontWeight: 700, color: '#f59e0b' }}>
                        {(results.evaluation_summary.precision * 100).toFixed(2)}%
                      </div>
                    </div>
                    <div style={{ padding: '1rem', borderRadius: '8px', background: 'rgba(255,255,255,0.02)', border: '1px solid var(--border-color)' }}>
                      <div style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>Recall (Fraud)</div>
                      <div style={{ fontSize: '1.5rem', fontWeight: 700, color: '#ef4444' }}>
                        {(results.evaluation_summary.recall * 100).toFixed(2)}%
                      </div>
                    </div>
                    <div style={{ padding: '1rem', borderRadius: '8px', background: 'rgba(255,255,255,0.02)', border: '1px solid var(--border-color)' }}>
                      <div style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>F1-Score (Fraud)</div>
                      <div style={{ fontSize: '1.5rem', fontWeight: 700, color: '#10b981' }}>
                        {(results.evaluation_summary.f1 * 100).toFixed(2)}%
                      </div>
                    </div>
                  </div>
                </div>

                {/* Confusion Matrix */}
                <div className="glass-card">
                  <h3 style={{ fontSize: '1rem', fontWeight: 600, marginBottom: '1.5rem' }}>Confusion Matrix</h3>
                  <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center' }}>
                    <div style={{ display: 'grid', gridTemplateColumns: '100px 100px 100px', gap: '4px', textAlign: 'center' }}>
                      <div></div>
                      <div style={{ fontSize: '0.75rem', fontWeight: 600, color: 'var(--text-secondary)' }}>Predicted Clean</div>
                      <div style={{ fontSize: '0.75rem', fontWeight: 600, color: 'var(--text-secondary)' }}>Predicted Fraud</div>
                      
                      <div style={{ fontSize: '0.75rem', fontWeight: 600, color: 'var(--text-secondary)', display: 'flex', alignItems: 'center', justifyContent: 'flex-end', paddingRight: '8px' }}>
                        Actual Clean
                      </div>
                      <div style={{ padding: '1.5rem 0.5rem', background: 'rgba(16, 185, 129, 0.1)', border: '1px solid rgba(16,185,129,0.2)', borderRadius: '4px' }}>
                        <div style={{ fontWeight: 700, fontSize: '1.1rem' }}>{results.evaluation_summary.confusion_matrix.tn.toLocaleString()}</div>
                        <span style={{ fontSize: '0.65rem', color: 'var(--text-secondary)', textTransform: 'uppercase' }}>True Neg</span>
                      </div>
                      <div style={{ padding: '1.5rem 0.5rem', background: 'rgba(239, 68, 68, 0.05)', border: '1px solid rgba(239,68,68,0.1)', borderRadius: '4px' }}>
                        <div style={{ fontWeight: 700, fontSize: '1.1rem' }}>{results.evaluation_summary.confusion_matrix.fp.toLocaleString()}</div>
                        <span style={{ fontSize: '0.65rem', color: 'var(--text-secondary)', textTransform: 'uppercase' }}>False Pos</span>
                      </div>
                      
                      <div style={{ fontSize: '0.75rem', fontWeight: 600, color: 'var(--text-secondary)', display: 'flex', alignItems: 'center', justifyContent: 'flex-end', paddingRight: '8px' }}>
                        Actual Fraud
                      </div>
                      <div style={{ padding: '1.5rem 0.5rem', background: 'rgba(239, 68, 68, 0.05)', border: '1px solid rgba(239,68,68,0.1)', borderRadius: '4px' }}>
                        <div style={{ fontWeight: 700, fontSize: '1.1rem' }}>{results.evaluation_summary.confusion_matrix.fn.toLocaleString()}</div>
                        <span style={{ fontSize: '0.65rem', color: 'var(--text-secondary)', textTransform: 'uppercase' }}>False Neg</span>
                      </div>
                      <div style={{ padding: '1.5rem 0.5rem', background: 'rgba(239, 68, 68, 0.15)', border: '1px solid rgba(239,68,68,0.3)', borderRadius: '4px' }}>
                        <div style={{ fontWeight: 700, fontSize: '1.1rem' }}>{results.evaluation_summary.confusion_matrix.tp.toLocaleString()}</div>
                        <span style={{ fontSize: '0.65rem', color: 'var(--text-secondary)', textTransform: 'uppercase' }}>True Pos</span>
                      </div>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
