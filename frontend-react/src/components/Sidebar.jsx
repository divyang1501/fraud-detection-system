import React from 'react';
import { 
  Shield, 
  Activity, 
  UploadCloud, 
  Search, 
  BarChart2, 
  Server 
} from 'lucide-react';

export default function Sidebar({ activeView, onViewChange, backendConnected }) {
  const menuItems = [
    { id: 'dashboard', label: 'Dashboard Feed', icon: Activity },
    { id: 'batch', label: 'Batch Analyzer', icon: UploadCloud },
    { id: 'single', label: 'Risk Predictor', icon: Search },
    { id: 'diagnostics', label: 'Model Intelligence', icon: BarChart2 }
  ];

  return (
    <div className="sidebar">
      <div className="logo-container">
        <Shield className="logo-icon" size={28} />
        <span className="logo-text">FraudGuard AI</span>
      </div>

      <ul className="nav-menu">
        {menuItems.map((item) => {
          const Icon = item.icon;
          return (
            <li 
              key={item.id}
              className={`nav-item ${activeView === item.id ? 'active' : ''}`}
              onClick={() => onViewChange(item.id)}
            >
              <Icon size={18} />
              <span>{item.label}</span>
            </li>
          );
        })}
      </ul>

      <div className="sidebar-footer">
        <div className="system-status">
          <div 
            className="status-indicator" 
            style={{ 
              backgroundColor: backendConnected ? '#10b981' : '#ef4444',
              boxShadow: backendConnected ? '0 0 8px #10b981' : '0 0 8px #ef4444'
            }}
          />
          <span style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
            <Server size={12} style={{ opacity: 0.6 }} />
            {backendConnected ? 'API Connected' : 'API Offline'}
          </span>
        </div>
      </div>
    </div>
  );
}
