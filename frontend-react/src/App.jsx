import React, { useState, useEffect } from 'react';
import Sidebar from './components/Sidebar';
import Dashboard from './views/Dashboard';
import BatchAnalyzer from './views/BatchAnalyzer';
import SinglePredictor from './views/SinglePredictor';
import Diagnostics from './views/Diagnostics';

export default function App() {
  const [activeView, setActiveView] = useState('dashboard');
  const [backendConnected, setBackendConnected] = useState(false);

  // Heartbeat backend checker
  const checkBackend = async () => {
    try {
      const res = await fetch('http://localhost:8000/');
      if (res.ok) {
        setBackendConnected(true);
      } else {
        setBackendConnected(false);
      }
    } catch (err) {
      setBackendConnected(false);
    }
  };

  useEffect(() => {
    checkBackend();
    const interval = setInterval(checkBackend, 5000);
    return () => clearInterval(interval);
  }, []);

  const renderActiveView = () => {
    switch (activeView) {
      case 'dashboard':
        return <Dashboard />;
      case 'batch':
        return <BatchAnalyzer />;
      case 'single':
        return <SinglePredictor />;
      case 'diagnostics':
        return <Diagnostics />;
      default:
        return <Dashboard />;
    }
  };

  return (
    <div className="app-container">
      <Sidebar 
        activeView={activeView} 
        onViewChange={setActiveView} 
        backendConnected={backendConnected} 
      />
      <main className="main-content">
        {renderActiveView()}
      </main>
    </div>
  );
}
