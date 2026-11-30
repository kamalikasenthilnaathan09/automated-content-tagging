import React, { useState, useEffect } from 'react';
import { 
  FileText, 
  Tag, 
  Clock, 
  Cpu, 
  ArrowRight,
  TrendingUp, 
  Plus, 
  Database, 
  Inbox, 
  ShieldCheck, 
  Server
} from 'lucide-react';
import { Link } from 'react-router-dom';
import { checkHealth, getReviewQueue } from '../services/api';

const PROFILE_KEY = 'persevex_user_profile';

const GENERIC_NAME_PLACEHOLDERS = [
  'editorial reviewer',
  'guest reviewer',
  'content reviewer',
  'reviewer',
  'guest',
  'admin',
  'user',
  'demo user',
  'anonymous',
  'default',
  'test',
  'tester'
];

function computeGreeting(profileName) {
  const hour = new Date().getHours();
  let timeOfDayGreeting = 'Good morning';
  if (hour >= 12 && hour < 17) {
    timeOfDayGreeting = 'Good afternoon';
  } else if (hour >= 17) {
    timeOfDayGreeting = 'Good evening';
  }

  const cleanName = (profileName || '').trim();
  const isGeneric = !cleanName || GENERIC_NAME_PLACEHOLDERS.includes(cleanName.toLowerCase());

  if (isGeneric) {
    return 'Welcome back';
  }

  // Extract first name (e.g. "Alex Morgan" -> "Alex")
  const firstName = cleanName.split(/\s+/)[0].replace(/[^a-zA-Z0-9'-]/g, '');
  if (!firstName || GENERIC_NAME_PLACEHOLDERS.includes(firstName.toLowerCase())) {
    return 'Welcome back';
  }

  return `${timeOfDayGreeting}, ${firstName}`;
}

export default function Dashboard() {
  const [health, setHealth] = useState({
    status: 'checking',
    model_loaded: false,
    model_name: 'Checking...',
    uptime_seconds: 0,
    taxonomy_size: 20
  });
  const [recentArticles, setRecentArticles] = useState([]);
  const [pendingCount, setPendingCount] = useState(0);
  const [submittedCount, setSubmittedCount] = useState(0);
  const [approvedCount, setApprovedCount] = useState(0);

  // Personalized dynamic greeting state
  const [greetingText, setGreetingText] = useState(() => {
    try {
      const saved = localStorage.getItem(PROFILE_KEY);
      const parsed = saved ? JSON.parse(saved) : null;
      return computeGreeting(parsed?.name);
    } catch {
      return computeGreeting('');
    }
  });

  const formattedDate = new Date().toLocaleDateString('en-US', {
    weekday: 'short',
    month: 'short',
    day: 'numeric',
    year: 'numeric'
  });

  useEffect(() => {
    const handleProfileSync = () => {
      try {
        const saved = localStorage.getItem(PROFILE_KEY);
        const parsed = saved ? JSON.parse(saved) : null;
        setGreetingText(computeGreeting(parsed?.name));
      } catch {
        setGreetingText(computeGreeting(''));
      }
    };
    window.addEventListener('persevex_profile_updated', handleProfileSync);
    return () => window.removeEventListener('persevex_profile_updated', handleProfileSync);
  }, []);

  useEffect(() => {
    let mounted = true;

    async function loadDashboardData() {
      try {
        const [healthData, queueData] = await Promise.all([
          checkHealth(),
          getReviewQueue('all').catch(() => []),
        ]);

        if (!mounted) return;
        setHealth(healthData);

        if (Array.isArray(queueData)) {
          setRecentArticles(queueData.slice(0, 6));
          setSubmittedCount(queueData.length);
          const pending = queueData.filter(item => item.status === 'pending').length;
          setPendingCount(pending);
          const approved = queueData.filter(item => item.status === 'approved').length;
          setApprovedCount(approved);
        }
      } catch (err) {
        console.error('Error loading dashboard telemetry:', err);
      }
    }

    loadDashboardData();
    const interval = setInterval(loadDashboardData, 20000);
    return () => {
      mounted = false;
      clearInterval(interval);
    };
  }, []);

  const isOnline = health.status === 'ok' && health.model_loaded;

  // Essential KPI Definitions (Strictly separating Benchmark Corpus from Live App Submissions)
  const kpis = [
    {
      label: 'Benchmark Corpus',
      value: '2,000',
      badge: 'Elsevier CC-BY',
      badgeClass: 'badge-info',
      icon: FileText,
      caption: 'Train: 1,400 · Val: 300 · Test: 300',
    },
    {
      label: 'Live Submissions',
      value: String(submittedCount),
      badge: 'SQLite Database',
      badgeClass: 'badge-primary',
      icon: Database,
      caption: `Approved: ${approvedCount} · Pending: ${pendingCount}`,
    },
    {
      label: 'Pending Reviews',
      value: String(pendingCount),
      badge: pendingCount > 0 ? 'Action Needed' : 'Queue Clear',
      badgeClass: pendingCount > 0 ? 'badge-warning' : 'badge-success',
      icon: Clock,
      caption: 'Human-in-the-loop moderation',
    },
    {
      label: 'Production Model',
      value: 'Model 2',
      badge: isOnline ? 'Online' : 'Standby',
      badgeClass: isOnline ? 'badge-success' : 'badge-neutral',
      icon: Cpu,
      caption: 'TF-IDF + OvR · 8.18 ms median latency',
    },
  ];

  return (
    <div>
      {/* 1. Personalized Welcome Section */}
      <div className="dashboard-welcome">
        <div className="welcome-content">
          <div className="welcome-eyebrow">
            <span className="badge badge-primary">Workspace Overview</span>
            <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>•</span>
            <span className="welcome-date">{formattedDate}</span>
          </div>
          <h1 className="welcome-title">{greetingText}</h1>
          <p className="welcome-subtitle">
            Here's what's happening across your content workspace today.
          </p>
        </div>

        <div className="welcome-actions">
          <Link to="/tagging" className="btn btn-primary welcome-cta">
            <Plus size={14} />
            <span>Start Tagging</span>
          </Link>
        </div>
      </div>

      {/* 2. Essential KPI Metric Cards */}
      <div className="metrics-grid">
        {kpis.map((kpi, idx) => {
          const Icon = kpi.icon;
          return (
            <div key={idx} className="metric-card">
              <div className="metric-top">
                <span className="metric-label">{kpi.label}</span>
                <div className="metric-icon-wrap">
                  <Icon size={14} />
                </div>
              </div>
              <div className="metric-center">
                <span className="metric-val">{kpi.value}</span>
                <span className={`badge ${kpi.badgeClass}`} style={{ fontSize: '10px' }}>
                  {kpi.badge}
                </span>
              </div>
              <div className="metric-bottom">
                <span>{kpi.caption}</span>
              </div>
            </div>
          );
        })}
      </div>

      {/* 3. Primary Content Grid: Recent Ingested Articles & System Engine */}
      <div className="dashboard-grid">
        
        {/* Left: Recent Articles Table */}
        <div className="card" style={{ marginBottom: 0 }}>
          <div className="card-header">
            <div className="card-header-left">
              <FileText size={16} style={{ color: 'var(--primary)' }} />
              <div>
                <div className="card-heading">Recent Ingested Articles</div>
                <div className="card-subheading">Articles processed through the tagging engine</div>
              </div>
            </div>
            <Link to="/tagging" className="btn btn-secondary btn-sm">
              <Plus size={12} />
              <span>Tag Article</span>
            </Link>
          </div>

          <div className="card-body" style={{ padding: 0 }}>
            <div className="table-wrapper" style={{ border: 'none', borderRadius: 0 }}>
              <table className="enterprise-table">
                <thead>
                  <tr>
                    <th style={{ width: '45px' }}>ID</th>
                    <th>Article Title</th>
                    <th>Words</th>
                    <th>Suggested Tags</th>
                    <th>Status</th>
                    <th>Date & Time</th>
                  </tr>
                </thead>
                <tbody>
                  {recentArticles.length === 0 ? (
                    <tr>
                      <td colSpan={6} style={{ padding: 0 }}>
                        <div className="empty-state">
                          <div className="empty-state-icon-wrap">
                            <Inbox size={20} />
                          </div>
                          <div className="empty-state-title">No Recent Submissions Yet</div>
                          <div className="empty-state-desc">
                            Tag new blog articles in the Studio to view real-time predictions and editorial audit records here.
                          </div>
                          <Link to="/tagging" className="btn btn-primary btn-sm" style={{ marginTop: '8px' }}>
                            <Plus size={12} />
                            <span>Start Tagging</span>
                          </Link>
                        </div>
                      </td>
                    </tr>
                  ) : (
                    recentArticles.map((art) => (
                      <tr key={art.id}>
                        <td style={{ fontWeight: 600, color: 'var(--text-muted)' }} className="tabular-nums">
                          #{art.id}
                        </td>
                        <td style={{ maxWidth: '240px' }}>
                          <div style={{ fontWeight: 600, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }} title={art.title}>
                            {art.title}
                          </div>
                          <div style={{ fontSize: '10.5px', color: 'var(--text-muted)' }}>
                            Record #{art.id}
                          </div>
                        </td>
                        <td className="tabular-nums" style={{ fontSize: '12px' }}>
                          {art.word_count}w
                        </td>
                        <td>
                          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '3px' }}>
                            {(art.predicted_tags || []).slice(0, 3).map((t, i) => (
                              <span key={i} className="badge badge-primary" style={{ fontSize: '10px' }}>
                                {t.name || t.code}
                              </span>
                            ))}
                            {(art.predicted_tags || []).length > 3 && (
                              <span className="badge badge-neutral" style={{ fontSize: '10px' }}>
                                +{(art.predicted_tags || []).length - 3}
                              </span>
                            )}
                          </div>
                        </td>
                        <td>
                          {art.status === 'pending' && <span className="badge badge-warning">Pending</span>}
                          {art.status === 'approved' && <span className="badge badge-success">Approved</span>}
                          {art.status === 'rejected' && <span className="badge badge-danger">Rejected</span>}
                        </td>
                        <td style={{ fontSize: '11px', color: 'var(--text-muted)' }} className="tabular-nums">
                          {art.created_at ? new Date(art.created_at).toLocaleString() : 'Recent'}
                        </td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </div>
        </div>

        {/* Right: Production Engine Summary & System Status */}
        <div className="card" style={{ marginBottom: 0 }}>
          <div className="card-header">
            <div className="card-header-left">
              <Server size={16} style={{ color: 'var(--primary)' }} />
              <div>
                <div className="card-heading">Production Model & Status</div>
                <div className="card-subheading">Deployed multi-label inference configuration</div>
              </div>
            </div>
            <Link to="/evaluation" className="btn btn-secondary btn-sm">
              <TrendingUp size={12} />
              <span>Benchmarks</span>
            </Link>
          </div>

          <div className="card-body">
            <div style={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
              <div style={{ padding: '12px', backgroundColor: '#f8fafc', borderRadius: 'var(--radius-sm)', border: '1px solid var(--card-border)' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '4px' }}>
                  <span style={{ fontSize: '13px', fontWeight: 600, color: 'var(--text-heading)' }}>
                    Model 2: TF-IDF + OvR Logistic Regression
                  </span>
                  <span className="badge badge-success" style={{ fontSize: '10px' }}>Production</span>
                </div>
                <p style={{ fontSize: '12px', color: 'var(--text-secondary)', lineHeight: 1.45, margin: 0 }}>
                  Selected as the winning engine from the 3-model benchmark. Achieves <strong>0.6348 Micro-F1</strong> with <strong>8.18 ms</strong> median latency per article.
                </p>
              </div>

              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2, 1fr)', gap: '10px' }}>
                <div style={{ padding: '10px', backgroundColor: '#f8fafc', borderRadius: 'var(--radius-sm)', border: '1px solid var(--card-border)' }}>
                  <div style={{ fontSize: '11px', color: 'var(--text-muted)', fontWeight: 600 }}>BACKEND STATUS</div>
                  <div style={{ fontSize: '13px', fontWeight: 600, color: isOnline ? 'var(--success)' : 'var(--danger)', marginTop: '2px', display: 'flex', alignItems: 'center', gap: '5px' }}>
                    <div style={{ width: 6, height: 6, borderRadius: '50%', backgroundColor: isOnline ? 'var(--success)' : 'var(--danger)' }} />
                    <span>{isOnline ? 'Online (Port 8000)' : 'Standby'}</span>
                  </div>
                </div>

                <div style={{ padding: '10px', backgroundColor: '#f8fafc', borderRadius: 'var(--radius-sm)', border: '1px solid var(--card-border)' }}>
                  <div style={{ fontSize: '11px', color: 'var(--text-muted)', fontWeight: 600 }}>STORAGE ENGINE</div>
                  <div style={{ fontSize: '13px', fontWeight: 600, color: 'var(--text-heading)', marginTop: '2px', display: 'flex', alignItems: 'center', gap: '5px' }}>
                    <Database size={13} style={{ color: 'var(--primary)' }} />
                    <span>SQLite (data/app.db)</span>
                  </div>
                </div>
              </div>

              <div style={{ fontSize: '12px', color: 'var(--text-muted)', lineHeight: 1.5, borderTop: '1px solid var(--card-border)', paddingTop: '10px' }}>
                The tagging studio enforces an automatic review gate: Articles containing fewer than 50 words are flagged for editorial review. Submissions with Model Score &lt; 0.60 (Review Score Gate) are also routed to the <strong>Tag Review Queue</strong>.
              </div>
            </div>
          </div>
        </div>

      </div>

    </div>
  );
}
