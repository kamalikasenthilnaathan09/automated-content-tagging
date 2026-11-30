import React, { useState, useEffect } from 'react';
import { 
  Bell, 
  FileEdit, 
  Cpu, 
  Database, 
  Trash2, 
  CheckCircle2, 
  AlertCircle, 
  ShieldCheck, 
  Save, 
  Info,
  Server,
  Layers,
  Clock,
  RotateCcw
} from 'lucide-react';
import { checkHealth } from '../services/api';

const SETTINGS_KEY = 'persevex_app_settings';
const DRAFT_KEY = 'persevex_draft_article';
const PREDICTION_KEY = 'persevex_last_prediction';

const DEFAULT_SETTINGS = {
  enableReviewNotifications: true,
  enableNotificationBadge: true,
  autoSaveDrafts: true,
};

export default function Settings() {
  const [settings, setSettings] = useState(() => {
    try {
      const saved = localStorage.getItem(SETTINGS_KEY);
      if (saved) return { ...DEFAULT_SETTINGS, ...JSON.parse(saved) };
    } catch (e) {
      console.warn('Failed to parse settings:', e);
    }
    return DEFAULT_SETTINGS;
  });

  const [backendHealth, setBackendHealth] = useState({
    status: 'checking',
    model_loaded: false,
    model_name: 'Checking...',
    uptime_seconds: 0,
    taxonomy_size: 20
  });

  const [hasSavedDraft, setHasSavedDraft] = useState(false);
  const [showDraftConfirmModal, setShowDraftConfirmModal] = useState(false);
  const [statusMessage, setStatusMessage] = useState(null);

  // Check saved draft existence in sessionStorage
  const checkDraftExistence = () => {
    try {
      const draft = sessionStorage.getItem(DRAFT_KEY);
      setHasSavedDraft(!!draft);
    } catch {
      setHasSavedDraft(false);
    }
  };

  useEffect(() => {
    checkDraftExistence();
    checkHealth()
      .then(setBackendHealth)
      .catch(() => setBackendHealth({ status: 'offline', model_loaded: false, model_name: 'Offline' }));
  }, []);

  const handleToggle = (key) => {
    setSettings(prev => {
      const updated = { ...prev, [key]: !prev[key] };
      try {
        localStorage.setItem(SETTINGS_KEY, JSON.stringify(updated));
        window.dispatchEvent(new Event('persevex_settings_updated'));
      } catch (e) {}
      return updated;
    });
    setStatusMessage({ type: 'success', text: 'Setting updated and saved.' });
    setTimeout(() => setStatusMessage(null), 3000);
  };

  const handleClearDraftConfirmed = () => {
    try {
      sessionStorage.removeItem(DRAFT_KEY);
      sessionStorage.removeItem(PREDICTION_KEY);
      setHasSavedDraft(false);
      setShowDraftConfirmModal(false);
      setStatusMessage({ type: 'success', text: 'Local unsent draft cleared successfully.' });
      setTimeout(() => setStatusMessage(null), 4000);
    } catch (err) {
      setStatusMessage({ type: 'error', text: 'Failed to clear local draft storage.' });
    }
  };

  const handleResetReadNotifications = () => {
    try {
      localStorage.removeItem('persevex_read_notifications');
      window.dispatchEvent(new Event('persevex_notifications_reset'));
      setStatusMessage({ type: 'success', text: 'All review notifications restored as unread.' });
      setTimeout(() => setStatusMessage(null), 3000);
    } catch {
      setStatusMessage({ type: 'error', text: 'Failed to reset notifications in local storage.' });
    }
  };

  const isOnline = backendHealth.status === 'ok' && backendHealth.model_loaded;

  return (
    <div>
      {/* 1. Page Header */}
      <div className="page-header">
        <div className="page-header-text">
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '2px' }}>
            <span className="badge badge-primary">Configuration</span>
            <span style={{ fontSize: '12px', color: 'var(--text-muted)' }}>•</span>
            <span style={{ fontSize: '12px', color: 'var(--text-muted)' }}>Workspace Preferences</span>
          </div>
          <h1 className="page-title">Platform & Editorial Settings</h1>
          <p className="page-subtitle">
            Configure editorial alerts, local draft preservation, and review operational hyperparameters.
          </p>
        </div>
      </div>

      {/* 2. Status Notification */}
      {statusMessage && (
        <div 
          className="callout" 
          style={{ 
            backgroundColor: statusMessage.type === 'success' ? '#f0fdf4' : '#fef2f2',
            borderColor: statusMessage.type === 'success' ? '#bbf7d0' : '#fca5a5',
            marginBottom: '20px' 
          }}
        >
          {statusMessage.type === 'success' ? (
            <CheckCircle2 size={16} style={{ color: 'var(--success)' }} />
          ) : (
            <AlertCircle size={16} style={{ color: 'var(--danger)' }} />
          )}
          <div className="callout-content">
            <div className="callout-title" style={{ color: statusMessage.type === 'success' ? '#166534' : '#991b1b' }}>
              {statusMessage.type === 'success' ? 'Settings Saved' : 'Error'}
            </div>
            <div className="callout-description" style={{ color: statusMessage.type === 'success' ? '#15803d' : '#b91c1c' }}>
              {statusMessage.text}
            </div>
          </div>
        </div>
      )}

      <div style={{ display: 'flex', flexDirection: 'column', gap: '20px' }}>
        
        {/* SECTION 1: Notification Preferences */}
        <div className="card">
          <div className="card-header">
            <div className="card-header-left">
              <Bell size={16} style={{ color: 'var(--primary)' }} />
              <div>
                <div className="card-heading">Notification & Alert Preferences</div>
                <div className="card-subheading">Control editorial review alert badges and dropdown notifications</div>
              </div>
            </div>
          </div>

          <div className="card-body">
            <div style={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
              {/* Toggle 1: Pending Review Notifications */}
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', padding: '12px 14px', backgroundColor: '#f8fafc', borderRadius: 'var(--radius-sm)', border: '1px solid var(--card-border)' }}>
                <div>
                  <div style={{ fontSize: '13px', fontWeight: 600, color: 'var(--text-heading)' }}>
                    Pending Review Notifications
                  </div>
                  <div style={{ fontSize: '12px', color: 'var(--text-secondary)' }}>
                    Display new moderation queue alerts when articles trigger confidence or short-length flags.
                  </div>
                </div>
                <label className="toggle-switch" style={{ cursor: 'pointer', display: 'flex', alignItems: 'center' }}>
                  <input
                    type="checkbox"
                    checked={settings.enableReviewNotifications}
                    onChange={() => handleToggle('enableReviewNotifications')}
                    style={{ width: '16px', height: '16px', cursor: 'pointer' }}
                  />
                  <span style={{ marginLeft: '8px', fontSize: '12px', fontWeight: 500 }}>
                    {settings.enableReviewNotifications ? 'Enabled' : 'Disabled'}
                  </span>
                </label>
              </div>

              {/* Toggle 2: Header Badge */}
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', padding: '12px 14px', backgroundColor: '#f8fafc', borderRadius: 'var(--radius-sm)', border: '1px solid var(--card-border)' }}>
                <div>
                  <div style={{ fontSize: '13px', fontWeight: 600, color: 'var(--text-heading)' }}>
                    Header Unread Counter Badge
                  </div>
                  <div style={{ fontSize: '12px', color: 'var(--text-secondary)' }}>
                    Show dynamic unread counter dot on the bell icon in the top header.
                  </div>
                </div>
                <label className="toggle-switch" style={{ cursor: 'pointer', display: 'flex', alignItems: 'center' }}>
                  <input
                    type="checkbox"
                    checked={settings.enableNotificationBadge}
                    onChange={() => handleToggle('enableNotificationBadge')}
                    style={{ width: '16px', height: '16px', cursor: 'pointer' }}
                  />
                  <span style={{ marginLeft: '8px', fontSize: '12px', fontWeight: 500 }}>
                    {settings.enableNotificationBadge ? 'Enabled' : 'Disabled'}
                  </span>
                </label>
              </div>

              {/* Reset Notification Badges */}
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', padding: '12px 14px', backgroundColor: '#ffffff', borderRadius: 'var(--radius-sm)', border: '1px dashed #cbd5e1' }}>
                <div>
                  <div style={{ fontSize: '13px', fontWeight: 600, color: 'var(--text-heading)' }}>
                    Reset Read Notification Badges
                  </div>
                  <div style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
                    Restore all pending moderation queue items as unread in your local browser session.
                  </div>
                </div>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={handleResetReadNotifications}
                  title="Reset read-tracking and show full pending counter on bell icon"
                >
                  <RotateCcw size={12} />
                  <span>Reset Badges</span>
                </button>
              </div>
            </div>
          </div>
        </div>

        {/* SECTION 2: Draft Storage Preferences */}
        <div className="card">
          <div className="card-header">
            <div className="card-header-left">
              <FileEdit size={16} style={{ color: 'var(--primary)' }} />
              <div>
                <div className="card-heading">Draft Preservation & Local Storage</div>
                <div className="card-subheading">Manage in-memory article drafting state between page navigation</div>
              </div>
            </div>
          </div>

          <div className="card-body">
            <div style={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', padding: '12px 14px', backgroundColor: '#f8fafc', borderRadius: 'var(--radius-sm)', border: '1px solid var(--card-border)' }}>
                <div>
                  <div style={{ fontSize: '13px', fontWeight: 600, color: 'var(--text-heading)', display: 'flex', alignItems: 'center', gap: '6px' }}>
                    <span>Session Draft Auto-Save</span>
                    <span className="badge badge-success" style={{ fontSize: '10px' }}>Active</span>
                  </div>
                  <div style={{ fontSize: '12px', color: 'var(--text-secondary)', marginTop: '2px' }}>
                    Unsubmitted article text in Article Tagging Studio is automatically preserved in <code style={{ fontSize: '11px' }}>sessionStorage</code> to prevent accidental content loss.
                  </div>
                </div>
                <span className="badge badge-neutral" style={{ fontSize: '11px' }}>
                  {hasSavedDraft ? 'Active Draft in Memory' : 'No Active Draft'}
                </span>
              </div>

              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', padding: '12px 14px', border: '1px dashed #cbd5e1', borderRadius: 'var(--radius-sm)', backgroundColor: '#ffffff' }}>
                <div>
                  <div style={{ fontSize: '13px', fontWeight: 600, color: 'var(--text-heading)' }}>
                    Clear Unsent Article Draft
                  </div>
                  <div style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
                    Reset temporary drafting state without affecting submitted articles stored in SQLite database.
                  </div>
                </div>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  style={{ color: 'var(--danger)', borderColor: '#fca5a5' }}
                  onClick={() => setShowDraftConfirmModal(true)}
                  disabled={!hasSavedDraft}
                >
                  <Trash2 size={12} />
                  <span>Clear Draft</span>
                </button>
              </div>
            </div>
          </div>
        </div>

        {/* SECTION 3: Application Information (Read-Only) */}
        <div className="card">
          <div className="card-header">
            <div className="card-header-left">
              <Cpu size={16} style={{ color: 'var(--primary)' }} />
              <div>
                <div className="card-heading">Production Model & Hyperparameter Specifications</div>
                <div className="card-subheading">Validated runtime configuration active in the FastAPI backend</div>
              </div>
            </div>
            <span className="badge badge-neutral">Read-Only</span>
          </div>

          <div className="card-body">
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: '12px', marginBottom: '16px' }}>
              <div style={{ padding: '12px', backgroundColor: '#f8fafc', borderRadius: 'var(--radius-sm)', border: '1px solid var(--card-border)' }}>
                <div style={{ fontSize: '11px', color: 'var(--text-muted)', fontWeight: 600 }}>PRODUCTION ENGINE</div>
                <div style={{ fontSize: '13px', fontWeight: 600, color: 'var(--text-heading)', marginTop: '2px' }}>
                  Model 2 (TF-IDF + OvR Logistic Regression)
                </div>
                <div style={{ fontSize: '11.5px', color: 'var(--text-secondary)', marginTop: '2px' }}>
                  20,000 sublinear n-gram features
                </div>
              </div>

              <div style={{ padding: '12px', backgroundColor: '#f8fafc', borderRadius: 'var(--radius-sm)', border: '1px solid var(--card-border)' }}>
                <div style={{ fontSize: '11px', color: 'var(--text-muted)', fontWeight: 600 }}>REVIEW SCORE GATE</div>
                <div style={{ fontSize: '13px', fontWeight: 600, color: 'var(--primary)', marginTop: '2px' }}>
                  0.60 Review Score Gate
                </div>
                <div style={{ fontSize: '11.5px', color: 'var(--text-secondary)', marginTop: '2px' }}>
                  Model scores &lt; 0.60 routed to Review Queue (configured score gate, not a calibrated probability)
                </div>
              </div>

              <div style={{ padding: '12px', backgroundColor: '#f8fafc', borderRadius: 'var(--radius-sm)', border: '1px solid var(--card-border)' }}>
                <div style={{ fontSize: '11px', color: 'var(--text-muted)', fontWeight: 600 }}>ARTICLE LENGTH GATE</div>
                <div style={{ fontSize: '13px', fontWeight: 600, color: 'var(--text-heading)', marginTop: '2px' }}>
                  50 Words Minimum
                </div>
                <div style={{ fontSize: '11.5px', color: 'var(--text-secondary)', marginTop: '2px' }}>
                  Articles containing fewer than 50 words are flagged for editorial review.
                </div>
              </div>

              <div style={{ padding: '12px', backgroundColor: '#f8fafc', borderRadius: 'var(--radius-sm)', border: '1px solid var(--card-border)' }}>
                <div style={{ fontSize: '11px', color: 'var(--text-muted)', fontWeight: 600 }}>DATABASE STORAGE</div>
                <div style={{ fontSize: '13px', fontWeight: 600, color: 'var(--text-heading)', marginTop: '2px', display: 'flex', alignItems: 'center', gap: '4px' }}>
                  <Database size={13} style={{ color: 'var(--primary)' }} />
                  <span>SQLite (data/app.db)</span>
                </div>
                <div style={{ fontSize: '11.5px', color: 'var(--text-secondary)', marginTop: '2px' }}>
                  Full decision & audit persistence
                </div>
              </div>
            </div>

            <div style={{ padding: '10px 14px', backgroundColor: '#f8fafc', borderRadius: 'var(--radius-sm)', border: '1px solid var(--card-border)', display: 'flex', alignItems: 'center', gap: '10px' }}>
              <Server size={14} style={{ color: isOnline ? 'var(--success)' : 'var(--danger)' }} />
              <div style={{ fontSize: '12px', color: 'var(--text-secondary)' }}>
                Backend service status: <strong>{isOnline ? 'Connected & Operational' : 'Offline'}</strong> • Latency: <strong>8.18 ms</strong> (CPU median) • Target Taxonomy: <strong>20 Scopus Categories</strong>
              </div>
            </div>
          </div>
        </div>

      </div>

      {/* Draft Clear Confirmation Modal */}
      {showDraftConfirmModal && (
        <div 
          style={{
            position: 'fixed',
            inset: 0,
            backgroundColor: 'rgba(15, 23, 42, 0.6)',
            backdropFilter: 'blur(2px)',
            zIndex: 70,
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            padding: '20px'
          }}
          onClick={() => setShowDraftConfirmModal(false)}
        >
          <div 
            className="card"
            style={{ maxWidth: '440px', width: '100%', marginBottom: 0, boxShadow: 'var(--shadow-lg)' }}
            onClick={(e) => e.stopPropagation()}
          >
            <div className="card-header" style={{ padding: '12px 18px' }}>
              <div className="card-header-left">
                <Trash2 size={16} style={{ color: 'var(--danger)' }} />
                <div className="card-heading">Clear Unsent Article Draft?</div>
              </div>
            </div>

            <div className="card-body">
              <p style={{ fontSize: '12.5px', color: 'var(--text-body)', lineHeight: 1.55, marginBottom: '16px' }}>
                Are you sure you want to clear your current unsent article draft? This action will remove the temporary title and body text in the Article Tagging Studio. 
              </p>
              <div style={{ padding: '10px 12px', backgroundColor: '#f8fafc', borderRadius: 'var(--radius-sm)', border: '1px solid var(--card-border)', fontSize: '12px', color: 'var(--text-secondary)', marginBottom: '20px' }}>
                <strong>Note:</strong> This will <em>not</em> delete any submitted articles or approved decisions saved in the SQLite database.
              </div>

              <div style={{ display: 'flex', justifyContent: 'flex-end', gap: '8px' }}>
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={() => setShowDraftConfirmModal(false)}
                >
                  Cancel
                </button>
                <button
                  type="button"
                  className="btn btn-primary"
                  style={{ backgroundColor: 'var(--danger)', borderColor: 'var(--danger)' }}
                  onClick={handleClearDraftConfirmed}
                >
                  <Trash2 size={12} />
                  <span>Yes, Clear Draft</span>
                </button>
              </div>
            </div>
          </div>
        </div>
      )}

    </div>
  );
}
