import React, { useState, useEffect } from 'react';
import { 
  User, 
  Mail, 
  Building, 
  ShieldCheck, 
  Save, 
  RotateCcw, 
  CheckCircle2, 
  AlertCircle,
  FileText,
  Sparkles,
  Info
} from 'lucide-react';

const PROFILE_KEY = 'persevex_user_profile';

const DEFAULT_PROFILE = {
  name: 'Editorial Reviewer',
  role: 'Content Intelligence Specialist',
  department: 'Editorial Operations',
  email: '',
  bio: '',
};

export default function Profile() {
  const [formData, setFormData] = useState(() => {
    try {
      const saved = localStorage.getItem(PROFILE_KEY);
      if (saved) return { ...DEFAULT_PROFILE, ...JSON.parse(saved) };
    } catch (e) {
      console.warn('Failed to parse saved profile:', e);
    }
    return DEFAULT_PROFILE;
  });

  const [initialData, setInitialData] = useState(formData);
  const [statusMessage, setStatusMessage] = useState(null);

  const isDirty = JSON.stringify(formData) !== JSON.stringify(initialData);

  const handleChange = (field, value) => {
    setFormData(prev => ({ ...prev, [field]: value }));
  };

  const handleSave = (e) => {
    e.preventDefault();
    try {
      localStorage.setItem(PROFILE_KEY, JSON.stringify(formData));
      setInitialData(formData);
      window.dispatchEvent(new Event('persevex_profile_updated'));
      setStatusMessage({ type: 'success', text: 'Profile details saved successfully.' });
      setTimeout(() => setStatusMessage(null), 4000);
    } catch (err) {
      setStatusMessage({ type: 'error', text: 'Failed to save profile changes to local storage.' });
    }
  };

  const handleReset = () => {
    setFormData(initialData);
    setStatusMessage(null);
  };

  const handleResetToDefaults = () => {
    try {
      localStorage.removeItem(PROFILE_KEY);
      setFormData(DEFAULT_PROFILE);
      setInitialData(DEFAULT_PROFILE);
      window.dispatchEvent(new Event('persevex_profile_updated'));
      setStatusMessage({ type: 'success', text: 'Profile restored to neutral demo defaults.' });
      setTimeout(() => setStatusMessage(null), 3000);
    } catch {
      setStatusMessage({ type: 'error', text: 'Failed to reset profile in local storage.' });
    }
  };

  // Extract initials
  const initials = formData.name
    .split(' ')
    .filter(Boolean)
    .map(p => p[0])
    .slice(0, 2)
    .join('')
    .toUpperCase() || 'YS';

  return (
    <div>
      {/* 1. Page Header */}
      <div className="page-header">
        <div className="page-header-text">
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '2px' }}>
            <span className="badge badge-primary">Workspace Account</span>
            <span style={{ fontSize: '12px', color: 'var(--text-muted)' }}>•</span>
            <span style={{ fontSize: '12px', color: 'var(--text-muted)' }}>Demo Session</span>
          </div>
          <h1 className="page-title">Editorial Engineer Profile</h1>
          <p className="page-subtitle">
            Manage your workspace identity, editorial attribution preferences, and local session details.
          </p>
        </div>
      </div>

      {/* 2. Educational & Security Disclaimer Callout */}
      <div className="callout" style={{ backgroundColor: '#f8fafc', borderColor: '#e2e8f0', marginBottom: '20px' }}>
        <Info size={16} className="callout-icon" style={{ color: 'var(--primary)' }} />
        <div className="callout-content">
          <div className="callout-title" style={{ color: 'var(--text-heading)' }}>
            Local Demonstration Session
          </div>
          <div className="callout-description" style={{ color: 'var(--text-secondary)' }}>
            This application operates in local development mode. Profile details are persisted in your browser's local storage and used for editorial attribution on reviews and submissions. It is not connected to a remote authentication or identity provider.
          </div>
        </div>
      </div>

      {/* 3. Status Notification */}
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
              {statusMessage.type === 'success' ? 'Saved' : 'Error'}
            </div>
            <div className="callout-description" style={{ color: statusMessage.type === 'success' ? '#15803d' : '#b91c1c' }}>
              {statusMessage.text}
            </div>
          </div>
        </div>
      )}

      {/* 4. Profile Form Grid */}
      <div style={{ display: 'grid', gridTemplateColumns: 'minmax(0, 320px) minmax(0, 1fr)', gap: '24px' }}>
        
        {/* Left Column: Avatar Card */}
        <div className="card" style={{ height: 'fit-content' }}>
          <div className="card-body" style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', textAlign: 'center', padding: '28px 20px' }}>
            <div 
              style={{
                width: '72px',
                height: '72px',
                borderRadius: '50%',
                background: 'linear-gradient(135deg, #1e3a8a 0%, #0f172a 100%)',
                color: '#38bdf8',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                fontSize: '24px',
                fontWeight: 700,
                border: '3px solid #e2e8f0',
                marginBottom: '14px',
                boxShadow: '0 4px 6px -1px rgba(0, 0, 0, 0.05)'
              }}
            >
              {initials}
            </div>

            <div style={{ fontSize: '16px', fontWeight: 700, color: 'var(--text-heading)', marginBottom: '2px' }}>
              {formData.name}
            </div>
            <div style={{ fontSize: '12.5px', color: 'var(--text-muted)', marginBottom: '12px' }}>
              {formData.role}
            </div>

            <span className="badge badge-primary" style={{ fontSize: '11px', padding: '3px 8px', marginBottom: '16px' }}>
              <ShieldCheck size={12} style={{ marginRight: '4px' }} />
              <span>Full Access Editor</span>
            </span>

            <div style={{ width: '100%', borderTop: '1px solid var(--card-border)', paddingTop: '14px', fontSize: '12px', color: 'var(--text-secondary)', textAlign: 'left', display: 'flex', flexDirection: 'column', gap: '8px' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                <span style={{ color: 'var(--text-muted)' }}>Department:</span>
                <span style={{ fontWeight: 500 }}>{formData.department}</span>
              </div>
              <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                <span style={{ color: 'var(--text-muted)' }}>Status:</span>
                <span style={{ color: 'var(--success)', fontWeight: 600 }}>Active</span>
              </div>
              <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                <span style={{ color: 'var(--text-muted)' }}>Storage:</span>
                <span>Browser Local</span>
              </div>
            </div>
          </div>
        </div>

        {/* Right Column: Editable Profile Fields Form */}
        <div className="card">
          <div className="card-header">
            <div className="card-header-left">
              <User size={16} style={{ color: 'var(--primary)' }} />
              <div>
                <div className="card-heading">Identity & Editorial Details</div>
                <div className="card-subheading">Update display information shown in headers and audit records</div>
              </div>
            </div>
          </div>

          <div className="card-body">
            <form onSubmit={handleSave}>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))', gap: '16px', marginBottom: '16px' }}>
                {/* Full Name */}
                <div className="form-group" style={{ marginBottom: 0 }}>
                  <label className="form-label" htmlFor="profile-name">
                    Full Name <span className="form-label-required">*</span>
                  </label>
                  <input
                    id="profile-name"
                    type="text"
                    className="form-input"
                    value={formData.name}
                    onChange={(e) => handleChange('name', e.target.value)}
                    required
                  />
                </div>

                {/* Role / Designation */}
                <div className="form-group" style={{ marginBottom: 0 }}>
                  <label className="form-label" htmlFor="profile-role">
                    Role & Title <span className="form-label-required">*</span>
                  </label>
                  <input
                    id="profile-role"
                    type="text"
                    className="form-input"
                    value={formData.role}
                    onChange={(e) => handleChange('role', e.target.value)}
                    required
                  />
                </div>
              </div>

              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))', gap: '16px', marginBottom: '16px' }}>
                {/* Department */}
                <div className="form-group" style={{ marginBottom: 0 }}>
                  <label className="form-label" htmlFor="profile-dept">
                    Department / Team
                  </label>
                  <input
                    id="profile-dept"
                    type="text"
                    className="form-input"
                    value={formData.department}
                    onChange={(e) => handleChange('department', e.target.value)}
                  />
                </div>

                {/* Email Address */}
                <div className="form-group" style={{ marginBottom: 0 }}>
                  <label className="form-label" htmlFor="profile-email">
                    Work Email (Local Attribution)
                  </label>
                  <input
                    id="profile-email"
                    type="email"
                    className="form-input"
                    value={formData.email}
                    onChange={(e) => handleChange('email', e.target.value)}
                  />
                </div>
              </div>

              {/* Bio / Editorial Notes */}
              <div className="form-group" style={{ marginBottom: '24px' }}>
                <label className="form-label" htmlFor="profile-bio">
                  Editorial Specialization & Rationale
                </label>
                <textarea
                  id="profile-bio"
                  className="form-textarea"
                  rows={3}
                  value={formData.bio}
                  onChange={(e) => handleChange('bio', e.target.value)}
                  placeholder="Describe your subject-matter expertise or taxonomy review notes..."
                />
              </div>

              {/* Form Action Buttons */}
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '10px', borderTop: '1px solid var(--card-border)', paddingTop: '16px' }}>
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={handleResetToDefaults}
                  title="Restore neutral demo profile defaults"
                >
                  <RotateCcw size={13} />
                  <span>Restore Demo Defaults</span>
                </button>

                <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                  <button
                    type="button"
                    className="btn btn-secondary"
                    onClick={handleReset}
                    disabled={!isDirty}
                  >
                    <span>Discard Changes</span>
                  </button>
                  <button
                    type="submit"
                    className="btn btn-primary"
                    disabled={!isDirty || !formData.name.trim()}
                  >
                    <Save size={13} />
                    <span>Save Profile</span>
                  </button>
                </div>
              </div>
            </form>
          </div>
        </div>

      </div>
    </div>
  );
}
