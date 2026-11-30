import React, { useState, useEffect, useCallback } from 'react';
import { useLocation } from 'react-router-dom';
import { 
  Search, 
  Download, 
  Inbox, 
  Tag, 
  Check, 
  X, 
  Plus, 
  Eye, 
  CheckCircle2, 
  AlertTriangle, 
  Flag, 
  Loader2, 
  RefreshCw,
  Clock
} from 'lucide-react';
import { getReviewQueue, submitEditorDecision, exportToCsv, exportToJson, getArticleById } from '../services/api';

export default function TagReview() {
  const location = useLocation();
  const [activeTab, setActiveTab] = useState('pending');
  const [searchQuery, setSearchQuery] = useState('');
  const [priorityFilter, setPriorityFilter] = useState('all');
  const [selectedArticle, setSelectedArticle] = useState(null);
  const [showDetailModal, setShowDetailModal] = useState(false);

  // Live Data State
  const [queueItems, setQueueItems] = useState([]);
  const [isLoading, setIsLoading] = useState(false);
  const [errorMessage, setErrorMessage] = useState(null);
  const [successToast, setSuccessToast] = useState(null);

  // Modal Review State
  const [modalTags, setModalTags] = useState([]);
  const [modalNotes, setModalNotes] = useState('');
  const [customTagInput, setCustomTagInput] = useState('');
  const [isSubmitting, setIsSubmitting] = useState(false);

  // Status Tab Counts
  const [counts, setCounts] = useState({
    all: 0,
    pending: 0,
    approved: 0,
    rejected: 0,
  });

  const fetchQueueData = useCallback(async () => {
    setIsLoading(true);
    setErrorMessage(null);
    try {
      const data = await getReviewQueue(activeTab);
      setQueueItems(Array.isArray(data) ? data : []);

      const allData = await getReviewQueue('all');
      if (Array.isArray(allData)) {
        setCounts({
          all: allData.length,
          pending: allData.filter(i => i.status === 'pending').length,
          approved: allData.filter(i => i.status === 'approved').length,
          rejected: allData.filter(i => i.status === 'rejected').length,
        });
      }
    } catch (err) {
      console.error('Failed to load review queue:', err);
      setErrorMessage(err.message || 'Cannot connect to review queue backend service.');
    } finally {
      setIsLoading(false);
    }
  }, [activeTab]);

  useEffect(() => {
    fetchQueueData();
  }, [fetchQueueData]);

  // Check location state for incoming reviewArticleId or filterTag from search / notifications
  useEffect(() => {
    if (location.state?.filterTag) {
      setSearchQuery(location.state.filterTag);
    }
    if (location.state?.reviewArticleId) {
      const artId = location.state.reviewArticleId;
      getArticleById(artId)
        .then(art => {
          if (art) handleOpenReview(art);
        })
        .catch(err => console.warn('Could not load article for review:', err));
    }
  }, [location.state]);

  // Tab definitions with live counts
  const tabs = [
    { id: 'pending', label: 'Pending Review', count: counts.pending },
    { id: 'all', label: 'All Articles', count: counts.all },
    { id: 'approved', label: 'Approved', count: counts.approved },
    { id: 'rejected', label: 'Rejected', count: counts.rejected },
  ];

  // Open Modal for an article
  const handleOpenReview = (article) => {
    setSelectedArticle(article);
    const existingTags = (article.predicted_tags || []).map((t, idx) => ({
      id: idx + 1,
      code: t.code,
      name: t.name || t.code,
      score: t.score,
      threshold: t.threshold,
      status: article.status === 'approved' ? 'approved' : article.status === 'rejected' ? 'rejected' : 'pending',
      lowConfidence: t.score < 0.60,
    }));
    setModalTags(existingTags);
    setModalNotes(article.editor_decisions?.notes || '');
    setCustomTagInput('');
    setShowDetailModal(true);
  };

  const handleTagToggle = (id, newStatus) => {
    setModalTags(prev => prev.map(t => t.id === id ? { ...t, status: newStatus } : t));
  };

  const handleApproveAll = () => {
    setModalTags(prev => prev.map(t => ({ ...t, status: 'approved' })));
  };

  const handleRejectAll = () => {
    setModalTags(prev => prev.map(t => ({ ...t, status: 'rejected' })));
  };

  const handleAddCustomTag = (e) => {
    e.preventDefault();
    if (!customTagInput.trim()) return;
    const normalized = customTagInput.trim().toUpperCase().replace(/\s+/g, '_');
    setModalTags(prev => [
      ...prev,
      {
        id: Date.now(),
        code: normalized,
        name: customTagInput.trim(),
        score: 1.0,
        threshold: 0.50,
        status: 'approved',
        isManual: true,
      }
    ]);
    setCustomTagInput('');
  };

  // Submit editorial decision (Approve or Reject)
  const handleSubmitDecision = async (decision) => {
    if (!selectedArticle) return;
    setIsSubmitting(true);
    setErrorMessage(null);

    const accepted = modalTags.filter(t => t.status === 'approved').map(t => t.code);
    const rejected = modalTags.filter(t => t.status === 'rejected').map(t => t.code);

    try {
      await submitEditorDecision(selectedArticle.id, decision, accepted, rejected, modalNotes);
      setSuccessToast(`Article #${selectedArticle.id} successfully marked as ${decision}.`);
      setShowDetailModal(false);
      await fetchQueueData();
      setTimeout(() => setSuccessToast(null), 4000);
    } catch (err) {
      console.error('Failed to submit decision:', err);
      setErrorMessage(err.message || 'Failed to submit editorial decision.');
    } finally {
      setIsSubmitting(false);
    }
  };

  // Export handlers
  const handleExportCsv = () => {
    if (!filteredItems.length) return;
    const rows = [];
    filteredItems.forEach(item => {
      if (item.predicted_tags && item.predicted_tags.length) {
        item.predicted_tags.forEach(t => {
          rows.push({
            article_id: item.id,
            title: item.title,
            word_count: item.word_count,
            status: item.status,
            tag_code: t.code,
            tag_name: t.name,
            confidence_score: Number(t.score).toFixed(4),
            threshold: Number(t.threshold).toFixed(4),
            review_recommended: item.review_recommended ? 'YES' : 'NO',
            review_reason: item.review_reason || 'N/A',
            created_at: item.created_at || 'N/A',
            reviewed_at: item.reviewed_at || 'N/A',
          });
        });
      } else {
        rows.push({
          article_id: item.id,
          title: item.title,
          word_count: item.word_count,
          status: item.status,
          tag_code: 'NONE',
          tag_name: 'None',
          confidence_score: '0.0000',
          threshold: '0.5000',
          review_recommended: item.review_recommended ? 'YES' : 'NO',
          review_reason: item.review_reason || 'N/A',
          created_at: item.created_at || 'N/A',
          reviewed_at: item.reviewed_at || 'N/A',
        });
      }
    });
    exportToCsv(`review_queue_${activeTab}_${Date.now()}`, rows);
  };

  const handleExportJson = () => {
    if (!filteredItems.length) return;
    exportToJson(`review_queue_${activeTab}_${Date.now()}`, {
      status_filter: activeTab,
      total_items: filteredItems.length,
      exported_at: new Date().toISOString(),
      articles: filteredItems,
    });
  };

  // Filter items
  const filteredItems = queueItems.filter(item => {
    if (searchQuery.trim()) {
      const q = searchQuery.toLowerCase();
      const titleMatch = (item.title || '').toLowerCase().includes(q);
      const tagMatch = (item.predicted_tags || []).some(t => 
        (t.name || '').toLowerCase().includes(q) || (t.code || '').toLowerCase().includes(q)
      );
      if (!titleMatch && !tagMatch) return false;
    }
    if (priorityFilter === 'high') {
      return item.review_recommended || item.top_confidence < 0.60;
    }
    if (priorityFilter === 'normal') {
      return !item.review_recommended && item.top_confidence >= 0.60;
    }
    return true;
  });

  return (
    <div>
      {/* 1. Page Header */}
      <div className="page-header">
        <div className="page-header-text">
          <h1 className="page-title">Editorial Review Queue</h1>
          <p className="page-subtitle">
            Audit machine tag recommendations, confirm or reject predicted labels, and persist editorial feedback to SQLite.
          </p>
        </div>

        <div className="page-header-actions">
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={fetchQueueData}
            disabled={isLoading}
            title="Refresh queue"
          >
            <RefreshCw size={12} className={isLoading ? 'spinner' : ''} />
            <span>Refresh</span>
          </button>
          <button 
            type="button" 
            className="btn btn-secondary btn-sm" 
            onClick={handleExportCsv}
            disabled={filteredItems.length === 0}
            title="Export CSV"
          >
            <Download size={12} />
            <span>CSV</span>
          </button>
          <button 
            type="button" 
            className="btn btn-secondary btn-sm" 
            onClick={handleExportJson}
            disabled={filteredItems.length === 0}
            title="Export JSON"
          >
            <Download size={12} />
            <span>JSON</span>
          </button>
        </div>
      </div>

      {/* Success Notification */}
      {successToast && (
        <div className="callout" style={{ backgroundColor: '#f0fdf4', borderColor: '#bbf7d0', marginBottom: '16px', padding: '10px 14px' }}>
          <CheckCircle2 size={15} style={{ color: 'var(--success)', flexShrink: 0 }} />
          <div className="callout-content">
            <div className="callout-title" style={{ color: '#166534', fontSize: '12px' }}>Decision Saved</div>
            <div className="callout-description" style={{ color: '#15803d', fontSize: '11.5px' }}>{successToast}</div>
          </div>
        </div>
      )}

      {/* Error Callout */}
      {errorMessage && (
        <div className="callout" style={{ backgroundColor: '#fef2f2', borderColor: '#fca5a5', marginBottom: '16px', padding: '10px 14px' }}>
          <AlertTriangle size={15} style={{ color: 'var(--danger)', flexShrink: 0 }} />
          <div className="callout-content">
            <div className="callout-title" style={{ color: 'var(--danger)', fontSize: '12px' }}>Backend Error</div>
            <div className="callout-description" style={{ color: '#991b1b', fontSize: '11.5px' }}>{errorMessage}</div>
          </div>
        </div>
      )}

      {/* 2. Review Queue Card */}
      <div className="card">
        {/* Filter and Search Action Toolbar */}
        <div className="filter-toolbar">
          
          {/* Status Tabs */}
          <div className="review-tabs">
            {tabs.map((tab) => (
              <button
                key={tab.id}
                type="button"
                className={`review-tab ${activeTab === tab.id ? 'active' : ''}`}
                onClick={() => setActiveTab(tab.id)}
              >
                <span>{tab.label}</span>
                <span style={{ marginLeft: '4px', opacity: 0.7 }} className="tabular-nums">
                  ({tab.count})
                </span>
              </button>
            ))}
          </div>

          {/* Search & Priority Filters */}
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
            <div style={{ position: 'relative' }}>
              <input
                type="text"
                className="form-input"
                placeholder="Search articles or tags..."
                style={{ width: '210px', padding: '4.5px 8px 4.5px 26px', fontSize: '11.5px' }}
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
              />
              <Search 
                size={12} 
                style={{ position: 'absolute', left: '8px', top: '50%', transform: 'translateY(-50%)', color: 'var(--text-subtle)' }} 
              />
            </div>

            <select
              className="form-select"
              value={priorityFilter}
              onChange={(e) => setPriorityFilter(e.target.value)}
              style={{ width: 'auto', padding: '4.5px 8px', fontSize: '11.5px' }}
            >
              <option value="all">Priority: All</option>
              <option value="high">High Risk (&lt; 60%)</option>
              <option value="normal">Standard (&ge; 60%)</option>
            </select>
          </div>
        </div>

        {/* Compact Queue Table */}
        <div className="card-body" style={{ padding: 0 }}>
          <div className="table-wrapper" style={{ border: 'none', borderRadius: 0 }}>
            <table className="enterprise-table">
              <thead>
                <tr>
                  <th style={{ width: '50px' }}>ID</th>
                  <th>Article Title</th>
                  <th>Words</th>
                  <th>Suggested Tags</th>
                  <th>Status</th>
                  <th>Date & Time</th>
                  <th>Action</th>
                </tr>
              </thead>
              <tbody>
                {isLoading ? (
                  <tr>
                    <td colSpan={7} style={{ padding: '36px', textAlign: 'center' }}>
                      <Loader2 size={20} className="spinner" style={{ margin: '0 auto 6px auto', color: 'var(--primary)' }} />
                      <div style={{ fontSize: '12px', color: 'var(--text-muted)' }}>Loading review queue...</div>
                    </td>
                  </tr>
                ) : filteredItems.length === 0 ? (
                  <tr>
                    <td colSpan={7} style={{ padding: 0 }}>
                      <div className="empty-state">
                        <div className="empty-state-icon-wrap">
                          <Inbox size={20} />
                        </div>
                        <div className="empty-state-title">
                          {activeTab === 'pending'
                            ? 'No Articles Awaiting Review'
                            : `No Articles in '${activeTab}' Status`}
                        </div>
                        <div className="empty-state-desc">
                          Articles containing fewer than 50 words are flagged for editorial review. Submissions with Model Score &lt; 0.60 (Review Score Gate) also appear here automatically.
                        </div>
                      </div>
                    </td>
                  </tr>
                ) : (
                  filteredItems.map((item) => (
                    <tr key={item.id}>
                      <td style={{ fontWeight: 600, color: 'var(--text-muted)' }} className="tabular-nums">
                        #{item.id}
                      </td>
                      <td style={{ maxWidth: '300px' }}>
                        <div style={{ fontWeight: 600, color: 'var(--text-heading)', fontSize: '12.5px', marginBottom: '2px', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }} title={item.title}>
                          {item.title}
                        </div>
                        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                          <span style={{ fontSize: '10.5px', color: 'var(--text-muted)' }}>
                            Record #{item.id}
                          </span>
                          {item.review_reason && (
                            <div style={{ fontSize: '10.5px', color: '#b45309', display: 'flex', alignItems: 'center', gap: '3px' }}>
                              <Flag size={9} />
                              <span>{item.review_reason}</span>
                            </div>
                          )}
                        </div>
                      </td>
                      <td className="tabular-nums" style={{ fontSize: '11.5px' }}>
                        {item.word_count}w
                      </td>
                      <td>
                        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '3px', maxWidth: '280px' }}>
                          {(item.predicted_tags || []).map((t, idx) => (
                            <span 
                              key={idx} 
                              className={`badge ${t.score < 0.60 ? 'badge-warning' : 'badge-primary'}`}
                              style={{ fontSize: '10px' }}
                              title={`Model score: ${Number(t.score).toFixed(2)}`}
                            >
                              <span>{t.name || t.code}</span>
                              <span style={{ opacity: 0.75, fontSize: '9.5px' }}>
                                {Number(t.score).toFixed(2)}
                              </span>
                            </span>
                          ))}
                        </div>
                      </td>
                      <td>
                        {item.status === 'pending' && <span className="badge badge-warning">Pending</span>}
                        {item.status === 'approved' && <span className="badge badge-success">Approved</span>}
                        {item.status === 'rejected' && <span className="badge badge-danger">Rejected</span>}
                      </td>
                      <td style={{ fontSize: '11px', color: 'var(--text-muted)' }} className="tabular-nums">
                        {item.created_at ? new Date(item.created_at).toLocaleString() : 'Recent'}
                      </td>
                      <td>
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          onClick={() => handleOpenReview(item)}
                          title="Open full review detail modal"
                        >
                          <Eye size={11} />
                          <span>Review</span>
                        </button>
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* 3. Review Detail Modal (Full Details displayed ONLY inside modal) */}
      {showDetailModal && selectedArticle && (
        <div 
          style={{
            position: 'fixed',
            inset: 0,
            backgroundColor: 'rgba(15, 23, 42, 0.6)',
            backdropFilter: 'blur(2px)',
            zIndex: 60,
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            padding: '20px'
          }}
          onClick={() => setShowDetailModal(false)}
        >
          <div 
            className="card"
            style={{
              maxWidth: '800px',
              width: '100%',
              maxHeight: '90vh',
              overflowY: 'auto',
              marginBottom: 0,
              boxShadow: 'var(--shadow-lg)',
              backgroundColor: '#ffffff'
            }}
            onClick={(e) => e.stopPropagation()}
          >
            {/* Modal Header */}
            <div className="card-header" style={{ position: 'sticky', top: 0, zIndex: 10, backgroundColor: '#ffffff', padding: '12px 18px' }}>
              <div className="card-header-left">
                <Tag size={16} style={{ color: 'var(--primary)' }} />
                <div>
                  <div className="card-heading">Article Review #{selectedArticle.id}</div>
                  <div className="card-subheading">Audit recommendations and confirm taxonomy assignment</div>
                </div>
              </div>
              <button 
                type="button" 
                className="btn btn-secondary btn-sm"
                onClick={() => setShowDetailModal(false)}
              >
                <X size={13} />
              </button>
            </div>

            <div className="card-body">
              {/* Metadata row */}
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', paddingBottom: '10px', borderBottom: '1px solid var(--card-border)', marginBottom: '14px', flexWrap: 'wrap', gap: '8px' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                  <span className="badge badge-primary">Model 2: TF-IDF OvR</span>
                  <span className="badge badge-neutral">{selectedArticle.word_count} words</span>
                  {selectedArticle.review_recommended && (
                    <span className="badge badge-warning">
                      <Flag size={10} />
                      <span>{selectedArticle.review_reason || 'Review Required'}</span>
                    </span>
                  )}
                </div>
                <div style={{ fontSize: '11.5px', color: 'var(--text-muted)' }}>
                  Ingested: {new Date(selectedArticle.created_at).toLocaleDateString()}
                </div>
              </div>

              {/* Full Article Content */}
              <div style={{ marginBottom: '16px' }}>
                <h3 style={{ fontSize: '14.5px', fontWeight: 700, color: 'var(--text-heading)', marginBottom: '6px' }}>
                  {selectedArticle.title}
                </h3>
                <div style={{ maxHeight: '180px', overflowY: 'auto', fontSize: '12.5px', color: 'var(--text-secondary)', lineHeight: 1.6, backgroundColor: '#f8fafc', padding: '12px', borderRadius: 'var(--radius-sm)', border: '1px solid var(--card-border)' }}>
                  {selectedArticle.body}
                </div>
              </div>

              {/* Tag review & actions */}
              <div style={{ marginBottom: '16px' }}>
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '8px' }}>
                  <span style={{ fontSize: '12.5px', fontWeight: 600, color: 'var(--text-heading)' }}>
                    Machine Suggested Tags ({modalTags.length})
                  </span>
                  <div style={{ display: 'flex', gap: '6px' }}>
                    <button type="button" className="btn btn-secondary btn-sm" onClick={handleApproveAll}>
                      <Check size={11} />
                      <span>Approve All</span>
                    </button>
                    <button type="button" className="btn btn-secondary btn-sm" onClick={handleRejectAll} style={{ color: 'var(--danger)' }}>
                      <X size={11} />
                      <span>Reject All</span>
                    </button>
                  </div>
                </div>

                <div className="tag-suggestion-list">
                  {modalTags.map(tag => (
                    <div 
                      key={tag.id}
                      className="tag-suggestion-card"
                      style={{
                        borderColor: tag.status === 'approved' ? 'var(--success-border)' : tag.status === 'rejected' ? 'var(--danger-border)' : 'var(--card-border)',
                        backgroundColor: tag.status === 'approved' ? 'var(--success-subtle)' : tag.status === 'rejected' ? 'var(--danger-subtle)' : '#ffffff',
                      }}
                    >
                      <div className="tag-info-left" style={{ flex: 1 }}>
                        <Tag size={12} style={{ color: 'var(--primary)' }} />
                        <div>
                          <span className="tag-name-text">{tag.name}</span>
                          <span style={{ fontSize: '10px', color: 'var(--text-muted)', marginLeft: '4px' }}>({tag.code})</span>
                        </div>
                        {tag.isManual && <span className="badge badge-info" style={{ fontSize: '9px', padding: '1px 4px' }}>Custom</span>}
                        {tag.lowConfidence && (
                          <span className="badge badge-warning" style={{ fontSize: '9px', padding: '1px 4px' }}>
                            Low Conf
                          </span>
                        )}
                      </div>

                      <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                        <div className="confidence-bar-wrap" title={`Model Score: ${Number(tag.score).toFixed(2)} · Review Score Gate: 0.60`}>
                          <div className="confidence-track">
                            <div 
                              className="confidence-fill" 
                              style={{ 
                                width: `${Math.min(100, Math.round((tag.score || 0) * 100))}%`,
                                backgroundColor: tag.score < 0.6 ? 'var(--warning)' : 'var(--primary)'
                              }} 
                            />
                          </div>
                          <span className="confidence-pct tabular-nums">{Number(tag.score || 0).toFixed(2)}</span>
                        </div>

                        <div style={{ display: 'flex', gap: '3px' }}>
                          <button
                            type="button"
                            className={`btn btn-sm ${tag.status === 'approved' ? 'btn-primary' : 'btn-secondary'}`}
                            style={{ padding: '2px 6px', fontSize: '10px' }}
                            onClick={() => handleTagToggle(tag.id, tag.status === 'approved' ? 'pending' : 'approved')}
                            title="Accept tag"
                          >
                            <Check size={11} />
                          </button>
                          <button
                            type="button"
                            className={`btn btn-sm ${tag.status === 'rejected' ? 'btn-primary' : 'btn-secondary'}`}
                            style={{ padding: '2px 6px', fontSize: '10px', color: tag.status === 'rejected' ? '#fff' : 'var(--danger)' }}
                            onClick={() => handleTagToggle(tag.id, tag.status === 'rejected' ? 'pending' : 'rejected')}
                            title="Reject tag"
                          >
                            <X size={11} />
                          </button>
                        </div>
                      </div>
                    </div>
                  ))}
                </div>

                {/* Add Custom Tag */}
                <form onSubmit={handleAddCustomTag} style={{ display: 'flex', gap: '6px', marginTop: '10px' }}>
                  <input
                    type="text"
                    className="form-input"
                    placeholder="Add approved taxonomy tag (e.g., Computer Science)..."
                    value={customTagInput}
                    onChange={(e) => setCustomTagInput(e.target.value)}
                    style={{ fontSize: '11.5px', padding: '5px 8px' }}
                  />
                  <button type="submit" className="btn btn-secondary btn-sm" disabled={!customTagInput.trim()}>
                    <Plus size={11} />
                    <span>Add</span>
                  </button>
                </form>
              </div>

              {/* Editor Notes */}
              <div style={{ marginBottom: '16px' }}>
                <label className="form-label" style={{ marginBottom: '4px', fontSize: '12px' }}>
                  Editorial Rationale & Notes
                </label>
                <textarea
                  className="form-textarea"
                  rows={2}
                  placeholder="Optional review feedback..."
                  value={modalNotes}
                  onChange={(e) => setModalNotes(e.target.value)}
                  style={{ fontSize: '12px' }}
                />
              </div>

              {/* Action Buttons */}
              <div style={{ display: 'flex', justifyContent: 'flex-end', gap: '8px', borderTop: '1px solid var(--card-border)', paddingTop: '12px' }}>
                <button 
                  type="button" 
                  className="btn btn-secondary" 
                  onClick={() => setShowDetailModal(false)}
                  disabled={isSubmitting}
                >
                  Cancel
                </button>
                <button 
                  type="button" 
                  className="btn btn-secondary"
                  style={{ color: 'var(--danger)' }}
                  onClick={() => handleSubmitDecision('rejected')}
                  disabled={isSubmitting}
                >
                  <X size={13} />
                  <span>Reject Article</span>
                </button>
                <button 
                  type="button" 
                  className="btn btn-primary"
                  onClick={() => handleSubmitDecision('approved')}
                  disabled={isSubmitting}
                >
                  {isSubmitting ? (
                    <>
                      <Loader2 size={13} className="spinner" />
                      <span>Saving...</span>
                    </>
                  ) : (
                    <>
                      <CheckCircle2 size={13} />
                      <span>Approve Decision</span>
                    </>
                  )}
                </button>
              </div>

            </div>
          </div>
        </div>
      )}

    </div>
  );
}
