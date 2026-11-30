import React, { useState, useRef, useEffect } from 'react';
import { 
  Sparkles, 
  AlertCircle, 
  Tag, 
  RotateCcw, 
  Eye, 
  FileText, 
  Hash, 
  AlignLeft, 
  Info, 
  CheckCircle2, 
  Cpu, 
  Bold, 
  Italic, 
  Heading, 
  Code, 
  List, 
  Quote, 
  Type, 
  Plus, 
  Check, 
  X, 
  Download, 
  Loader2, 
  ShieldAlert, 
  ShieldCheck,
  History,
  ArrowUpRight
} from 'lucide-react';
import { predictTags, exportToJson, exportToCsv, getArticleHistory } from '../services/api';

const DRAFT_KEY = 'persevex_draft_article';
const PREDICTION_KEY = 'persevex_last_prediction';

export default function ArticleTagging() {
  // ---------------------------------------------------------------------------
  // Draft Restoration (sessionStorage)
  // ---------------------------------------------------------------------------
  const [title, setTitle] = useState(() => {
    try {
      const saved = sessionStorage.getItem(DRAFT_KEY);
      if (saved) {
        const parsed = JSON.parse(saved);
        return parsed.title || '';
      }
    } catch (e) {
      console.warn('Failed to load draft title:', e);
    }
    return '';
  });

  const [body, setBody] = useState(() => {
    try {
      const saved = sessionStorage.getItem(DRAFT_KEY);
      if (saved) {
        const parsed = JSON.parse(saved);
        return parsed.body || '';
      }
    } catch (e) {
      console.warn('Failed to load draft body:', e);
    }
    return '';
  });

  const [touched, setTouched] = useState({ title: false, body: false });
  const [selectedModel, setSelectedModel] = useState('model-2');
  const [isMonospace, setIsMonospace] = useState(false);
  const [customTagInput, setCustomTagInput] = useState('');
  const [activeRightTab, setActiveRightTab] = useState('results'); // 'results' | 'preview'

  // Live Prediction State restored from sessionStorage
  const [predictionResult, setPredictionResult] = useState(() => {
    try {
      const saved = sessionStorage.getItem(PREDICTION_KEY);
      if (saved) return JSON.parse(saved);
    } catch (e) {}
    return null;
  });

  const [predictedTags, setPredictedTags] = useState(() => {
    try {
      const saved = sessionStorage.getItem(PREDICTION_KEY);
      if (saved) {
        const parsed = JSON.parse(saved);
        if (parsed.predicted_tags) {
          return parsed.predicted_tags.map((t, idx) => ({
            id: idx + 1,
            code: t.code,
            name: t.name || t.code,
            score: t.score,
            threshold: t.threshold,
            status: 'pending',
            lowConfidence: t.score < 0.60,
          }));
        }
      }
    } catch (e) {}
    return [];
  });

  const [isPredicting, setIsPredicting] = useState(false);
  const [predictionError, setPredictionError] = useState(null);

  // Saved Articles History
  const [historyArticles, setHistoryArticles] = useState([]);
  const [showHistory, setShowHistory] = useState(false);

  const textareaRef = useRef(null);
  const lastSubmittedRef = useRef({ title: '', body: '' });

  // Auto-save draft on input (never overwrite with empty)
  useEffect(() => {
    try {
      if (title.trim() || body.trim()) {
        sessionStorage.setItem(DRAFT_KEY, JSON.stringify({ title, body }));
      }
    } catch (e) {}
  }, [title, body]);

  // Load article history from backend
  useEffect(() => {
    let mounted = true;
    getArticleHistory(8)
      .then((data) => {
        if (mounted && Array.isArray(data)) setHistoryArticles(data);
      })
      .catch((err) => console.warn('Could not retrieve article history:', err));
    return () => {
      mounted = false;
    };
  }, [predictionResult]);

  // Validation
  const isTitleEmpty = !title.trim();
  const isBodyEmpty = !body.trim();
  const isFormValid = !isTitleEmpty && !isBodyEmpty;

  const titleError = touched.title && isTitleEmpty 
    ? 'Article title is required.' 
    : '';

  const bodyError = touched.body && isBodyEmpty 
    ? 'Article body content is required.' 
    : '';

  // Word statistics
  const countWords = (text) => {
    const trimmed = text.trim();
    return trimmed ? trimmed.split(/\s+/).length : 0;
  };

  const titleWordCount = countWords(title);
  const bodyWordCount = countWords(body);
  const totalWordCount = titleWordCount + bodyWordCount;
  const totalCharCount = title.length + body.length;

  const handleTitleChange = (e) => setTitle(e.target.value);
  const handleBodyChange = (e) => setBody(e.target.value);
  const handleTitleBlur = () => setTouched((prev) => ({ ...prev, title: true }));
  const handleBodyBlur = () => setTouched((prev) => ({ ...prev, body: true }));

  // Clear draft
  const handleClear = () => {
    setTitle('');
    setBody('');
    setTouched({ title: false, body: false });
    setPredictionResult(null);
    setPredictionError(null);
    setPredictedTags([]);
    try {
      sessionStorage.removeItem(DRAFT_KEY);
      sessionStorage.removeItem(PREDICTION_KEY);
    } catch (e) {}
  };

  const applyFormatting = (prefix, suffix = '') => {
    const textarea = textareaRef.current;
    if (!textarea) return;
    const start = textarea.selectionStart;
    const end = textarea.selectionEnd;
    const selectedText = body.substring(start, end);
    const replacement = selectedText 
      ? `${prefix}${selectedText}${suffix}`
      : `${prefix}sample text${suffix}`;
    const newBody = body.substring(0, start) + replacement + body.substring(end);
    setBody(newBody);
    setTimeout(() => {
      textarea.focus();
      textarea.setSelectionRange(start + prefix.length, start + replacement.length - suffix.length);
    }, 0);
  };

  const hasAnyContent = title.length > 0 || body.length > 0;

  // Run Inference (with disabled transit guard)
  const handlePredict = async () => {
    if (!isFormValid || isPredicting) return;

    setIsPredicting(true);
    setPredictionError(null);

    try {
      const data = await predictTags(title, body);
      lastSubmittedRef.current = { title: title.trim(), body: body.trim() };
      setPredictionResult(data);
      try {
        sessionStorage.setItem(PREDICTION_KEY, JSON.stringify(data));
      } catch (e) {}

      const initialTags = (data.predicted_tags || []).map((t, idx) => ({
        id: idx + 1,
        code: t.code,
        name: t.name || t.code,
        score: t.score,
        threshold: t.threshold,
        status: 'pending',
        lowConfidence: t.score < 0.60,
      }));
      setPredictedTags(initialTags);
      setActiveRightTab('results');
    } catch (err) {
      console.error('Prediction failed:', err);
      setPredictionError(err.message || 'Tag prediction failed. Please ensure the backend server is running.');
      setActiveRightTab('results');
    } finally {
      setIsPredicting(false);
    }
  };

  const handleTagAction = (id, newStatus) => {
    setPredictedTags(prev => prev.map(t => t.id === id ? { ...t, status: newStatus } : t));
  };

  const handleAddCustomTag = (e) => {
    e.preventDefault();
    if (!customTagInput.trim()) return;
    const normalized = customTagInput.trim().toUpperCase().replace(/\s+/g, '_');
    setPredictedTags(prev => [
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

  const handleRestoreFromHistory = (article) => {
    setTitle(article.title);
    setBody(article.body);
    const restoredTags = (article.predicted_tags || []).map((t, idx) => ({
      id: idx + 1,
      code: t.code,
      name: t.name || t.code,
      score: t.score,
      threshold: t.threshold,
      status: article.status === 'approved' ? 'approved' : article.status === 'rejected' ? 'rejected' : 'pending',
      lowConfidence: t.score < 0.60,
    }));
    setPredictedTags(restoredTags);
    const predData = {
      article_id: article.id,
      title: article.title,
      word_count: article.word_count,
      predicted_tags: article.predicted_tags,
      top_confidence: article.top_confidence,
      review_recommended: article.review_recommended,
      review_reason: article.review_reason,
      flags: { is_low_confidence: article.top_confidence < 0.60, is_short_content: article.word_count < 50, is_empty_input: false },
      model_used: 'TfidfOneVsRestClassifier',
      created_at: article.created_at,
    };
    setPredictionResult(predData);
    setActiveRightTab('results');
    try {
      sessionStorage.setItem(DRAFT_KEY, JSON.stringify({ title: article.title, body: article.body }));
      sessionStorage.setItem(PREDICTION_KEY, JSON.stringify(predData));
    } catch (e) {}
    setShowHistory(false);
  };

  const handleExportJson = () => {
    if (!predictionResult) return;
    exportToJson(`article_prediction_${predictionResult.article_id || 'draft'}_${Date.now()}`, {
      ...predictionResult,
      tags: predictedTags,
      exported_at: new Date().toISOString(),
    });
  };

  const handleExportCsv = () => {
    if (!predictionResult || !predictedTags.length) return;
    const rows = predictedTags.map((t) => ({
      article_id: predictionResult.article_id || 'N/A',
      title: predictionResult.title,
      model_used: predictionResult.model_used,
      tag_code: t.code,
      tag_name: t.name,
      confidence_score: Number(t.score).toFixed(4),
      threshold: Number(t.threshold).toFixed(4),
      status: t.status,
      review_recommended: predictionResult.review_recommended ? 'YES' : 'NO',
      review_reason: predictionResult.review_reason || 'N/A',
    }));
    exportToCsv(`article_prediction_${predictionResult.article_id || 'draft'}_${Date.now()}`, rows);
  };

  return (
    <div>
      {/* 1. Page Header */}
      <div className="page-header">
        <div className="page-header-text">
          <h1 className="page-title">Article Tagging Studio</h1>
          <p className="page-subtitle">
            Draft or paste blog content to calculate live token statistics and generate taxonomy-constrained tag recommendations.
          </p>
        </div>

        <div className="page-header-actions">
          {historyArticles.length > 0 && (
            <button
              type="button"
              className="btn btn-secondary"
              onClick={() => setShowHistory(!showHistory)}
              title="View and restore previously submitted articles"
            >
              <History size={13} />
              <span>Submissions ({historyArticles.length})</span>
            </button>
          )}

          <button
            type="button"
            className="btn btn-secondary"
            onClick={handleClear}
            disabled={!hasAnyContent && !predictionResult}
            title="Reset editor and clear saved draft"
          >
            <RotateCcw size={13} />
            <span>Clear Draft</span>
          </button>
        </div>
      </div>

      {/* 2. Collapsible Saved Submissions History Drawer */}
      {showHistory && (
        <div className="card" style={{ marginBottom: '20px', borderLeft: '3px solid var(--primary)' }}>
          <div className="card-header" style={{ padding: '8px 16px' }}>
            <div className="card-header-left">
              <History size={15} style={{ color: 'var(--primary)' }} />
              <div>
                <div className="card-heading" style={{ fontSize: '13px' }}>Saved Submissions History (SQLite)</div>
                <div className="card-subheading">Click load to restore any past article and predictions</div>
              </div>
            </div>
            <button type="button" className="btn btn-secondary btn-sm" onClick={() => setShowHistory(false)}>
              <X size={13} />
            </button>
          </div>
          <div className="card-body" style={{ padding: 0 }}>
            <div className="table-wrapper" style={{ border: 'none', borderRadius: 0 }}>
              <table className="enterprise-table">
                <thead>
                  <tr>
                    <th style={{ width: '45px' }}>ID</th>
                    <th>Title</th>
                    <th>Words</th>
                    <th>Tags</th>
                    <th>Status</th>
                    <th>Action</th>
                  </tr>
                </thead>
                <tbody>
                  {historyArticles.map((art) => (
                    <tr key={art.id}>
                      <td style={{ fontWeight: 600, color: 'var(--text-muted)' }}>#{art.id}</td>
                      <td style={{ fontWeight: 600, maxWidth: '280px' }}>
                        <div style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }} title={art.title}>
                          {art.title}
                        </div>
                      </td>
                      <td className="tabular-nums" style={{ fontSize: '11.5px' }}>{art.word_count}w</td>
                      <td>
                        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '3px' }}>
                          {(art.predicted_tags || []).slice(0, 3).map((t, idx) => (
                            <span key={idx} className="badge badge-primary" style={{ fontSize: '10px' }}>
                              {t.name || t.code} ({Number(t.score || 0).toFixed(2)})
                            </span>
                          ))}
                        </div>
                      </td>
                      <td>
                        {art.status === 'pending' && <span className="badge badge-warning">Pending</span>}
                        {art.status === 'approved' && <span className="badge badge-success">Approved</span>}
                        {art.status === 'rejected' && <span className="badge badge-danger">Rejected</span>}
                      </td>
                      <td>
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          onClick={() => handleRestoreFromHistory(art)}
                          title="Restore into editor"
                        >
                          <ArrowUpRight size={11} />
                          <span>Load</span>
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* 3. Primary Two-Column Grid: Editor & Prediction Results */}
      <div className="editor-grid">
        
        {/* Left Column: Document Composition */}
        <div className="card" style={{ marginBottom: 0 }}>
          <div className="card-header">
            <div className="card-header-left">
              <FileText size={16} style={{ color: 'var(--primary)' }} />
              <div>
                <div className="card-heading">Document Composition</div>
                <div className="card-subheading">Plaintext, Markdown, or HTML (Draft auto-preserved)</div>
              </div>
            </div>

            <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
              {hasAnyContent && (
                <span className="badge badge-info" style={{ fontSize: '10px' }}>Draft Saved</span>
              )}
              {isFormValid ? (
                <span className="badge badge-success" style={{ fontSize: '10px' }}>
                  <CheckCircle2 size={11} />
                  <span>Valid</span>
                </span>
              ) : (
                <span className="badge badge-neutral" style={{ fontSize: '10px' }}>Drafting</span>
              )}
            </div>
          </div>

          <div className="card-body">
            <form onSubmit={(e) => e.preventDefault()} noValidate>
              
              {/* Title */}
              <div className="form-group">
                <div className="form-label-row">
                  <label htmlFor="article-title" className="form-label">
                    Article Title <span className="form-label-required">*</span>
                  </label>
                  <span className="form-label-meta tabular-nums">
                    {titleWordCount} words · {title.length} chars
                  </span>
                </div>

                <input
                  id="article-title"
                  type="text"
                  className={`form-input ${titleError ? 'has-error' : ''}`}
                  placeholder="e.g., Scaling Vector Search in Production: Architecture and Benchmarks"
                  value={title}
                  onChange={handleTitleChange}
                  onBlur={handleTitleBlur}
                  autoComplete="off"
                />

                {titleError && (
                  <div className="form-error-msg" role="alert">
                    <AlertCircle size={12} />
                    <span>{titleError}</span>
                  </div>
                )}
              </div>

              {/* Body Content */}
              <div className="form-group">
                <div className="form-label-row">
                  <label htmlFor="article-body" className="form-label">
                    Article Body Content <span className="form-label-required">*</span>
                  </label>
                  <span className="form-label-meta tabular-nums">
                    {bodyWordCount} words · {body.length} chars
                  </span>
                </div>

                {/* Toolbar */}
                <div className="editor-toolbar">
                  <div className="editor-toolbar-actions">
                    <button type="button" className="toolbar-btn" onClick={() => applyFormatting('**', '**')} title="Bold">
                      <Bold size={13} />
                    </button>
                    <button type="button" className="toolbar-btn" onClick={() => applyFormatting('*', '*')} title="Italic">
                      <Italic size={13} />
                    </button>
                    <button type="button" className="toolbar-btn" onClick={() => applyFormatting('### ', '')} title="Heading">
                      <Heading size={13} />
                    </button>
                    <button type="button" className="toolbar-btn" onClick={() => applyFormatting('`', '`')} title="Code">
                      <Code size={13} />
                    </button>
                    <button type="button" className="toolbar-btn" onClick={() => applyFormatting('- ', '')} title="List">
                      <List size={13} />
                    </button>
                    <button type="button" className="toolbar-btn" onClick={() => applyFormatting('> ', '')} title="Quote">
                      <Quote size={13} />
                    </button>
                  </div>

                  <button
                    type="button"
                    className={`toolbar-btn ${isMonospace ? 'active' : ''}`}
                    onClick={() => setIsMonospace(!isMonospace)}
                    title="Toggle Monospace font"
                    style={{ fontSize: '11px', gap: '3px' }}
                  >
                    <Type size={12} />
                    <span>{isMonospace ? 'Mono' : 'Sans'}</span>
                  </button>
                </div>

                <textarea
                  id="article-body"
                  ref={textareaRef}
                  className={`form-textarea ${bodyError ? 'has-error' : ''}`}
                  style={{
                    borderTopLeftRadius: 0,
                    borderTopRightRadius: 0,
                    fontFamily: isMonospace ? 'ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace' : 'inherit',
                    fontSize: isMonospace ? '12.5px' : '13px',
                  }}
                  rows={12}
                  placeholder="Paste or write article body here..."
                  value={body}
                  onChange={handleBodyChange}
                  onBlur={handleBodyBlur}
                />

                {bodyError && (
                  <div className="form-error-msg" role="alert">
                    <AlertCircle size={12} />
                    <span>{bodyError}</span>
                  </div>
                )}
              </div>

              {/* Document Metrics Bar */}
              <div className="stats-card-bar">
                <div className="stats-chips">
                  <span className="stat-pill primary-stat tabular-nums">
                    <Hash size={12} />
                    <span>Total: {totalWordCount} words</span>
                  </span>
                  <span className="stat-pill tabular-nums">
                    <AlignLeft size={12} />
                    <span>{totalCharCount} characters</span>
                  </span>
                </div>

                <div style={{ fontSize: '11px', color: 'var(--text-muted)', display: 'flex', alignItems: 'center', gap: '8px' }}>
                  <span>Articles containing fewer than 50 words are flagged for editorial review.</span>
                  <span>•</span>
                  <span>Review Score Gate: 0.60</span>
                </div>
              </div>

              {/* Model Action Row */}
              <div className="action-bar">
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '10px' }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                    <Cpu size={14} style={{ color: 'var(--primary)' }} />
                    <span style={{ fontSize: '12px', fontWeight: 600 }}>Model:</span>
                    <select 
                      className="form-select" 
                      style={{ padding: '4px 8px', fontSize: '12px', width: 'auto' }}
                      value={selectedModel}
                      onChange={(e) => setSelectedModel(e.target.value)}
                    >
                      <option value="model-2">Model 2: TF-IDF + Logistic Regression (Production)</option>
                    </select>
                    <span className="badge badge-neutral" style={{ fontSize: '10.5px' }} title="Configured decision boundary, not a calibrated probability">
                      0.60 Review Score Gate
                    </span>
                  </div>

                  <button
                    type="button"
                    className="btn btn-primary"
                    disabled={!isFormValid || isPredicting}
                    onClick={handlePredict}
                  >
                    {isPredicting ? (
                      <>
                        <Loader2 size={13} className="spinner" />
                        <span>Predicting...</span>
                      </>
                    ) : (
                      <>
                        <Sparkles size={13} />
                        <span>Predict Tags</span>
                      </>
                    )}
                  </button>
                </div>
              </div>

            </form>
          </div>
        </div>

        {/* Right Column: Prediction Results (Primary Focus) */}
        <div className="card" style={{ marginBottom: 0 }}>
          <div className="card-header" style={{ padding: '10px 16px' }}>
            <div className="review-tabs">
              <button
                type="button"
                className={`review-tab ${activeRightTab === 'results' ? 'active' : ''}`}
                onClick={() => setActiveRightTab('results')}
              >
                <Sparkles size={12} style={{ marginRight: '4px' }} />
                <span>
                  Predictions
                  {predictedTags.length > 0 && ` (${predictedTags.length})`}
                </span>
              </button>
              <button
                type="button"
                className={`review-tab ${activeRightTab === 'preview' ? 'active' : ''}`}
                onClick={() => setActiveRightTab('preview')}
              >
                <Eye size={12} style={{ marginRight: '4px' }} />
                <span>Text Preview</span>
              </button>
            </div>

            {predictionResult && (
              <div style={{ display: 'flex', gap: '4px' }}>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={handleExportCsv}
                  title="Export prediction as CSV"
                >
                  <Download size={11} />
                  <span>CSV</span>
                </button>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={handleExportJson}
                  title="Export prediction as JSON"
                >
                  <Download size={11} />
                  <span>JSON</span>
                </button>
              </div>
            )}
          </div>

          <div className="card-body">
            {/* Error Message */}
            {predictionError && (
              <div className="callout" style={{ backgroundColor: '#fef2f2', borderColor: '#fca5a5', marginBottom: '14px' }}>
                <AlertCircle size={15} style={{ color: 'var(--danger)', flexShrink: 0 }} />
                <div className="callout-content">
                  <div className="callout-title" style={{ color: 'var(--danger)' }}>Prediction Error</div>
                  <div className="callout-description" style={{ color: '#991b1b' }}>{predictionError}</div>
                </div>
              </div>
            )}

            {/* TAB: Text Preview */}
            {activeRightTab === 'preview' && (
              <div>
                {hasAnyContent ? (
                  <div>
                    <h3 style={{ fontSize: '15px', fontWeight: 700, color: 'var(--text-heading)', marginBottom: '8px', paddingBottom: '6px', borderBottom: '1px solid var(--card-border)' }}>
                      {title.trim() || 'Untitled'}
                    </h3>
                    <div style={{ fontSize: '12.5px', color: 'var(--text-body)', lineHeight: 1.6, whiteSpace: 'pre-wrap', maxHeight: '420px', overflowY: 'auto' }}>
                      {body.trim() || 'Body content empty.'}
                    </div>
                  </div>
                ) : (
                  <div className="empty-state">
                    <div className="empty-state-icon-wrap">
                      <Eye size={18} />
                    </div>
                    <div className="empty-state-title">Preview Waiting for Content</div>
                    <div className="empty-state-desc">Draft an article on the left to see clean safe rendering here.</div>
                  </div>
                )}
              </div>
            )}

            {/* TAB: Prediction Results */}
            {activeRightTab === 'results' && (
              <div>
                {predictionResult ? (
                  <div>
                    {/* Review Flag Notice */}
                    {predictionResult.review_recommended ? (
                      <div className="callout" style={{ backgroundColor: '#fffbeb', borderColor: '#fde68a', marginBottom: '14px', padding: '10px 14px' }}>
                        <ShieldAlert size={15} style={{ color: 'var(--warning)', flexShrink: 0 }} />
                        <div className="callout-content">
                          <div className="callout-title" style={{ color: '#92400e', fontSize: '12px' }}>Review Recommended</div>
                          <div className="callout-description" style={{ color: '#78350f', fontSize: '11.5px' }}>
                            {predictionResult.review_reason || 'Article has been queued for human moderation.'}
                          </div>
                        </div>
                      </div>
                    ) : (
                      <div className="callout" style={{ backgroundColor: '#f0fdf4', borderColor: '#bbf7d0', marginBottom: '14px', padding: '10px 14px' }}>
                        <ShieldCheck size={15} style={{ color: 'var(--success)', flexShrink: 0 }} />
                        <div className="callout-content">
                          <div className="callout-title" style={{ color: '#166534', fontSize: '12px' }}>Automated Verification Passed</div>
                          <div className="callout-description" style={{ color: '#15803d', fontSize: '11.5px' }}>
                            Top Model Score: {Number(predictionResult.top_confidence || 0).toFixed(2)}. Passed 0.60 Review Score Gate (configured decision boundary, not a calibrated probability).
                          </div>
                        </div>
                      </div>
                    )}

                    {/* Meta bar */}
                    <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '10px' }}>
                      <span style={{ fontSize: '12.5px', fontWeight: 600, color: 'var(--text-heading)' }}>
                        Model Predictions & Candidates ({predictedTags.length})
                      </span>
                      {predictionResult.article_id && (
                        <span className="badge badge-neutral" style={{ fontSize: '10px' }}>
                          SQLite ID #{predictionResult.article_id}
                        </span>
                      )}
                    </div>

                    {/* Check if no tags passed threshold */}
                    {predictedTags.length > 0 && predictedTags.every(t => t.score < (t.threshold || 0.50) || t.score < 0.60) && (
                      <div className="callout" style={{ backgroundColor: '#fffbeb', borderColor: '#fde68a', marginBottom: '14px', padding: '10px 14px' }}>
                        <AlertCircle size={15} style={{ color: '#b45309', flexShrink: 0 }} />
                        <div className="callout-content">
                          <div className="callout-title" style={{ color: '#92400e', fontSize: '12px' }}>
                            No tags passed the 0.60 Review Score Gate
                          </div>
                          <div className="callout-description" style={{ color: '#78350f', fontSize: '11.5px' }}>
                            Model confidence scores remained below configured decision boundaries. The categories below are suggestions for manual editorial review, not confirmed classifications.
                          </div>
                        </div>
                      </div>
                    )}

                    {/* Tag list */}
                    {predictedTags.length === 0 ? (
                      <div className="empty-state" style={{ padding: '24px 16px' }}>
                        <Info size={18} />
                        <div className="empty-state-title">No Tags Exceeded Threshold</div>
                        <div className="empty-state-desc">The content did not trigger any category above the tuned decision boundary.</div>
                      </div>
                    ) : (
                      <div className="tag-suggestion-list">
                        {predictedTags.map((tag) => {
                          const isConfirmed = tag.score >= (tag.threshold || 0.50) && tag.score >= 0.60;
                          return (
                            <div 
                              key={tag.id} 
                              className="tag-suggestion-card"
                              style={{
                                borderColor: tag.status === 'approved' ? 'var(--success-border)' : tag.status === 'rejected' ? 'var(--danger-border)' : isConfirmed ? 'var(--card-border)' : '#fde68a',
                                backgroundColor: tag.status === 'approved' ? 'var(--success-subtle)' : tag.status === 'rejected' ? 'var(--danger-subtle)' : isConfirmed ? '#ffffff' : '#fffdfa',
                              }}
                            >
                              <div className="tag-info-left" style={{ flex: 1 }}>
                                <Tag size={12} style={{ color: tag.isManual ? 'var(--info)' : isConfirmed ? 'var(--primary)' : 'var(--warning)' }} />
                                <div>
                                  <span className="tag-name-text">{tag.name}</span>
                                  <span style={{ fontSize: '10px', color: 'var(--text-muted)', marginLeft: '4px' }}>({tag.code})</span>
                                </div>
                                {tag.isManual ? (
                                  <span className="badge badge-info" style={{ fontSize: '9px', padding: '1px 4px' }}>Custom</span>
                                ) : isConfirmed ? (
                                  <span className="badge badge-success" style={{ fontSize: '9px', padding: '1px 4px' }}>Score Gate Passed</span>
                                ) : (
                                  <span className="badge badge-warning" style={{ fontSize: '9px', padding: '1px 4px' }}>
                                    Review Candidate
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
                                  <span className="confidence-pct tabular-nums" title={`Model Score: ${Number(tag.score || 0).toFixed(2)}`}>
                                    {Number(tag.score || 0).toFixed(2)}
                                  </span>
                                </div>

                                <div style={{ display: 'flex', alignItems: 'center', gap: '3px' }}>
                                  <button
                                    type="button"
                                    className={`btn btn-sm ${tag.status === 'approved' ? 'btn-primary' : 'btn-secondary'}`}
                                    style={{ padding: '2px 6px', fontSize: '10px' }}
                                    onClick={() => handleTagAction(tag.id, tag.status === 'approved' ? 'pending' : 'approved')}
                                    title="Accept tag"
                                  >
                                    <Check size={11} />
                                  </button>
                                  <button
                                    type="button"
                                    className={`btn btn-sm ${tag.status === 'rejected' ? 'btn-primary' : 'btn-secondary'}`}
                                    style={{ padding: '2px 6px', fontSize: '10px', color: tag.status === 'rejected' ? '#fff' : 'var(--danger)' }}
                                    onClick={() => handleTagAction(tag.id, tag.status === 'rejected' ? 'pending' : 'rejected')}
                                    title="Reject tag"
                                  >
                                    <X size={11} />
                                  </button>
                                </div>
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    )}

                    {/* Custom Tag Form */}
                    <form onSubmit={handleAddCustomTag} style={{ display: 'flex', gap: '6px', marginTop: '12px' }}>
                      <input
                        type="text"
                        className="form-input"
                        placeholder="Add taxonomy tag (e.g., Computer Science)..."
                        value={customTagInput}
                        onChange={(e) => setCustomTagInput(e.target.value)}
                        style={{ fontSize: '11.5px', padding: '5px 8px' }}
                      />
                      <button type="submit" className="btn btn-secondary btn-sm" disabled={!customTagInput.trim()}>
                        <Plus size={12} />
                        <span>Add</span>
                      </button>
                    </form>
                  </div>
                ) : (
                  <div className="empty-state">
                    <div className="empty-state-icon-wrap">
                      <Sparkles size={18} />
                    </div>
                    <div className="empty-state-title">Ready for Inference</div>
                    <div className="empty-state-desc">
                      Enter article title and body on the left and click <strong>Predict Tags</strong> to generate recommendations.
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        </div>

      </div>
    </div>
  );
}
