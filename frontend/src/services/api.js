/**
 * API Service Client for Automated Content Tagging
 * Persevex AI/ML - Content Intelligence Platform
 *
 * Connects React frontend to the FastAPI backend service (Milestone 6B).
 * - Production: uses same-origin '/api' (or VITE_API_URL if specified)
 * - Development: falls back to 'http://localhost:8000/api'
 */

const API_BASE_URL =
  import.meta.env.VITE_API_URL ||
  (import.meta.env.PROD ? '/api' : 'http://localhost:8000/api');

/**
 * Handle API HTTP response and extract structured error messages.
 */
async function handleResponse(response) {
  if (!response.ok) {
    let errorDetail = `Request failed with status ${response.status}`;
    try {
      const errorJson = await response.json();
      if (errorJson && errorJson.detail) {
        if (typeof errorJson.detail === 'string') {
          errorDetail = errorJson.detail;
        } else if (Array.isArray(errorJson.detail)) {
          errorDetail = errorJson.detail.map((d) => d.msg || JSON.stringify(d)).join('; ');
        }
      }
    } catch {
      // Failed to parse JSON error, fall back to default error text
    }
    const err = new Error(errorDetail);
    err.status = response.status;
    throw err;
  }
  return await response.json();
}

/**
 * Check backend service health, loaded model status, and uptime.
 * GET /api/health
 */
export async function checkHealth() {
  try {
    const res = await fetch(`${API_BASE_URL}/health`, {
      method: 'GET',
      headers: { 'Accept': 'application/json' },
    });
    return await handleResponse(res);
  } catch (error) {
    return {
      status: 'offline',
      model_loaded: false,
      model_name: 'Unavailable (Backend Offline)',
      model_version: '1.0.0',
      taxonomy_size: 20,
      uptime_seconds: 0,
      error: error.message || 'Cannot reach FastAPI backend server.',
    };
  }
}

/**
 * Retrieve approved Scopus taxonomy categories.
 * GET /api/taxonomy
 */
export async function getTaxonomy() {
  try {
    const res = await fetch(`${API_BASE_URL}/taxonomy`, {
      method: 'GET',
      headers: { 'Accept': 'application/json' },
    });
    return await handleResponse(res);
  } catch (error) {
    console.error('Error fetching taxonomy:', error);
    throw error;
  }
}

/**
 * Predict multi-label tags for an article.
 * POST /api/predict
 *
 * @param {string} title - Article title
 * @param {string} body - Article body text
 * @returns {Promise<Object>} Prediction response from FastAPI
 */
export async function predictTags(title, body) {
  if (!title || !title.trim()) {
    throw new Error('Article title is required and cannot be empty or whitespace only.');
  }
  if (!body || !body.trim()) {
    throw new Error('Article body is required and cannot be empty or whitespace only.');
  }

  const res = await fetch(`${API_BASE_URL}/predict`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'Accept': 'application/json',
    },
    body: JSON.stringify({
      title: title.trim(),
      body: body.trim(),
    }),
  });
  return await handleResponse(res);
}

/**
 * Retrieve all submitted articles history regardless of review status, with optional search query.
 * GET /api/articles?limit={limit}&q={query}
 *
 * @param {number} limit - Maximum number of articles
 * @param {string|null} q - Optional search query
 * @returns {Promise<Array>} List of article records
 */
export async function getArticleHistory(limit = 50, q = null) {
  const params = new URLSearchParams();
  if (limit) params.set('limit', limit);
  if (q && q.trim()) params.set('q', q.trim());
  const queryStr = params.toString() ? `?${params.toString()}` : '';
  const res = await fetch(`${API_BASE_URL}/articles${queryStr}`, {
    method: 'GET',
    headers: { 'Accept': 'application/json' },
  });
  return await handleResponse(res);
}

/**
 * Global search across submitted articles and taxonomy tags.
 *
 * @param {string} query - Search term (ID, title, body, tag code, tag name)
 * @param {number} limit - Maximum number of results
 * @returns {Promise<Array>} Matching article records
 */
export async function searchArticles(query, limit = 20) {
  if (!query || !query.trim()) return [];
  return await getArticleHistory(limit, query.trim());
}

/**
 * Retrieve a single submitted article record by ID.
 * GET /api/articles/{articleId}
 *
 * @param {number|string} articleId - Article ID
 * @returns {Promise<Object>} Article record with predictions
 */
export async function getArticleById(articleId) {
  const res = await fetch(`${API_BASE_URL}/articles/${articleId}`, {
    method: 'GET',
    headers: { 'Accept': 'application/json' },
  });
  return await handleResponse(res);
}

/**
 * Retrieve articles in the editorial review queue.
 * GET /api/review-queue?status={status}
 *
 * @param {string} status - 'pending' | 'approved' | 'rejected' | 'all'
 * @returns {Promise<Array>} List of review queue items
 */
export async function getReviewQueue(status = 'pending') {
  const queryParam = status ? `?status=${encodeURIComponent(status)}` : '';
  const res = await fetch(`${API_BASE_URL}/review-queue${queryParam}`, {
    method: 'GET',
    headers: { 'Accept': 'application/json' },
  });
  return await handleResponse(res);
}

/**
 * Submit editorial moderation decision for an article.
 * POST /api/review-queue/{id}/decision
 *
 * @param {number|string} articleId - Article record ID
 * @param {string} decision - 'approved' | 'rejected'
 * @param {Array<string>} acceptedTags - Tag codes accepted
 * @param {Array<string>} rejectedTags - Tag codes rejected
 * @param {string} notes - Optional editorial notes
 * @returns {Promise<Object>} Decision result
 */
export async function submitEditorDecision(
  articleId,
  decision,
  acceptedTags = [],
  rejectedTags = [],
  notes = ''
) {
  const res = await fetch(`${API_BASE_URL}/review-queue/${articleId}/decision`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'Accept': 'application/json',
    },
    body: JSON.stringify({
      decision: decision.toLowerCase(),
      accepted_tags: acceptedTags,
      rejected_tags: rejectedTags,
      notes: notes || '',
    }),
  });
  return await handleResponse(res);
}

/**
 * Legacy / convenience alias for editor feedback.
 */
export async function submitEditorFeedback(articleId, acceptedTags, rejectedTags, notes = '') {
  return await submitEditorDecision(articleId, 'approved', acceptedTags, rejectedTags, notes);
}

/**
 * Utility: Client-side export helper for JSON files.
 */
export function exportToJson(filename, data) {
  const jsonStr = JSON.stringify(data, null, 2);
  const blob = new Blob([jsonStr], { type: 'application/json;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.setAttribute('href', url);
  link.setAttribute('download', filename.endsWith('.json') ? filename : `${filename}.json`);
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}

/**
 * Utility: Client-side export helper for CSV files.
 */
export function exportToCsv(filename, rows, headers) {
  if (!rows || !rows.length) return;

  const columnHeaders = headers || Object.keys(rows[0]);
  const csvContent = [
    columnHeaders.join(','),
    ...rows.map((row) =>
      columnHeaders
        .map((field) => {
          let val = row[field];
          if (val === null || val === undefined) val = '';
          else if (typeof val === 'object') val = JSON.stringify(val);
          else val = String(val);
          // Escape quotes and wrap in quotes if containing comma, newline or quotes
          if (val.includes(',') || val.includes('"') || val.includes('\n')) {
            val = `"${val.replace(/"/g, '""')}"`;
          }
          return val;
        })
        .join(',')
    ),
  ].join('\r\n');

  const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.setAttribute('href', url);
  link.setAttribute('download', filename.endsWith('.csv') ? filename : `${filename}.csv`);
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}
