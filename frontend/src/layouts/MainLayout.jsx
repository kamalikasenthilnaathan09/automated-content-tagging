import React, { useState, useEffect, useRef } from 'react';
import { NavLink, Link, Outlet, useLocation, useNavigate } from 'react-router-dom';
import { 
  LayoutDashboard, 
  FileEdit, 
  CheckSquare, 
  BarChart3, 
  Menu,
  X,
  ShieldCheck,
  ShieldAlert,
  ChevronRight,
  Database,
  Search,
  Bell,
  Plus,
  User,
  Settings,
  Tag,
  Loader2,
  Check,
  CheckCheck,
  Flag,
  ArrowRight,
  Inbox
} from 'lucide-react';
import { checkHealth, searchArticles, getReviewQueue, getTaxonomy } from '../services/api';

const NOTIFICATIONS_READ_KEY = 'persevex_read_notifications';
const PROFILE_KEY = 'persevex_user_profile';
const SETTINGS_KEY = 'persevex_app_settings';

const navigationItems = [
  { path: '/', label: 'Overview', icon: LayoutDashboard },
  { path: '/tagging', label: 'Article Tagging', icon: FileEdit },
  { path: '/review', label: 'Tag Review Queue', icon: CheckSquare },
  { path: '/evaluation', label: 'Model Benchmark', icon: BarChart3 },
];

const secondaryNavItems = [
  { path: '/profile', label: 'Profile', icon: User },
  { path: '/settings', label: 'Settings', icon: Settings },
];

export default function MainLayout() {
  const location = useLocation();
  const navigate = useNavigate();
  const [mobileNavOpen, setMobileNavOpen] = useState(false);

  // ---------------------------------------------------------------------------
  // 1. Backend Health State
  // ---------------------------------------------------------------------------
  const [backendHealth, setBackendHealth] = useState({
    status: 'checking',
    model_loaded: false,
    model_name: 'Checking...',
    uptime_seconds: 0,
    taxonomy_size: 20
  });

  useEffect(() => {
    let mounted = true;
    const verifyHealth = async () => {
      try {
        const data = await checkHealth();
        if (mounted) setBackendHealth(data);
      } catch (err) {
        if (mounted) {
          setBackendHealth({ status: 'offline', model_loaded: false, model_name: 'Offline' });
        }
      }
    };
    verifyHealth();
    const interval = setInterval(verifyHealth, 15000);
    return () => {
      mounted = false;
      clearInterval(interval);
    };
  }, []);

  // ---------------------------------------------------------------------------
  // 2. User Profile State (Synchronized via localStorage & custom events)
  // ---------------------------------------------------------------------------
  const [userProfile, setUserProfile] = useState(() => {
    try {
      const saved = localStorage.getItem(PROFILE_KEY);
      if (saved) return JSON.parse(saved);
    } catch {}
    return { name: 'Editorial Reviewer', role: 'Content Intelligence Specialist' };
  });

  useEffect(() => {
    const handleProfileUpdate = () => {
      try {
        const saved = localStorage.getItem(PROFILE_KEY);
        if (saved) {
          setUserProfile(JSON.parse(saved));
        } else {
          setUserProfile({ name: 'Editorial Reviewer', role: 'Content Intelligence Specialist' });
        }
      } catch {}
    };
    window.addEventListener('persevex_profile_updated', handleProfileUpdate);
    return () => window.removeEventListener('persevex_profile_updated', handleProfileUpdate);
  }, []);

  const profileInitials = (userProfile.name || 'Editorial Reviewer')
    .split(' ')
    .filter(Boolean)
    .map(p => p[0])
    .slice(0, 2)
    .join('')
    .toUpperCase() || 'ER';

  // ---------------------------------------------------------------------------
  // 3. App Settings State
  // ---------------------------------------------------------------------------
  const [appSettings, setAppSettings] = useState(() => {
    try {
      const saved = localStorage.getItem(SETTINGS_KEY);
      if (saved) return JSON.parse(saved);
    } catch {}
    return { enableReviewNotifications: true, enableNotificationBadge: true };
  });

  useEffect(() => {
    const handleSettingsUpdate = () => {
      try {
        const saved = localStorage.getItem(SETTINGS_KEY);
        if (saved) setAppSettings(JSON.parse(saved));
      } catch {}
    };
    window.addEventListener('persevex_settings_updated', handleSettingsUpdate);
    return () => window.removeEventListener('persevex_settings_updated', handleSettingsUpdate);
  }, []);

  // ---------------------------------------------------------------------------
  // 4. Global Search State & Shortcuts
  // ---------------------------------------------------------------------------
  const [searchQuery, setSearchQuery] = useState('');
  const [searchResults, setSearchResults] = useState({ articles: [], taxonomy: [] });
  const [isSearching, setIsSearching] = useState(false);
  const [searchError, setSearchError] = useState(null);
  const [searchDropdownOpen, setSearchDropdownOpen] = useState(false);

  const searchInputRef = useRef(null);
  const searchWrapRef = useRef(null);

  // Platform shortcut detection (⌘K on macOS, Ctrl+K on Windows/Linux)
  const isMac = typeof window !== 'undefined' && /Mac|iPod|iPhone|iPad/.test(navigator.platform || navigator.userAgent);
  const shortcutLabel = isMac ? '⌘K' : 'Ctrl+K';

  // Global Ctrl+K / ⌘K listener
  useEffect(() => {
    const handleKeyDown = (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        searchInputRef.current?.focus();
        setSearchDropdownOpen(true);
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, []);

  // Debounced search execution
  useEffect(() => {
    const trimmed = searchQuery.trim();
    if (!trimmed) {
      setSearchResults({ articles: [], taxonomy: [] });
      setIsSearching(false);
      setSearchError(null);
      return;
    }

    setIsSearching(true);
    setSearchError(null);
    const timeout = setTimeout(async () => {
      try {
        const [articlesData, taxonomyData] = await Promise.all([
          searchArticles(trimmed, 10).catch(() => []),
          getTaxonomy().catch(() => ({ categories: [] })),
        ]);

        // Filter matching taxonomy categories
        const qLower = trimmed.toLowerCase();
        const matchedTaxonomy = (taxonomyData.categories || []).filter(cat => 
          cat.code.toLowerCase().includes(qLower) || 
          cat.name.toLowerCase().includes(qLower) ||
          cat.description.toLowerCase().includes(qLower)
        ).slice(0, 4);

        setSearchResults({
          articles: Array.isArray(articlesData) ? articlesData : [],
          taxonomy: matchedTaxonomy
        });
        setSearchDropdownOpen(true);
      } catch (err) {
        setSearchError('Search query failed. Please verify the backend connection.');
      } finally {
        setIsSearching(false);
      }
    }, 220);

    return () => clearTimeout(timeout);
  }, [searchQuery]);

  const handleSelectArticleResult = (article) => {
    setSearchDropdownOpen(false);
    setSearchQuery('');
    navigate('/review', { state: { reviewArticleId: article.id } });
  };

  const handleSelectTaxonomyResult = (cat) => {
    setSearchDropdownOpen(false);
    setSearchQuery('');
    navigate('/review', { state: { filterTag: cat.code } });
  };

  const handleSearchKeyDown = (e) => {
    if (e.key === 'Escape') {
      setSearchDropdownOpen(false);
      searchInputRef.current?.blur();
    } else if (e.key === 'Enter') {
      if (searchResults.articles.length > 0) {
        handleSelectArticleResult(searchResults.articles[0]);
      } else if (searchResults.taxonomy.length > 0) {
        handleSelectTaxonomyResult(searchResults.taxonomy[0]);
      }
    }
  };

  // ---------------------------------------------------------------------------
  // 5. Notification Bell State & Read Tracking
  // ---------------------------------------------------------------------------
  const [notificationsOpen, setNotificationsOpen] = useState(false);
  const [pendingReviewItems, setPendingReviewItems] = useState([]);
  const [readNotificationIds, setReadNotificationIds] = useState(() => {
    try {
      const saved = localStorage.getItem(NOTIFICATIONS_READ_KEY);
      if (saved) return JSON.parse(saved);
    } catch {}
    return [];
  });

  const notificationWrapRef = useRef(null);

  const fetchPendingReviews = async () => {
    try {
      const items = await getReviewQueue('pending');
      if (Array.isArray(items)) {
        setPendingReviewItems(items);
      }
    } catch (e) {
      // Backend may be offline
    }
  };

  useEffect(() => {
    fetchPendingReviews();
    const interval = setInterval(fetchPendingReviews, 15000);
    
    const handleNotificationsReset = () => {
      setReadNotificationIds([]);
      fetchPendingReviews();
    };
    window.addEventListener('persevex_notifications_reset', handleNotificationsReset);

    return () => {
      clearInterval(interval);
      window.removeEventListener('persevex_notifications_reset', handleNotificationsReset);
    };
  }, []);

  const unreadItems = pendingReviewItems.filter(item => !readNotificationIds.includes(item.id));
  const unreadCount = appSettings.enableReviewNotifications ? unreadItems.length : 0;
  const showBadge = appSettings.enableNotificationBadge && unreadCount > 0;

  const handleMarkAsRead = (e, articleId) => {
    e.stopPropagation();
    const updated = Array.from(new Set([...readNotificationIds, articleId]));
    setReadNotificationIds(updated);
    try {
      localStorage.setItem(NOTIFICATIONS_READ_KEY, JSON.stringify(updated));
    } catch {}
  };

  const handleMarkAllAsRead = () => {
    const allPendingIds = pendingReviewItems.map(item => item.id);
    const updated = Array.from(new Set([...readNotificationIds, ...allPendingIds]));
    setReadNotificationIds(updated);
    try {
      localStorage.setItem(NOTIFICATIONS_READ_KEY, JSON.stringify(updated));
    } catch {}
  };

  const handleOpenNotificationItem = (item) => {
    handleMarkAsRead({ stopPropagation: () => {} }, item.id);
    setNotificationsOpen(false);
    navigate('/review', { state: { reviewArticleId: item.id } });
  };

  // ---------------------------------------------------------------------------
  // 6. Profile Dropdown State
  // ---------------------------------------------------------------------------
  const [profileDropdownOpen, setProfileDropdownOpen] = useState(false);
  const profileDropdownWrapRef = useRef(null);

  // Click outside listener for all dropdowns & Escape key
  useEffect(() => {
    const handleDocumentClick = (e) => {
      if (searchWrapRef.current && !searchWrapRef.current.contains(e.target)) {
        setSearchDropdownOpen(false);
      }
      if (notificationWrapRef.current && !notificationWrapRef.current.contains(e.target)) {
        setNotificationsOpen(false);
      }
      if (profileDropdownWrapRef.current && !profileDropdownWrapRef.current.contains(e.target)) {
        setProfileDropdownOpen(false);
      }
    };

    const handleGlobalEscape = (e) => {
      if (e.key === 'Escape') {
        setSearchDropdownOpen(false);
        setNotificationsOpen(false);
        setProfileDropdownOpen(false);
      }
    };

    document.addEventListener('mousedown', handleDocumentClick);
    document.addEventListener('keydown', handleGlobalEscape);
    return () => {
      document.removeEventListener('mousedown', handleDocumentClick);
      document.removeEventListener('keydown', handleGlobalEscape);
    };
  }, []);

  // ---------------------------------------------------------------------------
  // 7. Breadcrumbs Routing Metadata
  // ---------------------------------------------------------------------------
  const getBreadcrumbs = (pathname) => {
    switch (pathname) {
      case '/':
        return { section: 'Platform', current: 'Overview' };
      case '/tagging':
        return { section: 'Content Studio', current: 'Article Tagging' };
      case '/review':
        return { section: 'Editorial', current: 'Tag Review Queue' };
      case '/evaluation':
        return { section: 'ML Analytics', current: 'Model Benchmark' };
      case '/profile':
        return { section: 'Account', current: 'Editorial Profile' };
      case '/settings':
        return { section: 'Preferences', current: 'Platform Settings' };
      default:
        return { section: 'Platform', current: 'Console' };
    }
  };

  const breadcrumbs = getBreadcrumbs(location.pathname);
  const closeMobileNav = () => setMobileNavOpen(false);
  const isOnline = backendHealth.status === 'ok' && backendHealth.model_loaded;

  return (
    <div className="app-container">
      {/* Mobile Drawer Backdrop */}
      {mobileNavOpen && (
        <div 
          className="sidebar-backdrop" 
          onClick={closeMobileNav}
          aria-hidden="true"
        />
      )}

      {/* Enterprise Dark Navy Vertical Sidebar */}
      <aside className={`sidebar ${mobileNavOpen ? 'open' : ''}`}>
        <div className="sidebar-header">
          <div className="brand-badge">
            <img 
              src="/logo.png" 
              alt="Persevex Content Intelligence Logo" 
              className="brand-logo-img" 
            />
          </div>
          <div className="brand-text-block">
            <span className="brand-org">Persevex AI/ML</span>
            <span className="brand-product">Content Intelligence</span>
          </div>
        </div>

        {/* Quick Action in Sidebar */}
        <div className="sidebar-action-wrap">
          <Link 
            to="/tagging" 
            className="btn btn-primary" 
            style={{ width: '100%', justifyContent: 'center', fontSize: '12px', padding: '7px 10px' }}
            onClick={closeMobileNav}
          >
            <Plus size={14} />
            <span>Start Tagging</span>
          </Link>
        </div>

        {/* Core Navigation Items */}
        <nav className="sidebar-nav">
          <div className="nav-section-title">Workspace Navigation</div>
          {navigationItems.map((item) => {
            const Icon = item.icon;
            return (
              <NavLink
                key={item.path}
                to={item.path}
                className={({ isActive }) => 
                  isActive ? 'nav-item active' : 'nav-item'
                }
                end={item.path === '/'}
                onClick={closeMobileNav}
              >
                <Icon size={16} />
                <span>{item.label}</span>
              </NavLink>
            );
          })}

          {/* Secondary Preferences & Account Items */}
          <div className="nav-section-title" style={{ marginTop: '16px' }}>Preferences & Account</div>
          {secondaryNavItems.map((item) => {
            const Icon = item.icon;
            return (
              <NavLink
                key={item.path}
                to={item.path}
                className={({ isActive }) => 
                  isActive ? 'nav-item active' : 'nav-item'
                }
                onClick={closeMobileNav}
              >
                <Icon size={16} />
                <span>{item.label}</span>
              </NavLink>
            );
          })}
        </nav>

        {/* Sidebar Footer with System Status */}
        <div className="sidebar-footer">
          <div 
            className="system-status-pill"
            style={{
              backgroundColor: isOnline ? 'rgba(34, 197, 94, 0.12)' : 'rgba(239, 68, 68, 0.12)',
              borderColor: isOnline ? 'rgba(34, 197, 94, 0.3)' : 'rgba(239, 68, 68, 0.3)',
            }}
            title={
              isOnline 
                ? `Model: ${backendHealth.model_name} • Taxonomy: ${backendHealth.taxonomy_size} categories • Uptime: ${backendHealth.uptime_seconds}s` 
                : 'FastAPI Backend is currently unreachable at http://localhost:8000/api'
            }
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
              <div 
                className="pulse-dot" 
                style={{ backgroundColor: isOnline ? '#22c55e' : '#ef4444' }}
              />
              <span style={{ color: isOnline ? '#4ade80' : '#f87171', fontWeight: 500 }}>
                {isOnline ? 'Backend Online • TF-IDF' : 'Backend Offline'}
              </span>
            </div>
            {isOnline ? (
              <ShieldCheck size={12} style={{ color: '#4ade80' }} />
            ) : (
              <ShieldAlert size={12} style={{ color: '#f87171' }} />
            )}
          </div>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', fontSize: '10.5px', color: '#64748b' }}>
            <span>Schema: v1.0 • Persevex</span>
            <span style={{ display: 'flex', alignItems: 'center', gap: '3px' }}>
              <Database size={10} />
              <span>SQLite</span>
            </span>
          </div>
        </div>
      </aside>

      {/* Main Content Viewport */}
      <div className="main-wrapper">
        <header className="topbar">
          <div className="topbar-left">
            <button 
              type="button" 
              className="mobile-menu-btn"
              onClick={() => setMobileNavOpen(!mobileNavOpen)}
              aria-label="Toggle Navigation Menu"
            >
              {mobileNavOpen ? <X size={17} /> : <Menu size={17} />}
            </button>

            <nav className="topbar-breadcrumbs" aria-label="Breadcrumbs">
              <span>{breadcrumbs.section}</span>
              <ChevronRight size={12} style={{ color: '#cbd5e1' }} />
              <span className="topbar-breadcrumb-active">{breadcrumbs.current}</span>
            </nav>
          </div>

          <div className="topbar-right">
            
            {/* 1. Global Search Bar */}
            <div className="topbar-search-wrap" ref={searchWrapRef}>
              <Search 
                size={13} 
                style={{ position: 'absolute', left: '9px', top: '50%', transform: 'translateY(-50%)', color: 'var(--text-subtle)' }} 
              />
              <input 
                ref={searchInputRef}
                type="text" 
                className="topbar-search-input" 
                placeholder="Search articles, tags, IDs..." 
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                onFocus={() => { if (searchQuery.trim()) setSearchDropdownOpen(true); }}
                onKeyDown={handleSearchKeyDown}
                aria-label="Global search articles and tags"
              />
              {searchQuery && (
                <button
                  type="button"
                  className="search-clear-btn"
                  onClick={() => { setSearchQuery(''); setSearchDropdownOpen(false); }}
                  aria-label="Clear search input"
                >
                  <X size={12} />
                </button>
              )}
              <span className="topbar-search-kbd">{shortcutLabel}</span>

              {/* Search Dropdown Popover */}
              {searchDropdownOpen && searchQuery.trim() && (
                <div className="search-dropdown" role="region" aria-label="Search Results">
                  {isSearching ? (
                    <div style={{ padding: '24px 16px', display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '8px', color: 'var(--text-muted)' }}>
                      <Loader2 size={16} className="spinner" />
                      <span style={{ fontSize: '12px' }}>Searching database & taxonomy...</span>
                    </div>
                  ) : searchError ? (
                    <div style={{ padding: '16px', color: 'var(--danger)', fontSize: '12px', textAlign: 'center' }}>
                      {searchError}
                    </div>
                  ) : searchResults.articles.length === 0 && searchResults.taxonomy.length === 0 ? (
                    <div style={{ padding: '28px 16px', textAlign: 'center' }}>
                      <div className="empty-state-icon-wrap" style={{ margin: '0 auto 8px auto' }}>
                        <Search size={16} />
                      </div>
                      <div style={{ fontSize: '13px', fontWeight: 600, color: 'var(--text-heading)' }}>
                        No Results Found
                      </div>
                      <div style={{ fontSize: '11.5px', color: 'var(--text-muted)', marginTop: '2px' }}>
                        No articles, IDs, or taxonomy categories match "{searchQuery}".
                      </div>
                    </div>
                  ) : (
                    <div>
                      {/* Matching Articles */}
                      {searchResults.articles.length > 0 && (
                        <div>
                          <div className="search-dropdown-section-title">
                            Saved Articles ({searchResults.articles.length})
                          </div>
                          {searchResults.articles.map((art) => (
                            <div
                              key={art.id}
                              className="search-result-item"
                              onClick={() => handleSelectArticleResult(art)}
                              role="button"
                              tabIndex={0}
                              onKeyDown={(e) => { if (e.key === 'Enter') handleSelectArticleResult(art); }}
                            >
                              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '2px' }}>
                                <span style={{ fontWeight: 600, fontSize: '12.5px', color: 'var(--text-heading)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', maxWidth: '280px' }}>
                                  #{art.id} · {art.title}
                                </span>
                                <span className={`badge ${art.status === 'pending' ? 'badge-warning' : art.status === 'approved' ? 'badge-success' : 'badge-danger'}`} style={{ fontSize: '9.5px', padding: '1px 5px' }}>
                                  {art.status}
                                </span>
                              </div>
                              <div style={{ display: 'flex', alignItems: 'center', gap: '4px', flexWrap: 'wrap' }}>
                                {(art.predicted_tags || []).slice(0, 3).map((t, idx) => (
                                  <span key={idx} className="badge badge-primary" style={{ fontSize: '9px', padding: '1px 4px' }}>
                                    {t.name || t.code}
                                  </span>
                                ))}
                                <span style={{ fontSize: '10.5px', color: 'var(--text-muted)', marginLeft: 'auto' }}>
                                  {art.word_count} words
                                </span>
                              </div>
                            </div>
                          ))}
                        </div>
                      )}

                      {/* Matching Taxonomy Categories */}
                      {searchResults.taxonomy.length > 0 && (
                        <div>
                          <div className="search-dropdown-section-title">
                            Taxonomy Categories ({searchResults.taxonomy.length})
                          </div>
                          {searchResults.taxonomy.map((cat) => (
                            <div
                              key={cat.code}
                              className="search-result-item"
                              onClick={() => handleSelectTaxonomyResult(cat)}
                              role="button"
                              tabIndex={0}
                              onKeyDown={(e) => { if (e.key === 'Enter') handleSelectTaxonomyResult(cat); }}
                            >
                              <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                                <Tag size={12} style={{ color: 'var(--primary)' }} />
                                <span style={{ fontWeight: 600, fontSize: '12px', color: 'var(--text-heading)' }}>
                                  {cat.name}
                                </span>
                                <span className="code-pill" style={{ fontSize: '9px', padding: '1px 4px' }}>
                                  {cat.code}
                                </span>
                              </div>
                              <div style={{ fontSize: '11px', color: 'var(--text-muted)', marginTop: '2px', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                                {cat.description}
                              </div>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  )}
                </div>
              )}
            </div>

            {/* 2. Notifications Bell & Popover */}
            <div style={{ position: 'relative' }} ref={notificationWrapRef}>
              <button 
                type="button" 
                className={`topbar-icon-btn ${notificationsOpen ? 'active' : ''}`} 
                aria-label="Notifications" 
                title={unreadCount > 0 ? `${unreadCount} pending review items` : 'No unread notifications'}
                onClick={() => setNotificationsOpen(!notificationsOpen)}
              >
                <Bell size={15} />
                {showBadge && (
                  <div className="notification-badge-count tabular-nums">
                    {unreadCount > 9 ? '9+' : unreadCount}
                  </div>
                )}
              </button>

              {notificationsOpen && (
                <div className="notification-popover" role="region" aria-label="Notifications Panel">
                  <div className="popover-header">
                    <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                      <span style={{ fontSize: '13px', fontWeight: 600, color: 'var(--text-heading)' }}>
                        Pending Reviews
                      </span>
                      {unreadCount > 0 && (
                        <span className="badge badge-warning" style={{ fontSize: '10px' }}>
                          {unreadCount} unread
                        </span>
                      )}
                    </div>
                    {pendingReviewItems.length > 0 && (
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        style={{ fontSize: '10.5px', padding: '2px 6px' }}
                        onClick={handleMarkAllAsRead}
                      >
                        <CheckCheck size={11} />
                        <span>Mark All Read</span>
                      </button>
                    )}
                  </div>

                  <div className="popover-body">
                    {pendingReviewItems.length === 0 ? (
                      <div style={{ padding: '32px 16px', textAlign: 'center' }}>
                        <div className="empty-state-icon-wrap" style={{ margin: '0 auto 8px auto' }}>
                          <Inbox size={16} />
                        </div>
                        <div style={{ fontSize: '13px', fontWeight: 600, color: 'var(--text-heading)' }}>
                          All Caught Up
                        </div>
                        <div style={{ fontSize: '11.5px', color: 'var(--text-muted)', marginTop: '2px' }}>
                          No pending review items currently require editorial attention.
                        </div>
                      </div>
                    ) : (
                      pendingReviewItems.map((item) => {
                        const isRead = readNotificationIds.includes(item.id);
                        return (
                          <div
                            key={item.id}
                            className={`notification-item ${!isRead ? 'unread' : ''}`}
                            onClick={() => handleOpenNotificationItem(item)}
                          >
                            <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', gap: '6px', marginBottom: '3px' }}>
                              <span style={{ fontSize: '12px', fontWeight: 600, color: 'var(--text-heading)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', maxWidth: '240px' }}>
                                #{item.id} · {item.title}
                              </span>
                              {!isRead && (
                                <button
                                  type="button"
                                  className="btn btn-secondary btn-sm"
                                  style={{ padding: '1px 5px', fontSize: '9.5px' }}
                                  title="Mark as read"
                                  onClick={(e) => handleMarkAsRead(e, item.id)}
                                >
                                  <Check size={9} />
                                </button>
                              )}
                            </div>

                            <div style={{ display: 'flex', alignItems: 'center', gap: '6px', fontSize: '11px', color: '#b45309', marginBottom: '4px' }}>
                              <Flag size={10} />
                              <span>{item.review_reason || 'Requires manual editorial review'}</span>
                            </div>

                            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', fontSize: '10.5px', color: 'var(--text-muted)' }}>
                              <span>
                                Model Score: {Number(item.top_confidence || 0).toFixed(2)} · Review Score Gate: 0.60 · {item.word_count} words
                              </span>
                              <span>{item.created_at ? new Date(item.created_at).toLocaleDateString() : 'Recent'}</span>
                            </div>
                          </div>
                        );
                      })
                    )}
                  </div>
                </div>
              )}
            </div>

            {/* 3. User Profile Chip & Dropdown */}
            <div style={{ position: 'relative' }} ref={profileDropdownWrapRef}>
              <div 
                className={`topbar-profile-chip ${profileDropdownOpen ? 'active' : ''}`} 
                onClick={() => setProfileDropdownOpen(!profileDropdownOpen)}
                role="button"
                tabIndex={0}
                aria-haspopup="true"
                aria-expanded={profileDropdownOpen}
                title="Workspace Profile & Preferences"
              >
                <div className="user-avatar">{profileInitials}</div>
                <div className="user-meta-text">
                  <span className="user-name">{userProfile.name}</span>
                  <span className="user-role">{userProfile.role}</span>
                </div>
              </div>

              {profileDropdownOpen && (
                <div className="profile-dropdown" role="menu">
                  <div className="profile-dropdown-header">
                    <div style={{ fontWeight: 600, fontSize: '13px', color: 'var(--text-heading)' }}>
                      {userProfile.name}
                    </div>
                    <div style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                      {userProfile.role}
                    </div>
                  </div>

                  <Link 
                    to="/profile" 
                    className="profile-dropdown-item"
                    onClick={() => setProfileDropdownOpen(false)}
                    role="menuitem"
                  >
                    <User size={14} style={{ color: 'var(--primary)' }} />
                    <span>View Profile</span>
                  </Link>

                  <Link 
                    to="/settings" 
                    className="profile-dropdown-item"
                    onClick={() => setProfileDropdownOpen(false)}
                    role="menuitem"
                  >
                    <Settings size={14} style={{ color: 'var(--primary)' }} />
                    <span>Platform Settings</span>
                  </Link>
                </div>
              )}
            </div>

          </div>
        </header>

        <main className="content-viewport">
          <div className="page-container">
            <Outlet />
          </div>
        </main>
      </div>
    </div>
  );
}
