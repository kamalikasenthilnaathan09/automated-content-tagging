import React, { useState } from 'react';
import { 
  BarChart3, 
  TrendingUp, 
  Target, 
  Zap, 
  ShieldCheck,
  CheckCircle2,
  Award,
  ChevronDown,
  ChevronUp,
  Clock,
  Layers,
  FileText,
  Activity,
  ArrowRight,
  Info
} from 'lucide-react';

export default function ModelEvaluation() {
  const [selectedFigure, setSelectedFigure] = useState('f1');
  const [showCategoryBreakdown, setShowCategoryBreakdown] = useState(false);

  // 1. Empirical Three-Model Benchmark Test Results (N = 300 Holdout Test Articles)
  const modelBenchmarks = [
    {
      id: 'm1',
      name: 'Model 1: Keyword Baseline',
      method: 'Rule-Based Lexical Matching & Aliases',
      microF1: '0.4348',
      macroF1: '0.4034',
      p3: '0.3433',
      r3: '0.6269',
      latency: '256.4 ms',
      artifactSize: '0 KB',
      status: 'Lexical Baseline',
      badgeClass: 'badge-neutral',
      isWinner: false,
    },
    {
      id: 'm2',
      name: 'Model 2: TF-IDF + Logistic Regression',
      method: 'Statistical n-grams (1,2) + One-vs-Rest',
      microF1: '0.6348',
      macroF1: '0.5952',
      p3: '0.4444',
      r3: '0.8115',
      latency: '8.18 ms',
      artifactSize: '3.81 MB',
      status: 'Production Deployed',
      badgeClass: 'badge-success',
      isWinner: true,
    },
    {
      id: 'm3',
      name: 'Model 3: Sentence Transformers',
      method: 'all-MiniLM-L6-v2 + 256-token Chunk Pooling',
      microF1: '0.6021',
      macroF1: '0.5636',
      p3: '0.4333',
      r3: '0.7890',
      latency: '2,020.2 ms',
      artifactSize: '69.1 KB',
      status: 'Semantic Offline Head',
      badgeClass: 'badge-neutral',
      isWinner: false,
    },
  ];

  // 2. Publication Benchmark Figures
  const benchmarkFigures = {
    f1: {
      label: 'F1 Performance',
      title: 'Global F1 Score Comparison (Micro, Macro, Weighted F1)',
      subtitle: 'Evaluated across 300 holdout test articles (N = 300, 15% stratified partition)',
      image: '/figures/model_f1_comparison.png',
      alt: 'Model F1 Comparison Bar Chart',
      takeaway: 'Model 2 (TF-IDF + OvR) achieves the highest test Micro-F1 (0.6348) and Macro-F1 (0.5952), outperforming dense Sentence Transformers (+3.27% Micro-F1) by preserving distinct domain keywords.'
    },
    ir: {
      label: 'Precision & Recall @ 3',
      title: 'Top-3 Recommendation Utility (Precision@3 and Recall@3)',
      subtitle: 'Simulating the top 3 tag suggestions presented to human blog editors',
      image: '/figures/precision_recall_at_3_comparison.png',
      alt: 'Precision and Recall at 3 Comparison Chart',
      takeaway: 'Model 2 achieves 81.15% Recall@3 — capturing more than 4 out of 5 relevant subject areas within its top 3 suggestions, with 44.44% precision.'
    },
    latency: {
      label: 'Inference Latency',
      title: 'Operational Latency & Throughput Benchmark (Wall-Clock ms)',
      subtitle: 'High-resolution CPU timing across 300 test articles (mean word count: 4,814 words)',
      image: '/figures/inference_latency_comparison.png',
      alt: 'Inference Latency Comparison Chart',
      takeaway: 'Model 2 executes in 8.18 ms (median), delivering a 247× speed advantage over Model 3 (2,020 ms) which requires 34 sequential transformer chunk evaluations.'
    },
    per_cat: {
      label: 'Per-Category F1 (20 Areas)',
      title: 'Per-Category F1 Breakdown Across All 20 Scopus Subject Areas',
      subtitle: 'Comparing classification accuracy between statistical n-grams and dense sentence embeddings',
      image: '/figures/per_category_f1_comparison.png',
      alt: 'Per-Category F1 Breakdown Chart',
      takeaway: 'Model 2 leads in 13 categories (notably NEUR 0.8000, MEDI 0.7679, SOCI 0.7143). Model 3 leads in 6 complex semantic areas (MATE 0.6809, PSYC 0.6061, PHAR 0.5217).'
    },
    review: {
      label: 'Model 2 Review Gate',
      title: 'Production Model 2 Score Gating & Editorial Review Rate',
      subtitle: 'Operational review routing active on Model 2 (TF-IDF + OvR Logistic Regression)',
      image: '/figures/review_recommendation_rate.png',
      alt: 'Review Recommendation Rate Chart',
      takeaway: 'Model 2 actively enforces a 0.60 review score gate and 50-word length check, flagging 8.67% (26/300) of test submissions for human verification. Model 1 (heuristic keyword matching) and Model 3 (raw chunk pooled embeddings) did not enforce threshold gating and are reported as N/A (inactive filter).'
    }
  };

  // 3. Per-Category Granular Data (20 Approved Scopus Categories)
  const categoryData = [
    { code: 'BIOC', name: 'Biochemistry, Genetics & Mol. Bio', support: 60, m1: '0.6000', m2: '0.6928', m3: '0.6624', leader: 'Model 2' },
    { code: 'MEDI', name: 'Medicine', support: 52, m1: '0.4845', m2: '0.7679', m3: '0.7083', leader: 'Model 2' },
    { code: 'ENVI', name: 'Environmental Science', support: 48, m1: '0.5401', m2: '0.6667', m3: '0.6552', leader: 'Model 2' },
    { code: 'ENGI', name: 'Engineering', support: 37, m1: '0.4272', m2: '0.6154', m3: '0.5610', leader: 'Model 2' },
    { code: 'AGRI', name: 'Agricultural & Biological Sciences', support: 35, m1: '0.4522', m2: '0.6889', m3: '0.6598', leader: 'Model 2' },
    { code: 'NEUR', name: 'Neuroscience', support: 31, m1: '0.6494', m2: '0.8000', m3: '0.7013', leader: 'Model 2' },
    { code: 'SOCI', name: 'Social Sciences', support: 28, m1: '0.4419', m2: '0.7143', m3: '0.6667', leader: 'Model 2' },
    { code: 'MATE', name: 'Materials Science', support: 26, m1: '0.4643', m2: '0.5926', m3: '0.6809', leader: 'Model 3' },
    { code: 'MULT', name: 'Multidisciplinary', support: 25, m1: '0.0769', m2: '0.8000', m3: '0.5769', leader: 'Model 2' },
    { code: 'IMMU', name: 'Immunology & Microbiology', support: 25, m1: '0.5116', m2: '0.5417', m3: '0.6102', leader: 'Model 3' },
    { code: 'ENER', name: 'Energy', support: 20, m1: '0.4198', m2: '0.5000', m3: '0.5000', leader: 'Tie' },
    { code: 'PHAR', name: 'Pharmacology, Toxicology & Pharm.', support: 19, m1: '0.3099', m2: '0.4400', m3: '0.5217', leader: 'Model 3' },
    { code: 'CHEM', name: 'Chemistry', support: 19, m1: '0.3636', m2: '0.4590', m3: '0.4706', leader: 'Model 3' },
    { code: 'EART', name: 'Earth & Planetary Sciences', support: 19, m1: '0.6182', m2: '0.6829', m3: '0.6122', leader: 'Model 2' },
    { code: 'PHYS', name: 'Physics & Astronomy', support: 17, m1: '0.3571', m2: '0.5909', m3: '0.4118', leader: 'Model 2' },
    { code: 'COMP', name: 'Computer Science', support: 15, m1: '0.2687', m2: '0.5385', m3: '0.5333', leader: 'Model 2' },
    { code: 'PSYC', name: 'Psychology', support: 14, m1: '0.2247', m2: '0.4516', m3: '0.6061', leader: 'Model 3' },
    { code: 'CENG', name: 'Chemical Engineering', support: 12, m1: '0.4138', m2: '0.4516', m3: '0.3333', leader: 'Model 2' },
    { code: 'ECON', name: 'Economics, Econometrics & Finance', support: 9, m1: '0.3158', m2: '0.5455', m3: '0.4000', leader: 'Model 2' },
    { code: 'ARTS', name: 'Arts & Humanities', support: 8, m1: '0.1290', m2: '0.3636', m3: '0.4000', leader: 'Model 3' },
  ];

  const activeFigure = benchmarkFigures[selectedFigure];

  return (
    <div>
      {/* 1. Enterprise Header */}
      <div className="page-header">
        <div className="page-header-text">
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '2px' }}>
            <span className="badge badge-primary">Model Analytics</span>
            <span style={{ fontSize: '12px', color: 'var(--text-muted)' }}>•</span>
            <span style={{ fontSize: '12px', color: 'var(--text-muted)' }}>Holdout Test Partition (N = 300)</span>
          </div>
          <h1 className="page-title">Model Comparison & Benchmark Suite</h1>
          <p className="page-subtitle">
            Side-by-side empirical evaluation of Keyword Baseline, TF-IDF + Logistic Regression, and Sentence Transformers on the untouched test partition.
          </p>
        </div>

        <div className="page-header-actions">
          <span className="badge badge-success" style={{ gap: '6px', padding: '6px 12px' }}>
            <CheckCircle2 size={13} />
            <span>Production Engine: Model 2 (TF-IDF + OvR)</span>
          </span>
        </div>
      </div>

      {/* Dataset Context & Limitation Note */}
      <div className="callout" style={{ backgroundColor: '#f8fafc', borderColor: '#e2e8f0', marginBottom: '20px' }}>
        <Info size={16} className="callout-icon" style={{ color: 'var(--primary)' }} />
        <div className="callout-content">
          <div className="callout-title" style={{ color: 'var(--text-heading)' }}>
            Benchmark Dataset Context & Limitation Note
          </div>
          <div className="callout-description" style={{ color: 'var(--text-secondary)' }}>
            The 2,000-article benchmark corpus is derived from the Elsevier OA CC-BY multi-label scientific corpus across 20 Scopus ASJC disciplines, not a conventional blog dataset. While academic articles provide rigorous multi-label ground truth and structured abstracts, empirical performance on informal, colloquial, or short blog posts has not been independently benchmarked and benefits from ongoing human-in-the-loop review.
          </div>
        </div>
      </div>

      {/* 2. Top Executive KPI Cards */}
      <div className="kpi-grid" style={{ marginBottom: '20px' }}>
        <div className="kpi-card">
          <div className="kpi-header">
            <span className="kpi-title">Best Micro-F1</span>
            <div className="kpi-icon-wrap" style={{ backgroundColor: '#eff6ff', color: 'var(--primary)' }}>
              <TrendingUp size={16} />
            </div>
          </div>
          <div className="kpi-value tabular-nums">0.6348 <span style={{ fontSize: '14px', fontWeight: 500, color: 'var(--text-secondary)' }}>Micro-F1</span></div>
          <div className="kpi-footer">
            <span className="badge badge-success" style={{ fontSize: '11px', padding: '2px 6px' }}>Model 2 Winner</span>
            <span className="kpi-subtext" style={{ marginLeft: '6px' }}>Macro-F1: 0.5952 (+3.16% over M3)</span>
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-header">
            <span className="kpi-title">Recommendation Utility</span>
            <div className="kpi-icon-wrap" style={{ backgroundColor: '#ecfdf5', color: 'var(--success)' }}>
              <Target size={16} />
            </div>
          </div>
          <div className="kpi-value tabular-nums">81.15% <span style={{ fontSize: '14px', fontWeight: 500, color: 'var(--text-secondary)' }}>Recall@3</span></div>
          <div className="kpi-footer">
            <span className="badge badge-neutral" style={{ fontSize: '11px', padding: '2px 6px' }}>Top-3 Tags</span>
            <span className="kpi-subtext" style={{ marginLeft: '6px' }}>Precision@3: 44.44% across test articles</span>
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-header">
            <span className="kpi-title">Median Inference Latency</span>
            <div className="kpi-icon-wrap" style={{ backgroundColor: '#fef3c7', color: 'var(--warning)' }}>
              <Zap size={16} />
            </div>
          </div>
          <div className="kpi-value tabular-nums">8.18 <span style={{ fontSize: '14px', fontWeight: 500, color: 'var(--text-secondary)' }}>ms (median)</span></div>
          <div className="kpi-footer">
            <span className="badge badge-primary" style={{ fontSize: '11px', padding: '2px 6px' }}>247× Faster</span>
            <span className="kpi-subtext" style={{ marginLeft: '6px' }}>Model 3 CPU: 2,020 ms / doc</span>
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-header">
            <span className="kpi-title">Model 2 Review Gate</span>
            <div className="kpi-icon-wrap" style={{ backgroundColor: '#f1f5f9', color: 'var(--text-secondary)' }}>
              <ShieldCheck size={16} />
            </div>
          </div>
          <div className="kpi-value tabular-nums">8.67% <span style={{ fontSize: '14px', fontWeight: 500, color: 'var(--text-secondary)' }}>Review Rate</span></div>
          <div className="kpi-footer">
            <span className="badge badge-warning" style={{ fontSize: '11px', padding: '2px 6px' }}>26 / 300 Flagged</span>
            <span className="kpi-subtext" style={{ marginLeft: '6px' }}>M1 &amp; M3: N/A (Gate inactive)</span>
          </div>
        </div>
      </div>

      {/* 3. Three-Model Benchmark Matrix Table */}
      <div className="card" style={{ marginBottom: '20px' }}>
        <div className="card-header">
          <div className="card-header-left">
            <BarChart3 size={17} style={{ color: 'var(--primary)' }} />
            <div>
              <div className="card-heading">Three-Model Benchmark Matrix</div>
              <div className="card-subheading">Standardized test metrics evaluated on identical test partitions (N = 300)</div>
            </div>
          </div>
          <span className="badge badge-neutral">Milestone 5 Benchmark</span>
        </div>

        <div className="card-body" style={{ padding: 0 }}>
          <div className="table-wrapper" style={{ border: 'none', borderRadius: 0 }}>
            <table className="enterprise-table">
              <thead>
                <tr>
                  <th>Architecture & Model Specs</th>
                  <th style={{ textAlign: 'right' }}>Micro-F1</th>
                  <th style={{ textAlign: 'right' }}>Macro-F1</th>
                  <th style={{ textAlign: 'right' }}>Precision@3</th>
                  <th style={{ textAlign: 'right' }}>Recall@3</th>
                  <th style={{ textAlign: 'right' }}>Latency</th>
                  <th style={{ textAlign: 'center' }}>Production Status</th>
                </tr>
              </thead>
              <tbody>
                {modelBenchmarks.map((row) => (
                  <tr 
                    key={row.id}
                    style={row.isWinner ? { backgroundColor: '#f8fafd' } : undefined}
                  >
                    <td>
                      <div>
                        <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                          {row.isWinner && (
                            <Award size={14} style={{ color: 'var(--primary)', flexShrink: 0 }} />
                          )}
                          <span style={{ fontWeight: row.isWinner ? 600 : 500, color: row.isWinner ? 'var(--primary)' : 'var(--text-heading)' }}>
                            {row.name}
                          </span>
                        </div>
                        <div style={{ fontSize: '11.5px', color: 'var(--text-secondary)', marginTop: '2px' }}>
                          {row.method} • <span style={{ color: 'var(--text-muted)' }}>Disk: {row.artifactSize}</span>
                        </div>
                      </div>
                    </td>
                    <td className="tabular-nums" style={{ textAlign: 'right', fontWeight: row.isWinner ? 700 : 500, color: row.isWinner ? 'var(--primary)' : 'inherit' }}>
                      {row.microF1}
                    </td>
                    <td className="tabular-nums" style={{ textAlign: 'right', fontWeight: row.isWinner ? 700 : 500, color: row.isWinner ? 'var(--primary)' : 'inherit' }}>
                      {row.macroF1}
                    </td>
                    <td className="tabular-nums" style={{ textAlign: 'right', fontWeight: row.isWinner ? 700 : 500, color: row.isWinner ? 'var(--primary)' : 'inherit' }}>
                      {row.p3}
                    </td>
                    <td className="tabular-nums" style={{ textAlign: 'right', fontWeight: row.isWinner ? 700 : 500, color: row.isWinner ? 'var(--primary)' : 'inherit' }}>
                      {row.r3}
                    </td>
                    <td className="tabular-nums" style={{ textAlign: 'right', fontWeight: row.isWinner ? 700 : 500, color: row.isWinner ? 'var(--primary)' : 'inherit' }}>
                      {row.latency}
                    </td>
                    <td style={{ textAlign: 'center' }}>
                      <span className={`badge ${row.badgeClass}`}>
                        {row.status}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* 4. Interactive Visual Benchmark Figures */}
      <div className="card" style={{ marginBottom: '20px' }}>
        <div className="card-header">
          <div className="card-header-left">
            <TrendingUp size={17} style={{ color: 'var(--primary)' }} />
            <div>
              <div className="card-heading">Visual Benchmark Telemetry</div>
              <div className="card-subheading">Publication-grade charts comparing accuracy, precision/recall, latency, and gating</div>
            </div>
          </div>

          {/* Metric Selector Tabs */}
          <div className="review-tabs">
            {Object.entries(benchmarkFigures).map(([key, fig]) => (
              <button
                key={key}
                type="button"
                className={`review-tab ${selectedFigure === key ? 'active' : ''}`}
                onClick={() => setSelectedFigure(key)}
              >
                <span>{fig.label}</span>
              </button>
            ))}
          </div>
        </div>

        <div className="card-body">
          <div style={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
            {/* Active Tab Header */}
            <div style={{ 
              display: 'flex', 
              alignItems: 'center', 
              justifyContent: 'space-between', 
              padding: '10px 14px', 
              backgroundColor: '#f8fafc', 
              borderRadius: 'var(--radius-sm)', 
              border: '1px solid var(--card-border)' 
            }}>
              <div>
                <span style={{ fontSize: '13px', fontWeight: 600, color: 'var(--text-heading)' }}>
                  {activeFigure.title}
                </span>
                <span style={{ fontSize: '12px', color: 'var(--text-muted)', marginLeft: '8px' }}>
                  — {activeFigure.subtitle}
                </span>
              </div>
              <span className="badge badge-neutral">Test Set N = 300</span>
            </div>

            {/* Rendered Publication Figure */}
            <div style={{ 
              backgroundColor: '#ffffff', 
              border: '1px solid var(--card-border)', 
              borderRadius: 'var(--radius-sm)', 
              padding: '16px', 
              display: 'flex', 
              flexDirection: 'column', 
              alignItems: 'center',
              justifyContent: 'center',
              boxShadow: '0 1px 3px rgba(0,0,0,0.03)'
            }}>
              <img 
                src={activeFigure.image} 
                alt={activeFigure.alt} 
                style={{ 
                  maxWidth: '100%', 
                  maxHeight: '440px', 
                  objectFit: 'contain',
                  borderRadius: 'var(--radius-xs)'
                }} 
              />
            </div>

            {/* Empirical Takeaway Callout */}
            <div style={{ 
              padding: '12px 16px', 
              backgroundColor: '#eff6ff', 
              borderRadius: 'var(--radius-sm)', 
              border: '1px solid #bfdbfe',
              display: 'flex',
              alignItems: 'flex-start',
              gap: '10px'
            }}>
              <Award size={16} style={{ color: 'var(--primary)', marginTop: '2px', flexShrink: 0 }} />
              <div>
                <div style={{ fontSize: '12px', fontWeight: 600, color: '#1e40af', marginBottom: '2px' }}>
                  Empirical Benchmark Finding
                </div>
                <div style={{ fontSize: '12.5px', color: '#1e3a8a', lineHeight: 1.5 }}>
                  {activeFigure.takeaway}
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* 5. Granular Per-Category Breakdown (Collapsible) */}
      <div className="card">
        <div 
          className="card-header" 
          style={{ cursor: 'pointer', userSelect: 'none' }}
          onClick={() => setShowCategoryBreakdown(!showCategoryBreakdown)}
        >
          <div className="card-header-left">
            <Layers size={17} style={{ color: 'var(--primary)' }} />
            <div>
              <div className="card-heading">Per-Category F1 Breakdown Across All 20 Scopus Categories</div>
              <div className="card-subheading">Granular performance comparison across the approved ASJC taxonomy</div>
            </div>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            <span className="badge badge-neutral">
              {showCategoryBreakdown ? 'Click to Collapse' : 'Click to Expand 20 Categories'}
            </span>
            {showCategoryBreakdown ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
          </div>
        </div>

        {showCategoryBreakdown && (
          <div className="card-body" style={{ padding: 0 }}>
            <div className="table-wrapper" style={{ border: 'none', borderRadius: 0 }}>
              <table className="enterprise-table">
                <thead>
                  <tr>
                    <th style={{ width: '80px' }}>ASJC Code</th>
                    <th>Category Name</th>
                    <th style={{ textAlign: 'right', width: '100px' }}>Test Support</th>
                    <th style={{ textAlign: 'right', width: '110px' }}>Model 1 F1</th>
                    <th style={{ textAlign: 'right', width: '110px' }}>Model 2 F1</th>
                    <th style={{ textAlign: 'right', width: '110px' }}>Model 3 F1</th>
                    <th style={{ textAlign: 'center', width: '120px' }}>Category Leader</th>
                  </tr>
                </thead>
                <tbody>
                  {categoryData.map((cat) => (
                    <tr key={cat.code}>
                      <td>
                        <span className="code-pill">{cat.code}</span>
                      </td>
                      <td style={{ fontWeight: 500, color: 'var(--text-heading)' }}>
                        {cat.name}
                      </td>
                      <td className="tabular-nums" style={{ textAlign: 'right', color: 'var(--text-secondary)' }}>
                        {cat.support}
                      </td>
                      <td className="tabular-nums" style={{ textAlign: 'right', color: 'var(--text-muted)' }}>
                        {cat.m1}
                      </td>
                      <td className="tabular-nums" style={{ textAlign: 'right', fontWeight: cat.leader === 'Model 2' ? 700 : 500, color: cat.leader === 'Model 2' ? 'var(--primary)' : 'inherit' }}>
                        {cat.m2}
                      </td>
                      <td className="tabular-nums" style={{ textAlign: 'right', fontWeight: cat.leader === 'Model 3' ? 700 : 500, color: cat.leader === 'Model 3' ? 'var(--primary)' : 'inherit' }}>
                        {cat.m3}
                      </td>
                      <td style={{ textAlign: 'center' }}>
                        <span className={`badge ${cat.leader === 'Model 2' ? 'badge-primary' : cat.leader === 'Model 3' ? 'badge-neutral' : 'badge-neutral'}`} style={{ fontSize: '11px' }}>
                          {cat.leader}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
