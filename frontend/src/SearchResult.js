import { useEffect, useState } from "react";
import { Link, useLocation, useParams } from "react-router-dom";
import { ArrowLeft, Loader2, Search, UploadCloud } from "lucide-react";
import { fetchResumeById } from "./api";
import CandidateProfile from "./components/CandidateProfile";

function SearchResult() {
  const { id } = useParams();
  const location = useLocation();
  const searchResponse = location.state?.searchResponse || null;

  const [selectedIndex, setSelectedIndex] = useState(0);
  const [singleResume, setSingleResume] = useState(location.state?.resume || null);
  const [loading, setLoading] = useState(Boolean(id && !location.state?.resume));
  const [error, setError] = useState("");

  useEffect(() => {
    if (!id) return;
    let active = true;
    setLoading(true);
    fetchResumeById(id)
      .then((data) => {
        if (active) {
          setSingleResume(data);
          setError("");
        }
      })
      .catch(() => {
        if (active) setError("Candidate profile could not be loaded.");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [id]);

  if (id) {
    return (
      <div>
        <div className="page-header">
          <div>
            <Link to="/" className="btn btn-secondary" style={{ marginBottom: 12, padding: "6px 12px" }}>
              <ArrowLeft size={15} /> Back to Repository
            </Link>
            <h1 className="page-title">Candidate Profile</h1>
          </div>
        </div>

        {loading ? (
          <div className="card empty-state">
            <Loader2 size={28} className="spin" style={{ color: "var(--primary)" }} />
            <p>Loading candidate profile...</p>
          </div>
        ) : error ? (
          <div className="card empty-state">
            <p>{error}</p>
            <Link to="/" className="btn btn-primary">
              Back to Dashboard
            </Link>
          </div>
        ) : (
          <CandidateProfile resume={singleResume} />
        )}
      </div>
    );
  }

  const results = searchResponse?.results || [];
  const activeMatch = results[selectedIndex] || null;
  const isRelativeResponse = Boolean(searchResponse?.is_relative_scoring);
  const fewerThanRequested = Boolean(
    results.length > 0 &&
      (searchResponse?.results_note ||
        (searchResponse?.requested_top_k && results.length < searchResponse.requested_top_k))
  );

  const getBandBadgeClass = (band) => {
    if (band === "Strong") return "badge-green";
    if (band === "Good") return "badge-blue";
    return "badge-amber";
  };

  return (
    <div>
      <div className="page-header">
        <div>
          <Link to="/search" className="btn btn-secondary" style={{ marginBottom: 12, padding: "6px 12px" }}>
            <ArrowLeft size={15} /> New Search
          </Link>
          <h1 className="page-title">Search Results</h1>
          {searchResponse?.query && (
            <p className="page-subtitle">
              Query: <strong>“{searchResponse.query}”</strong> — Evaluated{" "}
              {searchResponse.total_candidates} indexed candidate(s)
            </p>
          )}
        </div>
      </div>

      {results.length === 0 ? (
        <div className="card empty-state">
          <Search size={36} style={{ color: "var(--text-muted)", marginBottom: 10 }} />
          <h3 style={{ margin: "0 0 6px" }}>
            {searchResponse?.message || "No matching candidates found"}
          </h3>
          <p style={{ margin: "0 0 18px" }}>
            Upload candidate PDF resumes first or try a broader search prompt.
          </p>
          <div style={{ display: "flex", justifyContent: "center", gap: 10 }}>
            <Link to="/upload" className="btn btn-primary">
              <UploadCloud size={16} /> Upload Resumes
            </Link>
            <Link to="/search" className="btn btn-secondary">
              Try Another Query
            </Link>
          </div>
        </div>
      ) : (
        <div className="results-layout">
          <div className="card card-compact">
            <div style={{ fontWeight: 700, fontSize: "0.9rem", marginBottom: fewerThanRequested ? 4 : 12, color: "var(--text-secondary)" }}>
              RANKED MATCHES ({results.length})
            </div>
            {fewerThanRequested && (
              <div className="candidate-meta" style={{ fontSize: "0.78rem", marginBottom: 10 }}>
                {searchResponse?.results_note || "Showing only candidates with relevant evidence"}
              </div>
            )}
            <div className="rank-list">
              {results.map((item, idx) => {
                const itemRelative = Boolean(isRelativeResponse || item.score_band || item.relative_score != null);
                const bandClass = itemRelative ? getBandBadgeClass(item.score_band) : "badge-green";
                return (
                  <button
                    type="button"
                    key={item.resume.id}
                    onClick={() => setSelectedIndex(idx)}
                    className={`rank-item ${selectedIndex === idx ? "active" : ""}`}
                  >
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                      <span style={{ fontWeight: 700, fontSize: "0.95rem", color: "var(--text-primary)" }}>
                        #{idx + 1} {item.resume.name}
                      </span>
                      {itemRelative ? (
                        <span className={`badge ${bandClass} mono`} title="Relative to this search">
                          {item.score_band || "Good"} · {item.relative_score ?? item.match_score}
                        </span>
                      ) : (
                        <span className="badge badge-green mono">{item.match_score}%</span>
                      )}
                    </div>
                    <div className="candidate-meta" style={{ marginTop: 4 }}>
                      {item.resume.email || item.resume.file_name || "Candidate"}
                    </div>
                    {itemRelative ? (
                      <div className="candidate-meta" style={{ marginTop: 4, fontSize: "0.78rem" }}>
                        {item.why_matched ||
                          (item.best_chunk?.title ? `${item.best_chunk.type}: ${item.best_chunk.title}` : `Matched skills: ${item.matched_skills?.length || 0}`)}
                      </div>
                    ) : (
                      <div className="candidate-meta" style={{ marginTop: 4, fontSize: "0.78rem" }}>
                        Semantic: {item.semantic_score}% · Matched skills: {item.matched_skills?.length || 0}
                      </div>
                    )}
                  </button>
                );
              })}
            </div>
          </div>

          <CandidateProfile
            resume={activeMatch?.resume}
            matchMeta={
              activeMatch
                ? {
                    match_score: activeMatch.match_score,
                    semantic_score: activeMatch.semantic_score,
                    matched_skills: activeMatch.matched_skills,
                    missing_skills: activeMatch.missing_skills,
                    matched_criteria: activeMatch.matched_criteria,
                    is_relative_scoring: Boolean(isRelativeResponse || activeMatch.score_band || activeMatch.relative_score != null),
                    relative_score: activeMatch.relative_score,
                    score_band: activeMatch.score_band,
                    score_label: activeMatch.score_label,
                    why_matched: activeMatch.why_matched,
                    matched_must_haves: activeMatch.matched_must_haves,
                    matched_nice_to_haves: activeMatch.matched_nice_to_haves,
                    top_matching_terms: activeMatch.top_matching_terms,
                    best_chunk: activeMatch.best_chunk,
                    applied_filters: activeMatch.applied_filters,
                    flags: activeMatch.flags,
                  }
                : null
            }
          />
        </div>
      )}
    </div>
  );
}

export default SearchResult;
