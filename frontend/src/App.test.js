import { render, screen } from "@testing-library/react";
import CandidateProfile from "./components/CandidateProfile";
import SearchResult from "./SearchResult";

let mockRouterState = {};

jest.mock(
  "react-router-dom",
  () => ({
    Link: ({ children, to, ...rest }) => (
      <a href={to} {...rest}>
        {children}
      </a>
    ),
    useLocation: () => ({ state: mockRouterState }),
    useParams: () => ({}),
  }),
  { virtual: true }
);

jest.mock("./api", () => ({
  fetchResumeById: jest.fn(),
}));

test("renders candidate profile with matched and missing skill badges in legacy mode", () => {
  const sampleResume = {
    id: 1,
    name: "Jane Doe",
    email: "jane@example.com",
    phone_number: "+1 555-0199",
    gpa: "3.9",
    model_type: "gemini",
    skills: {
      Languages: ["Python", "TypeScript"],
      Frameworks: ["FastAPI", "React"],
    },
    work_experience: [
      { Company: "TechCorp", Position: "Software Engineer", Duration: "2022-2025" },
    ],
    education: [{ Degree: "B.S. Computer Science", Institution: "MIT", Year: "2022" }],
    projects: [{ Name: "AI Search", Description: "Built semantic RAG search." }],
    certifications: ["AWS Solutions Architect"],
  };

  render(
    <CandidateProfile
      resume={sampleResume}
      matchMeta={{
        match_score: 91.5,
        semantic_score: 86.0,
        matched_skills: ["Python", "FastAPI"],
        missing_skills: ["Kubernetes"],
        matched_criteria: ["Python", "FastAPI"],
      }}
    />
  );

  expect(screen.getByText("Jane Doe")).toBeInTheDocument();
  expect(screen.getByText("91.5% Match")).toBeInTheDocument();
  expect(screen.getAllByText("FastAPI").length).toBeGreaterThanOrEqual(2);
  expect(screen.getByText("Kubernetes")).toBeInTheDocument();
  expect(screen.getByText("TechCorp")).toBeInTheDocument();
  expect(screen.getByText("AWS Solutions Architect")).toBeInTheDocument();
});

test("renders fused relative score band, explanations, chunk snippet, flags, and fewer-results note", () => {
  const searchResponse = {
    query: "Python RAG engineer",
    search_mode: "fused",
    total_candidates: 8,
    requested_top_k: 5,
    is_relative_scoring: true,
    results_note: "Showing only candidates with relevant evidence",
    results: [
      {
        match_score: 100,
        semantic_score: 0,
        relative_score: 100,
        score_band: "Strong",
        score_label: "Relative to this search",
        why_matched: "Met python (evidenced) · Strongest project: Hybrid RAG",
        matched_skills: ["python", "rag"],
        missing_skills: ["kubernetes"],
        matched_must_haves: ["python (evidenced)"],
        matched_nice_to_haves: ["rag (evidenced)"],
        top_matching_terms: [{ term: "rag", sections: ["projects", "skills"] }],
        best_chunk: {
          type: "project",
          title: "Hybrid RAG",
          snippet: "Project: Hybrid RAG. Built retrieval pipeline with Python.",
        },
        flags: ["unknown years of experience"],
        resume: {
          id: 42,
          name: "Alex Mercer",
          email: "alex@example.com",
          phone_number: "+1 555-0123",
          skills: { Languages: ["Python"] },
          work_experience: [],
          education: [],
          projects: [],
          certifications: [],
        },
      },
    ],
  };

  mockRouterState = { searchResponse };
  render(<SearchResult />);

  expect(screen.getByText("Showing only candidates with relevant evidence")).toBeInTheDocument();
  expect(screen.getByText("Strong · 100")).toBeInTheDocument();
  expect(screen.getByText("Strong · 100/100")).toBeInTheDocument();
  expect(screen.getByText("Why this matched")).toBeInTheDocument();
  expect(screen.getByText(/Best evidence \(project: Hybrid RAG\):/)).toBeInTheDocument();
  expect(screen.getByText("unknown years of experience")).toBeInTheDocument();
  expect(screen.queryByText(/semantic similarity/i)).not.toBeInTheDocument();
});

test("renders weak-evidence #1 result without Strong band and preserves legacy-mode SearchResult rendering", () => {
  const weakTopResponse = {
    query: "Senior Enterprise Sales",
    search_mode: "fused",
    total_candidates: 8,
    requested_top_k: 5,
    is_relative_scoring: true,
    results_note: "Showing only candidates with relevant evidence",
    results: [
      {
        match_score: 100,
        semantic_score: 0,
        relative_score: 100,
        score_band: "Fair",
        score_label: "Relative to this search",
        why_matched: "Note: skills-list-only evidence",
        matched_skills: ["salesforce"],
        missing_skills: ["enterprise saas", "quota attainment"],
        matched_must_haves: [],
        matched_nice_to_haves: [],
        top_matching_terms: [{ term: "salesforce", sections: ["skills"] }],
        best_chunk: null,
        flags: ["skills-list-only evidence"],
        resume: {
          id: 55,
          name: "Pat Weak",
          email: "pat@example.com",
          phone_number: "+1 555-0155",
          skills: { Tools: ["Salesforce"] },
          work_experience: [],
          education: [],
          projects: [],
          certifications: [],
        },
      },
    ],
  };

  mockRouterState = { searchResponse: weakTopResponse };
  const { rerender } = render(<SearchResult />);

  expect(screen.getByText("Fair · 100")).toBeInTheDocument();
  expect(screen.getByText("Fair · 100/100")).toBeInTheDocument();
  expect(screen.getByText("skills-list-only evidence")).toBeInTheDocument();
  expect(screen.queryByText(/Strong/i)).not.toBeInTheDocument();

  const legacyResponse = {
    query: "Python FastAPI engineer",
    search_mode: "legacy",
    total_candidates: 8,
    is_relative_scoring: false,
    results: [
      {
        match_score: 88.4,
        semantic_score: 79.2,
        matched_skills: ["Python", "FastAPI"],
        missing_skills: [],
        matched_criteria: ["Python", "FastAPI"],
        resume: {
          id: 12,
          name: "Legacy User",
          email: "legacy@example.com",
          phone_number: "+1 555-0112",
          skills: { Backend: ["Python", "FastAPI"] },
          work_experience: [],
          education: [],
          projects: [],
          certifications: [],
        },
      },
    ],
  };

  mockRouterState = { searchResponse: legacyResponse };
  rerender(<SearchResult />);

  expect(screen.getByText("88.4%")).toBeInTheDocument();
  expect(screen.getByText("88.4% Match")).toBeInTheDocument();
  expect(screen.getByText(/Semantic: 79\.2%/)).toBeInTheDocument();
  expect(screen.queryByText("Why this matched")).not.toBeInTheDocument();
  expect(screen.queryByText(/Relative to this search/i)).not.toBeInTheDocument();
});
