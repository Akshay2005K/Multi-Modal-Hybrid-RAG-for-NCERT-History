"use client";

import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from "react";
import { ArrowDownRight, ArrowRight, BookOpen, ChevronDown, CircleAlert, FileText,
  Image as ImageIcon, Layers3, LoaderCircle, Search, SlidersHorizontal } from "lucide-react";
import { Button } from "@/components/ui/button";
import { chapterKey, type Chapter, type Era, type Grade, type Mode,
  type SearchResponse, type SearchResult, type Source } from "@/lib/search";

const examples = [
  "How did Harappan and Mesopotamian cities organise trade?",
  "What does the map of Asokan inscriptions show?",
  "Why did Gandhi choose salt for civil disobedience?",
];
const eras: Era[] = ["Ancient", "Medieval", "Early Modern", "Modern"];
const modes: { value: Mode; label: string }[] = [
  { value: "reranked", label: "Hybrid + Reranker" },
  { value: "dense", label: "Dense Only" },
  { value: "compare", label: "Compare both" },
];
const sourceLabels: Record<string, string> = { narrative: "Text passage",
  primary_source_box: "Primary source", visual_artifact: "Textbook figure" };
const citationPattern = /(\[Class \d+, Ch\. \d+, p\. \d+\])/g;

function SourceCard({ source, mode }: { source: Source; mode: SearchResult["mode"] }) {
  const kind = sourceLabels[source.kind] ?? source.kind;
  const scores = [
    { label: "Dense", value: source.dense_score },
    { label: "BM25", value: source.bm25_score },
    { label: "Reranker", value: source.reranker_score },
  ].filter((item) => item.value !== null);
  return (
    <details className="source-card" id={mode + "-" + source.id} open={Boolean(source.figure_url)}>
      <summary>
        <span className="source-icon">{source.figure_url ? <ImageIcon size={17} /> : <FileText size={17} />}</span>
        <span className="source-summary">
          <strong>{source.chapter_title}</strong>
          <small>{source.citation.slice(1, -1)} · {kind}</small>
        </span>
        <ChevronDown className="source-chevron" size={17} aria-hidden="true" />
      </summary>
      <div className="source-content">
        {source.section && <p className="source-section">{source.section}</p>}
        {source.figure_url && (
          <figure>
            <a href={source.figure_url} target="_blank" rel="noreferrer">
              {/* Indexed crops have variable aspect ratios and are served by the local API. */}
              <img src={source.figure_url} alt={source.caption || source.chapter_title} loading="lazy" />
            </a>
            {source.caption && <figcaption>{source.caption}</figcaption>}
          </figure>
        )}
        <p className="source-passage">{source.text}</p>
        {!!scores.length && (
          <dl className="scores">
            {scores.map(({ label, value }) => (
              <div key={label}><dt>{label}</dt><dd>{value?.toFixed(3)}</dd></div>
            ))}
          </dl>
        )}
      </div>
    </details>
  );
}

function AnswerCard({ result }: { result: SearchResult }) {
  return (
    <section className="answer-card" aria-label={result.mode === "dense" ? "Dense answer" : "Hybrid answer"}>
      <div className="answer-heading">
        <h2>{result.mode === "dense" ? "Dense Only" : "Hybrid + Reranker"}</h2>
        <span>{result.sources.length} sources</span>
      </div>
      <div className={"answer-body status-" + result.status}>
        {result.answer.split(/\n\s*\n/).map((paragraph, i) => (
          <p key={i}>
            {paragraph.split(citationPattern).map((part, j) => {
              const source = result.sources.find((candidate) => candidate.citation === part);
              if (!source) return part;
              const id = result.mode + "-" + source.id;
              return (
                <a className="citation" href={"#" + id} key={j} onClick={() => {
                  const detail = document.getElementById(id);
                  if (detail instanceof HTMLDetailsElement) detail.open = true;
                }}>
                  {part.slice(1, -1)}
                </a>
              );
            })}
          </p>
        ))}
      </div>
      {result.sources.length > 0 && (
        <div className="source-list">
          <h3>Retrieved sources</h3>
          {result.sources.map((source) => <SourceCard key={source.id} mode={result.mode} source={source} />)}
        </div>
      )}
    </section>
  );
}

export default function Home() {
  const [chapters, setChapters] = useState<Chapter[]>([]);
  const [catalogError, setCatalogError] = useState(false);
  const [catalogAttempt, setCatalogAttempt] = useState(0);
  const [grade, setGrade] = useState<Grade | "All">("All");
  const [era, setEra] = useState<Era | "All">("All");
  const [selected, setSelected] = useState<string[]>([]);
  const [mode, setMode] = useState<Mode>("reranked");
  const [question, setQuestion] = useState("");
  const [response, setResponse] = useState<SearchResponse | null>(null);
  const [error, setError] = useState("");
  const [pending, setPending] = useState(false);
  const currentRequest = useRef<AbortController | null>(null);
  const questionInput = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    const controller = new AbortController();
    fetch("/api/catalog", { signal: controller.signal })
      .then((data) => {
        if (!data.ok) throw Error("Catalog unavailable");
        return data.json() as Promise<{ chapters: Chapter[] }>;
      })
      .then((data) => { setChapters(data.chapters); setCatalogError(false); })
      .catch(() => { if (!controller.signal.aborted) setCatalogError(true); });
    return () => controller.abort();
  }, [catalogAttempt]);

  useEffect(() => () => currentRequest.current?.abort(), []);

  const available = chapters.filter((chapter) =>
    (grade === "All" || chapter.class_grade === grade) && (era === "All" || chapter.era === era));
  const applicable = new Set(available.map(chapterKey));
  const activeChapters = selected.filter((key) => applicable.has(key));

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const query = question.trim();
    if (!query || pending) return;
    currentRequest.current?.abort();
    const controller = new AbortController();
    currentRequest.current = controller;
    setPending(true);
    setError("");
    setResponse(null);
    try {
      const result = await fetch("/api/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify({
          question: query,
          mode,
          filters: {
            class_grade: grade,
            era: era === "All" ? null : era,
            chapters: activeChapters.map((key) => key.split(":").map(Number)),
          },
        }),
      });
      if (!result.ok) {
        const payload = await result.json().catch(() => null);
        throw new Error(typeof payload?.detail === "string"
          ? payload.detail : "Search is unavailable. Make sure the local API is running.");
      }
      setResponse(await result.json() as SearchResponse);
    } catch (err) {
      if (!controller.signal.aborted) setError(err instanceof Error ? err.message : "Search failed.");
    } finally {
      if (!controller.signal.aborted) setPending(false);
    }
  }

  function submitOnShortcut(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
      event.preventDefault();
      event.currentTarget.form?.requestSubmit();
    }
  }

  return (
    <>
      <header className="site-header">
        <div className="header-inner">
          <a className="wordmark" href="/" aria-label="History with Context home">
            <span className="brand-mark"><BookOpen size={19} strokeWidth={1.7} /></span>
            <span>History with Context</span>
          </a>
          <span className="header-scope">Explore NCERT History &middot; Classes 11 &amp; 12</span>
        </div>
      </header>

      <main className="workspace">
        <aside className="filter-panel">
          <div className="filter-heading">
            <SlidersHorizontal size={17} aria-hidden="true" />
            <h2>Filters</h2>
            <Button variant="ghost" className="reset-button" onClick={() => {
              setGrade("All"); setEra("All"); setSelected([]);
            }}>Reset</Button>
          </div>

          <label className="filter-label">
            Class
            <select value={grade} onChange={(event) =>
              setGrade(event.target.value === "All" ? "All" : Number(event.target.value) as Grade)}>
              <option value="All">All classes</option>
              <option value="11">Class 11 · World History</option>
              <option value="12">Class 12 · Indian History</option>
            </select>
          </label>
          <label className="filter-label">
            Era
            <select value={era} onChange={(event) => setEra(event.target.value as Era | "All")}>
              <option value="All">All eras</option>
              {eras.map((item) => <option key={item} value={item}>{item}</option>)}
            </select>
          </label>
          <details className="chapter-picker">
            <summary>
              <span>Chapters</span>
              <small>{activeChapters.length ? activeChapters.length + " selected" : "All"}</small>
              <ChevronDown size={15} aria-hidden="true" />
            </summary>
            <div className="chapter-options">
              {available.map((chapter) => {
                const key = chapterKey(chapter);
                return (
                  <label key={key}>
                    <input type="checkbox" checked={selected.includes(key)} onChange={() =>
                      setSelected((current) => current.includes(key)
                        ? current.filter((item) => item !== key) : [...current, key])} />
                    <span><small>Class {chapter.class_grade} · Ch. {chapter.chapter_num}</small>
                      {chapter.chapter_title}</span>
                  </label>
                );
              })}
              {!available.length && <p>{catalogError ? "Chapter catalog unavailable." :
                chapters.length ? "No chapters match these filters." : "Loading chapters…"}</p>}
            </div>
          </details>
          {catalogError && (
            <Button variant="outline" className="retry-catalog" onClick={() => setCatalogAttempt((n) => n + 1)}>
              Retry chapter catalog
            </Button>
          )}
        </aside>

        <div className="main-panel">
          <section className="search-intro" aria-labelledby="search-heading">
            <h1 id="search-heading">NCERT History Explorer</h1>
            <p>Ask a question and trace the answer back to textbook pages and figures.</p>
            <form className="search-form" onSubmit={submit}>
              <label className="sr-only" htmlFor="question">Your history question</label>
              <textarea id="question" ref={questionInput} maxLength={1800} value={question}
                onChange={(event) => setQuestion(event.target.value)} onKeyDown={submitOnShortcut}
                placeholder="Ask about a topic, period, or textbook figure…" />
              <div className="form-actions">
                <label className="sr-only" htmlFor="search-mode">Retrieval mode</label>
                <div className="mode-control">
                  <Layers3 size={17} aria-hidden="true" />
                  <select id="search-mode" value={mode} onChange={(event) => setMode(event.target.value as Mode)}>
                    {modes.map((item) => <option key={item.value} value={item.value}>{item.label}</option>)}
                  </select>
                </div>
                <Button type="submit" disabled={pending || !question.trim()}>
                  {pending ? <LoaderCircle size={17} className="spin" /> : <Search size={17} />}
                  {pending ? "Searching…" : "Search"}
                </Button>
              </div>
            </form>
          </section>

          {pending && <div className="request-note" role="status"><LoaderCircle size={18} className="spin" />
            Searching the index and preparing your answer.</div>}
          {error && <div className="request-note error-note" role="alert"><CircleAlert size={18} />{error}</div>}

          {response ? (
            <section className="results" aria-label="Search results">
              <div className="results-heading">
                <h2>{response.question}</h2>
                <small>Retrieval: {(response.retrieval_ms / 1000).toFixed(2)} s</small>
              </div>
              <div className={response.results.length > 1 ? "answer-grid compare-grid" : "answer-grid"}>
                {response.results.map((result) => <AnswerCard key={result.mode} result={result} />)}
              </div>
            </section>
          ) : !pending && (
            <section className="examples" aria-label="Example questions">
              <h2><ArrowDownRight size={16} /> Try a question</h2>
              {examples.map((example) => (
                <button key={example} onClick={() => { setQuestion(example); questionInput.current?.focus(); }}>
                  <span>{example}</span><ArrowRight size={16} aria-hidden="true" />
                </button>
              ))}
            </section>
          )}
        </div>
      </main>
    </>
  );
}
