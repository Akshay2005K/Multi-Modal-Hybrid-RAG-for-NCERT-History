export type Grade = 11 | 12;
export type Mode = "dense" | "reranked" | "compare";
export type Era = "Ancient" | "Medieval" | "Early Modern" | "Modern";

export type Chapter = {
  class_grade: Grade;
  chapter_num: number;
  chapter_title: string;
  era: Era;
};

export type Source = {
  id: string;
  citation: string;
  chapter_title: string;
  section: string;
  kind: string;
  text: string;
  caption: string | null;
  figure_url: string | null;
  bm25_score: number | null;
  dense_score: number | null;
  reranker_score: number | null;
};

export type SearchResult = {
  mode: Exclude<Mode, "compare">;
  answer: string;
  status: "answered" | "abstained" | "retrieval_only" | "rate_limited" | "error";
  sources: Source[];
};

export type SearchResponse = {
  question: string;
  results: SearchResult[];
  retrieval_ms: number;
};

export function chapterKey(chapter: Chapter) {
  return `${chapter.class_grade}:${chapter.chapter_num}`;
}
