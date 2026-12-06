export type Mode = 'passages' | 'flashrag' | 'qwen' | 'agent'

export interface Health {
  status: 'ok'
  chunks: number
  documents: number
  method: string
  mode: Mode
  demo_corpus: boolean
}

export interface Evidence {
  id: string
  document_id: string
  source: string
  text: string
  ordinal: number
  page: number | null
  score: number
  origin: string
}

export interface Citation {
  chunk_id: string
  document_id: string
  quote: string
}

export interface Answer {
  answer: string
  mode: Mode
  retrieval_method: string
  evidence: Evidence[]
  citations: Citation[]
  timing_ms: { retrieval: number; generation: number; total: number }
  status: string
  context_truncated: boolean
  stop_reason: string | null
  trace: unknown[]
  trace_id: string | null
  usage: { model_calls?: number; tool_calls?: number }
}

export const MAX_QUESTION = 2000

async function request<T>(path: string, options: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(path, options)
  } catch {
    throw new Error('Could not reach Evidence RAG. Check the connection and try again.')
  }
  if (!response.ok) {
    if (response.status === 429) throw new Error('The service is busy. Try again in a moment.')
    if (response.status === 422) throw new Error('The server rejected this question. Try rephrasing it.')
    throw new Error('The server could not complete the request. Try again.')
  }
  try {
    return await response.json() as T
  } catch {
    throw new Error('The server returned an unexpected response. Try again.')
  }
}

export function ask(question: string): Promise<Answer> {
  return request('/ask', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question, top_k: 3 }),
    signal: AbortSignal.timeout(180_000),
  })
}

export function getHealth(signal: AbortSignal): Promise<Health> {
  return request('/health', { signal })
}

export const CORPUS_URL = '/corpus'
export type CorpusDocument = { id: string; text: string }

export async function getCorpus(): Promise<CorpusDocument[]> {
  const data = await request<{ documents: CorpusDocument[] }>(CORPUS_URL, { signal: AbortSignal.timeout(10_000) })
  return data.documents
}
