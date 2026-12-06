// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, expect, test, vi } from 'vitest'
import { App } from './App'
import type { Answer } from './api'

const hit = {
  id: 'atlas-storage:0', document_id: 'atlas-storage', text: 'Atlas stores inventory in SQLite.',
  source: 'corpus.jsonl', page: null, ordinal: 0, origin: 'search', score: 4.2,
}
const passage: Answer = {
  answer: hit.text, mode: 'passages', retrieval_method: 'bm25', evidence: [hit], citations: [],
  timing_ms: { retrieval: 1, generation: 0, total: 1 }, status: 'unverified',
  context_truncated: false, stop_reason: null, trace: [], trace_id: null, usage: {},
}

function reply(...answers: (Answer | number)[]) {
  const fetch = vi.fn(async (input: string, _init?: RequestInit) => {
    if (input === '/health') return Response.json({ status: 'ok', mode: 'passages', method: 'bm25', chunks: 8 })
    const next = answers.shift()
    if (typeof next === 'number') return Response.json({ detail: 'internal detail' }, { status: next })
    return Response.json(next)
  })
  vi.stubGlobal('fetch', fetch)
  return fetch
}

function ask(question: string) {
  fireEvent.change(screen.getByLabelText('Question'), { target: { value: question } })
  fireEvent.click(screen.getByRole('button', { name: 'Ask' }))
}

afterEach(() => { cleanup(); vi.unstubAllGlobals() })

test('submits independent questions and opens the evidence from its own turn', async () => {
  const fetch = reply(passage, { ...passage, answer: 'No matching passages found.', evidence: [] })
  render(<App />)
  ask('Which database stores Atlas inventory?')
  await screen.findByRole('heading', { name: 'Best matching passage' })
  expect(JSON.parse(fetch.mock.calls[1][1]!.body as string)).toEqual({ question: 'Which database stores Atlas inventory?', top_k: 3 })
  ask('qqqxyz')
  await screen.findByText('No matching passages found.')
  fireEvent.click(screen.getByRole('button', { name: /inspect source 1/i }))
  expect(screen.getByRole('heading', { name: 'atlas-storage' })).toBeTruthy()
  expect(screen.getByText('corpus.jsonl')).toBeTruthy()
  expect(screen.getAllByText(hit.text)).toHaveLength(2)
})

test('opens a model citation by chunk ID and highlights the exact quote', async () => {
  reply({ ...passage, mode: 'agent', answer: 'SQLite', status: 'answered', citations: [
    { chunk_id: hit.id, document_id: hit.document_id, quote: 'inventory in SQLite' },
  ] })
  render(<App />)
  ask('What does Atlas use?')
  fireEvent.click(await screen.findByRole('button', { name: /inspect citation 1/i }))
  expect(document.querySelector('mark')?.textContent).toBe('inventory in SQLite')
})

test('shows a retryable overload message without losing the turn', async () => {
  reply(429, passage)
  render(<App />)
  ask('Which database?')
  expect((await screen.findByRole('alert')).textContent).toMatch(/busy/i)
  fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
  await screen.findByRole('heading', { name: 'Best matching passage' })
  expect(screen.getAllByText('Which database?')).toHaveLength(1)
})

test('labels an agent abstention without inventing a citation', async () => {
  reply({ ...passage, mode: 'agent', answer: 'unknown', status: 'abstained', stop_reason: 'step_budget' })
  render(<App />)
  ask('What is not known?')
  await screen.findByRole('heading', { name: 'Abstained' })
  expect(screen.getByText(/step budget/i)).toBeTruthy()
  expect(screen.queryByRole('button', { name: /inspect citation/i })).toBeNull()
})
