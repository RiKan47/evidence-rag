// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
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

function mockApi(publicDemo: boolean, ...answers: (Answer | number)[]) {
  const fetch = vi.fn(async (input: string, _init?: RequestInit) => {
    if (input === '/health') return Response.json({ status: 'ok', mode: 'passages', method: 'bm25', chunks: 8, documents: 8, public_demo: publicDemo, demo_corpus: publicDemo })
    if (input === '/corpus') return Response.json({ documents: [{ id: hit.document_id, text: hit.text }] })
    const next = answers.shift()
    if (typeof next === 'number') return Response.json({ detail: 'internal detail' }, { status: next })
    return Response.json(next)
  })
  vi.stubGlobal('fetch', fetch)
  return fetch
}

const reply = (...answers: (Answer | number)[]) => mockApi(false, ...answers)

function ask(question: string) {
  fireEvent.change(screen.getByLabelText('Question'), { target: { value: question } })
  fireEvent.click(screen.getByRole('button', { name: 'Ask' }))
}

afterEach(() => { cleanup(); vi.unstubAllGlobals() })

test('the public demo runs a real example on entry and shows its source automatically', async () => {
  const fetch = mockApi(true, passage)
  render(<App />)
  const desktop = within(document.querySelector('.desktop-inspector') as HTMLElement)
  expect(await desktop.findByRole('heading', { name: 'atlas-storage' })).toBeTruthy()
  expect(desktop.getByText('corpus.jsonl')).toBeTruthy()
  expect(fetch.mock.calls.filter(([url]) => url === '/ask')).toHaveLength(1)
  expect(JSON.parse(fetch.mock.calls[1][1]!.body as string).question).toBe('Which database stores Atlas inventory and receipts?')
})

test('a sample question runs in one click without waiting for Ask', async () => {
  const fetch = reply(passage)
  render(<App />)
  const sample = 'Which database stores Atlas inventory and receipts?'
  fireEvent.click(screen.getByRole('button', { name: sample }))
  await screen.findByRole('heading', { name: 'Best matching passage' })
  expect(JSON.parse(fetch.mock.calls[1][1]!.body as string).question).toBe(sample)
  expect(screen.getByRole('button', { name: /How long do Beacon cache entries live/ })).toBeTruthy()
})

test('the public demo shows corpus size and lets visitors browse or download it', async () => {
  mockApi(true, passage)
  render(<App />)
  expect(await screen.findByText(/8 sample documents · 8 indexed chunks/)).toBeTruthy()
  fireEvent.click(screen.getByRole('button', { name: 'Browse the demo corpus' }))
  const corpus = within(screen.getByRole('region', { name: 'Demo corpus' }))
  const download = await corpus.findByRole('link', { name: 'Download JSON' })
  expect(download.getAttribute('href')).toBe('/corpus')
  expect(await corpus.findByRole('heading', { name: hit.document_id })).toBeTruthy()
})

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

test.each([{}, { ctrlKey: true }, { metaKey: true }])('Enter sends the composer with modifiers %j', async (modifiers) => {
  const fetch = reply(passage)
  render(<App />)
  const input = screen.getByRole('textbox', { name: 'Question' })
  fireEvent.change(input, { target: { value: 'Which database?' } })
  expect(fireEvent.keyDown(input, { key: 'Enter', ...modifiers })).toBe(false)
  await screen.findByRole('heading', { name: 'Best matching passage' })
  expect(fetch.mock.calls.filter(([url]) => url === '/ask')).toHaveLength(1)
})

test('Shift+Enter and IME confirmation do not send the composer', () => {
  const fetch = reply()
  render(<App />)
  const input = screen.getByRole('textbox', { name: 'Question' })
  fireEvent.change(input, { target: { value: 'A multiline question' } })
  expect(fireEvent.keyDown(input, { key: 'Enter', shiftKey: true })).toBe(true)
  expect(fireEvent.keyDown(input, { key: 'Enter', isComposing: true })).toBe(true)
  expect(fetch.mock.calls.filter(([url]) => url === '/ask')).toHaveLength(0)
})
