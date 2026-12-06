import { useEffect, useId, useRef, useState, type FormEvent } from 'react'
import { ask, getHealth, MAX_QUESTION, type Answer, type Citation, type Evidence, type Health } from './api'

const prompts = [
  'Which database stores Atlas inventory and receipts?',
  'How long do Beacon cache entries live?',
  'What updates can Cedar lose after a crash?',
]

type Turn = { id: number; question: string } & (
  | { state: 'pending' }
  | { state: 'done'; result: Answer }
  | { state: 'error'; message: string }
)

type Selection = { turn: number; chunkId: string; citation?: Citation }

function Inspector({ selection, hit, entry, onClose }: {
  selection: Selection | null; hit?: Evidence; entry?: Turn; onClose: () => void
}) {
  const headingId = useId()
  const quote = selection?.citation?.quote
  const offset = hit && quote ? hit.text.indexOf(quote) : -1
  return (
    <aside className="inspector" aria-labelledby={headingId}>
      <div className="inspector-header">
        <h2 id={headingId}>Evidence inspector</h2>
        {selection && <button className="text-button" type="button" onClick={onClose}>Close</button>}
      </div>
      {selection && entry ? (
        <section className="source-content">
          <p className="eyebrow">Question {entry.id}</p>
          <h3>{hit?.document_id ?? selection.citation?.document_id}</h3>
          {quote && <blockquote>{quote}</blockquote>}
          {hit ? <>
            <dl>
              <dt>Source</dt><dd>{hit.source}</dd>
              <dt>Chunk</dt><dd><code>{hit.id}</code></dd>
              {hit.page !== null && <><dt>Page</dt><dd>{hit.page}</dd></>}
            </dl>
            <h4>Full passage</h4>
            <p className="passage">{quote && offset >= 0 ? <>
              {hit.text.slice(0, offset)}<mark>{quote}</mark>{hit.text.slice(offset + quote.length)}
            </> : hit.text}</p>
          </> : <p>The full passage was not included in this response.</p>}
        </section>
      ) : <p className="inspector-empty">Select a source or citation after asking a question to see its original passage here.</p>}
    </aside>
  )
}

function Result({ data, onSelect }: {
  data: Answer; onSelect: (chunkId: string, citation?: Citation) => void
}) {
  const passageMode = data.mode === 'passages'
  const abstained = data.status === 'abstained'
  return <div className="result">
    <h3>{passageMode ? (data.evidence.length ? 'Best matching passage' : 'No evidence') : abstained ? 'Abstained' : 'Answer'}</h3>
    <p className="passage">{abstained
      ? `The model declined to answer${data.stop_reason ? ` (${data.stop_reason.replaceAll('_', ' ')})` : ''}.`
      : data.answer}</p>
    <p className="metrics">{data.retrieval_method.toUpperCase()} · {data.timing_ms.total.toFixed(1)} ms total</p>
    {data.context_truncated && <p className="note">The model did not see all of the retrieved context.</p>}
    {data.citations.length > 0 && <>
      <h4>Source quotations</h4>
      <ul className="sources">
        {data.citations.map((citation, index) => <li key={`${citation.chunk_id}-${index}`}>
          <button type="button" aria-label={`Inspect citation ${index + 1}: ${citation.document_id}`}
            onClick={() => onSelect(citation.chunk_id, citation)}>
            <span className="index">C{index + 1}</span> {citation.document_id}
          </button>
        </li>)}
      </ul>
    </>}
    {data.evidence.length > 0 && <>
      <h4>Retrieved passages</h4>
      <ul className="sources">
        {data.evidence.map((hit, index) => <li key={hit.id}>
          <button type="button" aria-label={`Inspect source ${index + 1}: ${hit.document_id}`}
            onClick={() => onSelect(hit.id)}>
            <span className="index">{index + 1}</span> {hit.document_id}
          </button>
        </li>)}
      </ul>
    </>}
    {data.trace.length > 0 && <details className="trace">
      <summary>Run trace · {data.usage.model_calls ?? 0} model calls · {data.usage.tool_calls ?? 0} tool calls</summary>
      <pre>{JSON.stringify(data.trace, null, 2)}</pre>
    </details>}
  </div>
}

export function App() {
  const [health, setHealth] = useState<Health | 'unavailable' | null>(null)
  const [question, setQuestion] = useState('')
  const [turns, setTurns] = useState<Turn[]>([])
  const [selection, setSelection] = useState<Selection | null>(null)
  const [busy, setBusy] = useState(false)
  const [mobileOpen, setMobileOpen] = useState(false)
  const nextId = useRef(1)
  const inFlight = useRef(false)
  const questionInput = useRef<HTMLTextAreaElement>(null)
  const turnList = useRef<HTMLOListElement>(null)
  const inspector = useRef<HTMLDialogElement>(null)

  useEffect(() => {
    const controller = new AbortController()
    const signal = AbortSignal.any([controller.signal, AbortSignal.timeout(10_000)])
    getHealth(signal).then(setHealth).catch(() => {
      if (!controller.signal.aborted) setHealth('unavailable')
    })
    return () => controller.abort()
  }, [])

  useEffect(() => {
    if (turnList.current) turnList.current.scrollTop = turnList.current.scrollHeight
  }, [turns])

  function openSource(value: Selection) {
    setSelection(value)
    if (window.matchMedia?.('(max-width: 760px)').matches && !inspector.current?.open) {
      inspector.current?.showModal()
      setMobileOpen(true)
    }
  }

  function closeSource() {
    inspector.current?.close()
    setSelection(null)
  }

  async function run(question: string, retryId?: number) {
    if (inFlight.current) return
    inFlight.current = true
    setBusy(true)
    const id = retryId ?? nextId.current++
    const pending: Turn = { id, question, state: 'pending' }
    setTurns(previous => retryId
      ? previous.map(turn => turn.id === id ? pending : turn)
      : [...previous, pending])
    try {
      const result = await ask(question)
      setTurns(previous => previous.map(turn => turn.id === id ? { id, question, state: 'done', result } : turn))
    } catch (error) {
      const message = error instanceof Error ? error.message : 'Request failed. Try again.'
      setTurns(previous => previous.map(turn => turn.id === id ? { id, question, state: 'error', message } : turn))
    } finally {
      inFlight.current = false
      setBusy(false)
    }
  }

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const value = question.trim()
    if (!value || value.length > MAX_QUESTION || inFlight.current) return
    void run(value)
    setQuestion('')
    questionInput.current?.focus()
  }

  const entry = selection ? turns.find(turn => turn.id === selection.turn) : undefined
  const hit = entry?.state === 'done' ? entry.result.evidence.find(item => item.id === selection?.chunkId) : undefined
  const inspectorProps = { selection, entry, hit, onClose: closeSource }

  return <main className="workbench">
    <header className="masthead">
      <div>
        <p className="eyebrow">Document QA workbench</p>
        <h1>Evidence RAG</h1>
        <p className="intro">Ask a question. Inspect the text behind the result.</p>
      </div>
      <p className="health" role="status">
        {health === null ? 'Connecting…' : health === 'unavailable' ? 'Could not check service status' : <>
          <strong>{health.mode === 'passages' ? 'Passage retrieval · no LLM' : `${health.mode} · local model`}</strong>
          <span>{health.method.toUpperCase()} · {health.chunks} indexed chunks</span>
        </>}
      </p>
    </header>
    <div className="workspace">
      <section className="chat" aria-labelledby="chat-heading">
        <div className="chat-header">
          <h2 id="chat-heading">Questions</h2>
          <p>Each question runs independently.</p>
        </div>
        {turns.length === 0 ? <div className="examples">
          <p className="eyebrow">Try a sample query</p>
          <ul>{prompts.map(prompt => <li key={prompt}>
            <button type="button" onClick={() => { setQuestion(prompt); questionInput.current?.focus() }}>
              {prompt}<span aria-hidden="true">↗</span>
            </button>
          </li>)}</ul>
        </div> : <ol className="turns" ref={turnList} aria-label="Question history">
          {turns.map(turn => <li className="turn" key={turn.id}>
            <div className="question"><span className="eyebrow">Question {turn.id}</span><p>{turn.question}</p></div>
            {turn.state === 'pending' && <p role="status" className="pending">Searching the index…</p>}
            {turn.state === 'error' && <div className="error">
              <p role="alert">{turn.message}</p>
              <button type="button" className="text-button" disabled={busy} onClick={() => void run(turn.question, turn.id)}>Retry</button>
            </div>}
            {turn.state === 'done' && <Result data={turn.result}
              onSelect={(chunkId, citation) => openSource({ turn: turn.id, chunkId, citation })} />}
          </li>)}
        </ol>}
        <form className="composer" onSubmit={submit}>
          <label htmlFor="question">Question</label>
          <textarea id="question" ref={questionInput} rows={2} maxLength={MAX_QUESTION} required
            placeholder="Ask about the indexed documents…" value={question}
            onChange={event => setQuestion(event.target.value)} />
          <div className="composer-footer">
            <span>Don’t enter sensitive information.</span>
            <button type="submit" disabled={busy || !question.trim()}>Ask</button>
          </div>
        </form>
      </section>
      <div className="desktop-inspector"><Inspector {...inspectorProps} /></div>
    </div>
    <dialog ref={inspector} className="mobile-inspector" aria-label="Evidence inspector"
      onClose={() => { setMobileOpen(false); setSelection(null) }}>
      {mobileOpen && selection && <Inspector {...inspectorProps} />}
    </dialog>
    <footer>Retrieved passages show what matched. Model citations show source text, not a guarantee that the answer is correct.</footer>
  </main>
}
