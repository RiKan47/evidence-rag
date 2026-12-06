import { useCallback, useEffect, useId, useRef, useState, type FormEvent } from 'react'
import { ask, CORPUS_URL, getCorpus, getHealth, MAX_QUESTION, type Answer, type Citation, type CorpusDocument, type Evidence, type Health } from './api'

const prompts = [
  'Which database stores Atlas inventory and receipts?',
  'How long do Beacon cache entries live?',
  'What updates can Cedar lose after a crash?',
]

type Turn = { id: number; question: string; example: boolean } & (
  | { state: 'pending' }
  | { state: 'done'; result: Answer }
  | { state: 'error'; message: string }
)

type Selection = { turn: number; chunkId: string; citation?: Citation }

function CorpusBrowser() {
  const regionId = useId()
  const [open, setOpen] = useState(false)
  const [documents, setDocuments] = useState<CorpusDocument[] | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(false)

  async function load() {
    setLoading(true)
    setError(false)
    try {
      setDocuments(await getCorpus())
    } catch {
      setError(true)
    } finally {
      setLoading(false)
    }
  }

  return <div className="corpus">
    <button type="button" className="text-button" aria-expanded={open} aria-controls={regionId}
      onClick={() => { setOpen(!open); if (!open && !documents && !loading) void load() }}>
      {open ? 'Hide the demo corpus' : 'Browse the demo corpus'}
    </button>
    <section id={regionId} aria-label="Demo corpus" hidden={!open}>
      <p>These fictional notes are the full searchable collection for this demo.</p>
      <a href={CORPUS_URL} download="evidence-rag-demo-corpus.json">Download JSON</a>
      {loading && <p role="status">Loading the corpus…</p>}
      {error && <><p role="alert">Could not load the corpus.</p>
        <button type="button" className="text-button" onClick={() => void load()}>Retry</button></>}
      {documents && <ul>{documents.map(doc => <li key={doc.id}>
        <h3>{doc.id}</h3><p className="passage">{doc.text}</p>
      </li>)}</ul>}
    </section>
  </div>
}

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

  const run = useCallback(async (question: string, example = false, retryId?: number) => {
    if (inFlight.current) return
    inFlight.current = true
    setBusy(true)
    const id = retryId ?? nextId.current++
    const turn = { id, question, example }
    const pending: Turn = { ...turn, state: 'pending' }
    setTurns(previous => retryId
      ? previous.map(turn => turn.id === id ? pending : turn)
      : [...previous, pending])
    try {
      const result = await ask(question)
      setTurns(previous => previous.map(item => item.id === id ? { ...turn, state: 'done', result } : item))
      const first = result.evidence[0]
      if (example && first) setSelection({ turn: id, chunkId: first.id })
    } catch (error) {
      const message = error instanceof Error ? error.message : 'Request failed. Try again.'
      setTurns(previous => previous.map(item => item.id === id ? { ...turn, state: 'error', message } : item))
    } finally {
      inFlight.current = false
      setBusy(false)
    }
  }, [])

  useEffect(() => {
    const controller = new AbortController()
    const signal = AbortSignal.any([controller.signal, AbortSignal.timeout(10_000)])
    getHealth(signal).then(info => {
      if (controller.signal.aborted) return
      setHealth(info)
      if (info.demo_corpus && nextId.current === 1) void run(prompts[0], true)
    }).catch(() => {
      if (!controller.signal.aborted) setHealth('unavailable')
    })
    return () => controller.abort()
  }, [run])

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
  const demoCorpus = health !== null && health !== 'unavailable' && health.demo_corpus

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
          <span>{health.documents} {demoCorpus ? 'sample ' : ''}{health.documents === 1 ? 'document' : 'documents'} · {health.chunks} indexed {health.chunks === 1 ? 'chunk' : 'chunks'}</span>
        </>}
      </p>
    </header>
    {demoCorpus && <CorpusBrowser />}
    <div className="workspace">
      <section className="chat" aria-labelledby="chat-heading">
        <div className="chat-header">
          <h2 id="chat-heading">Questions</h2>
          <p>{demoCorpus ? 'Search fictional engineering notes. No upload or setup needed.' : 'Each question runs independently.'}</p>
        </div>
        {turns.length > 0 && <ol className="turns" ref={turnList} aria-label="Question history">
          {turns.map(turn => <li className="turn" key={turn.id}>
            <div className="question"><span className="eyebrow">{turn.example ? 'Sample question' : `Question ${turn.id}`}</span><p>{turn.question}</p></div>
            {turn.state === 'pending' && <p role="status" className="pending">Searching the index…</p>}
            {turn.state === 'error' && <div className="error">
              <p role="alert">{turn.message}</p>
              <button type="button" className="text-button" disabled={busy} onClick={() => void run(turn.question, turn.example, turn.id)}>Retry</button>
            </div>}
            {turn.state === 'done' && <Result data={turn.result}
              onSelect={(chunkId, citation) => openSource({ turn: turn.id, chunkId, citation })} />}
            {turn.example && selection?.turn === turn.id && !mobileOpen && <div className="inline-inspector">
              <Inspector {...inspectorProps} />
            </div>}
          </li>)}
        </ol>}
        <div className="examples">
          <p className="eyebrow">Run a sample question</p>
          <ul>{prompts.map(prompt => <li key={prompt}>
            <button type="button" disabled={busy} onClick={() => void run(prompt, true)}>
              {prompt}<span aria-hidden="true">↗</span>
            </button>
          </li>)}</ul>
        </div>
        <form className="composer" onSubmit={submit}>
          <label htmlFor="question">Question</label>
          <textarea id="question" ref={questionInput} rows={2} maxLength={MAX_QUESTION} required
            placeholder="Ask about the indexed documents…" value={question} aria-describedby="composer-shortcuts"
            onKeyDown={event => {
              if (event.key !== 'Enter' || event.shiftKey || event.altKey ||
                  event.nativeEvent.isComposing || event.nativeEvent.keyCode === 229) return
              event.preventDefault()
              if (!event.repeat) event.currentTarget.form?.requestSubmit()
            }}
            onChange={event => setQuestion(event.target.value)} />
          <div className="composer-footer">
            <div>
              <p id="composer-shortcuts">Enter to ask · Shift+Enter for a new line</p>
              <p>Don’t enter sensitive information.</p>
            </div>
            <button type="submit" title="Ask (Enter, Ctrl+Enter, or ⌘+Enter)" disabled={busy || !question.trim()}>Ask</button>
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
