import { useMemo, useState } from 'react'
import './App.css'

function App() {
  const [goal, setGoal] = useState(
    'Create a weekly newsletter on latest AI agent news and send it to our subscribers.',
  )
  const [provider, setProvider] = useState('openrouter')
  const [model, setModel] = useState('meta-llama/llama-3.2-3b-instruct:free')
  const [providerKey, setProviderKey] = useState('')
  const [tavilyKey, setTavilyKey] = useState('')
  const [humanInLoop, setHumanInLoop] = useState(false)
  const [status, setStatus] = useState('idle')

  const isReady = useMemo(() => {
    return Boolean(goal.trim() && providerKey.trim() && tavilyKey.trim())
  }, [goal, providerKey, tavilyKey])

  const handleSubmit = (event) => {
    event.preventDefault()
    if (!isReady) return
    setStatus('running')

    // Placeholder for backend integration.
    window.setTimeout(() => setStatus('completed'), 1000)
  }

  return (
    <main className="app">
      <section className="card">
        <div className="header">
          <h1>Newsletter Agent</h1>
          <p>Simple React frontend for provider/model/key inputs.</p>
        </div>

        <form className="form" onSubmit={handleSubmit}>
          <label>
            Goal
            <textarea value={goal} onChange={(e) => setGoal(e.target.value)} rows={4} />
          </label>

          <div className="grid">
            <label>
              Provider
              <select value={provider} onChange={(e) => setProvider(e.target.value)}>
                <option value="openrouter">OpenRouter</option>
                <option value="gemini">Gemini</option>
                <option value="claude">Claude</option>
              </select>
            </label>
            <label>
              Model
              <input value={model} onChange={(e) => setModel(e.target.value)} />
            </label>
          </div>

          <label>
            {provider} API key
            <input
              type="password"
              value={providerKey}
              onChange={(e) => setProviderKey(e.target.value)}
            />
          </label>

          <label>
            Tavily API key
            <input
              type="password"
              value={tavilyKey}
              onChange={(e) => setTavilyKey(e.target.value)}
            />
          </label>

          <label className="checkbox">
            <input
              type="checkbox"
              checked={humanInLoop}
              onChange={(e) => setHumanInLoop(e.target.checked)}
            />
            Human-in-the-loop mode
          </label>

          <button type="submit" disabled={!isReady || status === 'running'}>
            {status === 'running' ? 'Running...' : 'Run Newsletter Agent'}
          </button>
        </form>

        <div className="preview">
          <h2>Run status</h2>
          <p>
            <strong>{status}</strong>
          </p>
          <p>
            Provider: <strong>{provider}</strong>
          </p>
          <p>
            Model: <strong>{model}</strong>
          </p>
          <p>
            Mode: <strong>{humanInLoop ? 'Human-in-the-loop' : 'Fully autonomous'}</strong>
          </p>
        </div>
      </section>
    </main>
  )
}

export default App
