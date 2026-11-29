import { useEffect, useState } from 'react'
import { Chart as ChartJS, registerables } from 'chart.js'
import { get } from './api'
import RegionSelector from './components/RegionSelector'
import Dashboard from './pages/Dashboard'
import ModelComparison from './pages/ModelComparison'
import Forecast from './pages/Forecast'
import './App.css'

ChartJS.register(...registerables)

const pages = [
  { name: 'Dashboard', endpoint: 'history', View: Dashboard },
  { name: 'Model Comparison', endpoint: 'models', View: ModelComparison },
  { name: 'Future Forecast', endpoint: 'forecast', View: Forecast },
]

export default function App() {
  const [regions, setRegions] = useState([])
  const [region, setRegion] = useState('India')
  const [tab, setTab] = useState(0)
  const [state, setState] = useState(null)
  const [regionError, setRegionError] = useState('')
  const { View, endpoint } = pages[tab]
  const key = `${endpoint}/${region}`

  useEffect(() => {
    const request = new AbortController()
    get('regions', request.signal)
      .then(setRegions)
      .catch(error => {
        if (!request.signal.aborted) setRegionError(error.message)
      })
    return () => request.abort()
  }, [])

  useEffect(() => {
    const request = new AbortController()
    Promise.all([
      get(endpoint === 'forecast' ? `${key}?from_today=true` : key, request.signal),
      endpoint !== 'forecast' ? get(`analysis/${region}`, request.signal) : null,
    ])
      .then(([data, analysis]) => {
        if (!request.signal.aborted) setState({ key, data, analysis })
      })
      .catch(error => {
        if (!request.signal.aborted) setState({ key, error: error.message })
      })
    return () => request.abort()
  }, [key, endpoint, region])

  return (
    <>
      <header>
        <div className="brand">
          Terra<span>Watt</span>
          <small className="academic-tag">Time Series Analysis</small>
        </div>
        <nav aria-label="Project pages">
          {pages.map(({ name }, index) => (
            <button
              key={name}
              aria-current={tab === index ? 'page' : undefined}
              onClick={() => setTab(index)}
            >
              {name}
            </button>
          ))}
        </nav>
      </header>

      <main>
        <div className="page-heading">
          <div>
            <p className="topic">INDIAN MULTI-REGION ELECTRICITY DEMAND</p>
            <h1>{pages[tab].name}</h1>
          </div>
          <RegionSelector
            regions={regions}
            selectedRegion={region}
            onSelectRegion={setRegion}
            disabled={!regions.length}
          />
        </div>

        {regionError && <p className="error" role="alert">{regionError}</p>}
        {state?.key !== key ? (
          <p role="status" className="loading-state">Loading data for {region}…</p>
        ) : state.error ? (
          <p className="error" role="alert">{state.error}</p>
        ) : (
          <View key={key} data={state.data} analysis={state.analysis} />
        )}
      </main>
    </>
  )
}
