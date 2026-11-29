import { useState } from 'react'
import { Bar } from 'react-chartjs-2'
import ForecastChart from '../components/ForecastChart'
import MetricsTable from '../components/MetricsTable'
import EvaluationTimeline from '../components/EvaluationTimeline'
import { format } from '../format'

export default function ModelComparison({ data, analysis }) {
  const [split, setSplit] = useState('validation')
  const [metric, setMetric] = useState('rmse')
  const [model, setModel] = useState(data.selected?.selected_model || '')
  const [chosenOrigin, setChosenOrigin] = useState('')

  const rows = data.ranking
  const winner = rows.find(row => row.model === data.selected?.selected_model)
  const baseline = rows.find(row => row.model === 'Seasonal naive')
  const points = data.predictions.filter(row => row.model === model && row.split === split)
  const origins = [...new Set(points.map(row => row.forecast_origin))].sort()
  const origin = origins.includes(chosenOrigin) ? chosenOrigin : origins.at(-1)
  const week = points.filter(row => row.forecast_origin === origin)
  const volatility = Object.entries(data.volatility || {})

  return (
    <>
      <section className="winner-banner">
        <div>
          <span className="badge">Best Model for {data.region}</span>
          <h2>{data.selected?.selected_model || 'Unavailable'}</h2>
          <p>
            Automatically selected using strictly validation RMSE ({format(data.selected?.validation_score)} MU)
            with MAE tie-breaking. Untouched test score: {format(data.selected?.final_test_score)} MU.
          </p>
        </div>
      </section>

      <EvaluationTimeline dataset={analysis?.dataset} predictions={data.predictions} />

      <section className="card">
        <h2>Selected model vs. seasonal naive</h2>
        <p>Seasonal naive repeats the last observed week. Positive improvement means lower RMSE.</p>
        <div className="table-wrap"><table>
          <thead><tr><th>Period</th><th>Selected RMSE (MU)</th><th>Baseline RMSE (MU)</th><th>Improvement</th></tr></thead>
          <tbody>{['validation', 'test'].map(period => {
            const selectedError = winner?.[`${period}_rmse`]
            const baselineError = baseline?.[`${period}_rmse`]
            const improvement = Number.isFinite(selectedError) && baselineError > 0
              ? `${format(100 * (1 - selectedError / baselineError))}%` : '—'
            return <tr key={period}>
              <th scope="row">{period === 'validation' ? 'Validation' : 'Held-out test'}</th>
              <td>{format(selectedError)}</td><td>{format(baselineError)}</td><td>{improvement}</td>
            </tr>
          })}</tbody>
        </table></div>
      </section>

      <section className="card">
        <div className="section-header">
          <h2>Forecast Model Performance Comparison</h2>
          <div className="controls">
            <label>
              Period
              <select value={split} onChange={event => {
                setSplit(event.target.value)
                setChosenOrigin('')
              }}>
                <option value="validation">Validation (Selection)</option>
                <option value="test">Test (Held-Out Final)</option>
              </select>
            </label>
            <label>
              Metric
              <select value={metric} onChange={event => setMetric(event.target.value)}>
                <option value="rmse">RMSE (MU)</option>
                <option value="mae">MAE (MU)</option>
                <option value="mape">MAPE (%)</option>
              </select>
            </label>
          </div>
        </div>

        <div className="chart" style={{ height: '280px', marginTop: '1rem' }}>
          <Bar
            data={{
              labels: rows.map(r => r.model),
              datasets: [
                {
                  label: `${metric.toUpperCase()} (${metric === 'mape' ? '%' : 'MU'})`,
                  data: rows.map(r => r[`${split}_${metric}`]),
                  backgroundColor: rows.map(r =>
                    r.model === data.selected?.selected_model ? '#0284c7' : '#0d9488'
                  ),
                },
              ],
            }}
            options={{
              responsive: true,
              animation: false,
              maintainAspectRatio: false,
              plugins: {
                legend: { display: false },
                tooltip: {
                  callbacks: {
                    label: ctx => `${ctx.dataset.label}: ${format(ctx.raw)}`,
                  },
                },
              },
              scales: {
                y: {
                  beginAtZero: true,
                  title: {
                    display: true,
                    text: metric === 'mape' ? 'Percentage (%)' : 'Error in MU',
                  },
                },
              },
            }}
          />
        </div>

        <MetricsTable rows={rows} selectedModel={data.selected?.selected_model} />

        {data.unavailable && data.unavailable.length > 0 && (
          <details className="notice-box">
            <summary>Ineligible or Excluded Models ({data.unavailable.length})</summary>
            <ul>
              {data.unavailable.map(row => (
                <li key={row.model}>
                  <strong>{row.model}:</strong> {row.status} {row.message ? `— ${row.message}` : ''}
                </li>
              ))}
            </ul>
          </details>
        )}
      </section>

      <section className="card">
        <div className="section-header">
          <h2>Actual vs. Predicted Trajectories (7-Day Rolling Origin)</h2>
          <div className="controls"><label>
            Inspect Model
            <select value={model} onChange={event => setModel(event.target.value)}>
              {rows.map(r => (
                <option key={r.model} value={r.model}>
                  {r.model} {r.model === data.selected?.selected_model ? '★ (Best)' : ''}
                </option>
              ))}
            </select>
          </label>
          {origins.length > 0 && <label>
            Forecast origin
            <select value={origin} onChange={event => setChosenOrigin(event.target.value)}>
              {origins.map(date => <option key={date}>{date}</option>)}
            </select>
          </label>}</div>
        </div>

        {week.length ? (
          <ForecastChart
              labels={week.map(row => row.prediction_date)}
              series={[
                { name: 'Observed Actual Demand', points: week.map(row => row.actual) },
                { name: `${model} Forecast`, points: week.map(row => row.predicted) },
              ]}
          />
        ) : (
          <p>No predictions recorded for the selected model and period.</p>
        )}
      </section>

      <section className="card">
        <h2>Conditional Volatility Analysis (ARCH / GARCH)</h2>
        <p className="subtitle">
          Estimated 7-day conditional standard deviation of daily demand changes ($\sigma_t$ in MU).
          Reported separately from point-demand forecasts as volatility measures risk/variance.
        </p>
        <ForecastChart
          labels={Array.from({ length: 7 }, (_, i) => `Day +${i + 1}`)}
          series={volatility
            .filter(([, r]) => r.status === 'ok')
            .map(([name, r]) => ({
              name: `${name}(1) Conditional Std Dev`,
              points: r.conditional_std_mu,
            }))}
        />
        {volatility
          .filter(([, r]) => r.status !== 'ok')
          .map(([name, r]) => (
            <p key={name} className="error">
              {name}: {r.message || 'Execution error'}
            </p>
          ))}
      </section>
    </>
  )
}
