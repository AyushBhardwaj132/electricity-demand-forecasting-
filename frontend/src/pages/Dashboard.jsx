import ForecastChart from '../components/ForecastChart'
import { format } from '../format'

const weekdays = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']

export default function Dashboard({ data, analysis }) {
  const monthly = new Map()
  for (const { date, demand } of data.history) {
    const key = date.slice(0, 7)
    const entry = monthly.get(key) || { sum: 0, count: 0 }
    if (demand != null) {
      entry.sum += demand
      entry.count += 1
    }
    monthly.set(key, entry)
  }

  return (
    <>
      <div className="stats">
        {[
          ['Average', analysis.average],
          ['Maximum', analysis.maximum],
          ['Minimum', analysis.minimum],
        ].map(([label, value]) => (
          <section key={label} className="stat-card">
            <span>{label} daily demand</span>
            <strong>{format(value)} <small>MU</small></strong>
          </section>
        ))}
      </div>

      <section className="card">
        <h2>Historical Daily Electricity Demand</h2>
        <p className="subtitle">
          Recorded daily energy met in Million Units (MU) from POSOCO / GRID-INDIA
        </p>
        <ForecastChart
          labels={data.history.map(row => row.date)}
          series={[{ name: 'Observed Energy Met', points: data.history.map(row => row.demand) }]}
        />
      </section>

      <section className="card">
        <h2>Monthly Average Daily Demand Trends</h2>
        <p className="subtitle">Aggregation showing annual demand cycles and seasonal shifts</p>
        <ForecastChart
          labels={[...monthly.keys()]}
          series={[{
            name: 'Monthly Mean Demand',
            points: [...monthly.values()].map(({ sum, count }) => (count ? sum / count : null)),
          }]}
        />
      </section>

      <section className="card">
        <h2>Weekly demand pattern</h2>
        <p className="subtitle">Average weekday effect from the weekly STL seasonal component, in MU.</p>
        <ForecastChart labels={weekdays} series={[{ name: 'Weekly seasonal effect',
          points: analysis.weekly_effect_mu }]} />
      </section>

      <section className="card">
        <h2>Dataset Overview & Stationarity Analysis</h2>
        <div className="analysis-grid">
          <div>
            <h3>Data Coverage</h3>
            <p><strong>Total Observations:</strong> {format(analysis.observations)} days</p>
            <p><strong>Missing Gaps:</strong> {format(analysis.missing_days)} days (preserved as breaks)</p>
            <p><strong>Modeling Period:</strong> {analysis.dataset.model_start} to {analysis.dataset.model_end}</p>
            <p><strong>Weekly STL Trend Variation:</strong> {format(analysis.trend_change_mu)} MU</p>
          </div>
          <div>
            <h3>Statistical Tests</h3>
            <p>
              <strong>ADF Test:</strong> Levels p = {analysis.levels.adf_p.toPrecision(3)} |
              1st Diff p = {analysis.first_difference.adf_p.toPrecision(3)}
            </p>
            <p>
              <strong>KPSS Test:</strong> Levels p = {analysis.levels.kpss_p.toPrecision(3)} |
              1st Diff p = {analysis.first_difference.kpss_p.toPrecision(3)}
            </p>
            <p>
              <strong>Source Provenance:</strong>{' '}
              <a href={analysis.dataset.source} target="_blank" rel="noreferrer">
                POSOCO / GRID-INDIA Public Repository
              </a>
            </p>
          </div>
        </div>
      </section>
    </>
  )
}
