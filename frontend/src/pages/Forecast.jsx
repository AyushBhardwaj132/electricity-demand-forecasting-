import ForecastChart from '../components/ForecastChart'
import { format } from '../format'

export default function Forecast({ data }) {
  const { selected, forecast, unit = 'MU', region, as_of: asOf } = data
  const origin = forecast[0].forecast_origin
  const csv = [
    ['region', 'model', 'forecast_origin', 'prediction_date', 'predicted_demand', 'unit'],
    ...forecast.map(row => [region, row.model, row.forecast_origin, row.prediction_date, row.predicted, unit]),
  ].map(row => row.map(value => `"${String(value).replaceAll('"', '""')}"`).join(',')).join('\r\n')

  return (
    <>
      <div className="stats">
        <section className="stat-card">
          <span>Winning Model</span>
          <strong style={{ color: '#0284c7' }}>{selected.selected_model}</strong>
        </section>
        <section className="stat-card">
          <span>Validation RMSE</span>
          <strong>{format(selected.validation_score)} <small>{unit}</small></strong>
        </section>
        <section className="stat-card">
          <span>Held-Out Test RMSE</span>
          <strong>{format(selected.final_test_score)} <small>{unit}</small></strong>
        </section>
        <section className="stat-card">
          <span>Forecast Horizon</span>
          <strong>{forecast.length} <small>Days</small></strong>
        </section>
      </div>

      <section className="card">
        <div className="section-header">
          <div>
            <h2>Next 7-Day Electricity Demand Prediction</h2>
            <p className="subtitle">
              Tomorrow through the next seven calendar days in India. Last observation used: <code>{origin}</code>.
            </p>
            {asOf > origin && <p className="subtitle">
              The model projects across the gap in observations through {asOf} before the displayed week.
              The listed errors apply to seven-day forecasts starting immediately after an observation.
            </p>}
          </div>
          <a className="forecast-download" download={`terrawatt-${region}-${forecast[0]?.forecast_origin}.csv`}
            href={`data:text/csv;charset=utf-8,${encodeURIComponent(csv)}`}>Download forecast CSV</a>
        </div>

        <ForecastChart
          labels={forecast.map(row => row.prediction_date)}
          series={[{
            name: `${region} Predicted Demand (${selected.selected_model})`,
            points: forecast.map(row => row.predicted),
          }]}
        />

        <div className="table-wrap" style={{ marginTop: '1.5rem' }}>
          <table>
            <caption>Day-by-Day Forecast Schedule ({unit})</caption>
            <thead>
              <tr>
                <th scope="col">Step</th>
                <th scope="col">Forecast Target Date</th>
                <th scope="col">Predicted Demand ({unit})</th>
                <th scope="col">Model Selected</th>
              </tr>
            </thead>
            <tbody>
              {forecast.map((row, idx) => (
                <tr key={row.prediction_date}>
                  <td>Day +{idx + 1}</td>
                  <td><strong>{row.prediction_date}</strong></td>
                  <td><strong>{format(row.predicted)}</strong></td>
                  <td>{row.model}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="card">
        <h2>Model Selection & Academic Integrity Note</h2>
        <p>
          In accordance with time-series evaluation standards, the winning algorithm for each region was selected{' '}
          <strong>solely based on chronological validation RMSE</strong> (with validation MAE as tie-breaker).{' '}
          The final test set was held out and never used for model selection or tuning. The winning configuration was then{' '}
          refit on the complete historical series to predict the upcoming seven days.
        </p>
      </section>
    </>
  )
}
