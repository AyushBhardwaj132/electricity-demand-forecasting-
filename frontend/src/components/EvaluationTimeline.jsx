const day = 86_400_000
const previousDay = date => new Date(Date.parse(date) - day).toISOString().slice(0, 10)

export default function EvaluationTimeline({ dataset, predictions }) {
  const periods = ['validation', 'test'].map(split => {
    const windows = new Map()
    for (const row of predictions) {
      if (row.split !== split || row.model !== 'Seasonal naive') continue
      const dates = windows.get(row.forecast_origin) ?? []
      dates.push(row.prediction_date)
      windows.set(row.forecast_origin, dates)
    }
    return [...windows.values()].map(dates => dates.sort()).sort((a, b) => a[0].localeCompare(b[0]))
  })
  const [validation, test] = periods
  if (!dataset || !validation.length || !test.length) return null

  const timeline = [
    ['Training', dataset.model_start, previousDay(validation[0][0]), []],
    ['Validation', validation[0][0], previousDay(test[0][0]), validation],
    ['Test', test[0][0], dataset.model_end, test],
  ]

  return <section className="card">
    <h2>Evaluation timeline</h2>
    <p>At each forecast origin, models train on the observations available up to that day.</p>
    <ol className="evaluation-timeline">
      {timeline.map(([label, start, end, weeks]) => <li key={label}>
        <h3>{label}</h3>
        <p>{start} to {end}</p>
        <p>{(Date.parse(end) - Date.parse(start)) / day + 1} days in the period</p>
        {weeks.length > 0 && <details>
          <summary>{weeks.length} scored weeks · {weeks.flat().length} days</summary>
          <ul>{weeks.map(dates => <li key={dates[0]}>{dates[0]} to {dates.at(-1)}</li>)}</ul>
        </details>}
      </li>)}
    </ol>
  </section>
}
