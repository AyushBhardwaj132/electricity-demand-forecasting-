import { format } from '../format'

export default function MetricsTable({ rows, selectedModel }) {
  if (!rows || rows.length === 0) {
    return <p>No model evaluation metrics available.</p>
  }

  return (
    <div className="table-wrap">
      <table>
        <caption>Validation ranking and held-out test errors (sorted by validation RMSE, MAE tie-breaker)</caption>
        <thead>
          <tr>
            <th scope="col">Rank</th>
            <th scope="col">Model</th>
            <th scope="col">Validation MAE (MU)</th>
            <th scope="col">Validation RMSE (MU)</th>
            <th scope="col">Validation MAPE (%)</th>
            <th scope="col">Test MAE (MU)</th>
            <th scope="col">Test RMSE (MU)</th>
            <th scope="col">Test MAPE (%)</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row, idx) => {
            const isWinner = row.model === selectedModel
            return (
              <tr key={row.model} className={isWinner ? 'winner-row' : ''}>
                <td>{idx + 1}</td>
                <th scope="row">
                  {row.model} {isWinner && <span className="winner-pill">Best</span>}
                </th>
                <td>{format(row.validation_mae)}</td>
                <td><strong>{format(row.validation_rmse)}</strong></td>
                <td>{format(row.validation_mape)}</td>
                <td>{format(row.test_mae)}</td>
                <td>{format(row.test_rmse)}</td>
                <td>{format(row.test_mape)}</td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}
