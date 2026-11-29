import { Line } from 'react-chartjs-2'

export default function ForecastChart({ labels, series, units = 'MU' }) {
  return <div className="chart">
    <Line data={{ labels, datasets: series.map(({ name, points }, index) => ({
      label: name, data: points, borderColor: index ? '#0f766e' : '#2454a4',
      pointRadius: labels.length <= 35 ? 2 : 0, borderWidth: 2,
    })) }} options={{
      animation: false, maintainAspectRatio: false,
      scales: { x: { ticks: { maxTicksLimit: 10 } }, y: { title: { display: true, text: units } } },
    }} />
  </div>
}

