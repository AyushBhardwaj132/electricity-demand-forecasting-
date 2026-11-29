export default function RegionSelector({ regions, selectedRegion, onSelectRegion, disabled = false }) {
  return (
    <div className="region-selector-control">
      <label htmlFor="geography-select">Geography</label>
      <select
        id="geography-select"
        value={selectedRegion}
        onChange={event => onSelectRegion(event.target.value)}
        disabled={disabled || !regions.length}
      >
        {regions.map(({ id, name }) => (
          <option key={id} value={id}>
            {name}
          </option>
        ))}
      </select>
    </div>
  )
}
