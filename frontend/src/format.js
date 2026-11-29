export const format = value => value == null ? '—' :
  new Intl.NumberFormat('en-IN', { maximumFractionDigits: 2 }).format(value)


