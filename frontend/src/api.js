const base = import.meta.env.VITE_API_URL || ''

export async function get(path, signal) {
  const response = await fetch(`${base}/api/${path}`, { signal })
  if (!response.ok) {
    const body = await response.json().catch(() => ({}))
    throw new Error(body.detail || `Request failed (${response.status})`)
  }
  return response.json()
}
