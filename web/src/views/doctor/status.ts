export type DoctorTone = 'ok' | 'warn' | 'fail' | 'skip'

export function toneForStatus(status: string): DoctorTone {
  const norm = status.trim().toUpperCase()
  if (norm === 'FAIL') return 'fail'
  if (norm === 'WARN') return 'warn'
  if (norm === 'SKIP') return 'skip'
  return 'ok'
}
