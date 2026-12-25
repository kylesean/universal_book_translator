import { create } from 'zustand'

export type BlockFilter = 'all' | 'needs_review' | 'pending' | 'verified'

interface UiState {
  apiToken: string
  blockFilter: BlockFilter
  setApiToken: (token: string) => void
  setBlockFilter: (filter: BlockFilter) => void
}

const TOKEN_KEY = 'ubt_api_token'

function readStored(key: string, fallback: string): string {
  try {
    return window.sessionStorage.getItem(key) ?? fallback
  } catch {
    return fallback
  }
}

export const useUiStore = create<UiState>((set) => ({
  apiToken: readStored(TOKEN_KEY, ''),
  blockFilter: 'all',
  setApiToken: (apiToken) => {
    try {
      if (apiToken) {
        window.sessionStorage.setItem(TOKEN_KEY, apiToken)
      } else {
        window.sessionStorage.removeItem(TOKEN_KEY)
      }
    } catch {
      // ignore storage errors in private browsing
    }
    set({ apiToken })
  },
  setBlockFilter: (blockFilter) => set({ blockFilter }),
}))
