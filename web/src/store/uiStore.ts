import { create } from 'zustand'

export type BlockFilter = 'all' | 'needs_review' | 'pending' | 'verified'
export type Locale = 'zh' | 'en'

interface UiState {
  apiToken: string
  locale: Locale
  blockFilter: BlockFilter
  selectedBlockId: string | null
  setApiToken: (token: string) => void
  setLocale: (locale: Locale) => void
  setBlockFilter: (filter: BlockFilter) => void
  setSelectedBlockId: (blockId: string | null) => void
}

const TOKEN_KEY = 'ubt_api_token'
const LOCALE_KEY = 'ubt_locale'

function readStored(key: string, fallback: string): string {
  try {
    return window.sessionStorage.getItem(key) ?? fallback
  } catch {
    return fallback
  }
}

export const useUiStore = create<UiState>((set) => ({
  apiToken: readStored(TOKEN_KEY, ''),
  locale: (readStored(LOCALE_KEY, 'zh') === 'en' ? 'en' : 'zh') as Locale,
  blockFilter: 'all',
  selectedBlockId: null,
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
  setLocale: (locale) => {
    try {
      window.sessionStorage.setItem(LOCALE_KEY, locale)
    } catch {
      // ignore storage errors
    }
    set({ locale })
  },
  setBlockFilter: (blockFilter) => set({ blockFilter }),
  setSelectedBlockId: (selectedBlockId) => set({ selectedBlockId }),
}))
