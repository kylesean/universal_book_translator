export type Language = 'en' | 'zh'

export interface TranslationKeys {
  common: {
    cancel: string
    close: string
    compilerConsole: string
    consoleSubtitle: string
    dismiss: string
    doesNotMatch: string
    interfaceLanguage: string
    remoteImageBlocked: string
    serviceConnected: string
    serviceUnavailable: string
    themeDark: string
    themeLight: string
    typeToConfirm: string
  }
  doctor: {
    auth: {
      checking: string
      failed: string
      keyLabel: string
      keyPlaceholder: string
      signIn: string
      signOut: string
      subtitle: string
      title: string
    }
  }
  mission: {
    noActiveJobTitle: string
  }
  nav: {
    currentJob: string
    languageAssets: string
    missionControl: string
    newJob: string
    operatorControl: string
    qualityGate: string
    reviewWorkbench: string
    searchCommands: string
    systemDoctor: string
    toggleNavigation: string
    workbenches: string
  }
  palette: {
    categoryPreferences: string
    cmdAssetsDesc: string
    cmdCurrentJobDesc: string
    cmdDarkThemeDesc: string
    cmdDoctorDesc: string
    cmdLanguageDesc: string
    cmdLightThemeDesc: string
    cmdMissionControlDesc: string
    cmdNewJobDesc: string
    cmdQualityDesc: string
    cmdReviewDesc: string
    execute: string
    footerBrand: string
    navigate: string
    noMatch: string
    placeholder: string
    title: string
  }
  quality: {
    downloadAction: string
    jobIdCopied: string
    pillarStatusPass: string
    pillarStatusWarn: string
    previewAction: string
    previewClose: string
    previewDownloadInstead: string
    previewLoading: string
  }
  review: {
    anchorBadgeFormula: string
    anchorBadgeNote: string
    anchorBadgeObject: string
    anchorInsertTag: string
    anchorMissingWarning: string
    anchorUnpairedWarning: string
  }
  wizard: {
    startCompile: string
    stepDelivery: string
    stepFile: string
    subtitle: string
    targetLang: string
    title: string
  }
  errorBoundary: {
    title: string
    retry: string
  }
}

export type TranslationDictionary = TranslationKeys
