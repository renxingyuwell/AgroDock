'use client';

import React, { createContext, useContext, useEffect, useState, useCallback } from 'react';

export type AgroLang = 'zh' | 'en';

interface I18nContextValue {
  lang: AgroLang;
  isEn: boolean;
  setLang: (next: AgroLang) => void;
  toggleLang: () => void;
  pick: <T>(zh: T, en: T) => T;
}

const STORAGE_KEY = 'agrodock_lang';

const I18nContext = createContext<I18nContextValue>({
  lang: 'zh',
  isEn: false,
  setLang: () => {},
  toggleLang: () => {},
  pick: (zh) => zh,
});

export function I18nProvider({ children }: { children: React.ReactNode }) {
  const [lang, setLangState] = useState<AgroLang>('zh');

  useEffect(() => {
    let resolved: AgroLang = 'zh';
    try {
      const qLang = new URLSearchParams(window.location.search).get('lang');
      if (qLang === 'en' || qLang === 'zh') {
        resolved = qLang;
        window.localStorage.setItem(STORAGE_KEY, qLang);
      } else {
        const saved = window.localStorage.getItem(STORAGE_KEY);
        if (saved === 'en' || saved === 'zh') {
          resolved = saved;
        } else if (typeof navigator !== 'undefined' && !navigator.language.toLowerCase().startsWith('zh')) {
          resolved = 'en';
        }
      }
    } catch {
      resolved = 'zh';
    }
    setLangState(resolved);
    if (typeof document !== 'undefined') {
      document.documentElement.lang = resolved === 'en' ? 'en' : 'zh-CN';
    }
  }, []);

  const setLang = useCallback((next: AgroLang) => {
    setLangState(next);
    try {
      window.localStorage.setItem(STORAGE_KEY, next);
    } catch {
      /* ignore storage errors */
    }
    if (typeof document !== 'undefined') {
      document.documentElement.lang = next === 'en' ? 'en' : 'zh-CN';
    }
  }, []);

  const toggleLang = useCallback(() => {
    setLangState((prev) => {
      const next: AgroLang = prev === 'zh' ? 'en' : 'zh';
      try {
        window.localStorage.setItem(STORAGE_KEY, next);
      } catch {
        /* ignore storage errors */
      }
      if (typeof document !== 'undefined') {
        document.documentElement.lang = next === 'en' ? 'en' : 'zh-CN';
      }
      return next;
    });
  }, []);

  const pick = useCallback(<T,>(zh: T, en: T): T => (lang === 'en' ? en : zh), [lang]);

  return (
    <I18nContext.Provider value={{ lang, isEn: lang === 'en', setLang, toggleLang, pick }}>
      {children}
    </I18nContext.Provider>
  );
}

export function useI18n(): I18nContextValue {
  return useContext(I18nContext);
}
