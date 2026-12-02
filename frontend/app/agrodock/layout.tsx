'use client';

import Link from 'next/link';
import { usePathname } from 'next/navigation';
import { Activity, BookOpen, Dna, Languages, ShieldAlert } from 'lucide-react';
import { useI18n } from '@/lib/i18n';

export default function AgroDockLayout({ children }: { children: React.ReactNode }) {
  const pathname = usePathname() || '/agrodock';
  const { lang, toggleLang, pick } = useI18n();
  const isDock = pathname === '/' || pathname === '/agrodock';
  const isMut = pathname.startsWith('/agrodock/mutation');
  const isMech = pathname.startsWith('/agrodock/mechanism');
  const isManual = pathname.startsWith('/agrodock/guide') || pathname.startsWith('/agrodock/manual');

  return (
    <div className="min-h-screen bg-gray-50">
      <div className="container mx-auto px-4 py-6 max-w-7xl w-full">
        <header className="mb-6">
          <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <div className="flex items-center select-none">
              <div className="relative group flex-shrink-0">
                <div className="absolute -inset-1 bg-gradient-to-r from-green-500 to-emerald-600 rounded-lg blur-sm opacity-25 group-hover:opacity-45 transition duration-700"></div>
                <div className="relative px-3.5 py-1.5 bg-white rounded-lg border border-emerald-200 shadow-sm leading-none flex items-center">
                  <span className="text-xl sm:text-2xl font-bold tracking-tighter text-gray-900">Agro</span>
                  <span className="text-xl sm:text-2xl font-bold tracking-tighter bg-gradient-to-r from-green-600 to-emerald-600 bg-clip-text text-transparent">
                    Dock
                  </span>
                </div>
              </div>
              <div className="mx-4 h-7 w-[1.5px] bg-gradient-to-b from-transparent via-gray-200 to-transparent"></div>
              <h1 className="text-xl sm:text-2xl font-bold tracking-tight">
                <span className="bg-gradient-to-r from-green-700 to-emerald-600 bg-clip-text text-transparent">
                  {pick('跨模型分子对接与农林靶标互作平台', 'Cross-Model Docking & Agricultural Target Workbench')}
                </span>
              </h1>
            </div>

            <div className="flex flex-wrap items-center gap-2 self-start sm:self-center">
              <button
                type="button"
                data-testid="lang-toggle"
                onClick={toggleLang}
                title={pick('切换为英文界面 (Switch to English)', 'Switch to Simplified Chinese (切换简体中文)')}
                className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg border border-slate-200 bg-white hover:bg-slate-50 text-xs font-bold text-slate-700 shadow-sm transition-colors"
              >
                <Languages className="w-3.5 h-3.5 text-emerald-600" />
                <span className={lang === 'en' ? 'text-emerald-700' : 'text-slate-400'}>EN</span>
                <span className="text-slate-300">/</span>
                <span className={lang === 'zh' ? 'text-emerald-700' : 'text-slate-400'}>中文</span>
              </button>
            </div>
          </div>

          <nav className="mt-4 bg-gray-100/80 backdrop-blur-md p-1 rounded-xl inline-flex flex-wrap gap-1 shadow-inner border border-gray-200/50">
            <Link
              href="/agrodock"
              className={`px-4 py-2 rounded-lg transition-all duration-200 flex items-center gap-2 text-sm ${
                isDock
                  ? 'bg-white shadow-sm text-emerald-700 font-bold'
                  : 'text-gray-600 hover:bg-white/60 hover:text-gray-900'
              }`}
            >
              <Activity className="w-4 h-4" />
              <span>{pick('智能分子对接', 'Molecular Docking')}</span>
            </Link>
            <Link
              href="/agrodock/mutation"
              className={`px-4 py-2 rounded-lg transition-all duration-200 flex items-center gap-2 text-sm ${
                isMut
                  ? 'bg-white shadow-sm text-emerald-700 font-bold'
                  : 'text-gray-600 hover:bg-white/60 hover:text-gray-900'
              }`}
            >
              <Dna className="w-4 h-4" />
              <span>{pick('抗药性突变扫描', 'Resistance Mutation Scan')}</span>
            </Link>
            <Link
              href="/agrodock/mechanism"
              className={`px-4 py-2 rounded-lg transition-all duration-200 flex items-center gap-2 text-sm ${
                isMech
                  ? 'bg-white shadow-sm text-emerald-700 font-bold'
                  : 'text-gray-600 hover:bg-white/60 hover:text-gray-900'
              }`}
            >
              <ShieldAlert className="w-4 h-4" />
              <span>{pick('四大机制审计', '4-Pillar Mechanism Audit')}</span>
            </Link>
            <Link
              href="/agrodock/manual"
              className={`px-4 py-2 rounded-lg transition-all duration-200 flex items-center gap-2 text-sm ${
                isManual
                  ? 'bg-white shadow-sm text-emerald-700 font-bold'
                  : 'text-gray-600 hover:bg-white/60 hover:text-gray-900'
              }`}
            >
              <BookOpen className="w-4 h-4" />
              <span>{pick('使用手册', 'Manual')}</span>
            </Link>
          </nav>
        </header>

        {children}
      </div>
    </div>
  );
}
