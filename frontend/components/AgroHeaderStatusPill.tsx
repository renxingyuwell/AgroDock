'use client';

import React, { useEffect, useState } from 'react';
import { Cpu } from 'lucide-react';
import { getAgroProfiles, type AgroProfilesResponse } from '@/lib/api';
import { useI18n } from '@/lib/i18n';

export default function AgroHeaderStatusPill() {
  const [profiles, setProfiles] = useState<AgroProfilesResponse | null>(null);
  const { isEn, pick } = useI18n();

  useEffect(() => {
    let active = true;
    getAgroProfiles()
      .then((res) => {
        if (active) setProfiles(res);
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, []);

  if (!profiles) {
    return (
      <span className="inline-flex items-center gap-1.5 text-slate-600">
        <Cpu className="w-3.5 h-3.5 text-emerald-600" />
        <span>{pick('独立开源版 v1.0 · 算力探测中', 'Standalone v1.0 · Detecting hardware')}</span>
      </span>
    );
  }

  const hw = profiles.hardware;
  const hwTextEn = hw
    ? `${hw.cpu_cores ?? '?'} CPU · ${Math.round(Number(hw.ram_gb || 0))} GB RAM${
        hw.gpu_count && hw.gpu_count > 0 ? ` · ${hw.gpu_count}x GPU (${hw.max_vram_gb ?? '?'} GB)` : ' · CPU-only'
      }`
    : `RAM ${Math.round(Number(profiles.hardware?.ram_gb || 0))} GB`;

  const hwText = isEn
    ? hwTextEn
    : profiles.hardware_summary_zh
      ? profiles.hardware_summary_zh
      : `RAM ${Math.round(Number(profiles.hardware?.ram_gb || 0))} GB`;

  return (
    <span
      className="inline-flex items-center gap-2 text-slate-700"
      title={
        isEn
          ? `Host hardware: ${hwText}; Recommended profile: ${profiles.recommended_name}`
          : `当前主机算力：${hwText}；自适应推荐版本：${profiles.recommended_name}`
      }
    >
      <Cpu className="w-3.5 h-3.5 text-emerald-600 shrink-0" />
      <span className="font-medium text-slate-800">{pick('独立开源版 v1.0', 'Standalone v1.0')}</span>
      <span className="text-slate-300">|</span>
      <span className="text-slate-600 hidden md:inline">{hwText}</span>
      <span className="text-slate-300 hidden md:inline">|</span>
      <span className="px-2 py-0.5 rounded-full bg-emerald-50 text-emerald-700 border border-emerald-200 font-semibold">
        {pick('推荐', 'Recommended')} {profiles.recommended_name}
      </span>
    </span>
  );
}
