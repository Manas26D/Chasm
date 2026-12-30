import type { Num, RiskLevel } from '../api/types';
import { ScoreRing } from './charts/charts';
import { RiskBadge } from './ui/primitives';

/** Headline scores as rings plus the privacy risk level; one row on wide screens, a 2×2 grid on phones. */
export function ScoreSummary({ fidelity, coverage, utility, privacy, captions }: {
  fidelity: Num; coverage: Num; utility: Num; privacy: RiskLevel | null;
  captions?: { fidelity?: string; coverage?: string; utility?: string };
}) {
  return (
    <div className="grid shrink-0 grid-cols-2 justify-items-center gap-x-6 gap-y-4 sm:grid-cols-4">
      <ScoreRing size={92} value={fidelity} label="Fidelity" caption={captions?.fidelity ?? 'out of 100'} />
      <ScoreRing size={92} value={coverage} label="Coverage" caption={captions?.coverage ?? 'out of 100'} />
      <ScoreRing size={92} value={utility} label="ML utility" caption={captions?.utility ?? 'TSTR vs TRTR'} />
      <div className="flex flex-col items-center gap-1.5">
        <div className="grid size-[92px] place-items-center rounded-full border-[9px] border-[var(--surface-2)]">
          <RiskBadge level={privacy} />
        </div>
        <span className="block text-center text-xs font-medium">Privacy risk</span>
        <span className="-mt-1.5 block text-[11px] text-[var(--text-muted)]">indicator</span>
      </div>
    </div>
  );
}
