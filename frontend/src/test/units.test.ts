import { describe, expect, it } from 'vitest';
import { fmt, pct, score, share } from '../lib/format';
import { validateAnalysisForm, validateFile, validateParams } from '../lib/validation';

const modulesOn = { statistics: true, coverage: true, ml_utility: true, privacy: true, fairness: true };
const validForm = {
  realId: 'r', syntheticId: 's', holdoutId: '', included: 3, modules: modulesOn, target: 'churn', subgroup: 'gender',
  models: ['linear' as const], testSize: 0.25,
};

describe('format', () => {
  it('renders undefined metrics as an em dash, never as zero', () => {
    expect(fmt(null)).toBe('—');
    expect(fmt(undefined)).toBe('—');
    expect(fmt(Number.NaN)).toBe('—');
    expect(share(null)).toBe('—');
    expect(pct(null)).toBe('—');
    expect(score(null)).toBe('—');
  });
  it('formats values', () => {
    expect(fmt(0.123456)).toBe('0.123');
    expect(fmt(0)).toBe('0');
    expect(share(0.1234)).toBe('12.3%');
    expect(pct(4.25, 2)).toBe('4.25%');
    expect(score(83.149)).toBe('83.1');
  });
});

describe('validateFile', () => {
  const file = (name: string, size: number) => new File([new Uint8Array(size)], name);
  it('accepts a non-empty CSV within the limit', () => expect(validateFile(file('data.CSV', 10), 1)).toBeNull());
  it('rejects other extensions', () => expect(validateFile(file('data.xlsx', 10), 1)).toMatch(/only \.csv/i));
  it('rejects empty files', () => expect(validateFile(file('data.csv', 0), 1)).toMatch(/empty/i));
  it('rejects files over the limit', () => expect(validateFile(file('data.csv', 2 * 1024 * 1024), 1)).toMatch(/1 MB limit/));
});

describe('validateAnalysisForm', () => {
  it('passes a complete configuration', () => expect(validateAnalysisForm(validForm)).toEqual({}));
  it('requires both datasets', () => {
    const errors = validateAnalysisForm({ ...validForm, realId: '', syntheticId: '' });
    expect(errors.real).toBeDefined();
    expect(errors.synthetic).toBeDefined();
  });
  it('requires a target for ML utility and a subgroup for fairness', () => {
    const errors = validateAnalysisForm({ ...validForm, target: '', subgroup: '' });
    expect(errors.target).toMatch(/target/i);
    expect(errors.subgroup).toMatch(/subgroup/i);
  });
  it('does not require a target when ML utility and fairness are disabled', () => {
    expect(validateAnalysisForm({ ...validForm, target: '', subgroup: '', modules: { ...modulesOn, ml_utility: false, fairness: false } })).toEqual({});
  });
  it('rejects the subgroup equal to the target, the holdout equal to the real set, and bad test sizes', () => {
    const errors = validateAnalysisForm({ ...validForm, subgroup: 'churn', holdoutId: 'r', testSize: 0.9 });
    expect(Object.keys(errors).sort()).toEqual(['holdout', 'subgroup', 'testSize']);
  });
  it('requires at least one module and one included column', () => {
    const errors = validateAnalysisForm({ ...validForm, included: 0, modules: { statistics: false, coverage: false, ml_utility: false, privacy: false, fairness: false } });
    expect(errors.modules).toBeDefined();
    expect(errors.mapping).toBeDefined();
  });
});

describe('validateParams', () => {
  const spec = {
    epochs: { type: 'int' as const, default: 300, min: 1, max: 500 },
    batch_size: { type: 'int' as const, default: 500, min: 10, max: 5000, multiple_of: 10 },
    enforce_rounding: { type: 'bool' as const, default: true },
    default_distribution: { type: 'choice' as const, default: 'beta', choices: ['beta', 'norm'] },
  };
  it('falls back to defaults for missing values', () => expect(validateParams(spec, {})).toEqual({}));
  it('reports range, integer, multiple and choice errors', () => {
    const errors = validateParams(spec, { epochs: 900, batch_size: 55, default_distribution: 'cauchy' });
    expect(errors.epochs).toMatch(/Maximum 500/);
    expect(errors.batch_size).toMatch(/multiple of 10/);
    expect(errors.default_distribution).toMatch(/beta, norm/);
    expect(validateParams(spec, { epochs: 2.5 }).epochs).toMatch(/whole number/);
    expect(validateParams(spec, { epochs: Number.NaN }).epochs).toMatch(/number/);
  });
});
