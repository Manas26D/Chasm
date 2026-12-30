/**
 * Client-side form validation. These checks mirror the server's so users get immediate feedback;
 * the API remains the authority and re-validates every request.
 */
import type { GeneratorParamSpec, ModelKey, ModuleKey } from '../api/types';

export type FormErrors = Record<string, string>;
export type ParamValue = number | boolean | string;

export function validateFile(file: File, maxMb: number): string | null {
  if (!file.name.toLowerCase().endsWith('.csv')) return 'Only .csv files are accepted.';
  if (file.size === 0) return 'The file is empty.';
  if (file.size > maxMb * 1024 * 1024) return `The file is larger than the ${maxMb} MB limit.`;
  return null;
}

export function validateAnalysisForm(input: {
  realId: string; syntheticId: string; holdoutId: string; included: number; modules: Record<ModuleKey, boolean>;
  target: string; subgroup: string; models: ModelKey[]; testSize: number;
}): FormErrors {
  const errors: FormErrors = {};
  if (!input.realId) errors.real = 'Select the real dataset.';
  if (!input.syntheticId) errors.synthetic = 'Select the synthetic dataset.';
  if (input.holdoutId && input.holdoutId === input.realId) errors.holdout = 'The holdout must differ from the real dataset.';
  if (input.realId && input.syntheticId && input.included === 0) errors.mapping = 'Include at least one mapped column.';
  if (!Object.values(input.modules).some(Boolean)) errors.modules = 'Enable at least one module.';
  if (input.modules.ml_utility && !input.target) errors.target = 'Select a target column, or disable ML utility.';
  if (input.modules.ml_utility && input.models.length === 0) errors.models = 'Select at least one model.';
  if (input.modules.fairness && !input.subgroup) errors.subgroup = 'Select a subgroup column, or disable fairness.';
  if (input.subgroup && input.subgroup === input.target) errors.subgroup = 'The subgroup column must differ from the target.';
  if (!(input.testSize >= 0.1 && input.testSize <= 0.5)) errors.testSize = 'Test size must be between 0.1 and 0.5.';
  return errors;
}

/** Validate generator hyper-parameters against the server-provided spec. */
export function validateParams(spec: Record<string, GeneratorParamSpec>, values: Record<string, ParamValue>): FormErrors {
  const errors: FormErrors = {};
  for (const [name, rule] of Object.entries(spec)) {
    const value = values[name] ?? rule.default;
    if (rule.type === 'int' || rule.type === 'float') {
      if (typeof value !== 'number' || Number.isNaN(value)) errors[name] = 'Enter a number.';
      else if (rule.type === 'int' && !Number.isInteger(value)) errors[name] = 'Enter a whole number.';
      else if (rule.min !== undefined && value < rule.min) errors[name] = `Minimum ${rule.min}.`;
      else if (rule.max !== undefined && value > rule.max) errors[name] = `Maximum ${rule.max}.`;
      else if (rule.multiple_of && value % rule.multiple_of !== 0) errors[name] = `Must be a multiple of ${rule.multiple_of}.`;
    } else if (rule.type === 'choice' && rule.choices && !rule.choices.includes(String(value))) {
      errors[name] = `Choose one of: ${rule.choices.join(', ')}.`;
    }
  }
  return errors;
}
