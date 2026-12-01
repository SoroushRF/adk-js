/**
 * @license
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * Structured error result returned by BigQuery tools on failure.
 */
export interface BigQueryToolErrorResult {
  status: 'ERROR';
  error_details: string;
}

/**
 * Returns a readable message for any thrown value. Plain objects thrown by
 * SDKs or HTTP clients keep their `message`, or are serialized as JSON, so the
 * result is never `'[object Object]'`.
 */
function getErrorMessage(error: unknown): string {
  if (typeof error === 'string') {
    return error;
  }
  if (typeof error === 'object' && error !== null) {
    if ('message' in error && typeof error.message === 'string') {
      return error.message;
    }
    try {
      const json = JSON.stringify(error);
      if (json !== undefined) {
        return json;
      }
    } catch {
      // Fall through to String() for values that JSON cannot serialize.
    }
  }
  return String(error);
}

const MAX_CAUSE_DEPTH = 32;

function asRecord(value: unknown): Record<string, unknown> | undefined {
  return value !== null && typeof value === 'object'
    ? (value as Record<string, unknown>)
    : undefined;
}

/**
 * Recognizes an invocation cancellation within {@link MAX_CAUSE_DEPTH} `cause`
 * levels when `signal` has been aborted.
 */
export function isInvocationCancellation(
  error: unknown,
  signal?: AbortSignal,
): boolean {
  if (!signal?.aborted) {
    return false;
  }
  const seen = new Set<unknown>();
  let current: unknown = error;
  for (let depth = 0; depth < MAX_CAUSE_DEPTH && !seen.has(current); depth++) {
    if (Object.is(current, signal.reason)) {
      return true;
    }
    seen.add(current);
    const record = asRecord(current);
    if (!record) {
      return false;
    }
    // Custom thrown objects can have getters that fail. Inspection must not
    // replace the original execution failure.
    try {
      const name = record['name'];
      if (name === 'AbortError' || name === 'InvocationAbortedError') {
        return true;
      }
      if (!('cause' in record)) {
        return false;
      }
      current = record['cause'];
    } catch {
      return false;
    }
  }
  return false;
}

/**
 * Throws the cancellation reason when `signal` has already been aborted.
 */
export function throwIfAborted(signal?: AbortSignal): void {
  if (!signal?.aborted) {
    return;
  }
  if (typeof signal.throwIfAborted === 'function') {
    signal.throwIfAborted();
  }
  throw signal.reason !== undefined
    ? signal.reason
    : new DOMException('The operation was aborted.', 'AbortError');
}

/**
 * Converts a thrown value into the structured error result returned to the
 * model.
 */
export function toBigQueryToolErrorResult(
  error: unknown,
): BigQueryToolErrorResult {
  return {status: 'ERROR', error_details: getErrorMessage(error)};
}

/**
 * Rethrows invocation cancellation errors when `signal` is aborted; otherwise
 * returns {@link toBigQueryToolErrorResult}.
 */
export function toBigQueryToolErrorOrThrowCancellation(
  error: unknown,
  signal?: AbortSignal,
): BigQueryToolErrorResult {
  if (isInvocationCancellation(error, signal)) {
    throw error;
  }
  return toBigQueryToolErrorResult(error);
}
