/**
 * @license
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import {inspect} from 'node:util';

/**
 * Error message returned when a GoogleSQL-only Spanner tool targets a
 * PostgreSQL-dialect database.
 */
export const POSTGRES_UNSUPPORTED_ERROR =
  'PostgreSQL dialect is not supported.';

const MAX_CAUSE_DEPTH = 32;

/**
 * Creates an `Error` describing why an `AbortSignal` was aborted.
 */
export function createSpannerAbortError(signal: AbortSignal): Error {
  const reason: unknown = signal.reason;
  if (reason instanceof Error) {
    return reason;
  }
  const message =
    typeof reason === 'string' && reason.length > 0
      ? reason
      : 'Spanner query aborted.';
  const error = new Error(message);
  error.name = 'AbortError';
  return error;
}

/**
 * Throws an abort error when `signal` has already been aborted.
 */
export function throwIfSpannerAborted(signal?: AbortSignal): void {
  if (signal?.aborted) {
    throw createSpannerAbortError(signal);
  }
}

/**
 * Returns whether `error` (or a value in its `.cause` chain) represents an
 * invocation cancellation once `signal` has aborted.
 */
export function isSpannerInvocationCancellation(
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
    if (typeof current !== 'object' || current === null) {
      return false;
    }
    // Custom thrown objects can have getters that fail. Inspection must not
    // replace the original execution failure.
    try {
      if (
        'name' in current &&
        (current.name === 'AbortError' ||
          current.name === 'InvocationAbortedError')
      ) {
        return true;
      }
      if (!('cause' in current)) {
        return false;
      }
      current = current.cause;
    } catch {
      return false;
    }
  }
  return false;
}

/**
 * Structured error result returned by Spanner tools on failure.
 */
export interface SpannerToolErrorResult {
  status: 'ERROR';
  error_details: string;
}

/**
 * Returns a readable message for any thrown value. Plain objects thrown by
 * SDKs or gRPC clients keep their `message`, or are serialized as JSON or
 * `util.inspect`, so the result is never `'[object Object]'`.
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
      // Fall through to util.inspect below when JSON serialization throws.
    }
    return inspect(error, {depth: null});
  }
  return String(error);
}

/**
 * Converts a thrown value into the structured error result returned to the
 * model.
 */
export function toSpannerToolErrorResult(
  error: unknown,
): SpannerToolErrorResult {
  return {status: 'ERROR', error_details: getErrorMessage(error)};
}
