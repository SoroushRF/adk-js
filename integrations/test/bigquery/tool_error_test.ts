/**
 * @license
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import {describe, expect, it} from 'vitest';

import {
  isInvocationCancellation,
  throwIfAborted,
  toBigQueryToolErrorOrThrowCancellation,
  toBigQueryToolErrorResult,
} from '../../src/bigquery/tool_error.js';

describe('BigQuery tool error and cancellation helpers', () => {
  it('formats Error instances, strings, and plain objects into error results', () => {
    expect(toBigQueryToolErrorResult(new Error('boom'))).toEqual({
      status: 'ERROR',
      error_details: 'boom',
    });
    expect(toBigQueryToolErrorResult('plain failure')).toEqual({
      status: 'ERROR',
      error_details: 'plain failure',
    });
    expect(toBigQueryToolErrorResult({code: 500, detail: 'bad'})).toEqual({
      status: 'ERROR',
      error_details: '{"code":500,"detail":"bad"}',
    });
  });

  it('throws the abort reason in throwIfAborted only when the signal is aborted', () => {
    expect(() => throwIfAborted(undefined)).not.toThrow();

    const activeController = new AbortController();
    expect(() => throwIfAborted(activeController.signal)).not.toThrow();

    const stringController = new AbortController();
    stringController.abort('cancelled-by-caller');
    expect(() => throwIfAborted(stringController.signal)).toThrow(
      'cancelled-by-caller',
    );

    const minimalSignal = {aborted: true} as AbortSignal;
    let thrown: unknown;
    try {
      throwIfAborted(minimalSignal);
    } catch (error: unknown) {
      thrown = error;
    }
    expect(thrown).toBeInstanceOf(DOMException);
    expect((thrown as DOMException).name).toBe('AbortError');
  });

  it('requires an aborted signal to classify an error as invocation cancellation', () => {
    const abortErr = new DOMException('cancelled', 'AbortError');
    expect(isInvocationCancellation(abortErr)).toBe(false);
    expect(
      isInvocationCancellation(abortErr, new AbortController().signal),
    ).toBe(false);
  });

  it.each([
    undefined,
    null,
    0,
    false,
    '',
    Number.NaN,
    'cancelled',
    {ok: false},
  ])(
    'recognizes exact signal reason %s directly and through cause wrappers',
    (reason) => {
      const controller = new AbortController();
      controller.abort(reason);
      expect(
        isInvocationCancellation(controller.signal.reason, controller.signal),
      ).toBe(true);
      const wrapped = new Error('wrapper', {
        cause: new Error('inner', {cause: controller.signal.reason}),
      });
      expect(isInvocationCancellation(wrapped, controller.signal)).toBe(true);
    },
  );

  it.each(['AbortError', 'InvocationAbortedError'])(
    'recognizes error name %s after abort',
    (name) => {
      const controller = new AbortController();
      controller.abort();
      expect(
        isInvocationCancellation(
          Object.assign(new Error('cancelled'), {name}),
          controller.signal,
        ),
      ).toBe(true);
    },
  );

  it('handles unrelated errors, cyclic cause chains, depth limits, and throwing getters safely', () => {
    const controller = new AbortController();
    controller.abort({cancelled: true});

    expect(
      isInvocationCancellation(new Error('other'), controller.signal),
    ).toBe(false);
    expect(isInvocationCancellation({cancelled: true}, controller.signal)).toBe(
      false,
    );

    const first: {cause?: unknown} = {};
    const second = {cause: first};
    first.cause = second;
    expect(isInvocationCancellation(first, controller.signal)).toBe(false);

    let deepError: unknown = controller.signal.reason;
    for (let i = 0; i < 32; i++) {
      deepError = new Error('wrap', {cause: deepError});
    }
    expect(isInvocationCancellation(deepError, controller.signal)).toBe(false);

    const throwingGetter = Object.defineProperty({}, 'name', {
      get() {
        throw new Error('bad getter');
      },
    });
    expect(isInvocationCancellation(throwingGetter, controller.signal)).toBe(
      false,
    );
  });

  it('rethrows cancellations and converts non-cancellation errors in toBigQueryToolErrorOrThrowCancellation', () => {
    const controller = new AbortController();
    const reason = new DOMException('Invocation cancelled', 'AbortError');
    controller.abort(reason);

    expect(() =>
      toBigQueryToolErrorOrThrowCancellation(reason, controller.signal),
    ).toThrow(reason);

    expect(
      toBigQueryToolErrorOrThrowCancellation(
        new Error('SQL syntax error'),
        controller.signal,
      ),
    ).toEqual({
      status: 'ERROR',
      error_details: 'SQL syntax error',
    });
  });
});
