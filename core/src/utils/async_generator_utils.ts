/**
 * @license
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import {Aclosing} from './context_utils.js';

type ClosableAsyncIterator<T> = AsyncIterator<T, unknown, unknown> & {
  return: NonNullable<AsyncIterator<T, unknown, unknown>['return']>;
};

/**
 * Checks whether `value` implements the `AsyncGenerator` protocol
 * (`[Symbol.asyncIterator]`, `next`, `return`, and `throw`).
 *
 * @param value The value to inspect.
 * @returns True if `value` is an `AsyncGenerator`.
 */
export function isAsyncGenerator<T = unknown>(
  value: unknown,
): value is AsyncGenerator<T, unknown, unknown> {
  return (
    typeof value === 'object' &&
    value !== null &&
    Symbol.asyncIterator in value &&
    typeof value[Symbol.asyncIterator] === 'function' &&
    'next' in value &&
    typeof value.next === 'function' &&
    'return' in value &&
    typeof value.return === 'function' &&
    'throw' in value &&
    typeof value.throw === 'function'
  );
}

function isAsyncIterable<T>(value: unknown): value is AsyncIterable<T> {
  return (
    typeof value === 'object' &&
    value !== null &&
    Symbol.asyncIterator in value &&
    typeof value[Symbol.asyncIterator] === 'function'
  );
}

function isClosableAsyncIterator<T>(
  iterator: AsyncIterator<T, unknown, unknown>,
): iterator is ClosableAsyncIterator<T> {
  return (
    typeof iterator === 'object' &&
    iterator !== null &&
    typeof iterator.next === 'function' &&
    typeof iterator.return === 'function'
  );
}

function toAsyncGenerator<T>(
  iterator: ClosableAsyncIterator<T>,
): AsyncGenerator<T, unknown, unknown> {
  if (isAsyncGenerator<T>(iterator)) {
    return iterator;
  }

  return {
    next: (...args) => iterator.next(...args),
    return: (value) => iterator.return(value),
    throw: (error) =>
      typeof iterator.throw === 'function'
        ? iterator.throw(error)
        : Promise.reject(error),
    [Symbol.asyncIterator]() {
      return this;
    },
  };
}

/**
 * Wraps an `AsyncGenerator` or `AsyncIterable` so `return(undefined)` is
 * awaited deterministically on early exit or `next()` rejection, while leaving
 * synchronous iterables and non-closable iterators unchanged.
 *
 * @param stream The stream or iterable to wrap.
 * @returns A closable iterable when `stream` supports async closing, or
 *     `stream` itself otherwise.
 */
export function toClosableAsyncIterable<T>(
  stream: AsyncIterable<T> | Iterable<T>,
): AsyncIterable<T> | Iterable<T> {
  if (isAsyncGenerator<T>(stream)) {
    return new Aclosing(stream);
  }

  if (isAsyncIterable<T>(stream)) {
    return {
      [Symbol.asyncIterator]() {
        const iterator = stream[Symbol.asyncIterator]();
        if (isClosableAsyncIterator<T>(iterator)) {
          return new Aclosing(toAsyncGenerator(iterator))[
            Symbol.asyncIterator
          ]();
        }
        return iterator;
      },
    };
  }

  return stream;
}
