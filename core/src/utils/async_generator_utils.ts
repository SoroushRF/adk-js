/**
 * @license
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import {Aclosing} from './context_utils.js';

interface ClosableAsyncIterator<T> {
  next(...args: [] | [unknown]): Promise<IteratorResult<T, unknown>>;
  return(value?: unknown): Promise<IteratorResult<T, unknown>>;
  throw?(error?: unknown): Promise<IteratorResult<T, unknown>>;
}

/**
 * Checks whether a value is an `AsyncGenerator` exposing `next()`, `return()`,
 * `throw()`, and `[Symbol.asyncIterator]()`.
 *
 * @param value The value to check.
 * @returns True if `value` is an `AsyncGenerator`, false otherwise.
 */
export function isAsyncGenerator<T>(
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
  value: unknown,
): value is ClosableAsyncIterator<T> {
  return (
    typeof value === 'object' &&
    value !== null &&
    'next' in value &&
    typeof value.next === 'function' &&
    'return' in value &&
    typeof value.return === 'function'
  );
}

function toAsyncGenerator<T>(
  iterator: ClosableAsyncIterator<T>,
): AsyncGenerator<T, unknown, unknown> {
  if (isAsyncGenerator<T>(iterator)) {
    return iterator;
  }
  const adapted: AsyncGenerator<T, unknown, unknown> = {
    next(...args) {
      return iterator.next(...args);
    },
    return(value) {
      return iterator.return(value);
    },
    async throw(error) {
      if (typeof iterator.throw === 'function') {
        return iterator.throw(error);
      }
      throw error;
    },
    [Symbol.asyncIterator]() {
      return adapted;
    },
  };
  return adapted;
}

/**
 * Wraps an `AsyncGenerator` or `AsyncIterable` so its iterator is acquired
 * lazily on iteration and any iterator exposing `next()` and `return()` is
 * wrapped in {@link Aclosing}, awaiting `return(undefined)` on early exit or
 * `next()` rejection while leaving plain arrays and non-closable iterables
 * untouched.
 *
 * @param stream The stream or iterable to wrap.
 * @returns An `AsyncIterable` with deterministic cleanup when supported.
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
