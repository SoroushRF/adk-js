/**
 * @license
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import {isAclosing} from '@google/adk';
import {describe, expect, it} from 'vitest';
import {
  isAsyncGenerator,
  toClosableAsyncIterable,
} from '../../src/utils/async_generator_utils.js';

describe('isAsyncGenerator', () => {
  it('returns true for native and custom AsyncGenerator instances', () => {
    async function* nativeGen(): AsyncGenerator<number, void, void> {
      yield 1;
    }

    const customGen: AsyncGenerator<number, void, unknown> = {
      async next() {
        return {value: undefined, done: true};
      },
      async return() {
        return {value: undefined, done: true};
      },
      async throw(err) {
        throw err;
      },
      [Symbol.asyncIterator]() {
        return this;
      },
    };

    expect(isAsyncGenerator(nativeGen())).toBe(true);
    expect(isAsyncGenerator(customGen)).toBe(true);
  });

  it('returns false when throw() is missing even if next(), return(), and Symbol.asyncIterator exist', () => {
    const iteratorWithoutThrow = {
      async next() {
        return {value: undefined, done: true};
      },
      async return() {
        return {value: undefined, done: true};
      },
      [Symbol.asyncIterator]() {
        return this;
      },
    };

    expect(isAsyncGenerator(iteratorWithoutThrow)).toBe(false);
  });

  it('returns false for plain AsyncIterables, arrays, null, and primitives', () => {
    const plainIterable: AsyncIterable<number> = {
      [Symbol.asyncIterator]() {
        return {
          async next() {
            return {value: undefined, done: true};
          },
        };
      },
    };

    expect(isAsyncGenerator(plainIterable)).toBe(false);
    expect(isAsyncGenerator([1, 2])).toBe(false);
    expect(isAsyncGenerator({})).toBe(false);
    expect(isAsyncGenerator(null)).toBe(false);
    expect(isAsyncGenerator(undefined)).toBe(false);
    expect(isAsyncGenerator('stream')).toBe(false);
  });
});

describe('toClosableAsyncIterable', () => {
  it('wraps a direct AsyncGenerator in Aclosing and awaits return() on next() rejection', async () => {
    const returnCalls: unknown[] = [];
    let callCount = 0;
    const generator: AsyncGenerator<string, void, unknown> = {
      async next() {
        callCount += 1;
        if (callCount === 1) {
          return {value: 'first', done: false};
        }
        throw new Error('read failed');
      },
      async return(value) {
        returnCalls.push(value);
        return {value: undefined, done: true};
      },
      async throw(err) {
        throw err;
      },
      [Symbol.asyncIterator]() {
        return this;
      },
    };

    const wrapped = toClosableAsyncIterable(generator);
    expect(isAclosing(wrapped)).toBe(true);

    const items: string[] = [];
    await expect(
      (async () => {
        for await (const item of wrapped) {
          items.push(item);
        }
      })(),
    ).rejects.toThrow('read failed');

    expect(items).toEqual(['first']);
    expect(returnCalls).toEqual([undefined]);
  });

  it('acquires the iterator lazily for an AsyncIterable returning an AsyncGenerator and awaits return() on next() rejection', async () => {
    const returnCalls: unknown[] = [];
    let iteratorFactoryCalls = 0;
    const iterable: AsyncIterable<string> = {
      [Symbol.asyncIterator]() {
        iteratorFactoryCalls += 1;
        let callCount = 0;
        return {
          async next() {
            callCount += 1;
            if (callCount === 1) {
              return {value: 'alpha', done: false};
            }
            throw new Error('iterable read failed');
          },
          async return(value) {
            returnCalls.push(value);
            return {value: undefined, done: true};
          },
          async throw(err) {
            throw err;
          },
          [Symbol.asyncIterator]() {
            return this;
          },
        };
      },
    };

    const wrapped = toClosableAsyncIterable(iterable);
    expect(isAclosing(wrapped)).toBe(false);
    expect(iteratorFactoryCalls).toBe(0);

    const items: string[] = [];
    await expect(
      (async () => {
        for await (const item of wrapped) {
          items.push(item);
        }
      })(),
    ).rejects.toThrow('iterable read failed');

    expect(iteratorFactoryCalls).toBe(1);
    expect(items).toEqual(['alpha']);
    expect(returnCalls).toEqual([undefined]);
  });

  it('wraps a standard AsyncIterator exposing only next() and return() without Symbol.asyncIterator', async () => {
    const returnCalls: unknown[] = [];
    let returnCompleted = false;
    let iteratorFactoryCalls = 0;

    const iterable: AsyncIterable<string> = {
      [Symbol.asyncIterator]() {
        iteratorFactoryCalls += 1;
        let callCount = 0;
        return {
          async next() {
            callCount += 1;
            if (callCount === 1) {
              return {value: 'chunkOne', done: false};
            }
            throw new Error('standard iterator failed');
          },
          async return(value) {
            returnCalls.push(value);
            await Promise.resolve();
            returnCompleted = true;
            return {value: undefined, done: true};
          },
        };
      },
    };

    const wrapped = toClosableAsyncIterable(iterable);
    expect(iteratorFactoryCalls).toBe(0);

    const items: string[] = [];
    await expect(
      (async () => {
        for await (const item of wrapped) {
          items.push(item);
        }
      })(),
    ).rejects.toThrow('standard iterator failed');

    expect(iteratorFactoryCalls).toBe(1);
    expect(items).toEqual(['chunkOne']);
    expect(returnCalls).toEqual([undefined]);
    expect(returnCompleted).toBe(true);
  });

  it('awaits return() on early break for a standard AsyncIterator exposing only next() and return()', async () => {
    const returnCalls: unknown[] = [];
    let iteratorFactoryCalls = 0;

    const iterable: AsyncIterable<string> = {
      [Symbol.asyncIterator]() {
        iteratorFactoryCalls += 1;
        let index = 0;
        const values = ['first', 'second'];
        return {
          async next() {
            if (index < values.length) {
              return {value: values[index++], done: false};
            }
            return {value: undefined, done: true};
          },
          async return(value) {
            returnCalls.push(value);
            return {value: undefined, done: true};
          },
        };
      },
    };

    const wrapped = toClosableAsyncIterable(iterable);
    expect(iteratorFactoryCalls).toBe(0);

    const items: string[] = [];
    for await (const item of wrapped) {
      items.push(item);
      break;
    }

    expect(iteratorFactoryCalls).toBe(1);
    expect(items).toEqual(['first']);
    expect(returnCalls).toEqual([undefined]);
  });

  it('preserves an AsyncIterable whose iterator has no return() without calling Symbol.asyncIterator eagerly', async () => {
    let iteratorFactoryCalls = 0;
    const values = ['one', 'two'];
    const iterable: AsyncIterable<string> = {
      [Symbol.asyncIterator]() {
        iteratorFactoryCalls += 1;
        let index = 0;
        return {
          async next() {
            if (index < values.length) {
              return {value: values[index++], done: false};
            }
            return {value: undefined, done: true};
          },
        };
      },
    };

    const wrapped = toClosableAsyncIterable(iterable);
    expect(isAclosing(wrapped)).toBe(false);
    expect(iteratorFactoryCalls).toBe(0);

    const items: string[] = [];
    for await (const item of wrapped) {
      items.push(item);
    }

    expect(iteratorFactoryCalls).toBe(1);
    expect(items).toEqual(['one', 'two']);
  });

  it('leaves plain array iterables untouched', async () => {
    const plainArray = ['a', 'b'];
    const wrapped = toClosableAsyncIterable(plainArray);

    expect(wrapped).toBe(plainArray);
    const items: string[] = [];
    for await (const item of wrapped) {
      items.push(item);
    }
    expect(items).toEqual(['a', 'b']);
  });
});
