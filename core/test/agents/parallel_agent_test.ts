/**
 * @license
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import {
  BaseAgent,
  BaseAgentConfig,
  BasePlugin,
  Event,
  InvocationContext,
  ParallelAgent,
  PluginManager,
  SequentialAgent,
  createEvent,
  createSession,
  isParallelAgent,
} from '@google/adk';
import {context, trace} from '@opentelemetry/api';
import {AsyncLocalStorageContextManager} from '@opentelemetry/context-async-hooks';
import {
  BasicTracerProvider,
  InMemorySpanExporter,
  SimpleSpanProcessor,
} from '@opentelemetry/sdk-trace-base';
import {afterEach, beforeEach, describe, expect, it, vi} from 'vitest';

class MockSubAgent extends BaseAgent {
  private eventsToYield: Event[];
  private delay: number;

  constructor(config: BaseAgentConfig, eventsToYield: Event[], delay = 0) {
    super(config);
    this.eventsToYield = eventsToYield;
    this.delay = delay;
  }

  protected async *runAsyncImpl(
    context: InvocationContext,
  ): AsyncGenerator<Event, void, void> {
    for (const event of this.eventsToYield) {
      await new Promise((resolve) => setTimeout(resolve, this.delay));

      yield {
        ...event,
        invocationId: context.invocationId,
        branch: context.branch,
      };
    }
  }

  protected async *runLiveImpl(
    _context: InvocationContext,
  ): AsyncGenerator<Event, void, void> {
    // Not needed for this test
  }
}

describe('ParallelAgent', () => {
  it('should be identified as ParallelAgent', () => {
    const agent = new ParallelAgent({name: 'parallel'});
    expect(isParallelAgent(agent)).toBe(true);
  });

  it('should run sub-agents in parallel and merge events', async () => {
    const event1 = createEvent({
      author: 'sub1',
      content: {role: 'model', parts: [{text: 'hello'}]},
    });
    const event2 = createEvent({
      author: 'sub2',
      content: {role: 'model', parts: [{text: 'world'}]},
    });

    // sub1 takes longer, so sub2 should yield first
    const sub1 = new MockSubAgent({name: 'sub1'}, [event1], 50);
    const sub2 = new MockSubAgent({name: 'sub2'}, [event2], 10);

    const parallelAgent = new ParallelAgent({
      name: 'parallel',
      subAgents: [sub1, sub2],
    });

    const session = createSession({
      id: 'test-session',
      appName: 'test-app',
    });

    const context = new InvocationContext({
      invocationId: 'test-invocation',
      agent: parallelAgent,
      session,
      pluginManager: new PluginManager(),
    });

    const yieldedEvents: Event[] = [];
    for await (const event of parallelAgent.runAsync(context)) {
      yieldedEvents.push(event);
    }

    expect(yieldedEvents.length).toBe(2);
    // sub2 should be first because it has a shorter delay
    expect(yieldedEvents[0].author).toBe('sub2');
    expect(yieldedEvents[1].author).toBe('sub1');
  });

  it('should create isolated branch context for sub-agents', async () => {
    const event = createEvent({
      author: 'sub',
      content: {role: 'model', parts: [{text: 'hello'}]},
    });

    const sub = new MockSubAgent({name: 'sub'}, [event]);

    const parallelAgent = new ParallelAgent({
      name: 'parallel',
      subAgents: [sub],
    });

    const session = createSession({
      id: 'test-session',
      appName: 'test-app',
    });

    const context = new InvocationContext({
      invocationId: 'test-invocation',
      agent: parallelAgent,
      session,
      pluginManager: new PluginManager(),
    });

    const yieldedEvents: Event[] = [];
    for await (const e of parallelAgent.runAsync(context)) {
      yieldedEvents.push(e);
    }

    expect(yieldedEvents.length).toBe(1);
    expect(yieldedEvents[0].branch).toBe('parallel.sub');
  });

  it('should give descendants of a sub-agent the sub-agent branch', async () => {
    const event1 = createEvent({
      author: 'sub1',
      content: {role: 'model', parts: [{text: 'one'}]},
    });
    const event2 = createEvent({
      author: 'sub2',
      content: {role: 'model', parts: [{text: 'two'}]},
    });
    const event3 = createEvent({
      author: 'sub3',
      content: {role: 'model', parts: [{text: 'three'}]},
    });

    // sub1 is slow, so the sequential branch reports first.
    const sub1 = new MockSubAgent({name: 'sub1'}, [event1], 50);
    const sub2 = new MockSubAgent({name: 'sub2'}, [event2]);
    const sub3 = new MockSubAgent({name: 'sub3'}, [event3]);

    const seq = new SequentialAgent({
      name: 'seq',
      subAgents: [sub2, sub3],
    });

    const parallelAgent = new ParallelAgent({
      name: 'parallel',
      subAgents: [seq, sub1],
    });

    const session = createSession({
      id: 'test-session',
      appName: 'test-app',
    });

    const context = new InvocationContext({
      invocationId: 'test-invocation',
      agent: parallelAgent,
      session,
      pluginManager: new PluginManager(),
    });

    const yieldedEvents: Event[] = [];
    for await (const e of parallelAgent.runAsync(context)) {
      yieldedEvents.push(e);
    }

    expect(yieldedEvents.map((e) => e.author)).toEqual([
      'sub2',
      'sub3',
      'sub1',
    ]);
    expect(yieldedEvents.map((e) => e.branch)).toEqual([
      'parallel.seq',
      'parallel.seq',
      'parallel.sub1',
    ]);
  });

  it('should respect abort signal', async () => {
    const event = createEvent({
      author: 'sub',
      content: {role: 'model', parts: [{text: 'hello'}]},
    });

    // Make it take some time so we can abort
    const sub = new MockSubAgent({name: 'sub'}, [event], 100);

    const parallelAgent = new ParallelAgent({
      name: 'parallel',
      subAgents: [sub],
    });

    const controller = new AbortController();

    const session = createSession({
      id: 'test-session',
      appName: 'test-app',
    });

    const context = new InvocationContext({
      invocationId: 'test-invocation',
      agent: parallelAgent,
      session,
      pluginManager: new PluginManager(),
      abortSignal: controller.signal,
    });

    // Run in background and abort
    const runPromise = (async () => {
      const events: Event[] = [];
      for await (const e of parallelAgent.runAsync(context)) {
        events.push(e);
      }
      return events;
    })();

    controller.abort();

    const yieldedEvents = await runPromise;

    expect(yieldedEvents.length).toBe(0);
  });

  it('should abort after some events are yielded', async () => {
    const event1 = createEvent({
      author: 'sub',
      content: {role: 'model', parts: [{text: 'hello'}]},
    });
    const event2 = createEvent({
      author: 'sub',
      content: {role: 'model', parts: [{text: 'world'}]},
    });

    const sub = new MockSubAgent({name: 'sub'}, [event1, event2], 10);

    const parallelAgent = new ParallelAgent({
      name: 'parallel',
      subAgents: [sub],
    });

    const controller = new AbortController();

    const session = createSession({
      id: 'test-session',
      appName: 'test-app',
    });

    const context = new InvocationContext({
      invocationId: 'test-invocation',
      agent: parallelAgent,
      session,
      pluginManager: new PluginManager(),
      abortSignal: controller.signal,
    });

    const yieldedEvents: Event[] = [];

    const runPromise = (async () => {
      for await (const e of parallelAgent.runAsync(context)) {
        yieldedEvents.push(e);
        controller.abort();
      }
    })();

    await runPromise;

    expect(yieldedEvents.length).toBe(1);
    expect(yieldedEvents[0].content?.parts?.[0]?.text).toBe('hello');
  });

  it('should throw when runLive is called', async () => {
    const parallelAgent = new ParallelAgent({name: 'parallel'});
    const session = createSession({
      id: 'test-session',
      appName: 'test-app',
    });
    const context = new InvocationContext({
      invocationId: 'test-invocation',
      agent: parallelAgent,
      session,
      pluginManager: new PluginManager(),
    });

    await expect(parallelAgent.runLive(context).next()).rejects.toThrow(
      'This is not supported yet for ParallelAgent.',
    );
  });

  describe('cooperative cancellation and generator cleanup', () => {
    let exporter: InMemorySpanExporter;
    let provider: BasicTracerProvider;
    let contextManager: AsyncLocalStorageContextManager;

    beforeEach(() => {
      exporter = new InMemorySpanExporter();
      provider = new BasicTracerProvider({
        spanProcessors: [new SimpleSpanProcessor(exporter)],
      });
      contextManager = new AsyncLocalStorageContextManager();
      context.setGlobalContextManager(contextManager.enable());
      trace.setGlobalTracerProvider(provider);
    });

    afterEach(async () => {
      await provider.shutdown();
      trace.disable();
      context.disable();
      contextManager.disable();
      vi.restoreAllMocks();
    });

    function createDeferred<T = void>() {
      let resolve!: (value: T | PromiseLike<T>) => void;
      let reject!: (reason?: unknown) => void;
      const promise = new Promise<T>((res, rej) => {
        resolve = res;
        reject = rej;
      });
      return {promise, resolve, reject};
    }

    function resolveOnAbort(signal?: AbortSignal): Promise<void> {
      if (!signal || signal.aborted) {
        return Promise.resolve();
      }
      return new Promise<void>((resolve) => {
        signal.addEventListener('abort', () => resolve(), {once: true});
      });
    }

    function rejectOnAbort(signal?: AbortSignal): Promise<never> {
      const abortReason = () =>
        signal?.reason ?? new DOMException('Aborted', 'AbortError');
      if (signal?.aborted) {
        return Promise.reject(abortReason());
      }
      if (!signal) {
        return Promise.reject(
          new Error('Expected branch abortSignal to be defined.'),
        );
      }
      return new Promise<never>((_resolve, reject) => {
        signal.addEventListener('abort', () => reject(abortReason()), {
          once: true,
        });
      });
    }

    it('aborts in-flight sibling branch signal, runs cleanup, and ends spans on early break without aborting parent signal', async () => {
      const slowStarted = createDeferred();
      let capturedSiblingSignal: AbortSignal | undefined;
      let fastCleaned = false;
      let slowCleaned = false;
      const erroredAgents: string[] = [];

      class FastSubAgent extends BaseAgent {
        protected override async *runAsyncImpl(
          ctx: InvocationContext,
        ): AsyncGenerator<Event, void, void> {
          await slowStarted.promise;
          try {
            yield createEvent({
              invocationId: ctx.invocationId,
              author: this.name,
              branch: ctx.branch,
              content: {role: 'model', parts: [{text: 'fast-event'}]},
            });
            await resolveOnAbort(ctx.abortSignal);
          } finally {
            fastCleaned = true;
          }
        }
        protected override async *runLiveImpl(): AsyncGenerator<
          Event,
          void,
          void
        > {}
      }

      class SlowSiblingAgent extends BaseAgent {
        protected override async *runAsyncImpl(
          ctx: InvocationContext,
        ): AsyncGenerator<Event, void, void> {
          capturedSiblingSignal = ctx.abortSignal;
          slowStarted.resolve();
          try {
            await resolveOnAbort(ctx.abortSignal);
            if (ctx.abortSignal?.aborted) {
              return;
            }
            yield createEvent({
              invocationId: ctx.invocationId,
              author: this.name,
              branch: ctx.branch,
              content: {role: 'model', parts: [{text: 'slow-event'}]},
            });
          } finally {
            slowCleaned = true;
          }
        }
        protected override async *runLiveImpl(): AsyncGenerator<
          Event,
          void,
          void
        > {}
      }

      const errorRecordingPlugin = new (class extends BasePlugin {
        override async onAgentErrorCallback({
          agent,
        }: {
          agent: BaseAgent;
        }): Promise<void> {
          erroredAgents.push(agent.name);
        }
      })('errorRecorder');

      const pluginManager = new PluginManager([errorRecordingPlugin]);
      const parentAbortController = new AbortController();
      const parallelAgent = new ParallelAgent({
        name: 'parallel',
        subAgents: [
          new FastSubAgent({name: 'fastSub'}),
          new SlowSiblingAgent({name: 'slowSibling'}),
        ],
      });

      const invocationContext = new InvocationContext({
        invocationId: 'inv-early-break',
        agent: parallelAgent,
        session: createSession({
          id: 'sess-early-break',
          appName: 'test-app',
          userId: 'user-1',
        }),
        pluginManager,
        abortSignal: parentAbortController.signal,
      });

      const unhandledRejections: unknown[] = [];
      const onUnhandledRejection = (reason: unknown) => {
        unhandledRejections.push(reason);
      };
      process.on('unhandledRejection', onUnhandledRejection);

      const yieldedEvents: Event[] = [];
      try {
        for await (const event of parallelAgent.runAsync(invocationContext)) {
          yieldedEvents.push(event);
          break;
        }
        await Promise.resolve();
      } finally {
        process.off('unhandledRejection', onUnhandledRejection);
      }

      expect(yieldedEvents).toHaveLength(1);
      expect(yieldedEvents[0].author).toBe('fastSub');
      expect(capturedSiblingSignal?.aborted).toBe(true);
      expect(parentAbortController.signal.aborted).toBe(false);
      expect(fastCleaned).toBe(true);
      expect(slowCleaned).toBe(true);
      expect(erroredAgents).toEqual([]);
      expect(unhandledRejections).toEqual([]);
      expect(exporter.getFinishedSpans().map((span) => span.name)).toEqual(
        expect.arrayContaining([
          'invoke_agent parallel',
          'invoke_agent fastSub',
          'invoke_agent slowSibling',
        ]),
      );
      expect(exporter.getFinishedSpans()).toHaveLength(3);
    });

    it('aborts siblings, skips error callbacks on cancelled branches, and avoids unhandled rejections when a sub-agent fails', async () => {
      const lateStarted = createDeferred();
      const primaryStarted = createDeferred();
      const abortGatedStarted = createDeferred();
      const customStarted = createDeferred();
      const lateFailureGate = createDeferred();
      const allBranchesStarted = Promise.all([
        lateStarted.promise,
        primaryStarted.promise,
        abortGatedStarted.promise,
        customStarted.promise,
      ]);

      let lateCleaned = false;
      let abortGatedCleaned = false;
      const erroredAgents: string[] = [];
      const customReturnSpy = vi.fn(
        async (): Promise<IteratorResult<Event, void>> => ({
          value: undefined,
          done: true,
        }),
      );

      class LateFailingSubAgent extends BaseAgent {
        protected override async *runAsyncImpl(): AsyncGenerator<
          Event,
          void,
          void
        > {
          lateStarted.resolve();
          try {
            await allBranchesStarted;
            await lateFailureGate.promise;
            yield* [];
            throw new Error('late sibling failure');
          } finally {
            lateCleaned = true;
          }
        }
        protected override async *runLiveImpl(): AsyncGenerator<
          Event,
          void,
          void
        > {}
      }

      class PrimaryFailingSubAgent extends BaseAgent {
        protected override async *runAsyncImpl(): AsyncGenerator<
          Event,
          void,
          void
        > {
          primaryStarted.resolve();
          await allBranchesStarted;
          yield* [];
          throw new Error('primary sub-agent failure');
        }
        protected override async *runLiveImpl(): AsyncGenerator<
          Event,
          void,
          void
        > {}
      }

      class AbortGatedSubAgent extends BaseAgent {
        protected override async *runAsyncImpl(
          ctx: InvocationContext,
        ): AsyncGenerator<Event, void, void> {
          abortGatedStarted.resolve();
          try {
            await allBranchesStarted;
            yield* [];
            await rejectOnAbort(ctx.abortSignal);
          } finally {
            abortGatedCleaned = true;
          }
        }
        protected override async *runLiveImpl(): AsyncGenerator<
          Event,
          void,
          void
        > {}
      }

      class CustomGeneratorSubAgent extends BaseAgent {
        protected override runAsyncImpl(
          ctx: InvocationContext,
        ): AsyncGenerator<Event, void, void> {
          const generator: AsyncGenerator<Event, void, void> = {
            next: async () => {
              customStarted.resolve();
              await allBranchesStarted;
              return rejectOnAbort(ctx.abortSignal);
            },
            return: customReturnSpy,
            throw: async (error: unknown) => {
              throw error;
            },
            [Symbol.asyncIterator]() {
              return this;
            },
          };
          return generator;
        }
        protected override async *runLiveImpl(): AsyncGenerator<
          Event,
          void,
          void
        > {}
      }

      const errorPlugin = new (class extends BasePlugin {
        override async onAgentErrorCallback({
          agent,
        }: {
          agent: BaseAgent;
        }): Promise<void> {
          erroredAgents.push(agent.name);
          if (agent.name === 'primaryFailingSub') {
            lateFailureGate.resolve();
          }
        }
      })('errorRecorder');

      const parallelAgent = new ParallelAgent({
        name: 'parallel',
        subAgents: [
          new LateFailingSubAgent({name: 'lateFailingSub'}),
          new PrimaryFailingSubAgent({name: 'primaryFailingSub'}),
          new AbortGatedSubAgent({name: 'abortGatedSub'}),
          new CustomGeneratorSubAgent({name: 'customGeneratorSub'}),
        ],
      });

      const invocationContext = new InvocationContext({
        invocationId: 'inv-sibling-error',
        agent: parallelAgent,
        session: createSession({
          id: 'sess-sibling-error',
          appName: 'test-app',
          userId: 'user-1',
        }),
        pluginManager: new PluginManager([errorPlugin]),
      });

      const unhandledRejections: unknown[] = [];
      const onUnhandledRejection = (reason: unknown) => {
        unhandledRejections.push(reason);
      };
      process.on('unhandledRejection', onUnhandledRejection);

      try {
        await expect(
          (async () => {
            for await (const _ of parallelAgent.runAsync(invocationContext)) {
              // Consumes merged stream until primary sub-agent rejects.
            }
          })(),
        ).rejects.toThrow('primary sub-agent failure');
        await Promise.resolve();
        await Promise.resolve();
      } finally {
        process.off('unhandledRejection', onUnhandledRejection);
      }

      expect(unhandledRejections).toEqual([]);
      expect(lateCleaned).toBe(true);
      expect(abortGatedCleaned).toBe(true);
      expect(customReturnSpy).toHaveBeenCalledTimes(1);
      expect(customReturnSpy).toHaveBeenCalledWith(undefined);
      expect(erroredAgents).toContain('primaryFailingSub');
      expect(erroredAgents).not.toContain('abortGatedSub');
      expect(erroredAgents).not.toContain('customGeneratorSub');
      expect(exporter.getFinishedSpans().map((span) => span.name)).toEqual(
        expect.arrayContaining([
          'invoke_agent parallel',
          'invoke_agent lateFailingSub',
          'invoke_agent primaryFailingSub',
          'invoke_agent abortGatedSub',
          'invoke_agent customGeneratorSub',
        ]),
      );
      expect(exporter.getFinishedSpans()).toHaveLength(5);
    });

    it('leaves branch abort signal unaborted on normal completion and detaches parent listener', async () => {
      let capturedBranchSignal: AbortSignal | undefined;

      class SignalCapturingSubAgent extends BaseAgent {
        protected override async *runAsyncImpl(
          ctx: InvocationContext,
        ): AsyncGenerator<Event, void, void> {
          capturedBranchSignal = ctx.abortSignal;
          yield createEvent({
            invocationId: ctx.invocationId,
            author: this.name,
            branch: ctx.branch,
            content: {role: 'model', parts: [{text: 'done'}]},
          });
        }
        protected override async *runLiveImpl(): AsyncGenerator<
          Event,
          void,
          void
        > {}
      }

      const parentAbortController = new AbortController();
      const parallelAgent = new ParallelAgent({
        name: 'parallel',
        subAgents: [new SignalCapturingSubAgent({name: 'capturingSub'})],
      });

      const invocationContext = new InvocationContext({
        invocationId: 'inv-normal-complete',
        agent: parallelAgent,
        session: createSession({
          id: 'sess-normal-complete',
          appName: 'test-app',
          userId: 'user-1',
        }),
        pluginManager: new PluginManager(),
        abortSignal: parentAbortController.signal,
      });

      const events: Event[] = [];
      for await (const event of parallelAgent.runAsync(invocationContext)) {
        events.push(event);
      }

      expect(events).toHaveLength(1);
      expect(capturedBranchSignal).toBeDefined();
      expect(capturedBranchSignal?.aborted).toBe(false);

      parentAbortController.abort();
      expect(parentAbortController.signal.aborted).toBe(true);
      expect(capturedBranchSignal?.aborted).toBe(false);
    });

    function nextMacrotask(): Promise<void> {
      return new Promise((resolve) => setImmediate(resolve));
    }

    it('avoids unhandled rejections when a sibling rejects while suspended at yield and still surfaces the failure', async () => {
      const yieldedEventReceived = createDeferred();
      let yieldingSubCleaned = false;

      class YieldingSubAgent extends BaseAgent {
        protected override async *runAsyncImpl(
          ctx: InvocationContext,
        ): AsyncGenerator<Event, void, void> {
          try {
            yield createEvent({
              invocationId: ctx.invocationId,
              author: this.name,
              branch: ctx.branch,
              content: {role: 'model', parts: [{text: 'first-event'}]},
            });
            await rejectOnAbort(ctx.abortSignal);
          } finally {
            yieldingSubCleaned = true;
          }
        }
        protected override async *runLiveImpl(): AsyncGenerator<
          Event,
          void,
          void
        > {}
      }

      class FailingDuringYieldSubAgent extends BaseAgent {
        protected override async *runAsyncImpl(): AsyncGenerator<
          Event,
          void,
          void
        > {
          await yieldedEventReceived.promise;
          yield* [];
          throw new Error('sibling failed during yield suspension');
        }
        protected override async *runLiveImpl(): AsyncGenerator<
          Event,
          void,
          void
        > {}
      }

      const parallelAgent = new ParallelAgent({
        name: 'parallel',
        subAgents: [
          new YieldingSubAgent({name: 'yieldingSub'}),
          new FailingDuringYieldSubAgent({name: 'failingDuringYieldSub'}),
        ],
      });

      const invocationContext = new InvocationContext({
        invocationId: 'inv-yield-rejection-window',
        agent: parallelAgent,
        session: createSession({
          id: 'sess-yield-rejection-window',
          appName: 'test-app',
          userId: 'user-1',
        }),
        pluginManager: new PluginManager(),
      });

      const unhandledRejections: unknown[] = [];
      const onUnhandledRejection = (reason: unknown) => {
        unhandledRejections.push(reason);
      };
      process.on('unhandledRejection', onUnhandledRejection);

      try {
        await expect(
          (async () => {
            for await (const _ of parallelAgent.runAsync(invocationContext)) {
              yieldedEventReceived.resolve();
              await nextMacrotask();
              await nextMacrotask();
            }
          })(),
        ).rejects.toThrow('sibling failed during yield suspension');
      } finally {
        process.off('unhandledRejection', onUnhandledRejection);
      }

      expect(unhandledRejections).toEqual([]);
      expect(yieldingSubCleaned).toBe(true);
    });

    it('avoids unhandled rejections when a sibling rejects while closing a finished branch', async () => {
      const closeEntered = createDeferred();
      const siblingFailed = createDeferred();

      class SlowClosingBranchAgent extends BaseAgent {
        protected override async *runAsyncImpl(): AsyncGenerator<
          Event,
          void,
          void
        > {}
        protected override async *runLiveImpl(): AsyncGenerator<
          Event,
          void,
          void
        > {}
        override runAsync(): AsyncGenerator<Event, void, void> {
          const generator: AsyncGenerator<Event, void, void> = {
            next: async () => ({value: undefined, done: true}),
            return: async () => {
              closeEntered.resolve();
              await siblingFailed.promise;
              await nextMacrotask();
              return {value: undefined, done: true};
            },
            throw: async (error: unknown) => {
              throw error;
            },
            [Symbol.asyncIterator]() {
              return this;
            },
          };
          return generator;
        }
      }

      class FailingDuringCloseSubAgent extends BaseAgent {
        protected override async *runAsyncImpl(): AsyncGenerator<
          Event,
          void,
          void
        > {
          await closeEntered.promise;
          yield* [];
          try {
            throw new Error('sibling failed during close suspension');
          } finally {
            siblingFailed.resolve();
          }
        }
        protected override async *runLiveImpl(): AsyncGenerator<
          Event,
          void,
          void
        > {}
      }

      const parallelAgent = new ParallelAgent({
        name: 'parallel',
        subAgents: [
          new SlowClosingBranchAgent({name: 'slowClosingSub'}),
          new FailingDuringCloseSubAgent({name: 'failingDuringCloseSub'}),
        ],
      });

      const invocationContext = new InvocationContext({
        invocationId: 'inv-close-rejection-window',
        agent: parallelAgent,
        session: createSession({
          id: 'sess-close-rejection-window',
          appName: 'test-app',
          userId: 'user-1',
        }),
        pluginManager: new PluginManager(),
      });

      const unhandledRejections: unknown[] = [];
      const onUnhandledRejection = (reason: unknown) => {
        unhandledRejections.push(reason);
      };
      process.on('unhandledRejection', onUnhandledRejection);

      try {
        await expect(
          (async () => {
            for await (const _ of parallelAgent.runAsync(invocationContext)) {
              // Rejects once slowClosingSub finishes closing.
            }
          })(),
        ).rejects.toThrow('sibling failed during close suspension');
      } finally {
        process.off('unhandledRejection', onUnhandledRejection);
      }

      expect(unhandledRejections).toEqual([]);
    });
  });
});
