/**
 * @license
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import {
  BaseTool,
  Context,
  FunctionTool,
  GOOGLE_SEARCH,
  InMemorySessionService,
  InvocationContext,
  LlmRequest,
  PluginManager,
  SequentialAgent,
} from '@google/adk';
import {FunctionDeclaration, Tool, Type} from '@google/genai';
import {describe, expect, it} from 'vitest';
import {z} from 'zod';

class TestingTool extends BaseTool {
  private readonly declaration?: FunctionDeclaration;

  constructor(
    declaration?: FunctionDeclaration,
    customMetadata?: Record<string, unknown>,
  ) {
    super({
      name: 'test_tool',
      description: 'test_description',
      customMetadata,
    });
    this.declaration = declaration;
  }

  override _getDeclaration(): FunctionDeclaration | undefined {
    return this.declaration;
  }

  override async runAsync(): Promise<unknown> {
    return undefined;
  }
}

async function createToolContext(): Promise<Context> {
  const sessionService = new InMemorySessionService();
  const session = await sessionService.createSession({
    appName: 'test_app',
    userId: 'test_user',
  });
  const agent = new SequentialAgent({name: 'test_agent'});
  const invocationContext = new InvocationContext({
    invocationId: 'invocation_id',
    agent,
    session,
    sessionService,
    pluginManager: new PluginManager(),
  });
  return new Context({invocationContext});
}

describe('BaseTool.processLlmRequest', () => {
  it('leaves the request config unset when the tool has no declaration', async () => {
    const tool = new TestingTool();
    const toolContext = await createToolContext();
    const llmRequest: LlmRequest = {
      contents: [],
      toolsDict: {},
      liveConnectConfig: {},
    };

    await tool.processLlmRequest({toolContext, llmRequest});

    expect(llmRequest.config).toBeUndefined();
  });

  it('adds the tool declaration to the request config', async () => {
    const declaration: FunctionDeclaration = {
      name: 'test_tool',
      description: 'test_description',
      parameters: {
        type: Type.STRING,
        title: 'param_1',
      },
    };
    const tool = new TestingTool(declaration);
    const llmRequest: LlmRequest = {
      contents: [],
      toolsDict: {},
      liveConnectConfig: {},
    };
    const toolContext = await createToolContext();

    await tool.processLlmRequest({toolContext, llmRequest});

    const firstTool = llmRequest.config?.tools?.[0] as Tool | undefined;
    expect(firstTool?.functionDeclarations).toEqual([declaration]);
  });

  it('appends a new function declarations entry after an existing built-in tool', async () => {
    const declaration: FunctionDeclaration = {
      name: 'test_tool',
      description: 'test_description',
      parameters: {
        type: Type.STRING,
        title: 'param_1',
      },
    };
    const tool = new TestingTool(declaration);
    const llmRequest: LlmRequest = {
      contents: [],
      config: {
        tools: [{googleSearch: {}}],
      },
      toolsDict: {},
      liveConnectConfig: {},
    };
    const toolContext = await createToolContext();

    await tool.processLlmRequest({toolContext, llmRequest});

    const secondTool = llmRequest.config?.tools?.[1] as Tool | undefined;
    expect(secondTool?.functionDeclarations).toEqual([declaration]);
  });

  it('adds the declaration to the existing function declarations entry next to a built-in tool', async () => {
    const declaration: FunctionDeclaration = {
      name: 'test_tool',
      description: 'test_description',
      parameters: {
        type: Type.STRING,
        title: 'param_1',
      },
    };
    const existingDeclaration: FunctionDeclaration = {
      name: 'existing_tool',
    };
    const tool = new TestingTool(declaration);
    const llmRequest: LlmRequest = {
      contents: [],
      config: {
        tools: [
          {googleSearch: {}},
          {functionDeclarations: [existingDeclaration]},
        ],
      },
      toolsDict: {},
      liveConnectConfig: {},
    };
    const toolContext = await createToolContext();

    await tool.processLlmRequest({toolContext, llmRequest});

    const secondTool = llmRequest.config?.tools?.[1] as Tool | undefined;
    expect(secondTool?.functionDeclarations?.[1]).toEqual(declaration);
  });

  it('consolidates declarations from sequential calls into a single tool entry', async () => {
    const toolOne = new FunctionTool({
      name: 'toolOne',
      description: 'First tool.',
      parameters: z.object({query: z.string()}),
      execute: async () => 'one',
    });
    const toolTwo = new FunctionTool({
      name: 'toolTwo',
      description: 'Second tool.',
      parameters: z.object({query: z.string()}),
      execute: async () => 'two',
    });
    const toolThree = new FunctionTool({
      name: 'toolThree',
      description: 'Third tool.',
      parameters: z.object({query: z.string()}),
      execute: async () => 'three',
    });
    const llmRequest: LlmRequest = {
      contents: [],
      toolsDict: {},
      liveConnectConfig: {},
    };
    const toolContext = await createToolContext();

    await toolOne.processLlmRequest({toolContext, llmRequest});
    await toolTwo.processLlmRequest({toolContext, llmRequest});
    await toolThree.processLlmRequest({toolContext, llmRequest});

    expect(llmRequest.config?.tools).toHaveLength(1);
    expect(llmRequest.config?.tools?.[0]).toEqual({
      functionDeclarations: [
        toolOne._getDeclaration(),
        toolTwo._getDeclaration(),
        toolThree._getDeclaration(),
      ],
    });
    expect(llmRequest.toolsDict).toEqual({
      toolOne,
      toolTwo,
      toolThree,
    });
  });

  it('calls _getDeclaration once across normal registration, BuiltInTool displacement, and declarationless duplicates', async () => {
    class CountingTool extends BaseTool {
      declarationCalls = 0;

      constructor(
        name: string,
        private readonly declaration?: FunctionDeclaration,
      ) {
        super({name, description: 'Counting test tool.'});
      }

      override _getDeclaration(): FunctionDeclaration | undefined {
        this.declarationCalls += 1;
        return this.declaration;
      }

      override async runAsync(): Promise<unknown> {
        return undefined;
      }
    }

    const toolContext = await createToolContext();
    const llmRequest: LlmRequest = {
      model: 'gemini-2.5-flash',
      contents: [],
      toolsDict: {},
      liveConnectConfig: {},
    };

    const primaryTool = new CountingTool('lookupDocs', {
      name: 'lookupDocs',
      description: 'Looks up docs.',
    });
    await primaryTool.processLlmRequest({toolContext, llmRequest});
    expect(primaryTool.declarationCalls).toBe(1);

    const declarationlessDuplicate = new CountingTool('lookupDocs', undefined);
    await declarationlessDuplicate.processLlmRequest({toolContext, llmRequest});
    expect(declarationlessDuplicate.declarationCalls).toBe(1);
    expect(llmRequest.toolsDict['lookupDocs']).toBe(primaryTool);

    await GOOGLE_SEARCH.processLlmRequest({toolContext, llmRequest});
    const displacingTool = new CountingTool(GOOGLE_SEARCH.name, {
      name: GOOGLE_SEARCH.name,
      description: 'Local search override.',
    });
    await displacingTool.processLlmRequest({toolContext, llmRequest});
    expect(displacingTool.declarationCalls).toBe(1);
    expect(llmRequest.toolsDict[GOOGLE_SEARCH.name]).toBe(displacingTool);
  });
});

describe('BaseTool.customMetadata', () => {
  it('defaults customMetadata to undefined when omitted from BaseToolParams', () => {
    const tool = new TestingTool();

    expect(tool.customMetadata).toBeUndefined();
  });

  it('stores caller-provided customMetadata and supports reading and updating it', () => {
    const tool = new TestingTool(undefined, {
      manifestVersion: '1.0',
      tags: ['search', 'internal'],
    });

    expect(tool.customMetadata).toEqual({
      manifestVersion: '1.0',
      tags: ['search', 'internal'],
    });

    tool.customMetadata = {manifestVersion: '2.0'};
    expect(tool.customMetadata).toEqual({manifestVersion: '2.0'});
  });
});
