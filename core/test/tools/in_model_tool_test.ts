/**
 * @license
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import {
  FunctionTool,
  GOOGLE_SEARCH,
  IN_MODEL_TOOL_SYMBOL as IN_MODEL_TOOL_SYMBOL_FROM_PACKAGE,
  isInModelTool as isInModelToolFromPackage,
} from '@google/adk';
import {describe, expect, it} from 'vitest';
import {
  IN_MODEL_TOOL_SYMBOL,
  isInModelTool,
} from '../../src/tools/in_model_tool.js';

describe('isInModelTool', () => {
  it('re-exports IN_MODEL_TOOL_SYMBOL and isInModelTool from the package entry point', () => {
    expect(IN_MODEL_TOOL_SYMBOL_FROM_PACKAGE).toBe(IN_MODEL_TOOL_SYMBOL);
    expect(isInModelToolFromPackage).toBe(isInModelTool);
  });

  it('returns true for BuiltInTool instances and objects marked with IN_MODEL_TOOL_SYMBOL', () => {
    expect(isInModelTool(GOOGLE_SEARCH)).toBe(true);
    expect(isInModelTool({[IN_MODEL_TOOL_SYMBOL]: true})).toBe(true);
  });

  it('returns false for callable tools, false markers, null, and primitives', () => {
    const callableTool = new FunctionTool({
      name: 'lookupWeather',
      description: 'Looks up weather.',
      execute: async () => 'sunny',
    });

    expect(isInModelTool(callableTool)).toBe(false);
    expect(isInModelTool({[IN_MODEL_TOOL_SYMBOL]: false})).toBe(false);
    expect(isInModelTool({})).toBe(false);
    expect(isInModelTool(null)).toBe(false);
    expect(isInModelTool(undefined)).toBe(false);
    expect(isInModelTool('google_search')).toBe(false);
    expect(isInModelTool(42)).toBe(false);
  });
});
