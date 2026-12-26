/**
 * Contract tests for the agent orchestration layer (`src/agent.ts`) against a fake `LlmProvider`.
 *
 * These tests prove the agent loop is provider-independent: the same allowlist enforcement,
 * tool-call correlation, conversation continuity, checkpointing, and STAGE_STATUS protocol work
 * for any provider implementing the common interface. No network or credentials are required.
 *
 * Issue #22 validation requirements covered here:
 * - Test tool calling through the provider abstraction.
 * - Test multiple tool calls in a single assistant response.
 * - Test conversation continuity across multiple tool-calling rounds.
 * - Test tool result correlation using tool call IDs.
 * - Test existing stage-level tool allowlist enforcement.
 * - Test provider-specific error handling surfaces as a protocol_error stage result.
 */
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import { Agent } from '../src/agent.js';
import type { RuntimeConfig, StageInstructions } from '../src/config.js';
import type { ChatMessage } from '../src/llm/provider.js';
import { FakeProvider, makeAppConfig, makeLlmConfig } from './helpers.js';

function makeRuntimeConfig(overrides: { agent?: Partial<ReturnType<typeof makeAppConfig>['agent']> } = {}): RuntimeConfig {
  return {
    app: makeAppConfig(overrides.agent ?? {}),
    token: 'test-token',
    owner: 'test-owner',
    repo: 'test-repo',
    repoPath: process.cwd(),
    llm: makeLlmConfig(),
    branchPrefix: 'ai'
  };
}

const stageInstructions: StageInstructions = {
  instructions: 'Read the package.json file and report.',
  allowedTools: ['read_file', 'get_environment']
};

const issue = { number: 1, title: 'Test issue', body: 'Do the thing.', url: 'https://example.test/1' };
const alwaysContinue = async (): Promise<boolean> => true;

describe('Agent orchestration (provider-independent)', () => {
  test('executes multiple tool calls from one assistant response and completes via STAGE_STATUS', async () => {
    const provider = new FakeProvider([
      {
        role: 'assistant',
        content: '',
        tool_calls: [
          { id: 'call_1', name: 'read_file', arguments: '{"path":"package.json"}' },
          { id: 'call_2', name: 'get_environment', arguments: '{}' }
        ]
      },
      { role: 'assistant', content: 'All done.\nSTAGE_STATUS: COMPLETE' }
    ]);
    const agent = new Agent(makeRuntimeConfig(), provider);
    const res = await agent.runStage('tests', stageInstructions, issue, alwaysContinue);
    assert.equal(res.status, 'complete');
    assert.equal(res.toolCalls, 2);
    assert.equal(res.rounds, 2);
    // Conversation continuity: the second request contains the assistant tool-call message and both tool results.
    const secondRequest = provider.requests[1]!;
    const toolResults = secondRequest.messages.filter((message) => message.role === 'tool');
    assert.equal(toolResults.length, 2);
    // Tool result correlation: each result carries the originating call ID and tool name.
    assert.deepEqual(toolResults.map((message) => message.tool_call_id).sort(), ['call_1', 'call_2']);
    assert.deepEqual(toolResults.map((message) => message.tool_name).sort(), ['get_environment', 'read_file']);
    // The allowed tool actually executed against the repository.
    const readResult = toolResults.find((message) => message.tool_name === 'read_file');
    assert.match(readResult!.content ?? '', /local-sde-cli/);
  });

  test('enforces the stage tool allowlist: disallowed tools produce TOOL_ERROR and are not executed', async () => {
    const provider = new FakeProvider([
      {
        role: 'assistant',
        content: '',
        tool_calls: [
          { id: 'call_bad', name: 'run_command', arguments: '{"program":"cmd","args":["/c","echo pwned"]}' },
          { id: 'call_good', name: 'get_environment', arguments: '{}' }
        ]
      },
      { role: 'assistant', content: 'STAGE_STATUS: COMPLETE' }
    ]);
    const agent = new Agent(makeRuntimeConfig(), provider);
    const res = await agent.runStage('tests', stageInstructions, issue, alwaysContinue);
    assert.equal(res.status, 'complete');
    const toolResults = provider.requests[1]!.messages.filter((message) => message.role === 'tool');
    const bad = toolResults.find((message) => message.tool_name === 'run_command');
    assert.match(bad!.content ?? '', /TOOL_ERROR/);
    assert.match(bad!.content ?? '', /not permitted/);
    const good = toolResults.find((message) => message.tool_name === 'get_environment');
    assert.match(good!.content ?? '', /platform/);
  });

  test('passes temperature, timeout, numCtx, and only allowlisted tool definitions to the provider', async () => {
    const provider = new FakeProvider([{ role: 'assistant', content: 'STAGE_STATUS: COMPLETE' }]);
    const cfg = makeRuntimeConfig({ agent: { temperature: 0.55, numCtx: 4096 } });
    // The agent sources the per-request timeout from the resolved provider settings, not app.agent.
    cfg.llm.providers.ollama.timeoutMs = 12345;
    const agent = new Agent(cfg, provider);
    await agent.runStage('tests', stageInstructions, issue, alwaysContinue);
    const request = provider.requests[0]!;
    assert.equal(request.temperature, 0.55);
    assert.equal(request.timeoutMs, 12345);
    assert.equal(request.numCtx, 4096);
    assert.deepEqual(request.tools.map((definition) => definition.function.name).sort(), ['get_environment', 'read_file']);
  });

  test('maps provider failures to a protocol_error stage result', async () => {
    const provider = new FakeProvider([new Error('Ollama HTTP 500: boom')]);
    const agent = new Agent(makeRuntimeConfig(), provider);
    const res = await agent.runStage('tests', stageInstructions, issue, alwaysContinue);
    assert.equal(res.status, 'protocol_error');
    assert.match(res.text, /Ollama HTTP 500/);
  });

  test('ends with protocol_error when the model repeatedly omits the STAGE_STATUS protocol', async () => {
    const provider = new FakeProvider([
      { role: 'assistant', content: 'I did some work but forgot the status line.' },
      { role: 'assistant', content: 'Still no status line.' },
      { role: 'assistant', content: 'And again, no status line.' }
    ]);
    const agent = new Agent(makeRuntimeConfig(), provider);
    const res = await agent.runStage('tests', stageInstructions, issue, alwaysContinue);
    assert.equal(res.status, 'protocol_error');
    assert.match(res.text, /repeatedly omitted the stage status protocol/i);
  });

  test('stops with user_stopped when the human declines the checkpoint', async () => {
    const provider = new FakeProvider([
      { role: 'assistant', content: '', tool_calls: [{ id: 'call_1', name: 'get_environment', arguments: '{}' }] },
      { role: 'assistant', content: 'STAGE_STATUS: COMPLETE' }
    ]);
    const cfg = makeRuntimeConfig({ agent: { humanCheckpointEveryToolCalls: 1 } });
    const agent = new Agent(cfg, provider);
    const res = await agent.runStage('tests', stageInstructions, issue, async () => false);
    assert.equal(res.status, 'user_stopped');
    assert.match(res.text, /checkpoint/);
  });

  test('preserves conversation history across multiple tool-calling rounds', async () => {
    const provider = new FakeProvider([
      { role: 'assistant', content: '', tool_calls: [{ id: 'r1c1', name: 'get_environment', arguments: '{}' }] },
      { role: 'assistant', content: '', tool_calls: [{ id: 'r2c1', name: 'read_file', arguments: '{"path":"package.json"}' }] },
      { role: 'assistant', content: 'STAGE_STATUS: COMPLETE' }
    ]);
    const agent = new Agent(makeRuntimeConfig(), provider);
    const res = await agent.runStage('tests', stageInstructions, issue, alwaysContinue);
    assert.equal(res.status, 'complete');
    assert.equal(res.rounds, 3);
    assert.equal(res.toolCalls, 2);
    // Each successive request grows: round 2 sees round 1's assistant message + tool result; round 3 sees both rounds.
    assert.equal(provider.requests[0]!.messages.length, 2); // system + user
    assert.equal(provider.requests[1]!.messages.length, 4); // + assistant tool call + tool result
    assert.equal(provider.requests[2]!.messages.length, 6); // + second assistant tool call + tool result
  });
});