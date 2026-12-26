/**
 * Contract tests for the `web_search` agent tool (`src/agent.ts`) against a fake `LlmProvider`
 * and a fake `WebSearchProvider`.
 *
 * Issue #23 validation requirements covered here:
 * - Test that the `web_search` tool executes when the stage allowlist permits it.
 * - Test stage-level tool allowlist enforcement for `web_search`.
 * - Test that search results are preserved in the conversation context for subsequent reasoning.
 * - Test graceful handling when web search is disabled or the provider fails (no workflow crash).
 * - Test malformed search queries/arguments and empty results.
 * - Test backward compatibility: existing workflows work unchanged without a search provider.
 */
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import { Agent } from '../src/agent.js';
import type { RuntimeConfig, StageInstructions } from '../src/config.js';
import { loadStagePrompt } from '../src/config.js';
import type { SearchRequest, SearchResponse, WebSearchProvider } from '../src/search/provider.js';
import { FakeProvider, makeAppConfig, makeLlmConfig } from './helpers.js';

function makeRuntimeConfig(): RuntimeConfig {
  return {
    app: makeAppConfig(),
    token: 'test-token',
    owner: 'test-owner',
    repo: 'test-repo',
    repoPath: process.cwd(),
    llm: makeLlmConfig(),
    branchPrefix: 'ai'
  };
}

/** A scripted `WebSearchProvider` that records every request and replays canned responses or errors. */
class FakeSearchProvider implements WebSearchProvider {
  readonly name = 'fake-search';
  /** Every search request the agent sent, in order. */
  readonly requests: SearchRequest[] = [];
  private readonly script: Array<SearchResponse | Error>;

  constructor(script: Array<SearchResponse | Error>) {
    this.script = [...script];
  }

  async search(request: SearchRequest): Promise<SearchResponse> {
    this.requests.push(structuredClone(request));
    const next = this.script.shift();
    if (next === undefined) throw new Error('FakeSearchProvider exhausted its scripted responses.');
    if (next instanceof Error) throw next;
    return next;
  }
}

const issue = { number: 23, title: 'Web search tool', body: 'Do the thing.', url: 'https://example.test/23' };
const alwaysContinue = async (): Promise<boolean> => true;

const searchStage: StageInstructions = {
  instructions: 'Research external references and report.',
  allowedTools: ['web_search', 'get_environment']
};

const noSearchStage: StageInstructions = {
  instructions: 'Use only local tools.',
  allowedTools: ['get_environment']
};

describe('web_search agent tool', () => {
  test('executes web_search when the stage allowlist permits it and preserves results in the conversation context', async () => {
    const search = new FakeSearchProvider([{
      provider: 'fake-search',
      query: 'typescript generics',
      results: [
        { title: 'Handbook', url: 'https://ts.test/docs', snippet: 'Generics explained.', domain: 'ts.test', publishedDate: '2024-05-01' },
        { title: 'Reference', url: 'https://ref.test/page', snippet: '', domain: 'ref.test' }
      ]
    }]);
    const provider = new FakeProvider([
      {
        role: 'assistant',
        content: '',
        tool_calls: [{ id: 'call_1', name: 'web_search', arguments: '{"query":"typescript generics"}' }]
      },
      { role: 'assistant', content: 'STAGE_STATUS: COMPLETE' }
    ]);
    const agent = new Agent(makeRuntimeConfig(), provider, search);
    const res = await agent.runStage('tests', searchStage, issue, alwaysContinue);
    assert.equal(res.status, 'complete');
    assert.equal(res.toolCalls, 1);
    // The search request reached the provider with the model's query.
    assert.equal(search.requests.length, 1);
    assert.equal(search.requests[0]!.query, 'typescript generics');
    // Search results are preserved as a role:'tool' message visible in the next provider request,
    // so subsequent reasoning and tool calls can use them.
    const toolResults = provider.requests[1]!.messages.filter((message) => message.role === 'tool');
    assert.equal(toolResults.length, 1);
    assert.equal(toolResults[0]!.tool_name, 'web_search');
    assert.equal(toolResults[0]!.tool_call_id, 'call_1');
    assert.match(toolResults[0]!.content ?? '', /Handbook/);
    assert.match(toolResults[0]!.content ?? '', /https:\/\/ts\.test\/docs/);
    assert.match(toolResults[0]!.content ?? '', /ts\.test/);
    assert.match(toolResults[0]!.content ?? '', /Published: 2024-05-01/);
    assert.match(toolResults[0]!.content ?? '', /Generics explained\./);
  });

  test('forwards maxResults, categories, and timeRange arguments to the search provider', async () => {
    const search = new FakeSearchProvider([{ provider: 'fake-search', query: 'q', results: [] }]);
    const provider = new FakeProvider([
      {
        role: 'assistant',
        content: '',
        tool_calls: [{ id: 'call_1', name: 'web_search', arguments: '{"query":"q","maxResults":3,"categories":["news","it"],"timeRange":"week"}' }]
      },
      { role: 'assistant', content: 'STAGE_STATUS: COMPLETE' }
    ]);
    const agent = new Agent(makeRuntimeConfig(), provider, search);
    await agent.runStage('tests', searchStage, issue, alwaysContinue);
    assert.deepEqual(search.requests[0], { query: 'q', maxResults: 3, categories: ['news', 'it'], timeRange: 'week' });
  });

  test('clamps an oversized maxResults argument to the 20-result ceiling', async () => {
    const search = new FakeSearchProvider([{ provider: 'fake-search', query: 'q', results: [] }]);
    const provider = new FakeProvider([
      { role: 'assistant', content: '', tool_calls: [{ id: 'call_1', name: 'web_search', arguments: '{"query":"q","maxResults":100}' }] },
      { role: 'assistant', content: 'STAGE_STATUS: COMPLETE' }
    ]);
    const agent = new Agent(makeRuntimeConfig(), provider, search);
    await agent.runStage('tests', searchStage, issue, alwaysContinue);
    assert.equal(search.requests[0]!.maxResults, 20);
  });

  test('enforces the stage tool allowlist: web_search is rejected when not permitted', async () => {
    const search = new FakeSearchProvider([{ provider: 'fake-search', query: 'q', results: [] }]);
    const provider = new FakeProvider([
      { role: 'assistant', content: '', tool_calls: [{ id: 'call_1', name: 'web_search', arguments: '{"query":"q"}' }] },
      { role: 'assistant', content: 'STAGE_STATUS: COMPLETE' }
    ]);
    const agent = new Agent(makeRuntimeConfig(), provider, search);
    const res = await agent.runStage('tests', noSearchStage, issue, alwaysContinue);
    assert.equal(res.status, 'complete');
    // The rejected tool never reached the search provider.
    assert.equal(search.requests.length, 0);
    const toolResults = provider.requests[1]!.messages.filter((message) => message.role === 'tool');
    assert.match(toolResults[0]!.content ?? '', /TOOL_ERROR/);
    assert.match(toolResults[0]!.content ?? '', /not permitted/);
  });

  test('exposes the web_search tool definition to the provider only when the stage allows it', async () => {
    const search = new FakeSearchProvider([]);
    const allowedProvider = new FakeProvider([{ role: 'assistant', content: 'STAGE_STATUS: COMPLETE' }]);
    await new Agent(makeRuntimeConfig(), allowedProvider, search).runStage('tests', searchStage, issue, alwaysContinue);
    const allowedNames = allowedProvider.requests[0]!.tools.map((definition) => definition.function.name);
    assert.ok(allowedNames.includes('web_search'));
    const webSearchDef = allowedProvider.requests[0]!.tools.find((definition) => definition.function.name === 'web_search');
    // The tool description marks results as untrusted external data.
    assert.match(webSearchDef!.function.description ?? '', /untrusted/i);
    assert.deepEqual(webSearchDef!.function.parameters.required, ['query']);

    const deniedProvider = new FakeProvider([{ role: 'assistant', content: 'STAGE_STATUS: COMPLETE' }]);
    await new Agent(makeRuntimeConfig(), deniedProvider, search).runStage('tests', noSearchStage, issue, alwaysContinue);
    const deniedNames = deniedProvider.requests[0]!.tools.map((definition) => definition.function.name);
    assert.equal(deniedNames.includes('web_search'), false);
  });

  test('reports a graceful TOOL_ERROR when web search is disabled (no search provider injected)', async () => {
    const provider = new FakeProvider([
      { role: 'assistant', content: '', tool_calls: [{ id: 'call_1', name: 'web_search', arguments: '{"query":"q"}' }] },
      { role: 'assistant', content: 'STAGE_STATUS: COMPLETE' }
    ]);
    const agent = new Agent(makeRuntimeConfig(), provider);
    const res = await agent.runStage('tests', searchStage, issue, alwaysContinue);
    // Search failures do not crash the agent workflow: the stage still completes.
    assert.equal(res.status, 'complete');
    const toolResults = provider.requests[1]!.messages.filter((message) => message.role === 'tool');
    assert.match(toolResults[0]!.content ?? '', /TOOL_ERROR/);
    assert.match(toolResults[0]!.content ?? '', /Web search is disabled/i);
  });

  test('reports a graceful TOOL_ERROR when the search provider fails and the stage continues', async () => {
    const search = new FakeSearchProvider([new Error('Searxng search timed out after 5000ms.')]);
    const provider = new FakeProvider([
      { role: 'assistant', content: '', tool_calls: [{ id: 'call_1', name: 'web_search', arguments: '{"query":"q"}' }] },
      { role: 'assistant', content: 'STAGE_STATUS: COMPLETE' }
    ]);
    const agent = new Agent(makeRuntimeConfig(), provider, search);
    const res = await agent.runStage('tests', searchStage, issue, alwaysContinue);
    assert.equal(res.status, 'complete');
    const toolResults = provider.requests[1]!.messages.filter((message) => message.role === 'tool');
    assert.match(toolResults[0]!.content ?? '', /TOOL_ERROR/);
    assert.match(toolResults[0]!.content ?? '', /timed out after 5000ms/);
  });

  test('reports empty search results gracefully', async () => {
    const search = new FakeSearchProvider([{ provider: 'fake-search', query: 'nothing', results: [] }]);
    const provider = new FakeProvider([
      { role: 'assistant', content: '', tool_calls: [{ id: 'call_1', name: 'web_search', arguments: '{"query":"nothing"}' }] },
      { role: 'assistant', content: 'STAGE_STATUS: COMPLETE' }
    ]);
    const agent = new Agent(makeRuntimeConfig(), provider, search);
    const res = await agent.runStage('tests', searchStage, issue, alwaysContinue);
    assert.equal(res.status, 'complete');
    const toolResults = provider.requests[1]!.messages.filter((message) => message.role === 'tool');
    assert.match(toolResults[0]!.content ?? '', /No web search results/);
  });

  test('rejects malformed web_search arguments with TOOL_ERROR without calling the provider', async () => {
    const search = new FakeSearchProvider([]);
    const provider = new FakeProvider([
      {
        role: 'assistant',
        content: '',
        tool_calls: [
          { id: 'call_1', name: 'web_search', arguments: '{}' }, // missing required query
          { id: 'call_2', name: 'web_search', arguments: '{"query":"q","timeRange":"decade"}' }, // invalid timeRange
          { id: 'call_3', name: 'web_search', arguments: '{"query":"q","maxResults":0}' }, // maxResults below 1
          { id: 'call_4', name: 'web_search', arguments: '{"query":"q","categories":["ok", 42]}' } // non-string category
        ]
      },
      { role: 'assistant', content: 'STAGE_STATUS: COMPLETE' }
    ]);
    const agent = new Agent(makeRuntimeConfig(), provider, search);
    const res = await agent.runStage('tests', searchStage, issue, alwaysContinue);
    assert.equal(res.status, 'complete');
    assert.equal(search.requests.length, 0);
    const toolResults = provider.requests[1]!.messages.filter((message) => message.role === 'tool');
    assert.equal(toolResults.length, 4);
    assert.ok(toolResults.every((message) => (message.content ?? '').includes('TOOL_ERROR')));
    assert.match(toolResults[0]!.content ?? '', /query must be a non-empty string/);
    assert.match(toolResults[1]!.content ?? '', /timeRange must be one of day, week, month, or year/);
    assert.match(toolResults[2]!.content ?? '', /maxResults must be an integer between 1 and 20/);
    assert.match(toolResults[3]!.content ?? '', /categories must be an array of non-empty strings/);
  });

  test('backward compatibility: existing workflows run unchanged without a search provider', async () => {
    // The default Agent construction (no search provider) still supports the pre-existing tools.
    const provider = new FakeProvider([
      { role: 'assistant', content: '', tool_calls: [{ id: 'call_1', name: 'get_environment', arguments: '{}' }] },
      { role: 'assistant', content: 'STAGE_STATUS: COMPLETE' }
    ]);
    const agent = new Agent(makeRuntimeConfig(), provider);
    const res = await agent.runStage('tests', noSearchStage, issue, alwaysContinue);
    assert.equal(res.status, 'complete');
    const toolResults = provider.requests[1]!.messages.filter((message) => message.role === 'tool');
    assert.match(toolResults[0]!.content ?? '', /platform/);
  });
});

describe('stage front matter allowlists for web_search', () => {
  test('design and implementation stages allow web_search; tests, github-push, and review do not', () => {
    assert.ok(loadStagePrompt('design').allowedTools.includes('web_search'));
    assert.ok(loadStagePrompt('implementation').allowedTools.includes('web_search'));
    assert.equal(loadStagePrompt('tests').allowedTools.includes('web_search'), false);
    assert.equal(loadStagePrompt('github-push').allowedTools.includes('web_search'), false);
    assert.equal(loadStagePrompt('review').allowedTools.includes('web_search'), false);
  });
});
