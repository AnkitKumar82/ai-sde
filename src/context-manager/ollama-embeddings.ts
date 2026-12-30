import type { EmbeddingProvider } from './interfaces.js';
import type { Embedding } from './types.js';

/** Default per-request timeout in milliseconds for an Ollama embedding request. */
const DEFAULT_TIMEOUT_MS = 120_000;
/** Default number of texts sent per `/api/embed` request when batching. */
const DEFAULT_BATCH_SIZE = 64;
/** Maximum characters of an Ollama error body retained in a sanitized error message. */
const ERROR_BODY_LIMIT = 500;

/** Optional tuning knobs for {@link OllamaEmbeddingProvider}; every field has a safe default. */
export type OllamaEmbeddingOptions = {
  /** Per-request timeout in milliseconds; enforced with an abort controller. Defaults to 120000. */
  timeoutMs?: number;
  /** Maximum number of texts per request; larger inputs are split into sequential batches. Defaults to 64. */
  batchSize?: number;
  /** When set, every returned vector must have exactly this many components; otherwise the call fails. */
  expectedDimensions?: number;
};

/**
 * Ollama embedding provider backed by the local `/api/embed` endpoint.
 * This adapter owns the Ollama-specific request body, response parsing, batching, and
 * error mapping; consumers interact only with the common `EmbeddingProvider` interface,
 * so the provider can be replaced without modifying any other component.
 *
 * Behavior notes:
 * - An empty input array resolves to `[]` without performing any request.
 * - Inputs larger than `batchSize` are embedded in sequential batches; output order and
 *   count always match the input order and count.
 * - Empty or whitespace-only strings inside a non-empty batch are passed through to Ollama
 *   unchanged (the server decides how to embed them); only the whole-empty-array case
 *   short-circuits locally.
 * - Query and document embeddings must use the same model to be comparable; that is a
 *   property of the configured model, not something enforceable at runtime beyond the
 *   consistency checks performed here.
 */
export class OllamaEmbeddingProvider implements EmbeddingProvider {
  /** Stable provider identifier used in configuration and logs. */
  readonly name = 'ollama';
  /** Effective per-request timeout in milliseconds. */
  private readonly timeoutMs: number;
  /** Effective maximum number of texts per request. */
  private readonly batchSize: number;
  /** Optional required vector length; when set, mismatched vectors are rejected. */
  private readonly expectedDimensions?: number;

  /**
   * Creates an Ollama embedding provider.
   * @param baseUrl Base URL of the Ollama server, e.g. `http://127.0.0.1:11434`; trailing slashes are ignored.
   * @param model Embedding model name/tag, e.g. `nomic-embed-text` or `mxbai-embed-large`.
   * @param options Optional timeout, batch size, and expected-dimension settings.
   */
  constructor(
    private readonly baseUrl: string,
    private readonly model: string,
    options: OllamaEmbeddingOptions = {}
  ) {
    this.timeoutMs = options.timeoutMs && options.timeoutMs > 0 ? options.timeoutMs : DEFAULT_TIMEOUT_MS;
    this.batchSize = options.batchSize && options.batchSize > 0 ? Math.trunc(options.batchSize) : DEFAULT_BATCH_SIZE;
    this.expectedDimensions = options.expectedDimensions;
  }

  /**
   * Embeds a batch of texts through the Ollama `/api/embed` endpoint.
   * @param texts Texts to embed; order is preserved. An empty array resolves to `[]` without any request.
   * @returns One `Embedding` per input text, in the same order as `texts`.
   * @throws With a sanitized, credential-free error describing timeouts, connection failures, HTTP errors, or malformed responses.
   * Processing: splits the input into sequential batches, posts each to `/api/embed` with an abort timer,
   * validates every returned vector, and concatenates the results in input order.
   */
  async embed(texts: string[]): Promise<Embedding[]> {
    if (texts.length === 0) return [];
    const embeddings: Embedding[] = [];
    for (let start = 0; start < texts.length; start += this.batchSize) {
      const batch = texts.slice(start, start + this.batchSize);
      const vectors = await this.embedBatch(batch);
      for (const vector of vectors) {
        embeddings.push({ vector, dimensions: vector.length, model: this.model });
      }
    }
    return embeddings;
  }

  /**
   * Embeds one batch of texts in a single `/api/embed` request.
   * @param batch Non-empty batch of texts to embed.
   * @returns One validated vector per input text, in batch order.
   * @throws With a sanitized error describing timeouts, connection failures, HTTP errors, or malformed responses.
   * Processing: posts the request with an abort timer, validates the response shape, vector count,
   * component values, and dimension consistency, then returns the raw vectors.
   */
  private async embedBatch(batch: string[]): Promise<number[][]> {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), this.timeoutMs);
    try {
      const response = await fetch(`${this.baseUrl.replace(/\/$/, '')}/api/embed`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        signal: controller.signal,
        body: JSON.stringify({ model: this.model, input: batch, stream: false })
      });
      if (!response.ok) {
        const body = (await response.text()).slice(0, ERROR_BODY_LIMIT);
        const hint = response.status === 404
          ? ' The /api/embed endpoint may not be supported by the installed Ollama version; upgrade Ollama or check the server URL.'
          : '';
        throw new Error(`Ollama embedding HTTP ${response.status}: ${body}${hint}`);
      }
      const data = await response.json() as unknown;
      if (!data || typeof data !== 'object' || !Array.isArray((data as { embeddings?: unknown }).embeddings)) {
        throw new Error('Ollama returned a malformed response: expected a JSON object with an "embeddings" array.');
      }
      const rawVectors = (data as { embeddings: unknown[] }).embeddings;
      if (rawVectors.length !== batch.length) {
        throw new Error(`Ollama returned ${rawVectors.length} embeddings for ${batch.length} input texts.`);
      }
      return this.validateVectors(rawVectors);
    } catch (error) {
      throw this.describeError(error);
    } finally {
      clearTimeout(timer);
    }
  }

  /**
   * Validates the raw vectors returned by `/api/embed`.
   * @param rawVectors Raw `embeddings` array from the Ollama response.
   * @returns The validated vectors, in input order.
   * @throws If any vector is empty, contains non-finite components, or differs in length from the first vector
   *   (or from the configured `expectedDimensions`).
   * Processing: checks each vector's type and components, then enforces a single consistent dimension across
   * the batch and against the configured expectation.
   */
  private validateVectors(rawVectors: unknown[]): number[][] {
    const vectors: number[][] = [];
    for (const raw of rawVectors) {
      if (!Array.isArray(raw) || raw.length === 0 || !raw.every((component: unknown) => typeof component === 'number' && Number.isFinite(component))) {
        throw new Error('Ollama returned a malformed embedding: expected a non-empty array of finite numbers.');
      }
      const vector = raw as number[];
      if (vectors.length > 0 && vector.length !== vectors[0].length) {
        throw new Error(`Ollama returned inconsistent embedding dimensions: ${vectors[0].length} and ${vector.length}.`);
      }
      vectors.push(vector);
    }
    if (this.expectedDimensions !== undefined && vectors.length > 0 && vectors[0].length !== this.expectedDimensions) {
      throw new Error(`Ollama embedding model "${this.model}" produced ${vectors[0].length}-dimensional vectors, but ${this.expectedDimensions} dimensions were expected.`);
    }
    return vectors;
  }

  /**
   * Maps transport/HTTP failures to a concise, credential-free error message.
   * @param error Unknown value thrown by fetch or response parsing.
   * @returns An Error suitable for the manager's error status path.
   * Processing: detects aborts (timeout) and connection failures (unreachable server), preserves
   * HTTP status details, and otherwise wraps the underlying message; never echoes credentials.
   */
  private describeError(error: unknown): Error {
    if (error instanceof Error && error.name === 'AbortError') {
      return new Error(`Ollama embedding request timed out after ${this.timeoutMs}ms.`);
    }
    // Errors already sanitized inside this adapter (HTTP status, malformed response, count/dimension
    // mismatches) are actionable as-is; wrapping them again would only add noise.
    if (error instanceof Error && (error.message.startsWith('Ollama embedding HTTP') || error.message.startsWith('Ollama returned'))) {
      return error;
    }
    const detail = error instanceof Error ? error.message : String(error);
    const code = (error as NodeJS.ErrnoException | undefined)?.code;
    if (error instanceof TypeError || code === 'ECONNREFUSED' || code === 'ECONNRESET' || code === 'ENOTFOUND') {
      return new Error(`Could not reach the Ollama server at ${this.baseUrl}. Is Ollama running? Start it with \`ollama serve\` and pull the model (${this.model}).`);
    }
    return new Error(`Ollama embedding request failed: ${detail}`);
  }
}