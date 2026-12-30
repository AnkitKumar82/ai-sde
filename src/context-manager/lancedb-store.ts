/**
 * LanceDB-backed `VectorStore` implementation: persistent local vector storage for indexed
 * repository chunks and their embeddings.
 *
 * This adapter owns every LanceDB-specific concern — connection lifecycle, table creation,
 * schema versioning, dimension validation, predicate construction, and error mapping — so no
 * vendor type leaks past the `VectorStore` boundary (mirroring `OllamaEmbeddingProvider` for
 * embeddings). Consumers interact only with the common interfaces in `./interfaces.ts`, so the
 * storage backend can be replaced without changing the manager, the indexer, or any consumer.
 *
 * Behavior notes:
 * - The database is a local embedded LanceDB directory (`.lclSDE/vectors/` by default); no
 *   separately managed database server is required.
 * - Chunk rows are keyed by the chunker's stable content-hash identifier (`chunk.id`), so
 *   repeated indexing upserts in place and never creates duplicate chunks.
 * - The document-chunks table is created on the first non-empty `upsert` (schema inferred from
 *   the first batch); every row carries the full chunk shape plus the embedding vector.
 * - A small `_meta` table stores the schema version; opening a database written by a newer,
 *   incompatible version fails with an actionable error (mirroring `parseIndexState`).
 */
import fs from 'node:fs/promises';
import * as lancedb from '@lancedb/lancedb';
import type { FilterableVectorStore, VectorStore, VectorStoreDeleter, VectorStoreFilter } from './interfaces.js';
import type { Chunk, Embedding, SearchResult } from './types.js';

/** Name of the LanceDB table holding indexed document chunks and their embeddings. */
export const DOCUMENT_CHUNKS_TABLE = 'document_chunks';

/** Name of the small LanceDB table holding the schema-version marker row. */
export const SCHEMA_META_TABLE = '_meta';

/** Current vector schema version written by this adapter; bump only with a migration path. */
export const VECTOR_SCHEMA_VERSION = 1;

/** Maximum number of chunk identifiers per `IN` predicate when deleting before an upsert. */
const DELETE_BATCH_SIZE = 500;

/** Connection type derived from the installed bindings, so no vendor type name is assumed. */
type LanceConnection = Awaited<ReturnType<typeof lancedb.connect>>;

/** Table type derived from the installed bindings. */
type LanceTable = Awaited<ReturnType<LanceConnection['openTable']>>;

/** One persisted document-chunk row: the full chunk shape plus the embedding vector. */
type ChunkRow = {
  id: string;
  documentId: string;
  text: string;
  order: number;
  startLine: number | null;
  endLine: number | null;
  filePath: string | null;
  language: string | null;
  type: string | null;
  vector: number[];
};

/** Options for {@link LanceDBVectorStore}; every field except `path` has a safe default. */
export type LanceDBVectorStoreOptions = {
  /** Absolute path to the directory holding the LanceDB database files (e.g. `.lclSDE/vectors/`). */
  path: string;
  /** Optional expected vector length; when set, vectors with a different length are rejected. */
  dimensions?: number;
  /** Optional document-chunks table name; defaults to `document_chunks`. */
  tableName?: string;
};

/**
 * LanceDB-backed vector store implementing the `VectorStore` interface plus the optional
 * `VectorStoreDeleter` and `FilterableVectorStore` capabilities.
 *
 * The connection is opened lazily on first use and the document-chunks table is created on the
 * first non-empty write, so constructing the store never touches the disk. All operations are
 * safe to call after `close()`: the store transparently re-opens the database, which is also
 * how persistence across application restarts is exercised.
 */
export class LanceDBVectorStore implements VectorStore, VectorStoreDeleter, FilterableVectorStore {
  private readonly directory: string;
  private readonly expectedDimensions: number | undefined;
  private readonly tableName: string;
  private connection: LanceConnection | undefined;
  private documentTable: LanceTable | undefined;
  /** Vector length established by the first stored batch when no expectation is configured. */
  private establishedDimensions: number | undefined;
  private readyPromise: Promise<void> | undefined;

  /**
   * Creates a LanceDB vector store. No disk access happens until the first operation.
   * @param options Storage location and optional dimension/table-name overrides.
   */
  constructor(options: LanceDBVectorStoreOptions) {
    this.directory = options.path;
    this.expectedDimensions = options.dimensions;
    this.tableName = options.tableName ?? DOCUMENT_CHUNKS_TABLE;
  }

  /**
   * Inserts or replaces the given chunks and their embeddings.
   * @param entries Chunk/embedding pairs to store; chunks are identified by `chunk.id`.
   * @returns Resolves when all entries are durable in the store.
   * @throws With a sanitized error on dimension mismatch or a backing-store failure.
   * Processing: validates every vector's dimension, deletes any rows whose `id` already exists
   * (so repeated indexing upserts in place and never duplicates chunks), then adds the batch.
   */
  async upsert(entries: Array<{ chunk: Chunk; embedding: Embedding }>): Promise<void> {
    if (entries.length === 0) return;
    await this.ensureReady();
    const rows = entries.map((entry) => this.toRow(entry.chunk, entry.embedding));
    const table = await this.ensureDocumentTable(rows);
    // Dedup by chunk id: remove any previously stored rows with the same identifiers before
    // adding the new batch. The chunker's identifiers are stable content hashes, so this is
    // what guarantees "duplicate chunks are not created during repeated indexing".
    const ids = rows.map((row) => row.id);
    for (let start = 0; start < ids.length; start += DELETE_BATCH_SIZE) {
      const batch = ids.slice(start, start + DELETE_BATCH_SIZE);
      await this.deleteRows(table, `${quoteSqlIdentifier('id')} IN (${batch.map(quoteSqlString).join(', ')})`);
    }
    await this.addRows(table, rows);
  }

  /**
   * Returns the `topK` most similar stored chunks to the query embedding.
   * @param embedding Query embedding produced by an `EmbeddingProvider`.
   * @param topK Maximum number of results to return; values below 1 resolve to `[]`.
   * @returns Ranked results ordered by descending score; may be empty when nothing matches.
   * @throws With a sanitized error on dimension mismatch or a backing-store failure.
   */
  async query(embedding: Embedding, topK: number): Promise<SearchResult[]> {
    return this.searchRows(embedding, topK, undefined);
  }

  /**
   * Returns the `topK` most similar stored chunks to the query embedding, restricted to chunks
   * matching the provider-neutral metadata filter.
   * @param embedding Query embedding produced by an `EmbeddingProvider`.
   * @param topK Maximum number of results to return; values below 1 resolve to `[]`.
   * @param filter Metadata filter; only the fields present are applied.
   * @returns Ranked results ordered by descending score; may be empty when nothing matches.
   * @throws With a sanitized error on dimension mismatch, an unsupported filter, or a
   *   backing-store failure.
   */
  async queryFiltered(embedding: Embedding, topK: number, filter: VectorStoreFilter): Promise<SearchResult[]> {
    return this.searchRows(embedding, topK, this.buildFilterClause(filter));
  }

  /**
   * Removes every stored chunk belonging to one document.
   * @param documentId Identifier of the `Document` whose chunks should be deleted.
   * @returns Resolves when the deletion is durable; deleting an unknown document is a no-op.
   * @throws With a sanitized error if the backing store rejects the deletion.
   */
  async delete(documentId: string): Promise<void> {
    await this.ensureReady();
    const table = await this.resolveDocumentTable();
    if (table === undefined) return;
    await this.deleteRows(table, `${quoteSqlIdentifier('documentId')} = ${quoteSqlString(documentId)}`);
  }

  /**
   * Removes the stored chunk with the given identifier (`VectorStoreDeleter` capability).
   * @param chunkId Identifier of the chunk to delete.
   * @returns Resolves when the deletion is durable; deleting an unknown chunk is a no-op.
   * @throws With a sanitized error if the backing store rejects the deletion.
   */
  async deleteByChunkId(chunkId: string): Promise<void> {
    await this.ensureReady();
    const table = await this.resolveDocumentTable();
    if (table === undefined) return;
    await this.deleteRows(table, `${quoteSqlIdentifier('id')} = ${quoteSqlString(chunkId)}`);
  }

  /**
   * Removes every stored chunk whose source file path matches (`VectorStoreDeleter` capability).
   * @param filePath Repository-relative path of the source file (forward slashes).
   * @returns Resolves when the deletion is durable; deleting an unknown path is a no-op.
   * @throws With a sanitized error if the backing store rejects the deletion.
   */
  async deleteByFilePath(filePath: string): Promise<void> {
    await this.ensureReady();
    const table = await this.resolveDocumentTable();
    if (table === undefined) return;
    await this.deleteRows(table, `${quoteSqlIdentifier('filePath')} = ${quoteSqlString(filePath)}`);
  }

  /**
   * Reports how many chunks are currently stored.
   * @returns The total number of stored chunks; 0 when the table does not exist yet.
   * @throws With a sanitized error if the backing store cannot report its size.
   */
  async count(): Promise<number> {
    await this.ensureReady();
    const table = await this.resolveDocumentTable();
    if (table === undefined) return 0;
    return table.countRows();
  }

  /**
   * Closes the underlying database connection. Idempotent; subsequent operations transparently
   * re-open the database, which is how persistence across application restarts is exercised.
   * @returns Resolves when the connection is closed (or was already closed).
   */
  async close(): Promise<void> {
    const connection = this.connection;
    this.connection = undefined;
    this.documentTable = undefined;
    this.readyPromise = undefined;
    if (connection === undefined) return;
    // The bindings declare `close(): void`; route through `unknown` so the cast does not depend
    // on the exact declared return type, and await defensively in case a future version returns
    // a promise.
    const close = (connection as unknown as { close?: () => void | Promise<void> }).close;
    if (typeof close === 'function') await close.call(connection);
  }

  /**
   * Opens the connection lazily and verifies the schema version. The initialization promise is
   * cached so concurrent operations share one connection attempt; a failed attempt is discarded
   * so the next operation retries.
   * @returns Resolves when the store is ready for use.
   */
  private async ensureReady(): Promise<void> {
    if (this.readyPromise === undefined) {
      this.readyPromise = this.initialize().catch((error: unknown) => {
        this.readyPromise = undefined;
        throw error;
      });
    }
    await this.readyPromise;
  }

  /**
   * Creates the storage directory, opens the embedded database, and verifies the schema version.
   * @throws With a sanitized error if the directory cannot be created, the database cannot be
   *   opened, or the stored schema version is unsupported.
   */
  private async initialize(): Promise<void> {
    await fs.mkdir(this.directory, { recursive: true });
    try {
      this.connection = await lancedb.connect(this.directory);
    } catch (error) {
      throw this.describeError(`Could not open the LanceDB database at ${this.directory}`, error);
    }
    await this.ensureSchemaVersion();
  }

  /**
   * Ensures the `_meta` table exists and carries the supported schema version.
   * @throws If the stored schema version differs from `VECTOR_SCHEMA_VERSION`.
   * Processing: creates the meta table with the current version on first use; on later opens,
   * reads the marker row and rejects versions this build cannot interpret (mirroring
   * `parseIndexState`'s version check).
   */
  private async ensureSchemaVersion(): Promise<void> {
    const connection = this.connection;
    if (connection === undefined) throw new Error('LanceDB vector store is not connected.');
    const names = await connection.tableNames();
    if (!names.includes(SCHEMA_META_TABLE)) {
      await connection.createTable(SCHEMA_META_TABLE, [{ version: VECTOR_SCHEMA_VERSION }]);
      return;
    }
    const metaTable = await connection.openTable(SCHEMA_META_TABLE);
    const rows = await this.readAllRows(metaTable, 1);
    const stored = rows.length > 0 ? Number((rows[0] as { version?: unknown }).version) : Number.NaN;
    if (stored !== VECTOR_SCHEMA_VERSION) {
      throw new Error(
        `Unsupported vector schema version: ${String((rows[0] as { version?: unknown } | undefined)?.version ?? '(missing)')}; supported version: ${VECTOR_SCHEMA_VERSION}.`
      );
    }
  }

  /**
   * Returns the document-chunks table, creating it from the first batch on first use.
   * @param rows The first batch of rows; used to infer the table schema when the table is absent.
   * @returns The open document-chunks table.
   */
  private async ensureDocumentTable(rows: ChunkRow[]): Promise<LanceTable> {
    if (this.documentTable !== undefined) return this.documentTable;
    const connection = this.connection;
    if (connection === undefined) throw new Error('LanceDB vector store is not connected.');
    const names = await connection.tableNames();
    if (!names.includes(this.tableName)) {
      try {
        this.documentTable = await connection.createTable(this.tableName, rows);
      } catch (error) {
        throw this.describeError(`Could not create the "${this.tableName}" table`, error);
      }
    } else {
      this.documentTable = await connection.openTable(this.tableName);
    }
    // The first stored batch establishes the vector dimension when no expectation is configured.
    if (this.establishedDimensions === undefined && rows.length > 0) {
      this.establishedDimensions = rows[0]!.vector.length;
    }
    return this.documentTable;
  }

  /**
   * Resolves the document-chunks table when it already exists on disk, without creating it.
   * This is what makes read paths (`count`, `query`, deletions) work on a fresh instance over a
   * database written by a previous run: the table field is only populated by writes, so reads
   * must open the persisted table explicitly.
   * @returns The open document-chunks table, or `undefined` when the table does not exist yet.
   */
  private async resolveDocumentTable(): Promise<LanceTable | undefined> {
    if (this.documentTable !== undefined) return this.documentTable;
    const connection = this.connection;
    if (connection === undefined) throw new Error('LanceDB vector store is not connected.');
    const names = await connection.tableNames();
    if (!names.includes(this.tableName)) return undefined;
    this.documentTable = await connection.openTable(this.tableName);
    await this.establishDimensionsFromTable(this.documentTable);
    return this.documentTable;
  }

  /**
   * Establishes the vector dimension from an existing persisted table when no expectation is
   * configured, so dimension validation also applies across restarts. Best-effort: if the stored
   * vectors cannot be inspected, validation falls back to the configured expectation only.
   * @param table The open document-chunks table.
   */
  private async establishDimensionsFromTable(table: LanceTable): Promise<void> {
    if (this.establishedDimensions !== undefined) return;
    try {
      const rows = await this.readAllRows(table, 1);
      const vector = rows.length > 0 ? rows[0]!['vector'] : undefined;
      const length = vector == null ? undefined : (vector as { length?: unknown }).length;
      if (typeof length === 'number' && length > 0) this.establishedDimensions = length;
    } catch {
      // Dimension validation remains available via the configured expectation; do not fail reads.
    }
  }

  /**
   * Converts a chunk/embedding pair into a persisted row, validating the vector dimension.
   * @param chunk The chunk to store.
   * @param embedding The embedding produced for the chunk's text.
   * @returns The row to persist.
   * @throws With a sanitized error if the vector is malformed or has the wrong dimension.
   */
  private toRow(chunk: Chunk, embedding: Embedding): ChunkRow {
    this.validateVector(embedding, `embedding for chunk "${chunk.id}"`);
    return {
      id: chunk.id,
      documentId: chunk.documentId,
      text: chunk.text,
      order: chunk.order,
      startLine: chunk.startLine ?? null,
      endLine: chunk.endLine ?? null,
      filePath: chunk.filePath ?? null,
      language: chunk.language ?? null,
      type: chunk.type ?? null,
      vector: embedding.vector
    };
  }

  /**
   * Validates an embedding vector against the configured or established dimension.
   * @param embedding The embedding to validate.
   * @param context Human-readable description of the vector's origin, used in error messages.
   * @throws With a sanitized error if the vector is malformed or has the wrong dimension.
   */
  private validateVector(embedding: Embedding, context: string): void {
    const vector = embedding?.vector;
    if (!Array.isArray(vector) || vector.length === 0 || !vector.every((component) => typeof component === 'number' && Number.isFinite(component))) {
      throw new Error(`LanceDB vector store: ${context} must be a non-empty array of finite numbers.`);
    }
    const expected = this.expectedDimensions ?? this.establishedDimensions;
    if (expected !== undefined && vector.length !== expected) {
      throw new Error(`LanceDB vector store: ${context} has ${vector.length} dimensions, but ${expected} dimensions are expected.`);
    }
  }

  /**
   * Executes a vector similarity search, optionally restricted by a metadata filter.
   * @param embedding Query embedding.
   * @param topK Maximum number of results; values below 1 resolve to `[]`.
   * @param whereClause Optional SQL-like predicate restricting eligible rows.
   * @returns Ranked results ordered by descending score.
   */
  private async searchRows(embedding: Embedding, topK: number, whereClause: string | undefined): Promise<SearchResult[]> {
    await this.ensureReady();
    // Resolve the persisted table first so dimension validation can use the dimension established
    // by a previous run when no expectation is configured.
    const table = await this.resolveDocumentTable();
    this.validateVector(embedding, 'query embedding');
    if (table === undefined || topK < 1) return [];
    const rows = await this.runSearch(table, embedding.vector, topK, whereClause);
    return rows.map((row) => this.toSearchResult(row));
  }

  /**
   * Runs the underlying vector search and normalizes the returned rows.
   * @param table The document-chunks table.
   * @param vector Query vector.
   * @param topK Maximum number of results.
   * @param whereClause Optional SQL-like predicate.
   * @returns Raw result rows including the store's distance column.
   */
  private async runSearch(table: LanceTable, vector: number[], topK: number, whereClause: string | undefined): Promise<Array<Record<string, unknown>>> {
    try {
      const builder = table.search(vector) as unknown as {
        where?(clause: string): unknown;
        limit(count: number): unknown;
        toArray(): Promise<Array<Record<string, unknown>>>;
      };
      let current: unknown = builder;
      if (whereClause !== undefined) {
        const where = (current as { where?: (clause: string) => unknown }).where;
        if (typeof where !== 'function') {
          throw new Error('The installed LanceDB version does not support filtered vector search (QueryBuilder.where).');
        }
        current = where.call(current, whereClause);
      }
      const limit = (current as { limit?: (count: number) => unknown }).limit;
      if (typeof limit === 'function') current = limit.call(current, topK);
      const toArray = (current as { toArray?: () => Promise<Array<Record<string, unknown>>> }).toArray;
      if (typeof toArray !== 'function') {
        throw new Error('The installed LanceDB version does not support vector search result retrieval (QueryBuilder.toArray).');
      }
      return await toArray.call(current);
    } catch (error) {
      throw this.describeError('LanceDB vector search failed', error);
    }
  }

  /**
   * Reads up to `limit` rows from a table via the bindings' full-scan query builder.
   * @param table The table to read.
   * @param limit Maximum number of rows to read.
   * @returns The raw rows.
   */
  private async readAllRows(table: LanceTable, limit: number): Promise<Array<Record<string, unknown>>> {
    const queryBuilder = (table as unknown as { query?: () => unknown }).query;
    if (typeof queryBuilder !== 'function') {
      throw new Error('The installed LanceDB version does not support full-table queries (Table.query).');
    }
    let current: unknown = queryBuilder.call(table);
    const limitFn = (current as { limit?: (count: number) => unknown }).limit;
    if (typeof limitFn === 'function') current = limitFn.call(current, limit);
    const toArray = (current as { toArray?: () => Promise<Array<Record<string, unknown>>> }).toArray;
    if (typeof toArray !== 'function') {
      throw new Error('The installed LanceDB version does not support query result retrieval (QueryBuilder.toArray).');
    }
    return toArray.call(current);
  }

  /**
   * Deletes rows matching a SQL-like predicate, mapping failures to sanitized errors.
   * @param table The document-chunks table.
   * @param predicate SQL-like row filter (e.g. `id IN ('a', 'b')`).
   */
  private async deleteRows(table: LanceTable, predicate: string): Promise<void> {
    try {
      await table.delete(predicate);
    } catch (error) {
      throw this.describeError('LanceDB delete failed', error);
    }
  }

  /**
   * Adds rows to the document-chunks table, mapping failures to sanitized errors.
   * @param table The document-chunks table.
   * @param rows The rows to add.
   */
  private async addRows(table: LanceTable, rows: ChunkRow[]): Promise<void> {
    try {
      await table.add(rows);
    } catch (error) {
      throw this.describeError('LanceDB insert failed', error);
    }
  }

  /**
   * Translates a provider-neutral metadata filter into a SQL-like predicate.
   * @param filter The filter to translate; absent fields contribute no clause.
   * @returns The combined predicate, or `undefined` when no filter field is present.
   * @throws If a filter field is present but empty in a way that cannot be expressed safely.
   */
  private buildFilterClause(filter: VectorStoreFilter): string | undefined {
    const clauses: string[] = [];
    if (filter.pathPrefix !== undefined) {
      clauses.push(`${quoteSqlIdentifier('filePath')} LIKE ${quoteSqlString(`${escapeLikePattern(filter.pathPrefix)}%`)}`);
    }
    if (filter.documentId !== undefined) {
      clauses.push(`${quoteSqlIdentifier('documentId')} = ${quoteSqlString(filter.documentId)}`);
    }
    if (filter.type !== undefined) {
      clauses.push(`${quoteSqlIdentifier('type')} = ${quoteSqlString(filter.type)}`);
    }
    if (clauses.length === 0) return undefined;
    return clauses.join(' AND ');
  }

  /**
   * Converts a raw LanceDB result row into the common `SearchResult` shape.
   * @param row The raw row, including the store's `_distance` column.
   * @returns The ranked result; the score is mapped so higher means more relevant.
   */
  private toSearchResult(row: Record<string, unknown>): SearchResult {
    const distance = Number(row['_distance'] ?? 0);
    const chunk: Chunk = {
      id: String(row['id'] ?? ''),
      documentId: String(row['documentId'] ?? ''),
      text: String(row['text'] ?? ''),
      order: Number(row['order'] ?? 0),
      startLine: row['startLine'] === null || row['startLine'] === undefined ? undefined : Number(row['startLine']),
      endLine: row['endLine'] === null || row['endLine'] === undefined ? undefined : Number(row['endLine']),
      filePath: row['filePath'] === null || row['filePath'] === undefined ? undefined : String(row['filePath']),
      language: row['language'] === null || row['language'] === undefined ? undefined : String(row['language']),
      type: row['type'] === null || row['type'] === undefined ? undefined : String(row['type'])
    };
    // LanceDB reports an L2 distance (lower = more similar); map it to a (0, 1] score where
    // higher means more relevant, matching the common `SearchResult` contract.
    const score = Number.isFinite(distance) && distance >= 0 ? 1 / (1 + distance) : 0;
    return { chunk, score };
  }

  /**
   * Maps backing-store failures to concise, credential-free error messages.
   * @param context Human-readable description of the failed operation.
   * @param error Unknown value thrown by the bindings.
   * @returns An Error suitable for the manager's error status path.
   */
  private describeError(context: string, error: unknown): Error {
    // Errors already sanitized inside this adapter (dimension mismatch, unsupported capability)
    // are actionable as-is; wrapping them again would only add noise.
    if (error instanceof Error && error.message.startsWith('LanceDB vector store:')) return error;
    const detail = error instanceof Error ? error.message : String(error);
    return new Error(`${context}: ${detail}`);
  }
}

/**
 * Quotes a value as a SQL string literal for use in LanceDB predicates.
 * @param value The value to quote.
 * @returns The value wrapped in single quotes with embedded quotes doubled.
 */
function quoteSqlString(value: string): string {
  return `'${value.replaceAll("'", "''")}'`;
}

/**
 * Quotes a column name as a SQL identifier for use in LanceDB predicates. DataFusion lowercases
 * unquoted identifiers, so camelCase columns (e.g. `documentId`, `filePath`) must be quoted or
 * predicate resolution fails with "No field named documentid". The installed bindings
 * (`@lancedb/lancedb@0.20.0`, DataFusion 0.29) silently ignore double-quoted identifiers in SQL
 * predicates (they match nothing), so backtick-quoted identifiers are used instead — verified to
 * resolve correctly across equality, `LIKE`, and `IN` predicates in both the delete and search paths.
 * @param name The column name to quote.
 * @returns The name wrapped in backticks with embedded backticks doubled.
 */
function quoteSqlIdentifier(name: string): string {
  return `\`${name.replaceAll('`', '``')}\``;
}

/**
 * Escapes SQL `LIKE` wildcard characters so a user-supplied prefix matches literally.
 * @param value The raw prefix value.
 * @returns The value with backslash-escaped `\`, `%`, and `_` characters.
 */
function escapeLikePattern(value: string): string {
  return value.replaceAll('\\', '\\\\').replaceAll('%', '\\%').replaceAll('_', '\\_');
}