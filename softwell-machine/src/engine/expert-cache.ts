/**
 * src/engine/expert-cache.ts — set-difference LRU expert cache (V4 + V7).
 *
 * The rank-1 mechanism of docs/VIRTUAL-BANDWIDTH.md: per token, the
 * router selects a set S_t of experts at each MoE layer; the cache
 * holds a resident set R per layer, and the fetch for the token is
 * exactly the set difference S_t \\ R_{t-1} — never the whole set,
 * never a weight delta (weights are constants; V5 refutes the delta).
 * Eviction is per-expert LRU (V7.1: expert-granular, above the 4 MiB
 * page layer, which could otherwise evict half an expert).
 *
 * The cache is a weight provider, not just an accounting layer: the
 * compute reads expert weights through `accessMany`, which returns
 * the backing-store weights on a miss (the fetch) and the resident
 * weights on a hit. The computation is therefore identical with the
 * cache on or off — the cache changes which bytes move, never the
 * numbers. Token identity between cache-on and cache-off runs is a
 * testable consequence (test/expert-cache.test.ts).
 *
 * Model-agnostic: the caller supplies the fetch cost per expert
 * (`expertBytes`) and a loader for the weights. On the DeepSeek
 * demo one expert is 196,608 B (float32 gate_up + down); on the
 * real DeepSeek-V4.1 model one routed expert is 67.50 MiB BF16
 * (V4). Capacity is per layer, in experts — V7's water-filling
 * allocation (unequal C_l per layer) is a configuration choice,
 * not a code change: pass a per-layer capacity function.
 *
 * Nothing here touches the engine, the loader, or vRAM: residency
 * is this class's per-layer map, and a miss is a call to the
 * caller's loader. Where the bytes physically come from (vRAM,
 * donor, disk) is the fetch path's job, not the cache's.
 */

export interface ExpertCacheOptions {
  /**
   * Max resident experts per layer. May be a fixed number or a
   * per-layer function (V7 water-filling). 0 = no caching: every
   * access fetches. Must be a non-negative integer at every layer.
   */
  capacityPerLayer: number | ((layerId: number) => number);
  /** Bytes fetched on a miss for one expert at (layerId, expertId). */
  expertBytes: (layerId: number, expertId: number) => number;
}

export interface ExpertCacheLayerStats {
  accesses: number;
  hits: number;
  misses: number;
  /** Bytes fetched on misses at this layer. */
  fetchBytes: number;
  evictions: number;
  residentExperts: number;
  residentBytes: number;
}

export interface ExpertCacheStats {
  accesses: number;
  hits: number;
  misses: number;
  /** Bytes fetched on misses, all layers. */
  fetchBytes: number;
  evictions: number;
  residentExperts: number;
  residentBytes: number;
  perLayer: Map<number, ExpertCacheLayerStats>;
}

export interface ExpertAccessResult<T> {
  /** Expert weights in the same order as the requested ids. */
  values: T[];
  /** Ids already resident before this access (S_t ∩ R_{t-1}). */
  hits: number[];
  /** Ids fetched by this access (S_t \\ R_{t-1}). */
  misses: number[];
}

interface ResidentEntry<T> {
  value: T;
  bytes: number;
}

function emptyLayerStats(): ExpertCacheLayerStats {
  return {
    accesses: 0,
    hits: 0,
    misses: 0,
    fetchBytes: 0,
    evictions: 0,
    residentExperts: 0,
    residentBytes: 0,
  };
}

/**
 * Per-layer LRU expert cache.
 *
 * Invariant: for each layer, the resident map holds at most
 * `capacityPerLayer(layerId)` entries, in LRU order (oldest first).
 * A hit refreshes recency; a miss fetches, inserts, and evicts
 * oldest-first until the capacity holds. Duplicate ids in one
 * `accessMany` call are served once (the set difference is a set).
 */
export class ExpertCache {
  private readonly capacityPerLayer: (layerId: number) => number;
  private readonly expertBytes: (layerId: number, expertId: number) => number;
  /** layerId -> resident experts, insertion order = LRU order. */
  private readonly layers = new Map<number, Map<number, ResidentEntry<unknown>>>();
  private readonly layerStats = new Map<number, ExpertCacheLayerStats>();

  constructor(opts: ExpertCacheOptions) {
    if (typeof opts.capacityPerLayer === "function") {
      this.capacityPerLayer = opts.capacityPerLayer;
    } else {
      const fixed = opts.capacityPerLayer;
      if (!Number.isInteger(fixed) || fixed < 0) {
        throw new Error(`ExpertCache: capacityPerLayer must be a non-negative integer, got ${fixed}`);
      }
      this.capacityPerLayer = () => fixed;
    }
    this.expertBytes = opts.expertBytes;
  }

  capacityFor(layerId: number): number {
    const c = this.capacityPerLayer(layerId);
    if (!Number.isInteger(c) || c < 0) {
      throw new Error(`ExpertCache: capacityPerLayer(${layerId}) must be a non-negative integer, got ${c}`);
    }
    return c;
  }

  /** Experts resident at this layer right now, LRU order (oldest first). */
  resident(layerId: number): number[] {
    const m = this.layers.get(layerId);
    return m === undefined ? [] : [...m.keys()];
  }

  isResident(layerId: number, expertId: number): boolean {
    return this.layers.get(layerId)?.has(expertId) ?? false;
  }

  /**
   * Serve one expert: hit returns the resident weights, miss loads
   * them (the fetch), inserts, and evicts LRU until capacity holds.
   */
  access<T>(layerId: number, expertId: number, load: (expertId: number) => T): { value: T; hit: boolean } {
    const res = this.accessMany(layerId, [expertId], load);
    return { value: res.values[0] as T, hit: res.hits.length === 1 };
  }

  /**
   * Serve a token's chosen set at one layer. The misses are exactly
   * the set difference S_t \\ R_{t-1}; the hits are S_t ∩ R_{t-1}.
   * Recency is refreshed for every served expert (hits and misses
   * alike), in the order given.
   */
  accessMany<T>(
    layerId: number,
    expertIds: number[],
    load: (expertId: number) => T,
  ): ExpertAccessResult<T> {
    const stats = this.statsFor(layerId);
    let resident = this.layers.get(layerId);
    if (resident === undefined) {
      resident = new Map<number, ResidentEntry<unknown>>();
      this.layers.set(layerId, resident);
    }
    const capacity = this.capacityFor(layerId);
    const values: T[] = [];
    const hits: number[] = [];
    const misses: number[] = [];
    const served = new Map<number, T>();
    for (const e of expertIds) {
      const already = served.get(e);
      if (already !== undefined) {
        // Duplicate within one set: the set difference is a set, so
        // serve the already-returned value again without re-counting.
        values.push(already);
        continue;
      }
      stats.accesses++;
      const entry = resident.get(e);
      if (entry !== undefined) {
        // Hit: refresh recency (move to MRU end).
        resident.delete(e);
        resident.set(e, entry);
        stats.hits++;
        values.push(entry.value as T);
        served.set(e, entry.value as T);
        hits.push(e);
        continue;
      }
      // Miss: fetch from the backing store, count the bytes.
      const value = load(e);
      const bytes = this.expertBytes(layerId, e);
      if (!Number.isInteger(bytes) || bytes < 0) {
        throw new Error(`ExpertCache: expertBytes(${layerId}, ${e}) must be a non-negative integer, got ${bytes}`);
      }
      stats.misses++;
      stats.fetchBytes += bytes;
      misses.push(e);
      values.push(value);
      served.set(e, value);
      if (capacity === 0) continue; // No residency: fetch every time.
      resident.set(e, { value, bytes });
      while (resident.size > capacity) {
        const oldest = resident.keys().next();
        if (oldest.done) break;
        resident.delete(oldest.value as number);
        stats.evictions++;
      }
    }
    return { values, hits, misses };
  }

  /** Total resident experts across layers. */
  get residentExperts(): number {
    let n = 0;
    for (const m of this.layers.values()) n += m.size;
    return n;
  }

  /** Total resident bytes across layers. */
  get residentBytes(): number {
    let n = 0;
    for (const m of this.layers.values()) {
      for (const e of m.values()) n += e.bytes;
    }
    return n;
  }

  stats(): ExpertCacheStats {
    let accesses = 0;
    let hits = 0;
    let misses = 0;
    let fetchBytes = 0;
    let evictions = 0;
    const perLayer = new Map<number, ExpertCacheLayerStats>();
    for (const [layerId, s] of this.layerStats) {
      const resident = this.layers.get(layerId);
      const copy: ExpertCacheLayerStats = {
        ...s,
        residentExperts: resident?.size ?? 0,
        residentBytes:
          resident === undefined ? 0 : [...resident.values()].reduce((a, e) => a + e.bytes, 0),
      };
      perLayer.set(layerId, copy);
      accesses += s.accesses;
      hits += s.hits;
      misses += s.misses;
      fetchBytes += s.fetchBytes;
      evictions += s.evictions;
    }
    return {
      accesses,
      hits,
      misses,
      fetchBytes,
      evictions,
      residentExperts: this.residentExperts,
      residentBytes: this.residentBytes,
      perLayer,
    };
  }

  /** Drop all residency and stats (fresh measurement). */
  clear(): void {
    this.layers.clear();
    this.layerStats.clear();
  }

  private statsFor(layerId: number): ExpertCacheLayerStats {
    let s = this.layerStats.get(layerId);
    if (s === undefined) {
      s = emptyLayerStats();
      this.layerStats.set(layerId, s);
    }
    return s;
  }
}
