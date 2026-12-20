import type { Texture } from "@luma.gl/core";

export type TileRequest<T> = {
  key: string;
  load: (signal: AbortSignal) => Promise<T>;
};

export class TileCache<T extends { texture: Texture }> {
  readonly #tiles = new Map<string, T>();
  readonly #loading = new Map<string, AbortController>();
  #neededKeys = new Set<string>();
  readonly #maxTiles: number;
  readonly #onLoad: (tile: T) => void;
  readonly #onError: (error: unknown) => void;
  readonly #onFree: (tile: T) => void;

  constructor(
    maxTiles: number,
    onLoad: (tile: T) => void,
    onError: (error: unknown) => void,
    onFree: (tile: T) => void,
  ) {
    this.#maxTiles = maxTiles;
    this.#onLoad = onLoad;
    this.#onError = onError;
    this.#onFree = onFree;
  }

  get(key: string): T | undefined {
    return this.#tiles.get(key);
  }

  need(requests: TileRequest<T>[]): void {
    this.#neededKeys = new Set(requests.map(({ key }) => key));
    for (const [key, controller] of this.#loading) {
      if (!this.#neededKeys.has(key)) {
        controller.abort();
        this.#loading.delete(key);
      }
    }
    for (const { key, load } of requests) {
      const tile = this.#tiles.get(key);
      if (tile) {
        this.#tiles.delete(key);
        this.#tiles.set(key, tile);
        continue;
      }
      if (this.#loading.has(key)) {
        continue;
      }
      const controller = new AbortController();
      this.#loading.set(key, controller);
      load(controller.signal)
        .then((loaded) => {
          if (controller.signal.aborted) {
            loaded.texture.destroy();
            return;
          }
          this.#tiles.set(key, loaded);
          this.#onLoad(loaded);
        })
        .catch((error: unknown) => {
          if (!controller.signal.aborted) {
            this.#onError(error);
          }
        })
        .finally(() => {
          if (this.#loading.get(key) === controller) {
            this.#loading.delete(key);
          }
        });
    }
  }

  /** List the loaded tiles that the last call of need asked for, in the order asked. */
  listNeeded(): T[] {
    return [...this.#neededKeys]
      .map((key) => this.#tiles.get(key))
      .filter((tile) => tile !== undefined);
  }

  evict(): void {
    for (const [key, tile] of this.#tiles) {
      if (this.#tiles.size <= this.#maxTiles) {
        break;
      }
      if (!this.#neededKeys.has(key)) {
        this.#onFree(tile);
        this.#tiles.delete(key);
      }
    }
  }
}
