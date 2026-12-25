// What a test reads off a PNG that the record does not say: whether anything was painted in a band,
// and whether any of it is in colour.

import { readFileSync } from "node:fs";

import { PNG } from "pngjs";

const INK = 128;
const SATURATION = 64;

/**
 * Count the pixels of rows `from` up to `to` whose red, green and blue all sit under 128: ink on a
 * white page, never a border or a tint.
 *
 * @param path - the PNG, 8-bit RGBA as Playwright writes it
 * @returns the count, 0 when the band holds only light pixels
 */
export function inkPixels(path: string, from: number, to: number): number {
  const { width, data } = PNG.sync.read(readFileSync(path));

  let count = 0;
  for (let offset = from * width * 4; offset < to * width * 4; offset += 4) {
    const red = data[offset] ?? 255;
    const green = data[offset + 1] ?? 255;
    const blue = data[offset + 2] ?? 255;
    if (red < INK && green < INK && blue < INK) count += 1;
  }

  return count;
}

/**
 * Count the pixels whose channels spread by more than 64: shiki's colours, never black text, a grey
 * border or the page.
 *
 * @param path - the PNG, 8-bit RGBA as Playwright writes it
 * @returns the count, 0 for a page of greys
 */
export function colouredPixels(path: string): number {
  const { data } = PNG.sync.read(readFileSync(path));

  let count = 0;
  for (let offset = 0; offset < data.length; offset += 4) {
    const channels = [data[offset] ?? 0, data[offset + 1] ?? 0, data[offset + 2] ?? 0];
    if (Math.max(...channels) - Math.min(...channels) > SATURATION) count += 1;
  }

  return count;
}
