// What a test reads off a PNG that the record does not say: whether anything was painted in a band,
// and whether anything blue or purple was drawn.

import { readFileSync } from "node:fs";

import { PNG } from "pngjs";

const INK = 128;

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
 * The sum over the page of blue minus red, in channel units. Subpixel text anti-aliasing paints
 * warm and cool fringes in pairs, so black text sums near zero on either rasteriser. A blue or
 * purple body sums far above it: shiki's highlighted tokens, Mermaid's lavender boxes.
 *
 * @param path - the PNG, 8-bit RGBA as Playwright writes it
 * @returns the balance, near zero for a page of black text and greys
 */
export function blueOverRed(path: string): number {
  const { data } = PNG.sync.read(readFileSync(path));

  let balance = 0;
  for (let offset = 0; offset < data.length; offset += 4) {
    balance += (data[offset + 2] ?? 0) - (data[offset] ?? 0);
  }

  return balance;
}
